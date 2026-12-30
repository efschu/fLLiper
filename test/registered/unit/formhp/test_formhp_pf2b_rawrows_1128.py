# SPDX-License-Identifier: Apache-2.0
"""formhp-pf2b-rawrows-1128 (310): the 5090's stream of a layer-bound PF2b episode takes an expert that lives in a CPU row FROM THAT ROW (DMA of the
page-locked ggml bytes + one conversion launch on the card) instead of a second copy in the form ring.

Counted on the dump pf2b-snap-977-ep12: 2586 of the 2592
CPU-tier experts lie in the 5090's 26 stage layers, and every one of them was a ring record too (6.7 GiB twice in host RAM). The decode's zero-copy kernel
computes on the raw rows, so the raw row is the copy that stays; the ring no longer has to hold these experts.

CPU only: a toy block, a toy tier call, a toy mover; ``block_write_rows`` (pinned by test_formhp_pkgg_1027) is replaced by a toy writer of the toy field.
  A  the partials equal the stream without the switch; the store is not asked for an expert that lives in a CPU row; the rows land behind the store's
  B  a raw landing that fails is named once and the store serves those experts (same partial)
  C  a row written while it was read ends the pass by name (the write sequences, formhp-rowseq-1028) -- at a later layer start and at the close
  D  ``host_raw_source``: only CPU-tier experts with a filled row that is not being written; no card mover / the switch off = the store, named
  E  the conversion batch is booked with the stream's blocks
  F  the layer landed AHEAD: the lane takes the store's experts, the rows follow on the copies' stream; a raw landing that fails settles the lane's job"""
from __future__ import annotations

import contextlib
import logging
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from flliper.srt import formhp_pf2b_lbswap as LS
from flliper.srt.formhp_placement import TIER_CPU, TIER_HOST
from flliper.srt.layers.moe import formhp_swap_cascade as SC

E, K, CAP = 12, 3, 8


class _Store:
    def __init__(self):
        self.calls = []

    def get_many(self, keys):
        self.calls.append(list(keys))
        return [torch.full((4,), float(100 * l + e), dtype=torch.float32).view(torch.uint8).clone() for l, e in keys]

    def release_now(self, layer, expert):
        pass


class _Mover:
    """``cpu_to_marlin_stacked`` of the toy: the rows' values as the toy field ``w`` [n, 4] + an exact pair."""

    def __init__(self, fail=False):
        self.calls, self.fail = [], fail

    def cpu_to_marlin_stacked(self, rows):
        self.calls.append(len(rows))
        if self.fail:
            raise RuntimeError("conversion refused")
        return {"w": torch.stack([torch.full((4,), float(r.val), dtype=torch.float32) for r in rows])}, torch.zeros(len(rows), 2)


def _tier(blk, h, slots, weights):
    val = blk.w[:, 0]
    return (torch.where(slots >= 0, val[slots.clamp(min=0).long()], torch.zeros(())) * weights).sum(dim=1, keepdim=True).expand(-1, h.shape[1]).contiguous()


def _write_rows(blk, addrs, fields, exact):
    blk.w[torch.tensor(list(addrs), dtype=torch.long)] = fields["w"]
    return True


@pytest.fixture(autouse=True)
def _toy(monkeypatch):
    for k in (LS.RAW_ROWS_ENV, LS.RAW_BATCH_ENV, LS.LAYER_WHOLE_ENV):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(SC, "block_write_rows", _write_rows)
    yield


def _wave(monkeypatch, missing, raw=(), mover=None, seq=None):
    store = _Store()
    fw = LS.FormWave(store, lambda l: SimpleNamespace(fields=("w",), exact_off=0), torch.device("cpu"), wave=4, tier_fn=_tier, n_experts=E, cache=CAP)
    fw.cache_on = False

    def block(codec):
        if fw.blk is None:
            fw.blk = SimpleNamespace(w=torch.zeros(fw.cap, 4, dtype=torch.float32))
            fw.plan = [(fw.blk.w.view(torch.uint8), 0, 16)]
        return fw.blk

    monkeypatch.setattr(fw, "_block", block)
    fw.missing_fn = missing
    if mover is not None:
        rs = set(raw)

        def raw_fn(layer, exps):
            es = [int(e) for e in exps if int(e) in rs]
            if not es:
                return None
            return es, [SimpleNamespace(val=100 * layer + e) for e in es], [(layer, 50 + e, e) for e in es], [(seq or {}).get((layer, 50 + e), 0) for e in es]

        fw.raw_fn, fw.raw_mover = raw_fn, mover
        fw.raw_seq_fn = (lambda l, r: seq.get((l, r), 0)) if seq is not None else None
    return fw, store


def _batch(seed, resident):
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, E, (10, K), generator=g)
    w = torch.rand(10, K, generator=g)
    h = torch.zeros(10, 2)
    return h, ids, w, ~torch.isin(ids, torch.tensor(sorted(resident)))


RESIDENT = {0, 1, 2, 3, 4}
MISS = lambda layer: [e for e in range(E) if e not in RESIDENT]     # noqa: E731


# ------------------------------------------------------------------------------------------------------------------------------------------ A
def test_310_the_experts_in_cpu_rows_come_from_their_rows_and_the_partials_stay_equal(monkeypatch):
    mv = _Mover()
    raw, s_r = _wave(monkeypatch, MISS, raw=(7, 9, 10), mover=mv)
    old, s_o = _wave(monkeypatch, MISS)
    for layer in (3, 4):
        for n in range(3):
            h, ids, w, want = _batch(10 * layer + n, RESIDENT)
            a, b = raw(layer, h, ids, w, want), old(layer, h, ids, w, want)
            assert torch.allclose(a, b) and float(a.abs().sum()) > 0
    asked = sorted({e for c in s_r.calls for _l, e in c})
    assert asked == [5, 6, 8, 11], "the store is asked only for the experts that live in no CPU row"
    assert sorted({e for c in s_o.calls for _l, e in c}) == [5, 6, 7, 8, 9, 10, 11]
    st = raw.stats
    assert st["raw"] == 6 and st["raw_launches"] == 2 and mv.calls == [3, 3] and st["raw_failed"] == 0 and st["landed"] == 14 and st["raw_bytes"] > 0
    # the store's experts take the first slots (the lane's order), the rows the slots behind them
    assert sorted(raw._slot[e] for e in (5, 6, 8, 11)) == [0, 1, 2, 3] and [raw._slot[e] for e in (7, 9, 10)] == [4, 5, 6]


def test_310_a_layers_rows_go_out_in_batches(monkeypatch):
    monkeypatch.setenv(LS.RAW_BATCH_ENV, "2")
    mv = _Mover()
    raw, _s = _wave(monkeypatch, MISS, raw=(5, 7, 9, 10, 11), mover=mv)
    old, _o = _wave(monkeypatch, MISS)
    h, ids, w, want = _batch(7, RESIDENT)
    assert torch.allclose(raw(2, h, ids, w, want), old(2, h, ids, w, want))
    assert mv.calls == [2, 2, 1] and raw.stats["raw_launches"] == 3 and LS.raw_batch() == 2


# ------------------------------------------------------------------------------------------------------------------------------------------ B
def test_310_a_raw_landing_that_fails_is_named_once_and_the_store_serves_the_experts(monkeypatch, caplog):
    raw, s_r = _wave(monkeypatch, MISS, raw=(7, 9, 10), mover=_Mover(fail=True))
    old, _o = _wave(monkeypatch, MISS)
    with caplog.at_level(logging.WARNING):
        for layer in (3, 4):
            h, ids, w, want = _batch(layer, RESIDENT)
            assert torch.allclose(raw(layer, h, ids, w, want), old(layer, h, ids, w, want))
    assert sorted({e for c in s_r.calls for _l, e in c}) == [5, 6, 7, 8, 9, 10, 11]
    assert raw.stats["raw"] == 0 and raw.stats["raw_failed"] == 6
    assert caplog.text.count("could not be streamed from their CPU rows") == 1 and "formhp-pf2b-rawrows-1128" in caplog.text


def test_310_mutant_without_the_fallback_the_layer_would_miss_its_experts(monkeypatch):
    raw, _s = _wave(monkeypatch, MISS, raw=(7, 9, 10), mover=_Mover(fail=True))
    monkeypatch.setattr(raw, "_land_store", lambda layer, exps, codec, blk, plan, base=0: {} if base else LS.FormWave._land_store(raw, layer, exps, codec, blk, plan, base))
    old, _o = _wave(monkeypatch, MISS)
    h, ids, w, want = _batch(3, RESIDENT)
    with pytest.raises(AssertionError):
        assert torch.allclose(raw(3, h, ids, w, want), old(3, h, ids, w, want))


# ------------------------------------------------------------------------------------------------------------------------------------------ C
def test_310_a_row_written_while_it_was_read_ends_the_pass_by_name(monkeypatch):
    seq = {}
    raw, _s = _wave(monkeypatch, MISS, raw=(7, 9), mover=_Mover(), seq=seq)
    h, ids, w, want = _batch(1, RESIDENT)
    raw(3, h, ids, w, want)
    raw(3, h, ids, w, want)                                   # the same layer again: no check, nothing new
    assert len(raw._raw_chk) == 1
    raw(4, h, ids, w, want)                                   # the next layer's first call: the rows of layer 3 are unwritten
    seq[(3, 57)] = 2                                          # a writer rewrote the row expert 7 of layer 3 was read from
    with pytest.raises(LS.LayerSwapRefused) as ei:
        raw(5, h, ids, w, want)
    assert "written while they were read (torn)" in str(ei.value) and "layer=3 expert=7 cpu_row=57 seq 0->2" in str(ei.value)
    assert raw.stats["raw_torn"] == 1


def test_310_an_entry_is_looked_at_twice_and_the_close_looks_at_what_is_left(monkeypatch, caplog):
    seq = {}
    raw, _s = _wave(monkeypatch, MISS, raw=(7,), mover=_Mover(), seq=seq)
    h, ids, w, want = _batch(1, RESIDENT)
    for layer in (3, 4, 5, 6):
        raw(layer, h, ids, w, want)
    assert len(raw._raw_chk) == 2, "an entry leaves after two looks: the two youngest stay"
    seq[(3, 57)] = 4                                          # long after its two looks: the layer's tier calls are through
    raw(7, h, ids, w, want)
    seq[(7, 57)] = 6
    with caplog.at_level(logging.ERROR):
        raw.close()                                           # the episode's end: named, never raised out of a release
    assert "layer=7 expert=7 cpu_row=57 seq 0->6" in caplog.text and raw._raw_chk == []


def test_310_a_row_that_is_being_written_is_left_to_the_store(monkeypatch):
    rt = _rt({(3, 7): (TIER_CPU, 2), (3, 9): (TIER_CPU, 3)})
    st = _hs({3: [_row(), _row(), _row(), _row()]}, seq={(3, 3): 5})
    monkeypatch.setattr("flliper.srt.formhp_kv_elastic.fill_mover", lambda store: "card-mover")
    raw_fn, mover, seq_fn, why = LS.host_raw_source(rt, st)
    es, rows, keys, seqs = raw_fn(3, [5, 7, 9])
    assert es == [7] and keys == [(3, 2, 7)] and seqs == [0] and mover == "card-mover" and why == "" and seq_fn(3, 3) == 5


# ------------------------------------------------------------------------------------------------------------------------------------------ D
def _row(filled=True):
    return SimpleNamespace(_filled=filled)


def _rt(cells):
    tier = np.full((8, E), TIER_HOST, dtype=np.int64)
    crow = np.full((8, E), -1, dtype=np.int64)
    for (l, e), (t, r) in cells.items():
        tier[l, e], crow[l, e] = t, r
    return SimpleNamespace(tier_map=SimpleNamespace(host_tables=lambda: (torch.from_numpy(tier), None, torch.from_numpy(crow))))


def _hs(cpu, seq=None):
    s = SimpleNamespace(cpu=cpu)
    if seq is not None:
        s.row_seq = lambda l, r: seq.get((int(l), int(r)), 0)
    return s


def test_310_the_source_names_the_cpu_tier_experts_whose_row_holds_bytes(monkeypatch):
    monkeypatch.setattr("flliper.srt.formhp_kv_elastic.fill_mover", lambda store: "card-mover")
    r0, r1, r2 = _row(), _row(filled=False), _row()
    rt = _rt({(3, 5): (TIER_CPU, 0), (3, 6): (TIER_CPU, 1), (3, 7): (1, 2), (3, 8): (TIER_CPU, 9), (3, 9): (TIER_CPU, 2)})
    raw_fn, mover, seq_fn, why = LS.host_raw_source(rt, _hs({3: [r0, r1, r2]}))
    assert why == "" and seq_fn is None
    es, rows, keys, seqs = raw_fn(3, [5, 6, 7, 8, 9, 10])
    # 6: its row holds no bytes; 7: on a partner card; 8: a row index beyond the layer's rows; 10: on the 5090
    assert es == [5, 9] and rows == [r0, r2] and keys == [(3, 0, 5), (3, 2, 9)] and seqs is None
    assert raw_fn(3, [7, 10]) is None and raw_fn(4, [5]) is None


def test_310_without_a_card_mover_or_with_the_switch_off_the_store_serves_as_before(monkeypatch):
    monkeypatch.setattr("flliper.srt.formhp_kv_elastic.fill_mover", lambda store: None)
    assert LS.host_raw_source(_rt({}), _hs({}))[::3] == (None, "the cascade's mover does not convert on the card")
    assert LS.host_raw_source(_rt({}), SimpleNamespace())[3] == "no host cascade store with CPU rows"
    monkeypatch.setenv(LS.RAW_ROWS_ENV, "0")
    assert LS.host_raw_source(_rt({}), _hs({}))[3] == f"{LS.RAW_ROWS_ENV}=0"
    mv = _Mover()
    raw, s_r = _wave(monkeypatch, MISS, raw=(7, 9, 10), mover=mv)       # the switch is read at every layer: off = the store
    old, _o = _wave(monkeypatch, MISS)
    h, ids, w, want = _batch(2, RESIDENT)
    assert torch.allclose(raw(3, h, ids, w, want), old(3, h, ids, w, want))
    assert mv.calls == [] and sorted({e for c in s_r.calls for _l, e in c}) == [5, 6, 7, 8, 9, 10, 11] and raw.stats["raw"] == 0


def test_310_a_source_that_raises_leaves_the_layer_to_the_store(monkeypatch, caplog):
    raw, s_r = _wave(monkeypatch, MISS, raw=(7,), mover=_Mover())
    raw.raw_fn = lambda layer, exps: 1 / 0
    old, _o = _wave(monkeypatch, MISS)
    h, ids, w, want = _batch(2, RESIDENT)
    with caplog.at_level(logging.WARNING):
        assert torch.allclose(raw(3, h, ids, w, want), old(3, h, ids, w, want))
    assert "could not be asked" in caplog.text and sorted({e for c in s_r.calls for _l, e in c}) == [5, 6, 7, 8, 9, 10, 11]


# ------------------------------------------------------------------------------------------------------------------------------------------ E
def test_310_the_conversion_batch_is_booked_with_the_streams_blocks(monkeypatch):
    on = LS.host_stream_mib()
    assert LS.host_raw_mib() == 32 * 2.75 * 2 and on > LS.host_raw_mib()
    monkeypatch.setenv(LS.RAW_BATCH_ENV, "64")
    assert LS.host_stream_mib() == pytest.approx(on + 32 * 2.75 * 2)
    monkeypatch.setenv(LS.RAW_ROWS_ENV, "0")
    assert LS.host_raw_mib() == 0.0 and LS.host_stream_mib() == pytest.approx(on - 32 * 2.75 * 2)


# ------------------------------------------------------------------------------------------------------------------------------------------ F
def _ahead_rig(monkeypatch, mover):
    monkeypatch.setenv(LS.LANE_COPY_ENV, "1")                        # the lane's way (the device chains set it; the code's default is the torch copies)
    fw, store = _wave(monkeypatch, MISS, raw=(7, 9, 10), mover=mover)
    fw.blk2 = SimpleNamespace(w=torch.zeros(fw.cap, 4, dtype=torch.float32))
    fw.plan2 = [(fw.blk2.w.view(torch.uint8), 0, 16)]
    fw.next_fn = lambda layer: (int(layer) + 1, MISS(layer + 1))
    lane = {"asked": [], "settled": []}

    def lane_land(layer, exps, codec, blk, plan, cs, dep=None):
        lane["asked"].append((int(layer), list(exps)))
        for i, e in enumerate(exps):
            blk.w[i] = float(100 * layer + e)
        return {int(e): i for i, e in enumerate(exps)}, 7, [(int(layer), int(e)) for e in exps]

    monkeypatch.setattr(fw, "_lane_land", lane_land)
    monkeypatch.setattr(fw, "_copy_stream", lambda: object())
    monkeypatch.setattr(fw, "_ahead_job_taken", lambda a: True)
    monkeypatch.setattr(fw, "_ahead_settle", lambda a: lane["settled"].append(None if not a else a.get("job")))
    monkeypatch.setattr(torch.cuda, "stream", lambda s: contextlib.nullcontext())
    return fw, store, lane


def test_310_ahead_the_lane_takes_the_stores_experts_and_the_rows_follow(monkeypatch):
    mv = _Mover()
    fw, store, lane = _ahead_rig(monkeypatch, mv)
    old, _o = _wave(monkeypatch, MISS)
    h, ids, w, want = _batch(5, RESIDENT)
    assert torch.allclose(fw(3, h, ids, w, want), old(3, h, ids, w, want))
    assert lane["asked"] == [(4, [5, 6, 8, 11])], "the lane is asked only for the experts the store serves"
    a = fw._ahead
    assert a["layer"] == 4 and a["job"] == 7 and [a["slot_of"][e] for e in (7, 9, 10)] == [4, 5, 6] and len(a["slot_of"]) == 7
    n_store = len(store.calls)
    assert torch.allclose(fw(4, h, ids, w, want), old(4, h, ids, w, want))       # the layer landed ahead is taken: nothing is read again
    assert len(store.calls) == n_store and fw.stats.get("ahead_hits", 0) == 1 and mv.calls == [3, 3, 3]


def test_310_ahead_a_raw_landing_that_fails_settles_the_lanes_job_and_the_layer_lands_at_its_call(monkeypatch):
    fw, store, lane = _ahead_rig(monkeypatch, _Mover(fail=True))
    old, _o = _wave(monkeypatch, MISS)
    h, ids, w, want = _batch(5, RESIDENT)
    assert torch.allclose(fw(3, h, ids, w, want), old(3, h, ids, w, want))
    assert fw._ahead is None and 7 in lane["settled"], "the lane's job is waited for and its records go back"
    assert torch.allclose(fw(4, h, ids, w, want), old(4, h, ids, w, want))       # landed at its first call, the store serving the rows' experts
    assert fw.stats["raw"] == 0 and fw.stats["raw_failed"] >= 6


# ------------------------------------------------------------------------------------------------------------------------------------------ G (311)
def _run_with(raw_fn, mover="card-mover"):
    return SimpleNamespace(episode=3, lb_sender=SimpleNamespace(form_wave=SimpleNamespace(raw_fn=raw_fn, raw_mover=mover)))


def test_311_the_experts_streamed_from_cpu_rows_are_no_candidates_of_the_ring(monkeypatch):
    from flliper.srt import formhp_pf2b_epbuf as EB
    from flliper.srt import formhp_pf2b_exec as EX

    monkeypatch.setattr("flliper.srt.formhp_kv_elastic.fill_mover", lambda store: "card-mover")
    cells = {(0, 2): (TIER_CPU, 0), (0, 5): (TIER_CPU, 1), (1, 4): (TIER_CPU, 0), (1, 6): (1, -1), (1, 7): (4, -1), (5, 3): (TIER_CPU, 0)}
    rt = _rt(cells)
    hs = _hs({0: [_row(), _row(filled=False)], 1: [_row()], 5: [_row()]})
    raw_fn = LS.host_raw_source(rt, hs)[0]
    T = rt.tier_map.host_tables()[0].numpy()
    before = EB.ring_candidates(T, [0, 1], [TIER_HOST])
    assert sorted(before) == [(0, 2), (0, 5), (1, 4), (1, 6), (1, 7)]
    T2, n = EX._ring_table_raw(_run_with(raw_fn), T, [0, 1])
    # (0, 5): its row holds no bytes -- the stream asks the store, so it stays a candidate; layer 5 is not a layer of the 5090's
    assert n == 2 and sorted(EB.ring_candidates(T2, [0, 1], [TIER_HOST])) == [(0, 5), (1, 6), (1, 7)]
    assert int(T[0, 2]) == TIER_CPU and int(T2[5, 3]) == TIER_CPU, "the live table is not touched; other layers are not marked"
    # no raw source on the stream / the switch off / a source that raises: the count of before
    assert EX._ring_table_raw(_run_with(None), T, [0, 1])[1] == 0 and EX._ring_table_raw(SimpleNamespace(), T, [0, 1])[1] == 0
    assert EX._ring_table_raw(_run_with(lambda l, es: 1 / 0), T, [0, 1])[1] == 0
    monkeypatch.setenv(LS.RAW_ROWS_ENV, "0")
    assert EX._ring_table_raw(_run_with(raw_fn), T, [0, 1])[1] == 0
