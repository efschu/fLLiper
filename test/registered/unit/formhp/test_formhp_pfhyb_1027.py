"""formhp-prefill-1027 FORMHP-PFHYB: a stream-all prefill window streams only the live cold rows worth their uplink bytes; the
dropped rows' routed lookups run on the CPU engine (layers/moe/formhp_pfhyb.py).

Covered:
  * the choice: ascending expected rows, the kappa price bound, the CPU/uplink balance, the per-window cap, a pure function of
    (layer, T) within a round, nothing dropped without heat or for another T;
  * HostPeerCold: the split covers exactly the kept rows, dropped rows have no owner, kept + dropped = the live rows, the host's
    prefetch prediction is the same split, idle_skipped does not count dropped rows;
  * the residual: its masks, tokens, counts; kept rows streamed + the dropped rows' CPU part == the full reference partial
    (exact, a toy expert function);
  * ResidualIO off a card; the line; the env switch (default on).
"""

from __future__ import annotations

import os
os.environ.setdefault("FLLIPER_FORMHP_PFHYB_WAIT_MEASURED", "0")  # formhp-latte-1029: these tests price the drop rule itself
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "python"))

from flliper.srt.layers.moe import formhp_peer_cold as PC
from flliper.srt.layers.moe import formhp_pfhyb as HY
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

L, E, R = 2, 16, 12  # layers, experts, CPU rows (experts 4..15 live on the CPU tier, row = expert - 4)


def _rows_map():
    hr = np.full((L, E), -1, dtype=np.int32)
    for l in range(L):
        for e in range(4, E):
            hr[l, e] = e - 4
    return hr


def _heat():
    h = np.zeros((L, E))
    h[:, :4] = 1000.0  # GPU experts: most lookups
    for e in range(4, E):
        h[:, e] = float(e - 3)  # cold experts: 1 .. 12, row r has heat r + 1
    return h


def _hyb(kappa=3.0, cpu_ms_max=0.0, heat=True, pe_us=116.0, pr_us=23.5, scale=1.0, lines=None, min_stream_ms=0.0):
    hy = _hyb_raw(kappa, cpu_ms_max, heat, pe_us, pr_us, scale, lines)
    hy.min_stream_ms = min_stream_ms  # the toy layers have 12 rows (~1.3 ms of uplink): below the production floor
    return hy


def _hyb_raw(kappa, cpu_ms_max, heat, pe_us, pr_us, scale, lines):
    return HY.HybridColdSet(heat_fn=(lambda: _heat()) if heat else (lambda: None), rows_fn=_rows_map,
                            cpu_costs_fn=lambda: (pe_us, pr_us, scale), expert_bytes=2_764_824, top_k=10, kappa=kappa,
                            cpu_ms_max=cpu_ms_max, emit=(lines.append if lines is not None else (lambda s: None)))


def test_the_link_s_rate_is_read_at_every_pass(monkeypatch):
    """A slower link leaves more to the processor, from the next pass on; 0 and nothing are the measured rate."""
    monkeypatch.delenv("FLLIPER_FORMHP_PFHYB_UPLINK_GBPS", raising=False)
    hy, left = _hyb(pe_us=20.0, pr_us=1.0), []
    for rate in (None, "13", "0", None):
        monkeypatch.delenv("FLLIPER_FORMHP_PFHYB_UPLINK_GBPS", raising=False) if rate is None else monkeypatch.setenv("FLLIPER_FORMHP_PFHYB_UPLINK_GBPS", rate)
        hy.freeze(256, budget_ms=1.0)
        assert hy._t_s == pytest.approx(2_764_824 / ((13.0 if rate == "13" else HY.UPLINK_GBPS_MEASURED) * 1e6))
        left.append(len(hy.select(0, list(range(R)), 256)[1]))
    assert left[1] > left[0] == left[2] == left[3]


def test_the_choice_drops_the_coldest_rows_first_and_keeps_the_balance():
    hy = _hyb()
    hy.freeze(256, h2d_ms_per_expert=0.106)
    keep, drop, pred = hy.select(0, list(range(R)), 256)
    assert drop and keep and sorted(keep + drop) == list(range(R))
    assert max(drop) < min(keep)  # ascending heat: the coldest rows go to the CPU
    t_s = hy._t_s
    assert pred <= (len(keep)) * t_s + 1e-9  # the CPU part stays below the uplink time of what still streams
    sh = _heat()[0] / _heat()[0].sum()
    lam = 256 * 10 * sh[[r + 4 for r in drop]]
    assert np.all(hy.cpu_ms(lam) <= hy.kappa * t_s + 1e-12)  # each dropped row within the kappa price bound
    # a pure function of (layer, T) within the round
    assert hy.select(0, list(range(R)), 256) == (keep, drop, pred)


def test_kappa_and_the_window_cap_bound_the_cpu_part():
    hy0 = _hyb(kappa=0.0)
    hy0.freeze(256, 0.106)
    assert hy0.select(0, list(range(R)), 256)[1] == []
    capped = _hyb(cpu_ms_max=0.05)
    capped.freeze(256, 0.106)
    _k, drop, pred = capped.select(0, list(range(R)), 256)
    assert pred <= 0.05 + 1e-12
    full = _hyb()
    full.freeze(256, 0.106)
    assert len(drop) <= len(full.select(0, list(range(R)), 256)[1])


def test_a_big_chunk_drops_less_than_a_small_one():
    small, big = _hyb(), _hyb()
    small.freeze(256, 0.106)
    big.freeze(16384, 0.106)
    assert len(big.select(0, list(range(R)), 16384)[1]) <= len(small.select(0, list(range(R)), 256)[1])


def test_nothing_dropped_without_heat_for_another_T_or_unknown_rows():
    hy = _hyb(heat=False)
    hy.freeze(256, 0.106)
    assert hy.select(0, list(range(R)), 256) == (list(range(R)), [], 0.0)
    hy2 = _hyb()
    hy2.freeze(256, 0.106)
    assert hy2.select(0, list(range(R)), 512)[1] == []  # not the frozen round's T
    keep, drop, _ = hy2.select(0, [0, 1, 99], 256)  # row 99 maps to no CPU-tier expert: always streamed
    assert 99 in keep and 99 not in drop


def _pc(hyb):
    sh = PC.create_local({"layers": L, "rows": R, "gu_shape": (1,), "down_shape": (1,), "size": 4 << 20, "expert_bytes": 128})
    sh.offs[:] = 0
    for c in (PC.CARD_P1, PC.CARD_P2):
        sh.stats[c, PC.ST_CAP] = 4
    pc = PC.HostPeerCold(sh, layers=L, stream_all_min=16)
    pc.stream_all_host_only = False
    pc.hyb = hyb
    return pc


class _E:
    sg = su = sd = 1.0


def test_host_peer_cold_splits_only_the_kept_rows_and_dropped_rows_have_no_owner():
    hy = _hyb()
    pc = _pc(hy)
    arena = [_E() for _ in range(R)]
    T = 256
    host = pc.assign(0, 7, None, arena, T, stream=True, n_cold=-1)
    split = pc.last[0]
    drop = pc.dropped_of(0, T)
    assert drop, "the toy heat must drop rows"
    taken = sorted(split[PC.CARD_HOST] + split[PC.CARD_P1] + split[PC.CARD_P2])
    assert sorted(taken + drop) == list(range(R)) and not set(taken) & set(drop)
    own = pc.share.owners[0, 1:]
    assert all(int(own[r]) == PC.NO_OWNER for r in drop)
    assert host == split[PC.CARD_HOST]
    # the host's prefetch of layer 1 and layer 1's own assignment are the same split (pre-assigned)
    pred1 = pc.predict(1, R, T)
    host1 = pc.assign(1, 8, None, arena, T, stream=True, n_cold=-1)
    assert pred1 == host1
    assert pc.round["idle_skipped"] == 0  # dropped live rows are not idle rows
    assert pc.dropped_of(0, T + 1) == drop and pc.dropped_of(0, 8) == []  # asked for another width: what no card has is the processor's, never silently none; a window by the routes leaves nothing out
    line = hy.end_round(1, T)
    assert line == "" or "FORMHP-PFHYB" in line


def test_residual_inputs_masks_tokens_and_counts():
    hy = _hyb()
    slots = torch.tensor([[0, 5, -1], [7, 7, 2], [-1, -1, -1], [1, 3, 0]], dtype=torch.int32)
    w = torch.tensor([[0.5, 0.3, 0.0], [0.2, 0.1, 0.4], [0.0, 0.0, 0.0], [0.25, 0.25, 0.5]])
    tok, sl, ww, n_e, n_r, counts = hy.residual_inputs(slots, w, [0, 7])
    assert tok.tolist() == [0, 1, 3]
    assert sl.tolist() == [[0, -1, -1], [7, 7, -1], [-1, -1, 0]]
    assert torch.allclose(ww, torch.tensor([[0.5, 0.0, 0.0], [0.2, 0.1, 0.0], [0.0, 0.0, 0.5]]))
    assert counts == {0: 2, 7: 2} and n_e == 2 and n_r == 4
    none = hy.residual_inputs(slots, w, [11])
    assert none[0].numel() == 0 and none[1] is None


def _toy_partial(h, slots, w, rows=None):
    """sum over the lookups (optionally only of ``rows``) of w x (row + 1) x h -- an exact stand-in for the experts."""
    out = torch.zeros(h.shape, dtype=torch.float64)
    for t in range(h.shape[0]):
        for j in range(slots.shape[1]):
            r = int(slots[t, j])
            if r < 0 or (rows is not None and r not in rows):
                continue
            out[t] += float(w[t, j]) * (r + 1) * h[t].to(torch.float64)
    return out


def test_kept_rows_streamed_plus_the_cpu_residual_is_the_full_partial():
    torch.manual_seed(0)
    T, H, k = 40, 6, 3
    hy = _hyb()
    pc = _pc(hy)
    arena = [_E() for _ in range(R)]
    pc.assign(0, 7, None, arena, T * 10, stream=True, n_cold=-1)  # a big T so the toy heat drops some rows
    split = pc.last[0]
    drop = pc.dropped_of(0, T * 10)
    assert drop
    h = torch.randn(T, H)
    slots = torch.randint(-1, R, (T, k), dtype=torch.int32)
    w = torch.rand(T, k)
    full = _toy_partial(h, slots, w)
    cards = sum(_toy_partial(h, slots, w, set(split[c])) for c in (PC.CARD_HOST, PC.CARD_P1, PC.CARD_P2))
    tok, sl, ww, n_e, n_r, counts = hy.residual_inputs(slots, w, drop)
    part = _toy_partial(h.index_select(0, tok), sl, ww)
    res = HY.ResidualIO().upload(part, tok, T, H, "cpu")
    assert isinstance(res, HY.CompactPartial) and res.part.shape[0] == tok.numel() < T or tok.numel() == T
    assert torch.allclose(cards + res.dense().to(torch.float64), full, atol=1e-6)
    tot = cards.to(torch.float32).clone()
    res.add_into(tot)
    assert torch.allclose(tot.to(torch.float64), full, atol=1e-5)
    m = T // 2
    head = res.head_added(cards[:m].to(torch.float32).clone(), m)
    assert torch.allclose(head.to(torch.float64), full[:m], atol=1e-5)


def test_residual_io_off_a_card_and_the_line():
    io = HY.ResidualIO()
    s = torch.zeros(2, 2, dtype=torch.int32)
    hdl = io.begin(s, torch.zeros(2, 2), torch.zeros(2, 4))
    a, b, c = io.finish(hdl)
    assert a.shape == (2, 2) and c.shape == (2, 4)
    lines = []
    hy = _hyb(lines=lines)
    hy.freeze(256, 0.106)
    hy.note_window(12, 8, 4, 1.5)
    hy.note_residual(2, 5, 1.2, 1.0, {0: 3, 1: 20}, 4, 6)
    out = hy.end_round(9, 256)
    assert out and lines == [out]
    for frag in ("FORMHP-PFHYB round=9 tokens=256 windows=1 live=12 streamed=8 dropped=4", "unrouted=2", "misses=1",
                 "cpu_rows=5", "uplink_gib_saved="):
        assert frag in out, frag
    assert hy.end_round(10, 256) == ""  # an empty round prints nothing


def test_env_switch_default_on(monkeypatch):
    from flliper.srt.environ import envs

    monkeypatch.delenv("FLLIPER_FORMHP_PFHYB", raising=False)
    # default on again (formhp-cpuw4a16-1029): the CPU tier computes W4A16 -- a Q8_0 tier never takes the rows
    assert envs.FLLIPER_FORMHP_PFHYB.get() is True and HY.enabled()
    assert envs.FLLIPER_FORMHP_PFHYB_KAPPA.get() == pytest.approx(3.0)
    monkeypatch.setenv("FLLIPER_FORMHP_PFHYB", "0")
    assert not HY.enabled()


# ---------------------------------------------------------------------------------------------------------------------
# end to end through the host window (the wp11 rig: exact against the dense reference)
# ---------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def rig_factory():
    sys.path.insert(0, os.path.dirname(__file__))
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


@pytest.mark.parametrize("prefetch", [True, False])
def test_stream_all_window_with_dropped_rows_stays_exact(rig_factory, prefetch):
    sys.path.insert(0, os.path.dirname(__file__))
    import test_formhp_peercold_1026 as pct
    from flliper.srt import formhp_worker_forward as fw
    from flliper.srt.formhp_placement import TIER_CPU
    from flliper.srt.layers.moe.formhp_prefill_cpu_split import PrefillCpuSplit

    rig = rig_factory()
    stream, sh, lines = pct._wire(rig)
    stream.stream_all_min = 1
    pc = rig.host.peer_cold
    pc.stream_all_min = 1
    pc.arenas = stream.arenas
    pc.pre_assign = prefetch
    rig.host.prefill_nosync = True
    for peer in rig.peers.values():
        peer.cold.prefetch = prefetch
    cpu_apply = rig.arenas[TIER_CPU].apply
    calls = []

    def engine(layer, h, slots, w):
        calls.append((layer, int(h.shape[0]), int((slots >= 0).sum())))
        return fw.reference_masked_partial(cpu_apply, layer, h.to(torch.float32), slots, w)

    rig.host.cpu_split = PrefillCpuSplit(engine, cpu_per_expert_us=1.0, cpu_per_row_us=0.1, rates=lambda: (0.1, 0.01, 0.0))
    tm = rig.host.tier_map
    hr = tm.host_cpu_rows()
    heat = np.where(hr >= 0, 0.01, 100.0)  # the CPU-tier experts are cold: the choice drops (some of) them
    hy_lines = []
    pc.hyb = HY.HybridColdSet(heat_fn=lambda: heat, rows_fn=tm.host_cpu_rows,
                              cpu_costs_fn=lambda: (1.0, 0.1, 1.0), expert_bytes=2_764_824, emit=hy_lines.append)
    pc.hyb.min_stream_ms = 0.0
    rig.forward(12)  # prefill, stream-all, no-sync, rows dropped to the CPU: checked against the dense reference, exactly
    rig.forward(12)
    rig.close()
    assert pc.hyb.total["dropped"] > 0 and pc.hyb.fallbacks == 0, pc.hyb.total
    assert calls, "the dropped rows' lookups ran on the CPU engine"
    assert all(n_tok <= 12 for _l, n_tok, _n in calls)  # only the token rows with a dropped lookup went to the CPU
    assert hy_lines and "FORMHP-PFHYB" in hy_lines[-1]
    assert pc.stats["fallbacks"] == 0 and pc.stats["pre_assign_mismatch"] == 0


def _hyb_rig(rig_factory, hyb_on):
    import test_formhp_peercold_1026 as pct
    from flliper.srt import formhp_worker_forward as fw
    from flliper.srt.formhp_placement import TIER_CPU
    from flliper.srt.layers.moe.formhp_prefill_cpu_split import PrefillCpuSplit

    rig = rig_factory()
    stream, sh, _lines = pct._wire(rig)
    stream.stream_all_min = 1
    pc = rig.host.peer_cold
    pc.stream_all_min = 1
    pc.arenas = stream.arenas
    rig.host.prefill_nosync = True
    if rig.host.pfpy is not None:
        rig.host.pfpy = None
    cpu_apply = rig.arenas[TIER_CPU].apply
    calls = []

    def engine(layer, h, slots, w):
        calls.append(int(h.shape[0]))
        return fw.reference_masked_partial(cpu_apply, layer, h.to(torch.float32), slots, w)

    rig.host.cpu_split = PrefillCpuSplit(engine, cpu_per_expert_us=1.0, cpu_per_row_us=0.1, rates=lambda: (0.1, 0.01, 0.0))
    if hyb_on:
        tm = rig.host.tier_map
        heat = np.where(tm.host_cpu_rows() >= 0, 0.01, 100.0)
        pc.hyb = HY.HybridColdSet(heat_fn=lambda: heat, rows_fn=tm.host_cpu_rows, cpu_costs_fn=lambda: (1.0, 0.1, 1.0),
                                  expert_bytes=2_764_824, emit=lambda s: None)
        pc.hyb.min_stream_ms = 0.0
    return rig, calls


@pytest.mark.parametrize("T", [21, 40])
def test_wavefront_with_dropped_rows_is_bit_identical_to_the_plain_stream_all_chunks(rig_factory, T, monkeypatch):
    """The hand-off of range A carries the compact CPU part's A rows (CompactPartial.head_added): the wavefront chunk with rows
    dropped to the CPU equals the same chunk as two sequential plain stream-all chunks, bit for bit."""
    sys.path.insert(0, os.path.dirname(__file__))
    import test_formhp_pfovl_1026 as ov

    heads = []
    orig = HY.CompactPartial.range_added  # formhp-pfpipe-1027: the hand-off adds a range's rows without a host read
    monkeypatch.setattr(HY.CompactPartial, "range_added",
                        lambda self, a, start, n: heads.append((start, n)) or orig(self, a, start, n))
    r_plain, _c0 = _hyb_rig(rig_factory, False)
    r_wf, calls = _hyb_rig(rig_factory, True)
    toy = ov.make_toy(r_plain)
    x = ov.tokens(T)
    m = r_wf.host.a_rows(T)
    assert m > 0 and r_wf.host.split_refusal(T) is None
    y_seq, _ = ov.sequential(r_plain, toy, x, [0, m])
    y_wf, _ = ov.wavefront(r_wf, toy, x, m)
    r_plain.close()
    r_wf.close()
    assert torch.equal(y_wf, y_seq)
    hy = r_wf.host.peer_cold.hyb
    assert hy.total["dropped"] > 0 and hy.fallbacks == 0 and calls
    assert heads and all(h == (0, m) for h in heads)  # range A was handed its rows early, with the CPU part's A rows


# ---------------------------------------------------------------------------------------------------------------------
# formhp-prefill3-1027: formb77b -- the scale ran away, the CPU part sat on the host thread
# ---------------------------------------------------------------------------------------------------------------------
def test_repro_formb77b_the_cpu_scale_does_not_compound_over_a_rounds_windows(monkeypatch):
    """formb77b round 2415: cpu_pred_ms 1620.6 vs 254 measured; the prediction carried the round's FROZEN scale, run() moved the
    scale by measured/pred once per window -> x0.74 per window, ~1e-7 after a round; round 2417 then dropped 4716 of 5000 rows
    (cpu_ms 966.9), later rounds cpu_pred_ms ~1e+27."""
    from flliper.srt.layers.moe.formhp_prefill_cpu_split import SCALE_MAX, SCALE_MIN, PrefillCpuSplit

    clock = {"t": 0.0}
    monkeypatch.setattr(PP_time := __import__("time"), "perf_counter", lambda: clock["t"])
    true_ms_per_window = 254.0 / 48

    def engine(layer, h, slots, w):
        clock["t"] += true_ms_per_window / 1000.0
        return torch.zeros(h.shape[0], 4)

    sp = PrefillCpuSplit(engine, cpu_per_expert_us=78.6, cpu_per_row_us=23.5)
    hy = HY.HybridColdSet(heat_fn=_heat, rows_fn=_rows_map, cpu_costs_fn=lambda: (sp.pe, sp.pr, sp.scale),
                          expert_bytes=2_764_824, emit=lambda s: None)
    hy.freeze(2031, 0.127)
    counts = {r: 6 for r in range(30)}  # 30 experts x 6 rows per window: base ~6.6 ms, measured 5.3
    for _ in range(3 * 48):
        sp.run(0, torch.zeros(4, 4), torch.zeros(4, 2, dtype=torch.int32), torch.zeros(4, 2), 30, 180, hy.pred_ms_of(counts))
    assert SCALE_MIN <= sp.scale <= SCALE_MAX
    base = 30 * 0.0786 + 180 * 0.0235
    assert abs(sp.scale - true_ms_per_window / base) < 0.05  # converged to measured / base, not compounded
    # the clamp holds even for a caller with a wildly wrong prediction
    for _ in range(200):
        sp.run(0, torch.zeros(4, 4), torch.zeros(4, 2, dtype=torch.int32), torch.zeros(4, 2), 1, 1, 1e-6)
    assert sp.scale == SCALE_MAX


def test_a_small_cold_volume_always_streams():
    hy = _hyb(min_stream_ms=HY.MIN_STREAM_MS_PER_LAYER)
    hy.freeze(256, 0.106)
    few = list(range(10))  # 10 rows x ~0.11 ms < MIN_STREAM_MS_PER_LAYER
    assert hy.select(0, few, 256) == (few, [], 0.0)


def test_the_cpu_part_runs_beside_the_window_and_is_joined_at_the_add():
    import threading

    gate = threading.Event()
    started = threading.Event()

    def work():
        started.set()
        gate.wait(5.0)
        return "PART"

    fut = HY.submit_cpu(work)
    seen = []
    pending = HY.PendingCpuPart(fut, lambda res, wait_ms: seen.append((res, wait_ms)) or "UPLOADED", lambda exc: "STREAMED")
    assert started.wait(5.0) and not fut.done()  # the host thread is free while the worker computes
    gate.set()
    assert pending.resolve() == "UPLOADED" and pending.resolve() == "UPLOADED" and len(seen) == 1  # joined once

    def boom():
        raise RuntimeError("engine failed")

    bad = HY.PendingCpuPart(HY.submit_cpu(boom), lambda r, w: "UPLOADED", lambda exc: f"STREAMED:{exc}")
    assert bad.resolve() == "STREAMED:engine failed"
