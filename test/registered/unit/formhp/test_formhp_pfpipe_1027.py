"""formhp-pfpipe-1027 -- the prefill pipeline of Form B: the 3080s fed without waiting for the host thread.

Stage a (XWIN-CREDIT): the next window's early range chunks may go to a 3080 once that 3080 READ the previous occupant of their
request slot (its partial arrived), not only after the host collected it; the 3080 never writes a partial over one the host has
not consumed, also across the window boundary.

Pinned here:
  * the exchange: a peer's partial of chunk 0 of window l waits for the host's consumed flag of its chunk 2 of window l - 1 on
    the same host slot; without the credit (mutant) it overwrites the unread partial and the host's collect of chunk 2 reads the
    wrong payload (named header mismatch);
  * the host's slot rule: collected -> "free"; not collected but every 3080's partial in -> "xwin"; one partial missing, the
    credit off, or pulled partials (R1 out-slots) -> not yet;
  * the wavefront over the real protocol stays bit-identical to the sequential chunks with the credit on, and a slow range A
    (its dense longer than the 3080s' work on range B) puts its next window early by the credit.
"""

from __future__ import annotations

import threading
import time
import types

import pytest
import torch

import formhp_wp11_kit as kit
import test_formhp_exchange_1025 as wp4
import test_formhp_pfovl_1026 as ovl
from flliper.srt import formhp_pf_overlap as pfo
from flliper.srt import formhp_worker_forward as fw
from flliper.srt.layers.moe.formhp_exchange import FormhpHeaderMismatch, plan_chunks
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=40, suite="stage-a-test-cpu")

rig_factory = ovl.rig_factory  # the fixture of the wavefront tests (real host + two peer threads over the fake fabric)


# ---------------------------------------------------------------------------------------------------------------------
# a. the exchange: the peer-side credit across the window boundary
# ---------------------------------------------------------------------------------------------------------------------
def _partial(rows, seed):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(rows, kit.H, generator=g, dtype=torch.float32)


def _send_both(ex, rnd, layer, k, n, seed):
    for peer in (kit.P1, kit.P2):
        ex[peer].send_partial(_partial(8, seed + peer), rnd, layer, k, n, deadline_s=5.0)


@pytest.mark.parametrize("credit", [True, False])
def test_a_peer_never_overwrites_an_unconsumed_partial_of_the_previous_window(credit):
    geo = kit.geometry()  # 8-row sub-chunks, depth 2
    _fab, _tr, ex = wp4._make(geo, "put")
    for r in ex.values():
        r.xwin_credit = credit
    n = 3
    plan = plan_chunks(n * 8, 8)
    total = torch.zeros(n * 8, kit.H)
    # window (0, 0): chunks 0, 1 collected, chunk 2 (slot 0) delivered but NOT collected (the host is in a hand-off)
    for k in range(n):
        _send_both(ex, 0, 0, k, n, seed=10 * k)
        if k < 2:
            ex[kit.HOST].collect_chunk(0, 0, k, plan, total, deadline_s=5.0)
    # window (0, 1) chunk 0 (slot 0 again): put early by the host; the peers compute it and send
    done = threading.Event()
    err = []

    def send_next():
        try:
            _send_both(ex, 0, 1, 0, n, seed=1000)
        except BaseException as exc:  # noqa: BLE001
            err.append(exc)
        done.set()

    t = threading.Thread(target=send_next, daemon=True)
    t.start()
    if credit:
        assert not done.wait(0.3), "the peer wrote over the host slot before the host consumed the previous window's chunk"
        ex[kit.HOST].collect_chunk(0, 0, 2, plan, total, deadline_s=5.0)  # the hand-off ends: chunk 2 collected
        assert done.wait(5.0) and not err
        for peer in (kit.P1, kit.P2):
            assert ex[peer].stats.get("xwin_credit", 0) == 1
        want = sum(_partial(8, 20 + p) for p in (kit.P1, kit.P2))
        assert torch.equal(total[16:24], want)  # chunk 2 of window 0 read intact
        nxt = torch.zeros(n * 8, kit.H)
        ex[kit.HOST].collect_chunk(0, 1, 0, plan, nxt, deadline_s=5.0)
        assert torch.equal(nxt[:8], sum(_partial(8, 1000 + p) for p in (kit.P1, kit.P2)))
    else:
        assert done.wait(5.0)  # mutant: nothing holds the peer back
        with pytest.raises(FormhpHeaderMismatch):
            ex[kit.HOST].collect_chunk(0, 0, 2, plan, total, deadline_s=1.0)
    t.join(5.0)


def test_the_credit_only_binds_the_window_right_after_the_last_write():
    """An older write on the slot (another round, a layer further back) was consumed before this window's requests existed:
    no wait, and no stale use compared across the counter wrap."""
    geo = kit.geometry()
    _fab, _tr, ex = wp4._make(geo, "put")
    n = 3
    plan = plan_chunks(n * 8, 8)
    total = torch.zeros(n * 8, kit.H)
    for k in range(n):
        _send_both(ex, 0, 0, k, n, seed=k)
        if k < 2:
            ex[kit.HOST].collect_chunk(0, 0, k, plan, total, deadline_s=5.0)
    # window (0, 2) -- not the next one -- and (1, 1) in the next round: neither waits on (0, 0) chunk 2
    t0 = time.monotonic()
    _send_both(ex, 0, 2, 0, n, seed=50)
    _send_both(ex, 1, 1, 0, n, seed=60)
    assert time.monotonic() - t0 < 1.0
    assert all(ex[p].stats.get("xwin_credit", 0) == 0 for p in (kit.P1, kit.P2))


# ---------------------------------------------------------------------------------------------------------------------
# b. the host's slot rule
# ---------------------------------------------------------------------------------------------------------------------
def _rt(n, last, *, arrived, xwin=True, pull=False):
    geo = types.SimpleNamespace(buffer_depth=2, pull_depth=5, peers=(1, 2))
    seen = []

    def partial_arrived(peer, r, layer, j):
        seen.append((peer, r, layer, j))
        return peer in arrived

    ex = types.SimpleNamespace(geometry=geo, pull=pull, xwin_credit=xwin, partial_arrived=partial_arrived)
    return types.SimpleNamespace(exchange=ex, _pfo_coll=(7, 3, n, last)), seen


@pytest.mark.parametrize("n,last,k,arrived,xwin,pull,want", [
    (4, 2, 0, (), True, False, "free"),          # slot 0 last held by chunk 2: collected
    (4, 1, 0, (1, 2), True, False, "xwin"),      # chunk 2 not collected, both 3080s delivered it: read
    (4, 1, 0, (1,), True, False, None),          # one 3080 still has it queued
    (4, 1, 0, (1, 2), False, False, None),       # credit off: the old rule
    (4, 1, 0, (1, 2), True, True, None),         # pulled partials: out-slots keep the collected-only rule
    (4, 3, 1, (), True, False, "free"),
    (4, -1, 1, (1, 2), True, False, "xwin"),     # the window just opened (nothing collected), its chunk 3 delivered
])
def test_the_slot_rule(n, last, k, arrived, xwin, pull, want):
    rt, seen = _rt(n, last, arrived=arrived, xwin=xwin, pull=pull)
    assert fw.FormhpHostRuntime._pfo_slot_state(rt, k) == want
    if want == "xwin":
        j = max(j for j in range(n) if j % 2 == k % 2)
        assert {(p, 7, 3, j) for p in (1, 2)} <= set(seen)  # the evidence is the slot's LAST occupant in that window
    rt._pfo_coll = None
    assert fw.FormhpHostRuntime._pfo_slot_state(rt, k) == "free"


# ---------------------------------------------------------------------------------------------------------------------
# c. the wavefront on the real protocol
# ---------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("T", [16, 21, 40, 56])
def test_the_wavefront_with_the_credit_stays_bit_identical(rig_factory, T):
    r_seq, r_wf = rig_factory(), rig_factory()
    assert r_wf.ex[0].xwin_credit
    toy = ovl.make_toy(r_seq)
    x = ovl.tokens(T)
    m = r_wf.host.a_rows(T)
    y_seq, _ = ovl.sequential(r_seq, toy, x, [0, m])
    y_wf, _ = ovl.wavefront(r_wf, toy, x, m)
    assert torch.equal(y_wf, y_seq)
    r_seq.close()
    r_wf.close()
    fw.check_flag_agreement(r_wf.traces[0], {kit.P1: r_wf.traces[kit.P1], kit.P2: r_wf.traces[kit.P2]}, kit.L, depth=2)
    ln = [ln for ln in r_wf.lines if "mode=wavefront" in ln][0]
    assert " xwin_puts=" in ln and " idle_puts=" in ln and " open_ms=" in ln


def test_a_slow_range_a_puts_its_next_window_by_the_credit(rig_factory, monkeypatch):
    """Range A's dense takes longer than the 3080s' work on range B (the formb111/112 hand-off): its early chunks of the next
    window go out at its own open (the 3080s read B's chunks meanwhile), not after B's collects; still exact."""
    r_seq, r_wf = rig_factory(), rig_factory()
    toy = ovl.make_toy(r_seq)
    T = 32  # 4 sub-chunks: A = 2, B = 2 -- A's chunk k of window l + 1 shares its slot with B's chunk k + 2 of window l
    x = ovl.tokens(T)
    m = r_wf.host.a_rows(T)
    assert m == 16
    y_seq, _ = ovl.sequential(r_seq, toy, x, [0, m])
    dense0 = ovl.dense

    def slow_dense(toy_, st, layer, x_, start):
        if start == 0 and pfo.current() is not None:
            time.sleep(0.15)  # range A's dense: longer than the peers' two chunks of B
        return dense0(toy_, st, layer, x_, start)

    monkeypatch.setattr(ovl, "dense", slow_dense)
    y_wf, _ = ovl.wavefront(r_wf, toy, x, m)
    assert torch.equal(y_wf, y_seq)
    r_seq.close()
    r_wf.close()
    ln = [ln for ln in r_wf.lines if "mode=wavefront" in ln][0]
    xwin = int(ln.split(" xwin_puts=")[1].split()[0])
    assert xwin >= kit.L - 1  # every window after the first: A's first chunk went out by the credit
    assert all(r_wf.ex[p].stats.get("xwin_credit", 0) >= 1 for p in (kit.P1, kit.P2))


# ---------------------------------------------------------------------------------------------------------------------
# a2. the hand-off reads nothing from the card: the PFHYB CPU part's head / range add
# ---------------------------------------------------------------------------------------------------------------------
def _old_head_added(cp, a, m):
    sel = cp.tok < int(m)
    if bool(sel.any()):
        a.index_add_(0, cp.tok[sel].to(a.device), cp.part[sel].to(device=a.device, dtype=a.dtype))
    return a


@pytest.mark.parametrize("start,n", [(0, 16), (0, 5), (16, 8), (24, 16), (40, 8)])
def test_the_cpu_parts_range_add_equals_the_selective_add_without_a_host_read(monkeypatch, start, n):
    from flliper.srt.layers.moe.formhp_pfhyb import CompactPartial

    T, Hh = 40, 6
    g = torch.Generator().manual_seed(5)
    tok = torch.tensor([0, 3, 4, 15, 16, 17, 23, 30, 39])
    part = torch.randn(int(tok.numel()), Hh, generator=g)
    part[2, 1] = -0.0
    cp = CompactPartial(tok, part, T, Hh)
    base = torch.randn(T, Hh, generator=g)
    n_eff = max(0, min(n, T - start))
    want = base[start: start + n_eff].clone()
    want[:] = base[start: start + n_eff]
    for i, r in enumerate(tok.tolist()):  # the reference: the selective add, row by row
        if start <= r < start + n_eff:
            want[r - start] += part[i]

    def no_read(*_a, **_k):
        raise AssertionError("the range add read the card (host sync)")

    monkeypatch.setattr(torch.Tensor, "__bool__", no_read)
    monkeypatch.setattr(torch.Tensor, "item", no_read)
    monkeypatch.setattr(torch.Tensor, "tolist", no_read)
    got = cp.range_added(base[start: start + n_eff].clone(), start, n_eff)
    monkeypatch.undo()
    assert torch.equal(got, want)
    if start == 0:
        assert torch.equal(cp.head_added(base[:n_eff].clone(), n_eff), _old_head_added(cp, base[:n_eff].clone(), n_eff))


# ---------------------------------------------------------------------------------------------------------------------
# c. K token ranges in the wavefront (stage c)
# ---------------------------------------------------------------------------------------------------------------------
def wavefront_k(rig, toy, x, cuts, *, slow=None):
    """The chunk as len(cuts) + 1 ranges in a wavefront over the real host runtime (``slow``: {range: seconds} added to that
    range's dense, to let the 3080s run ahead)."""
    T = int(x.shape[0])
    st = ovl.ReqState(T)
    wf = pfo.Wavefront(T, list(cuts))
    bounds = wf.bounds

    def moe(layer, h, ids, w):
        wf_, child = pfo.current()
        return rig.host.moe_forward_wavefront(wf_, child, layer, h, ids, w, kit.shared_out(toy.W, h))

    def body(i):
        a, b = bounds[i], bounds[i + 1]

        def run():
            xi = x[a:b]
            for layer in range(kit.L):
                if slow and i in slow:
                    time.sleep(slow[i])
                h = ovl.dense(toy, st, layer, xi, a)
                ids, w = ovl.route(toy, layer, h)
                out = moe(layer, h, ids, w)
                xi = torch.clamp(torch.round(h.float() + out.float() / 64.0), -3, 3).to(kit.DT)
            return xi

        return run

    outs = wf.run(*(body(i) for i in range(wf.K)))
    return torch.cat(list(outs)), st, wf


@pytest.mark.parametrize("T,cuts", [(32, [8, 16]), (40, [8, 24]), (40, [8, 16, 24]), (64, [16, 32, 48]), (61, [16, 32]),
                                    (24, [8, 16])])
def test_k_ranges_are_bit_identical_to_sequential_chunks_and_to_the_unsplit_chunk(rig_factory, T, cuts):
    r_seq, r_one, r_wf = rig_factory(), rig_factory(), rig_factory()
    toy = ovl.make_toy(r_seq)
    x = ovl.tokens(T)
    y_seq, st_seq = ovl.sequential(r_seq, toy, x, [0] + list(cuts))
    y_one, _ = ovl.sequential(r_one, toy, x, [0])
    y_wf, st_wf, wf = wavefront_k(r_wf, toy, x, cuts)
    assert torch.equal(y_wf, y_seq) and torch.equal(y_wf, y_one)
    assert torch.equal(st_wf.kv, st_seq.kv) and torch.equal(st_wf.s, st_seq.s)
    # the dense order of the diagonal: layer l range r runs after layer l range r - 1 and after layer l - 1 range r
    pos = {(l, s): i for i, (l, s) in enumerate(st_wf.reads)}
    starts = wf.bounds[:-1]
    for l in range(kit.L):
        for r in range(1, wf.K):
            assert pos[(l, starts[r])] > pos[(l, starts[r - 1])]
            if l:
                assert pos[(l, starts[r])] > pos[(l - 1, starts[r])]
    for r in (r_seq, r_one, r_wf):
        r.close()
    fw.check_flag_agreement(r_wf.traces[0], {kit.P1: r_wf.traces[kit.P1], kit.P2: r_wf.traces[kit.P2]}, kit.L, depth=2)
    ln = [ln for ln in r_wf.lines if "mode=wavefront" in ln]
    assert len(ln) == 1
    assert f" ranges={len(cuts) + 1} " in ln[0] and f" split={kit.L} joined=0 " in ln[0]
    assert " range_rows=" + "/".join(str(b - a) for a, b in zip(wf.bounds[:-1], wf.bounds[1:])) + " " in ln[0]


def test_k_ranges_with_slow_early_ranges_put_ahead_and_stay_exact(rig_factory):
    """The early ranges' dense takes longer than the 3080s' chunks: their next windows' chunks go out by the credit / from the
    owner's spins (xwin / idle puts), and the result stays bit-identical."""
    r_seq, r_wf = rig_factory(), rig_factory()
    toy = ovl.make_toy(r_seq)
    T, cuts = 32, [8, 16]
    x = ovl.tokens(T)
    y_seq, _ = ovl.sequential(r_seq, toy, x, [0] + cuts)
    y_wf, _, _ = wavefront_k(r_wf, toy, x, cuts, slow={0: 0.08, 1: 0.08})
    assert torch.equal(y_wf, y_seq)
    r_seq.close()
    r_wf.close()
    ln = [ln for ln in r_wf.lines if "mode=wavefront" in ln][0]
    xwin = int(ln.split(" xwin_puts=")[1].split()[0])
    assert xwin >= 1


def test_k_ranges_back_to_back_with_sequential_rounds_share_one_exchange(rig_factory):
    r = rig_factory()
    toy = ovl.make_toy(r)
    for T, cuts in ((40, [8, 16]), (21, None), (32, [8, 16, 24]), (16, [8])):
        x = ovl.tokens(T, seed=T)
        if cuts is None:
            ovl.sequential(r, toy, x, [0])
        else:
            y, _, _ = wavefront_k(r, toy, x, cuts)
            r_ref = rig_factory()
            y_ref, _ = ovl.sequential(r_ref, ovl.make_toy(r_ref), x, [0])
            r_ref.close()
            assert torch.equal(y, y_ref)
    r.close()
    fw.check_flag_agreement(r.traces[0], {kit.P1: r.traces[kit.P1], kit.P2: r.traces[kit.P2]}, kit.L, depth=2)


def test_a_window_that_cannot_go_early_hands_every_range_after_the_window_in_order(rig_factory, monkeypatch):
    r_seq, r_wf = rig_factory(), rig_factory()
    toy = ovl.make_toy(r_seq)
    T, cuts = 40, [8, 16, 24]
    x = ovl.tokens(T)
    y_seq, _ = ovl.sequential(r_seq, toy, x, [0] + cuts)
    monkeypatch.setattr(r_wf.host, "split_refusal", lambda T_: "routed_window")
    y_wf, _, _ = wavefront_k(r_wf, toy, x, cuts)
    assert torch.equal(y_wf, y_seq)
    r_seq.close()
    r_wf.close()
    ln = [ln for ln in r_wf.lines if "mode=wavefront" in ln][0]
    assert f" split=0 joined={kit.L} " in ln and "join=routed_window:" in ln


def test_the_baton_ring_runs_the_diagonal():
    """Three ranges, two layers, the owner handing in range order: the execution order of the ring."""
    wf = pfo.Wavefront(6, [2, 4])
    log = []

    def early(i):
        def run():
            for layer in range(2):
                log.append(("dense", layer, i))
                wf.yield_next()
                log.append(("rows", layer, i))
            return i
        return run

    def owner():
        for layer in range(2):
            log.append(("dense", layer, 2))
            log.append(("window", layer))
            wf.hand_to(0)
            wf.hand_to(1)
            log.append(("own", layer))
        return 2

    assert wf.run(early(0), early(1), owner) == (0, 1, 2)
    assert log == [("dense", 0, 0), ("dense", 0, 1), ("dense", 0, 2), ("window", 0),
                   ("rows", 0, 0), ("dense", 1, 0), ("rows", 0, 1), ("dense", 1, 1), ("own", 0),
                   ("dense", 1, 2), ("window", 1), ("rows", 1, 0), ("rows", 1, 1), ("own", 1)]


def test_an_exception_in_one_of_k_ranges_is_reraised_and_stops_the_others():
    wf = pfo.Wavefront(6, [2, 4])

    def ok():
        wf.yield_next()
        wf.yield_next()
        return 1

    def bad():
        raise ValueError("range 1")

    def owner():
        wf.hand_to(0)
        return 2

    with pytest.raises(ValueError, match="range 1"):
        wf.run(ok, bad, owner)


@pytest.mark.parametrize("env,adapt,n,depth,want", [
    # formhp-pfhost-1028 F2: auto = 2 ranges until measured rounds say more pay (test_formhp_pfhost_1028.py)
    ("0", "1", 1, 2, []), ("0", "1", 2, 2, [1, 1]), ("0", "1", 3, 2, [1, 2]), ("0", "1", 4, 2, [2, 2]),
    ("0", "1", 5, 2, [2, 3]), ("0", "1", 8, 2, [2, 6]), ("0", "1", 9, 2, [2, 7]),
    # FLLIPER_FORMHP_PF_RANGES_ADAPT=0: the formhp-pfpipe-1027 auto rule
    ("0", "0", 1, 2, []), ("0", "0", 2, 2, [1, 1]), ("0", "0", 3, 2, [1, 2]), ("0", "0", 4, 2, [1, 1, 2]),
    ("0", "0", 5, 2, [1, 2, 2]), ("0", "0", 8, 2, [2, 2, 2, 2]), ("0", "0", 9, 2, [2, 2, 2, 3]),
    # a hard setting wins over both
    ("2", "1", 8, 2, [2, 6]), ("5", "1", 3, 2, [1, 1, 1]), ("3", "1", 4, 2, [1, 1, 2]), ("3", "0", 4, 2, [1, 1, 2]),
])
def test_the_range_rule(monkeypatch, env, adapt, n, depth, want):
    monkeypatch.setenv("FLLIPER_FORMHP_PF_OVERLAP_RANGES", env)
    monkeypatch.setenv("FLLIPER_FORMHP_PF_RANGES_ADAPT", adapt)
    monkeypatch.delenv("FLLIPER_FORMHP_PF_OVERLAP_A_CHUNKS", raising=False)
    pfo.reset_range_policy(probe_every=0)
    assert pfo.range_chunks(n, depth) == want
    if want:
        assert pfo.range_cuts(n * 2048, 2048, depth) == [2048 * sum(want[:i + 1]) for i in range(len(want) - 1)]
        # a last sub-chunk that is not full: the same cut
        monkeypatch.delenv("FLLIPER_FORMHP_PF_OVERLAP_SHORT_A", raising=False)
        assert pfo.range_cuts(n * 2048 - 5, 2048, depth) == [2048 * sum(want[:i + 1]) for i in range(len(want) - 1)]
        # .. FLLIPER_FORMHP_PF_OVERLAP_SHORT_A=1, the rule before: unless range A of two would be the longer one then -- it gives a sub-chunk back (nemochonk-1223, a67eafde82)
        monkeypatch.setenv("FLLIPER_FORMHP_PF_OVERLAP_SHORT_A", "1")
        back = 1 if len(want) == 2 and want[0] > 1 and 2 * want[0] >= n else 0
        assert pfo.range_cuts(n * 2048 - 5, 2048, depth) == [2048 * (sum(want[:i + 1]) - back) for i in range(len(want) - 1)]


@pytest.mark.parametrize("by_range", ["1", "0"])
@pytest.mark.parametrize("T,cuts", [(40, [8, 16]), (40, [8, 16, 24]), (32, [16, 24])])
def test_k_ranges_with_rows_dropped_to_the_cpu_are_bit_identical(rig_factory, T, cuts, monkeypatch, by_range):
    """PFHYB: every early range's hand-off carries the compact CPU part's rows of ITS range (range_added at its start; ds41-1228: of a job of its own, counted from its first row)."""
    import test_formhp_pfhyb_1027 as hybt
    from flliper.srt.layers.moe import formhp_pfhyb as HY

    monkeypatch.setenv(HY.RANGES_ENV, by_range)
    seen = []
    orig = HY.CompactPartial.range_added
    monkeypatch.setattr(HY.CompactPartial, "range_added",
                        lambda self, a, start, n: seen.append((start, n)) or orig(self, a, start, n))
    r_plain, _c0 = hybt._hyb_rig(rig_factory, False)
    r_wf, calls = hybt._hyb_rig(rig_factory, True)
    toy = ovl.make_toy(r_plain)
    x = ovl.tokens(T)
    assert r_wf.host.split_refusal(T) is None
    y_seq, _ = ovl.sequential(r_plain, toy, x, [0] + cuts)
    y_wf, _, wf = wavefront_k(r_wf, toy, x, cuts)
    r_plain.close()
    r_wf.close()
    assert torch.equal(y_wf, y_seq)
    hy = r_wf.host.peer_cold.hyb
    assert hy.total["dropped"] > 0 and hy.fallbacks == 0 and calls
    early = {(0 if by_range == "1" else a, b - a) for a, b in zip(wf.bounds[:-2], wf.bounds[1:-1])}
    assert seen and set(seen) <= early and len(set(seen)) == len(early)


# ---------------------------------------------------------------------------------------------------------------------
# e. image chunks (mm_input_embeds) in the wavefront
# ---------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("cuts", [[6], [2, 6], [2, 4, 8]])
def test_an_image_chunk_is_cut_and_its_merged_embeddings_stay_with_the_parent(cuts):
    """formb112: 14 of 58 chunks >= 8k ran sequentially (reason=field:mm_input_embeds). The VL routine merged the image into the
    forward's input embeddings before the language model; the parent keeps mm_input_embeds for the logits / MTP draft, the
    children carry None, the M-RoPE positions are sliced per range."""
    T, p = 10, 4
    mm = torch.randn(T, 4)
    pos = torch.arange(p, p + T).expand(3, T).contiguous()
    fb = ovl._fb(T=T, p=p, mm_input_embeds=mm, mrope_positions=pos)
    assert pfo.batch_refusal(fb) is None
    kids = pfo.build_children_k(fb, cuts)
    bounds = [0] + cuts + [T]
    assert len(kids) == len(cuts) + 1
    for c, a, b in zip(kids, bounds[:-1], bounds[1:]):
        assert c.mm_input_embeds is None
        assert c.input_ids.tolist() == list(range(a, b))
        assert torch.equal(c.mrope_positions, pos[..., a:b])
        assert c.extend_prefix_lens_cpu == [p + a] and c.extend_seq_lens_cpu == [b - a]
    assert fb.mm_input_embeds is mm  # the parent is untouched


def test_an_unknown_field_beside_the_image_embeddings_is_still_refused_by_name():
    fb = ovl._fb(T=10, p=4, mm_input_embeds=torch.randn(10, 4), cross_attention_custom_mask=torch.ones(10, 10))
    assert pfo.batch_refusal(fb) == "field:cross_attention_custom_mask"
