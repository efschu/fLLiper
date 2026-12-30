"""qwen-uebertrag-1223 (q16): a host inbox in two places -- a 3080 writes its answers straight into the 5090 although the V100 members of the world cannot.

Device, 23.12.2026 (the same prefill code, the same day): the 95B on three cards pushes over BAR1, its 5090 collects by itself and stands 0 ms a pass; the Qwen on five cards logged "to_host
push: world members [3, 4] write the host's inbox through the host-staged window (a member cannot write a region in the 5090's VRAM)", so NOBODY pushed: the 3080s' prefill graphs were
refused ("pull-mode partials"), the card-side collect never ran and the 5090 stood 977 of 2 390 ms.

The REAL classes (link, transports, exchange, host runtime) over fake regions in host memory:
  * the way is decided per partner: both 3080s direct, one of them not, none, switched off -- each named, a 3080 that is not direct loudly;
  * five ranks, two direct and two behind the staged window: a prefill window of several sub-chunks and a decode window, every partner's part once, collected by the host thread and by the card;
  * nobody writes where the other half is read: the 3080s' partials only in the region, the members' only in the staged window, the control tail always in the staged window;
  * the decode endpoint adds the distance to a seat's offsets, the self-tests see the window's own;
  * a member's flag never leaves while its copy is under way;
  * the wavefront of the real host runtime with one direct and one staged partner gives the reference sum;
  * counter-checks: a host that looks for a direct partner in the staged window waits forever, a scratch sized by the moved offsets is refused.
"""
from __future__ import annotations

import os
import threading
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest
import torch

import formhp_wp11_kit as kit
import test_formhp_einecode_la10_transport_1113 as la10
from flliper.srt.layers.moe import formhp_exchange as fx
from flliper.srt.layers.moe import formhp_graph_ops as ops
from flliper.srt.layers.moe import formhp_transport as ft
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=60, suite="stage-a-test-cpu")

H, K = la10.H, la10.K
SUB = 8


def _near(geo, seats=2):
    return geo.host_part_slot(seats, 0)


def _up_opener(calls, regs, refuse=()):
    """The peer -> host regions: ``refuse`` = the edges' sources whose byte check fails (alone or together with others)."""

    def opener(cpu_group, device, sizes, edges, report):
        rank = int(threading.current_thread().name.removeprefix("rank"))
        srcs = tuple(a for a, _b in edges)
        calls.append((rank, tuple(sizes), tuple(edges)))
        if set(srcs) & set(refuse):
            report.update(stage="byte_check", reason=f"rank {sorted(set(srcs) & set(refuse))[0]} -> rank 0: 9 of 65536 bytes differ")
            return None
        return la10._Region(rank, sizes, regs.setdefault(srcs, {}))

    return opener


def _world(tmp_path, refuse=(), near=None):
    calls, regs = [], {}
    geo = la10._geometry((1, 2, 3, 4))
    links, lines, down, _c, _g = la10._select(tmp_path, extra={"bar1_up_opener": _up_opener(calls, regs, refuse), "near_bytes": _near(geo) if near is None else near})
    return links, lines, down, calls, regs, geo


# ---------------------------------------------------------------------------------------------------------------------
# who goes which way
# ---------------------------------------------------------------------------------------------------------------------
def test_both_3080s_write_into_the_host_card_beside_two_members(tmp_path):
    links, lines, _down, calls, regs, geo = _world(tmp_path)
    assert all(l.direct == (1, 2) and not l.push and not l.pull and l.to_host == "bar1" for l in links)
    assert len(calls) == 5 and all(e == ((1, 0), (2, 0)) and s[1:] == (0, 0, 0, 0) and s[0] >= _near(geo) for _r, s, e in calls)       # one collective, the region only on the host
    assert "to_host_path=push_bar1_write:1+2" in lines[0] and "members=3:host_staged,4:host_staged" in lines[0] and "skipped=-" in lines[0]
    assert [ln.split(" why=")[0] for ln in lines[1:]] == [f"FORMHP-TRANSPORT PARTNER rank={r} answers={w}" for r, w in
                                                          ((1, "push_bar1_write"), (2, "push_bar1_write"), (3, "host_staged"), (4, "host_staged"))]
    host, a, m = links[0].make(0), links[1].make(1), links[3].make(3)
    region = regs[(1, 2)]
    assert host.own.__class__ is ft.HostStagedExchangeTransport and not host.pull_partials and host.fenced == (3, 4)
    assert host.inbox_window(1, 64).data_ptr() == host.inbox_window(2, 64).data_ptr() == region[0].tensor.data_ptr() and host.inbox_window(3, 64) is None
    assert isinstance(a.routes[0], ft.SplitHostRoute) and a.route_names() == {0: "bar1"} and m.route_names()[0] == "host_staged"
    assert m.own.fenced_flags and not a.keep[0].fenced_flags and not host.own.fenced_flags


def test_one_partner_that_cannot_does_not_take_the_way_from_the_other(tmp_path, caplog):
    with caplog.at_level("WARNING", logger=ft.logger.name):
        links, lines, _down, calls, regs, _geo = _world(tmp_path, refuse=(2,))
    assert all(l.direct == (1,) for l in links)
    assert sorted({e for _r, _s, e in calls}) == [((1, 0),), ((1, 0), (2, 0)), ((2, 0),)] and len(calls) == 15       # together, then each alone, every rank in every collective
    loud = [r.getMessage() for r in caplog.records if "PARTNER rank=2" in r.getMessage()]
    assert len(loud) == 1 and "9 of 65536 bytes differ" in loud[0] and "the host thread collects them" in loud[0]
    assert not any("PARTNER rank=2" in ln for ln in lines) and any("PARTNER rank=1 answers=push_bar1_write" in ln for ln in lines)
    assert isinstance(links[1].make(1).routes[0], ft.SplitHostRoute) and links[2].make(2).route_names() == {0: "host_staged"} and set(links[0].make(0).inboxes) == {1}


@pytest.mark.parametrize("how", ["switch", "all_refused", "no_near_bytes"])
def test_without_a_direct_partner_the_world_is_as_before(tmp_path, monkeypatch, how):
    if how == "switch":
        monkeypatch.setenv("FLLIPER_FORMHP_TO_HOST_PUSH_MIXED", "0")
    links, lines, _down, calls, _regs, _geo = _world(tmp_path, refuse=(1, 2) if how == "all_refused" else (), near=0 if how == "no_near_bytes" else None)
    assert all(l.direct == () and not l.push for l in links) and "world members [3, 4] write the host's inbox" in lines[0]
    assert (calls == []) == (how != "all_refused")
    host = links[0].make(0)
    assert host.inboxes == {} and host.fenced == () and not links[3].make(3).own.fenced_flags and links[1].make(1).route_names() == {0: "host_staged"}


# ---------------------------------------------------------------------------------------------------------------------
# five ranks: two direct, two behind the staged window
# ---------------------------------------------------------------------------------------------------------------------
def _run(links, geo, rows, *, device_collect, monkeypatch, break_host=None):
    """One prefill window of ``rows`` rows (layer 1) and one decode window (layer 2): every partner answers ``rank * (chunk + 1)``. -> the sums, the host's exchange."""
    if device_collect:
        from flliper.srt.layers.moe import formhp_pfcpp

        formhp_pfcpp.prepare(("cpu",), wait=True)                                       # the CPU build of the stream ops
    monkeypatch.setattr(fx.FormhpExchangeV2, "DC_ALLOW_CPU", bool(device_collect))
    monkeypatch.setenv("FLLIPER_FORMHP_SE5_DEVCOLLECT", "1" if device_collect else "0")
    monkeypatch.setenv("FLLIPER_FORMHP_SE5_DEVCOLLECT_MIN_ROWS", "1")
    # the host's flag into a 3080's window as a word its card can write (on a card: the BAR1 pointer of that window)
    monkeypatch.setattr(ft.Bar1ExchangeTransport, "flag_word", lambda self, dst, off: (int(self.bar1.registry[dst].tensor.data_ptr()) + int(off), False))
    monkeypatch.setattr(ft.HostStagedExchangeTransport, "flag_word", lambda self, dst, off: (int(self.windows.tensor.data_ptr()) + self.windows.layout.span(dst, off, 4)[0], False))
    h = torch.randn(rows, H).to(torch.bfloat16)
    ids = torch.randint(0, 12, (rows, K), dtype=torch.int32)
    w = torch.rand(rows, K)
    out, exs, errs = {}, {}, []
    bar = threading.Barrier(5, timeout=60)

    def body(rank):
        ex = exs[rank] = fx.FormhpExchangeV2(links[rank].make(rank), geo, rank, dtype=torch.bfloat16)
        ex.set_push_peers([3, 4])                                  # as construct_rank does on every rank (PeerCard pull=0)
        if rank == 0 and break_host is not None:
            break_host(ex)
        bar.wait()
        if rank == 0:
            plan = fx.plan_chunks(rows, geo.prefill_sub_chunk_rows)
            total, placed = torch.zeros(rows, H), 0
            for k in range(plan.n_chunks):
                while placed < min(plan.n_chunks, k + geo.buffer_depth):
                    s, c = sum(plan.counts[:placed]), plan.counts[placed]
                    for p in (1, 2, 3, 4):
                        ex.place_request_chunk(p, h[s: s + c], ids[s: s + c], w[s: s + c], 0, 1, placed, plan.n_chunks, deadline_s=8.0)
                    placed += 1
                ex.collect_chunk(0, 1, k, plan, total, deadline_s=8.0)
            ex.devcollect_round_end()
            out[1] = total
            pl = ex.send_request(h[:3], ids[:3], w[:3], 0, 2)
            out[2] = ex.collect_partials(0, 2, torch.zeros(3, H), pl.n_chunks, deadline_s=8.0)
            return
        for layer in (1, 2):
            k, n = 0, None
            while n is None or k < n:
                gh, _gi, _gw, n = ex.await_request(0, layer, k, deadline_s=20.0)
                ex.send_partial(torch.full((gh.shape[0], H), float(rank) * (k + 1)), 0, layer, k, n, deadline_s=20.0)
                k += 1

    def run(r):
        try:
            body(r)
        except BaseException as e:  # noqa: BLE001
            errs.append((r, e))
            bar.abort()

    ts = [threading.Thread(target=run, args=(r,), name=f"rank{r}", daemon=True) for r in range(5)]
    [t.start() for t in ts]
    [t.join(60) for t in ts[:1]]
    return out, exs, errs


@pytest.mark.parametrize("device_collect", [False, True], ids=["host thread", "card"])
def test_every_partner_is_summed_once_whichever_way_it_answers(tmp_path, monkeypatch, device_collect):
    links, _lines, _down, _calls, regs, geo = _world(tmp_path)
    rows = SUB * 4
    out, exs, errs = _run(links, geo, rows, device_collect=device_collect, monkeypatch=monkeypatch)
    assert not errs, errs
    want = torch.cat([torch.full((SUB, H), 10.0 * (k + 1)) for k in range(4)])
    assert torch.equal(out[1], want) and torch.equal(out[2], torch.full((3, H), 10.0))
    ex, region, g = exs[0], regs[(1, 2)], geo
    assert ex.near_seats == (0, 1) and ex.fenced_seats == {2, 3} and not ex.pull
    if device_collect:
        st = ex._dc()
        assert st["on"] and st["chunks"] == 4 and st["fallback_chunks"] == 0, (st["why"], st["seat_why"], st.get("refused"), st.get("gate_passes"), st["seat_ok"])
        assert st["seat_ok"] == {0: True, 1: True, 2: True, 3: True}
    # the 3080s wrote their partials into the region and nowhere else, the members into the staged window and nowhere else
    near, staged = region[0].tensor, ex.window
    flag = lambda win, seat, slot: int(win[g.host_part_arrive_flag(seat, slot): g.host_part_arrive_flag(seat, slot) + 4].view(torch.int32))     # noqa: E731
    for slot in range(geo.buffer_depth):
        for seat in (0, 1):
            assert flag(near, seat, slot) != 0 and flag(staged, seat, slot) == 0
        for seat in (2, 3):
            assert flag(near, seat, slot) == 0 and flag(staged, seat, slot) != 0
    assert {e[1] for p in (1, 2) for e in region[p].log if e[0] == "put"} == {0} and any(e[0] == "fence" for e in region[1].log)


def test_the_boot_says_who_the_card_collects_from_and_what_keeps_the_host_thread_waiting(tmp_path, monkeypatch):
    from flliper.srt import formhp_pf2b_switches as sw

    assert "FLLIPER_FORMHP_SE5_DEVCOLLECT_MIN_ROWS" in sw.NAMES                        # with and without the card's collect in one running server
    links, _l, _d, _c, _r, geo = _world(tmp_path)
    ex = fx.FormhpExchangeV2(links[0].make(0), geo, 0, dtype=torch.bfloat16)
    ex.set_push_peers([3, 4])
    line = ex.devcollect_outlook()
    assert line.startswith("FORMHP-SE5-DEVCOLLECT BOOT on rank=0 seats=0:own_memory,1:own_memory,2:staged_fenced,3:staged_fenced") and line.endswith("why=-")
    monkeypatch.setenv("FLLIPER_FORMHP_SE5_DEVCOLLECT", "0")
    assert "BOOT OFF" in ex.devcollect_outlook() and "FLLIPER_FORMHP_SE5_DEVCOLLECT=0" in ex.devcollect_outlook()
    monkeypatch.delenv("FLLIPER_FORMHP_SE5_DEVCOLLECT")
    (tmp_path / "old").mkdir()
    old = fx.FormhpExchangeV2(la10._select(tmp_path / "old")[0][0].make(0), geo, 0, dtype=torch.bfloat16)
    old.set_push_peers([3, 4])
    assert "BOOT OFF" in old.devcollect_outlook() and "the host thread waits for every partner" in old.devcollect_outlook()


def test_the_captured_answers_of_a_direct_partner_start_at_the_region_in_the_host_card(tmp_path):
    """What a 3080's decode graph asks its way to the host for, on the objects the boot builds: the base its kernels add the slot offsets to is the region's, for the V100s it stays the staged window's."""
    links, _l, _d, _c, regs, geo = _world(tmp_path)
    a, m, host = links[1].make(1), links[3].make(3), links[0].make(0)
    region = regs[(1, 2)]
    host.local_window(geo.window_bytes)                                                  # the staged window exists before anyone asks for its address
    region[1].peers = {0: types.SimpleNamespace(dev_ptr=region[0].tensor.data_ptr())}    # what a mapped BAR1 region of the host card gives
    way = a.routes[0]
    assert a.graph_window_ptr(0) == way.graph_window_ptr(0) == host.inbox_window(1, 64).data_ptr()
    assert way.stream is getattr(way.far, "stream", None)
    way.order_after_current()                                                            # both halves are asked, neither needs to know the call
    for off in (0, 4, way.limit - 4, way.limit):
        assert way.flag_word(0, off) is None or len(way.flag_word(0, off)) == 2
    assert not isinstance(m.routes[0], ft.SplitHostRoute)


def test_a_round_with_relieved_experts_is_the_eager_loops(tmp_path):
    """The real partner side of the relief says whether a round can hold experts of a relieved seat; before its table is there: no."""
    import test_formhp_qwen_relief_wavefront_1223 as rw
    from flliper.srt.layers.moe import formhp_pf_relief as pr

    table = pr.ReliefTable.create(None, 4, 8, stride=2, rec_bytes=2, ring_bytes=64, peer_slots_=8, main_bytes=64)
    ring = torch.zeros(64, dtype=torch.uint8)
    p = pr.PfReliefPeer(1, "cpu", lambda _l: None, "", layers_per_round=4, n_experts=kit.E, sub_chunk_rows=8, tier_fn=lambda *a: None, lander=None, slots=8, attach=lambda _p: (table, ring, ring))
    assert rw.SLOW and p.may_share(3, 28) is False                                       # no table yet: nothing can be this card's
    p.paths = {"tab": "t", "ring": "r"}
    assert p.tick() and p.table is table
    assert p.may_share(3, 28) is True and p.may_share(3, pr.MIN_CHUNKS_DEFAULT) is True and p.may_share(3, 1) is False
    table.write_row(0, p._seq(3, 0), 3, [(5, 0, 1)])
    assert p.may_share(3, 1) is False                                                    # announced, not armed: the window may still be withdrawn
    table.arm_row(0, p._seq(3, 0))
    assert p.may_share(3, 1) is True


def test_a_direct_partner_keeps_the_control_tail_in_the_staged_window(tmp_path):
    links, _lines, _down, _calls, regs, geo = _world(tmp_path)
    host, a = links[0].make(0), links[1].make(1)
    win = host.local_window(geo.window_bytes)
    limit, r = _near(geo), a.routes[0]
    assert r.limit == limit < geo.window_bytes
    tail = limit + 64                                               # (here the members' slots; the control tail lies behind them)
    a.set_flag(0, tail, 77)
    assert int(win[tail: tail + 4].view(torch.int32)) == 77 and int(regs[(1, 2)][0].tensor.count_nonzero()) == 0
    a.set_flag(0, 4, 78)
    assert int(regs[(1, 2)][0].tensor[4: 8].view(torch.int32)) == 78 and int(win[4: 8].view(torch.int32)) == 0
    with pytest.raises(ft.FormhpTransportUnavailable, match="crosses the end"):
        a.stage(torch.zeros(32, dtype=torch.uint8))
        a.put(0, 0, 32, limit - 16)


def test_a_members_flag_waits_for_its_copy(tmp_path):
    links, _lines, _down, _calls, _regs, geo = _world(tmp_path)
    t = links[3].make(3).own
    order = []

    class _Stream:
        def synchronize(self):
            order.append("copy done")

    class _Ev:
        def query(self):
            return False

    t.stream, t._last_ev = _Stream(), _Ev()
    store = t.windows.tensor
    a, _b = t.windows.layout.span(0, 8, 4)
    t.set_flag(0, 8, 5)
    assert order == ["copy done"] and int(store[a: a + 4].view(torch.int32)) == 5 and t.stats["fenced_flags"] == 1 and t.stats["stream_flags"] == 0


# ---------------------------------------------------------------------------------------------------------------------
# the captured kernels' endpoint
# ---------------------------------------------------------------------------------------------------------------------
class _Bases:
    """The transport's device bases, invented (no card): only the arithmetic is looked at."""

    def __init__(self, inner):
        self.inner = inner

    def __getattr__(self, k):
        return getattr(self.inner, k)

    def graph_window_ptr(self, dst):
        return (dst + 1) << 40


def test_the_decode_endpoint_reaches_both_regions_and_a_self_test_sees_the_windows_own_offsets(tmp_path):
    links, _lines, _down, _calls, regs, geo = _world(tmp_path)
    ex = fx.FormhpExchangeV2(_Bases(links[0].make(0)), geo, 0, dtype=torch.bfloat16)
    ep = ops.xchg_endpoint(ex, 1 << 20, readback=False)
    near = regs[(1, 2)][0].tensor.data_ptr()
    for s in range(4):
        base = near if s < 2 else ex.window.data_ptr()
        for off, own in ((ep.host_part_slot_off[s], geo.host_part_slot(s, 0)), (ep.host_part_flag_off[s], geo.host_part_arrive_flag(s, 0))):
            assert (int(ep.host_win) + int(off)) % (1 << 64) == base + own, s
    assert int(ep.host_win) == ex.window.data_ptr() and ops.xchg_endpoint_violation(ep) is None
    own = ops.window_offsets(ep)
    assert [own.host_part_slot_off[s] for s in range(4)] == [geo.host_part_slot(s, 0) for s in range(4)] and ep.host_part_slot_off[0] != own.host_part_slot_off[0]
    dep = ops.DoorEndpointC()
    dep.geom = ops.GeomC(4, H, K, 2)
    dep.layers_per_round = 4
    scratch = ops._PutDoorScratch(ep, dep, lambda n: torch.zeros(int(n), dtype=torch.uint8), 4, 1)
    assert scratch.host_lo == 0 and int(scratch.xep.host_part_slot_off[1]) == geo.host_part_slot(1, 0)
    one = fx.FormhpExchangeV2(_Bases(la10._select(tmp_path / "old")[0][0].make(0)) if (tmp_path / "old").mkdir() is None else None, geo, 0, dtype=torch.bfloat16)
    plain = ops.xchg_endpoint(one, 1 << 20, readback=False)
    assert ops.window_offsets(plain) is plain and [plain.host_part_slot_off[s] for s in range(4)] == [geo.host_part_slot(s, 0) for s in range(4)]


# ---------------------------------------------------------------------------------------------------------------------
# the real host runtime
# ---------------------------------------------------------------------------------------------------------------------
class _NearRegion:
    """The region in the host card one partner writes into, over host memory."""

    def __init__(self, nbytes):
        self.tensor = torch.zeros(int(nbytes), dtype=torch.uint8)
        self.puts = []

    def put(self, dst, ptr, nbytes, offset=0, stream=None):
        import ctypes

        self.puts.append((int(offset), int(nbytes)))
        self.tensor[offset: offset + nbytes] = torch.frombuffer(bytearray(ctypes.string_at(ptr, nbytes)), dtype=torch.uint8)

    def fence(self, dst, stream=None):
        pass


def _mixed_rig(monkeypatch, direct=kit.P1):
    """The WP11 rig whose partner ``direct`` answers into a region of the host, the other one into the host's window."""
    import test_formhp_worker_forward_wp11 as wp11

    geo = kit.geometry(sub_chunk_rows=SUB)
    region = _NearRegion(geo.host_part_slot(geo.seat_of(direct) + 1, 0))
    made = wp11.wp4._make

    class _Routed(ft.RoutedExchangeTransport):
        local_window = None                                            # the kit's fabric leaves the window to the exchange

    def make(g, mode):
        fabric, transports, _old = made(g, mode)
        out, exs = dict(transports), {}
        out[kit.HOST] = _Routed(kit.HOST, transports[kit.HOST], {p: transports[kit.HOST] for p in g.peers},
                                inboxes={direct: ft.Bar1ExchangeTransport.from_region(region, kit.HOST, fence=True)})
        up = ft.Bar1ExchangeTransport.from_region(region, direct, fence=True)
        out[direct] = _Routed(direct, transports[direct], {kit.HOST: ft.SplitHostRoute(up, transports[direct], int(region.tensor.numel()))})
        for r in out:
            exs[r] = fx.FormhpExchangeV2(out[r], g, r, dtype=torch.bfloat16)
            fabric.register(r, exs[r].window)
        return fabric, out, exs

    monkeypatch.setattr(wp11.wp4, "_make", make)
    r = wp11.Rig()
    r.region = region
    return r


@pytest.mark.parametrize("direct", [kit.P1, kit.P2])
def test_passes_and_decode_rounds_of_the_real_runtime_with_one_direct_partner(monkeypatch, direct):
    r = _mixed_rig(monkeypatch, direct)
    try:
        ex = r.ex[kit.HOST]
        assert ex.near_seats == (r.geo.seat_of(direct),)
        for rows in (1, 3, 4, 20, 2, 33):
            r.forward(rows)                                            # each pass is checked against the dense reference inside
        assert not r.errors and r.region.puts and max(o + n for o, n in r.region.puts) <= int(r.region.tensor.numel())
    finally:
        r.stop.set()
        for t in r.threads:
            t.join(10.0)


# ---------------------------------------------------------------------------------------------------------------------
# counter-checks
# ---------------------------------------------------------------------------------------------------------------------
def test_counter_check_a_host_that_looks_in_the_staged_window_never_sees_a_direct_partner(tmp_path, monkeypatch):
    links, _lines, _down, _calls, _regs, geo = _world(tmp_path)

    def blind(ex):
        ex._near = {}

    out, _exs, errs = _run(links, geo, SUB * 2, device_collect=False, monkeypatch=monkeypatch, break_host=blind)
    assert 1 not in out and any(r == 0 and "Deadline" in type(e).__name__ for r, e in errs)


def test_counter_check_a_scratch_sized_by_the_moved_offsets_would_be_enormous(tmp_path, monkeypatch):
    links, _lines, _down, _calls, _regs, geo = _world(tmp_path)
    ex = fx.FormhpExchangeV2(_Bases(links[0].make(0)), geo, 0, dtype=torch.bfloat16)
    ep = ops.xchg_endpoint(ex, 1 << 20, readback=False)
    offs = [int(ep.host_part_slot_off[s]) for s in range(4)]
    assert max(offs) - min(offs) > 16 * geo.window_bytes
