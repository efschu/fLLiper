"""formhp-pf2b-runner-1108 S1b: the multi-sender exchange geometry (layers/moe/formhp_exchange_multi.py).

* ONE sender (today's form): every owner-window and host-inbox offset and size equals FormhpExchangeGeometry's byte for byte, and ``seq_use``
  of the window sequence ``round x layers + layer`` equals ``slot_use`` -- the live path's geometry is untouched (danger direction: a shifted
  flag offset would let a peer wake on a foreign word);
* THREE senders (5090 + two 3080) over five owners: every owner window holds one block per foreign sender, blocks and slots are disjoint and
  16 B aligned, a card never addresses itself, every sender's seat set is the other owners in rank order, the maps agree with the methods;
* the window budget refuses a geometry that does not fit (naming the rank); bad sender sets are refused;
* the counters stay strictly monotone per physical slot across windows of one sender.
"""

from __future__ import annotations

import itertools

import pytest

from flliper.srt.layers.moe.formhp_exchange import FormhpExchangeGeometry, FormhpShapeMismatch
from flliper.srt.layers.moe.formhp_exchange_multi import MultiSenderGeometry, single_sender
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

R8 = 256 << 20


def _base(peers=(1, 2, 3, 4), depth=2, window=R8, **kw) -> FormhpExchangeGeometry:
    b = dict(host_rank=0, peers=peers, hidden_size=2560, top_k=10, dtype_bytes=2, max_decode_rows=8, prefill_sub_chunk_rows=2048,
             buffer_depth=depth, layers_per_round=48, window_bytes=window, prefill_partial_bytes=2, decode_partial_bytes=2, partial_slot_bytes=2)
    b.update(kw)
    return FormhpExchangeGeometry(**b)


@pytest.mark.parametrize("depth", [2, 4])
@pytest.mark.parametrize("peers", [(1, 2), (1, 2, 3, 4)])
def test_one_sender_is_todays_geometry_byte_for_byte(depth, peers):
    g = _base(peers=peers, depth=depth)
    m = single_sender(g)
    assert m.required_owner_window_bytes(0) == 0   # the host has no request inbox today
    for p in peers:
        assert m.foreign_senders(p) == (0,)
        assert m.required_owner_window_bytes(p) == g.required_peer_window_bytes
        for k in range(depth):
            assert m.owner_req_arrive_flag(p, 0, k) == g.peer_req_arrive_flag(k)
            assert m.owner_part_consumed_flag(p, 0, k) == g.peer_part_consumed_flag(k)
            assert m.owner_req_slot(p, 0, k) == g.peer_req_slot(k)
    assert m.seats_of(0) == g.seat_order
    assert m.sender_flag_bytes(0) == g.host_flag_bytes
    assert m.required_sender_window_bytes(0) == g.required_host_window_bytes
    for p in peers:
        seat = g.seat_of(p)
        assert m.seat_of(0, p) == seat
        for k in range(depth):
            assert m.sender_part_arrive_flag(0, p, k) == g.host_part_arrive_flag(seat, k)
            assert m.sender_part_slot(0, p, k) == g.host_part_slot(seat, k)
    for k in range(depth):
        assert m.sender_req_consumed_flag(0, k) == g.host_req_consumed_flag(k)
    for rnd, layer, chunk in itertools.product((0, 1, 7), (0, 23, 47), (0, 1, 5, 63)):
        assert m.seq_use(rnd * g.layers_per_round + layer, chunk) == g.slot_use(rnd, layer, chunk)


def _spans(m: MultiSenderGeometry, rank: int):
    """(start, end, name) of every flag word and slot in the rank's owner window."""
    out = []
    for s in m.foreign_senders(rank):
        for k in range(m.depth):
            out.append((m.owner_req_arrive_flag(rank, s, k), 4, f"arrive s{s}k{k}"))
            out.append((m.owner_part_consumed_flag(rank, s, k), 4, f"consumed s{s}k{k}"))
            out.append((m.owner_req_slot(rank, s, k), int(m.base.req_chunk_bytes), f"slot s{s}k{k}"))
    return out


def _disjoint(spans):
    sp = sorted(spans)
    for (a, la, na), (b, _lb, nb) in zip(sp, sp[1:]):
        assert a + la <= b, f"{na} [{a}, {a + la}) overlaps {nb} at {b}"


def test_three_senders_five_owners_disjoint_aligned_never_self():
    m = MultiSenderGeometry(base=_base(), senders=(0, 1, 2))
    assert m.owners == (0, 1, 2, 3, 4)
    assert m.foreign_senders(0) == (1, 2) and m.foreign_senders(1) == (0, 2) and m.foreign_senders(3) == (0, 1, 2)
    for r in m.owners:
        sp = _spans(m, r)
        _disjoint(sp)
        assert all(a % 16 == 0 for a, ln, n in sp if n.startswith("slot")), "payload slots must be 16 B aligned"
        assert max((a + ln for a, ln, _ in sp), default=0) <= m.required_owner_window_bytes(r)
    for s in m.senders:
        assert m.seats_of(s) == tuple(o for o in (0, 1, 2, 3, 4) if o != s)
        with pytest.raises(FormhpShapeMismatch):
            m.seat_of(s, s)                       # a card never addresses itself
        with pytest.raises(FormhpShapeMismatch):
            m.owner_req_slot(s, s, 0)
        inbox = [(m.sender_req_consumed_flag(s, k), 4, f"cons{k}") for k in range(m.depth)]
        for o in m.seats_of(s):
            for k in range(m.depth):
                inbox.append((m.sender_part_arrive_flag(s, o, k), 4, f"arr o{o}k{k}"))
                inbox.append((m.sender_part_slot(s, o, k), int(m.base.part_chunk_bytes), f"part o{o}k{k}"))
        _disjoint(inbox)
        assert all(m.sender_part_slot(s, o, k) % 16 == 0 for o in m.seats_of(s) for k in range(m.depth))
    # a 3080 owner with two foreign senders carries two of today's peer windows
    assert m.required_owner_window_bytes(1) == 2 * m.base.required_peer_window_bytes
    fp = m.footprint()
    assert fp[1] == m.required_owner_window_bytes(1) + m.required_sender_window_bytes(1) and fp[3] == m.required_owner_window_bytes(3)


def test_maps_agree_with_methods():
    m = MultiSenderGeometry(base=_base(), senders=(0, 1, 2))
    om = m.owner_window_map(3)
    assert [b["sender"] for b in om["senders"]] == [0, 1, 2]
    for b in om["senders"]:
        assert b["req_slots"] == [m.owner_req_slot(3, b["sender"], k) for k in range(2)]
    sm = m.sender_window_map(1)
    assert [x["rank"] for x in sm["seats"]] == [0, 2, 3, 4]
    assert sm["seats"][2]["part_slots"] == [m.sender_part_slot(1, 3, k) for k in range(2)]


def test_window_budget_and_bad_sender_sets_are_refused():
    g = _base(peers=(1, 2))
    # today's regions fit (host inbox 2 seats x 2 x 10.49 MB), an owner window with two foreign sender blocks (2 x 21.3 MB) does not
    tight = _base(peers=(1, 2), window=max(g.required_host_window_bytes, g.required_peer_window_bytes) + 4096)
    assert 2 * g.required_peer_window_bytes > tight.window_bytes
    single_sender(tight)
    with pytest.raises(FormhpShapeMismatch, match="rank"):
        MultiSenderGeometry(base=tight, senders=(0, 1, 2))
    with pytest.raises(FormhpShapeMismatch):
        MultiSenderGeometry(base=_base(), senders=(0, 0))
    with pytest.raises(FormhpShapeMismatch):
        MultiSenderGeometry(base=_base(peers=(1, 2)), senders=(0, 3))
    with pytest.raises(FormhpShapeMismatch):
        MultiSenderGeometry(base=_base(), senders=())


def test_seq_use_is_monotone_per_slot_across_windows():
    m = MultiSenderGeometry(base=_base(), senders=(0, 1, 2))
    last = {}
    for w in range(200):
        for chunk in range(6):
            k = m.slot_of(chunk)
            u = m.seq_use(w, chunk)
            assert u > last.get(k, 0)
            last[k] = u
    with pytest.raises(FormhpShapeMismatch):
        m.seq_use(0, m.depth * m.base.max_uses_per_window)
    with pytest.raises(FormhpShapeMismatch):
        m.seq_use(-1, 0)
