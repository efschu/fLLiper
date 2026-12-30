# SPDX-License-Identifier: Apache-2.0
"""ds41-1228 FORMHP-ROUTED-RING: the 5090's experts of host RAM in a short prompt pass through buffers that are made once a pass; their copies set out in front of the requests and of the card's own experts.

Device (DeepSeek-V4.1, two passes written down): the card's first byte came 4.6 to 13.9 ms after a window of 45 to 95 had begun. CPU only, one file, plain pytest.
"""

from __future__ import annotations

import logging
import os
import sys
import threading
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")

import pytest
import torch

sys.path.insert(0, os.path.dirname(__file__))

import test_formhp_prefill_stream_1026 as ps  # noqa: E402  (real experts; the stand-ins of the card's streams and events)
from test_v100_card_book_1225 import _same as same_bits  # noqa: E402
from test_v100_card_book_1225 import card  # noqa: E402,F401  (a card whose queues run as far apart as its events allow, and a book of its memory)
from test_v100_cold_views_1225 import cold  # noqa: E402,F401
from flliper.srt import formhp_chunk_fit as cf  # noqa: E402
from flliper.srt.layers.moe import formhp_cold_stream as CS  # noqa: E402
from flliper.srt.layers.moe import formhp_heat_ahead as HA  # noqa: E402
from flliper.srt.layers.moe import formhp_pflevel as LV  # noqa: E402
from flliper.srt.layers.moe import formhp_routed_ring as RR  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

LAYERS, E, K = 4, 10, 4


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    saved = {k: list(v) for k, v in CS.ROUTED_MEASURED.items()}
    CS.ROUTED_MEASURED.clear()
    for k in (RR.ENV, LV.ENV, LV.ENV_WAVE):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv(HA.ENV, "0")                                             # (what goes ahead of a window: test_formhp_heat_ahead_1228)
    monkeypatch.setattr(LV, "_expert_bytes", lambda: 1)                         # (the wave of a routed window is the stream's own)
    yield
    CS.ROUTED_MEASURED.clear()
    CS.ROUTED_MEASURED.update(saved)


def _expert(seed):
    g = torch.Generator().manual_seed(seed)
    return types.SimpleNamespace(gu=torch.randint(0, 256, (2, 24), dtype=torch.uint8, generator=g), down=torch.randint(0, 256, (24,), dtype=torch.uint8, generator=g), sg=1.0, su=1.0, sd=1.0)


def _value(gu, down):
    """What an expert adds to a row: any one of its bytes changes it."""
    k = torch.arange(1, 25, dtype=torch.float64)
    return (gu.to(torch.float64) * k).sum((-1, -2)) + 0.5 * (down.to(torch.float64) * k).sum(-1)


def _sums(block, h, slots, w):
    v = torch.where(slots >= 0, block[slots.clamp(min=0).long()] * w.to(torch.float64), torch.zeros((), dtype=torch.float64))
    return (v.sum(1, keepdim=True) * h.to(torch.float64)).to(torch.float32)


def _exact(cs, layer, h, slots, w):
    ex = cs.arenas[layer]
    return _sums(torch.stack([_value(e.gu, e.down) for e in ex]), h, slots, w)


def _same(got, ref):
    assert float(ref.abs().max()) > 1.0
    torch.testing.assert_close(got, ref, rtol=1e-5, atol=1e-5 * float(ref.abs().max()))


def _stream(wave=3, layers=LAYERS):
    cs = CS.GpuStreamColdWave({l: [_expert(100 * l + i) for i in range(E)] for l in range(layers)}, device="cpu", wave=wave, stream_all_min=1 << 30, sub_chunk_rows=5,
                              convert=lambda gu, down, sg, sd: _value(gu, down), tier_fn=_sums, pin=False)
    cs.ca_tier_version = lambda: 0              # (a server's stream has the expert table's: formhp_construct)
    return cs


def _card(monkeypatch, wave=3):
    """The stream with the card's streams and events as stand-ins that write down who waits for whom."""
    log = ps._Log()
    St = ps._fake_cuda(monkeypatch, log)
    cs = _stream(wave)
    cs.cuda, cs.spans, cs._copy_stream, cs._to_device = True, CS._Spans(True, enabled=False), St("copy"), lambda t: t
    return cs, log


def _window(seed, cold, T=12):
    g = torch.Generator().manual_seed(seed)
    pick = torch.randperm(E, generator=g)[:cold].to(torch.int32)
    slots = pick[(torch.arange(T * K).view(T, K) + seed) % cold]
    slots = torch.where((torch.arange(T * K).view(T, K) + seed) % 7 == 0, torch.full_like(slots, -1), slots)
    return torch.randn(T, 4, generator=g) + 2.0, slots, torch.rand(T, K, generator=g), sorted(int(r) for r in torch.unique(slots[slots >= 0]).tolist())


# ---------------------------------------------------------------------------------------------------------------------
# the sums
# ---------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("begun", ["none", "first", "all", "others"])
@pytest.mark.parametrize("wave", [1, 3, 32])
def test_every_window_is_exact_and_the_same_as_with_buffers_a_call(monkeypatch, wave, begun):
    """Two passes over four layers, one to ten experts a window: the same bits as with the ring off, whatever set out early; a second call inside a window (experts another side could not do), too."""
    cs, old = _stream(wave), _stream(wave)
    n = 0
    for turn in range(2):
        for l in range(LAYERS):
            n += 1
            h, slots, w, rows = _window(n, cold=1 + (3 * n) % E)
            if begun != "none":
                cs.routed.begin(l, rows if begun != "others" else rows[::-1] + [0], 12)
            if begun == "all":
                cs.routed.more()
            again = [r for r in range(E) if r not in rows][:2] or rows[:1]
            h2, slots2, w2, _r = _window(n, cold=1, T=7)
            slots2 = torch.where(slots2 >= 0, torch.full_like(slots2, again[0]), slots2)
            got = [cs(l, h, slots, w, rows=rows), cs(l, h2, slots2, w2, rows=again)]
            monkeypatch.setenv(RR.ENV, "0")
            ref = [old(l, h, slots, w, rows=rows), old(l, h2, slots2, w2, rows=again)]
            monkeypatch.delenv(RR.ENV)
            assert all(torch.equal(a, b) for a, b in zip(got, ref)) and cs.stats["waves"] == old.stats["waves"] and cs.stats["experts"] == old.stats["experts"]
            _same(got[0], _exact(cs, l, h, slots, w))
            _same(got[1], _exact(cs, l, h2, slots2, w2))
        cs.end_round()
        assert not cs.routed.bufs and cs.held_bytes() == 0
    st = cs.routed.stats
    assert st["passes"] == 2 and old.routed.stats["passes"] == 0
    assert (st["early"] > 0) == (begun != "none") and (begun != "all" or wave != 3 or st["early"] > st["windows"])


def test_real_experts():
    arenas = {l: [ps.expert(100 * l + 10 * i + 1) for i in range(ps.E)] for l in range(2)}
    cs = CS.GpuStreamColdWave(arenas, device="cpu", wave=3, stream_all_min=1 << 30, tier_fn=ps.marlin_dense_tier_fn, pin=False)
    for l in range(2):
        h, slots, w = ps.window(l, cold=7)
        rows = sorted(int(r) for r in torch.unique(slots[slots >= 0]).tolist())
        cs.routed.begin(l, rows, 12)
        cs.routed.more()
        ps.assert_near(cs(l, h, slots, w, rows=rows), ps.dense_reference(arenas[l], h, slots, w))


def test_a_ring_of_one_group_and_one_that_is_too_small_for_a_window(monkeypatch):
    """Such windows had two experts, this one has ten: a wave after the other through one group."""
    CS.ROUTED_MEASURED[CS._bucket(12)] = [CS.ROUTED_MIN_CALLS, [2], 2]
    cs = _stream(8)
    h, slots, w, rows = _window(5, cold=10)
    assert RR.groups(12, 8)[:2] == (1, 3)                                       # 2 x 1.25, rounded up
    assert cs.routed.begin(0, rows, 12) == 1 and cs.routed.more() == 0
    _same(cs(0, h, slots, w, rows=rows), _exact(cs, 0, h, slots, w))
    assert [tuple(b[0].shape)[0] for b in cs.routed.bufs] == [3] and cs.stats["waves"] == 4


def test_the_line_of_a_pass():
    cs, said = _stream(3), []
    for turn in range(2):
        for l in range(LAYERS):
            h, slots, w, rows = _window(l, cold=8)
            cs.routed.begin(l, rows, 12)
            cs.routed.more()
            cs(l, h, slots, w, rows=rows)
        if turn:
            cs.end_round()                                                      # (the stream's own end comes first in the server)
        cs.routed.end_round(40 + turn, said.append)
        assert not cs.routed.bufs
    cs.routed.end_round(42, said.append)                                        # a pass that had none of it says nothing
    assert len(said) == 2 and all(f"round={40 + i} windows=4 waves=12 early=8 groups=2x3 " in s for i, s in enumerate(said))


def test_a_wide_pass_whose_last_layers_are_routed_changes_rings(monkeypatch):
    cs = _stream(4)
    for l in range(LAYERS):
        cs.stream_all_min = 1 if l < 2 else 1 << 30
        h, slots, w, rows = _window(20 + l, cold=6)
        if l >= 2:
            cs.routed.begin(l, rows, 12)
        _same(cs(l, h, slots, w, **({"rows": rows} if l >= 2 else {})), _exact(cs, l, h, slots, w))
        assert bool(cs._ring) == (l < 2) and bool(cs.routed.bufs) == (l >= 2), "one ring at a time"
    cs.end_round()
    assert cs._ring is None and not cs.routed.bufs


# ---------------------------------------------------------------------------------------------------------------------
# who waits for whom
# ---------------------------------------------------------------------------------------------------------------------
def test_only_a_passs_first_window_waits_for_what_the_card_has_queued(monkeypatch):
    waits = {}
    for on in ("1", "0"):
        with monkeypatch.context() as m:
            m.setenv(RR.ENV, on)
            cs, log = _card(m)
            for turn in range(2):
                for l in range(LAYERS):
                    h, slots, w, rows = _window(l, cold=8)
                    cs.routed.begin(l, rows, 12)
                    cs.routed.more()
                    _same(cs(l, h, slots, w, rows=rows), _exact(cs, l, h, slots, w))
                cs.end_round()
            waits[on] = log.count(("wait_stream", "copy", "cur")), log.count(("wait_stream", "cur", "copy"))
    assert waits == {"1": (2, 2), "0": (2 * LAYERS, 2 * LAYERS)}                # its memory; and its going back, behind the last copy


def test_the_first_waves_are_sent_before_the_call_and_a_group_is_written_when_it_has_been_read(monkeypatch):
    cs, log = _card(monkeypatch)
    sent = []
    real = cs._copy_wave
    cs._copy_wave = lambda experts, wave, buf, consumed, **k: sent.append((list(wave), [b is buf for b in cs.routed.bufs].index(True), getattr(consumed, "id", None))) or real(experts, wave, buf, consumed, **k)
    h, slots, w, rows = _window(3, cold=10)
    assert cs.routed.begin(0, rows, 12) == 1 and [s[0] for s in sent] == [rows[:3]], "in front of the requests: one wave"
    assert cs.routed.more() == 1 and [s[0] for s in sent] == [rows[:3], rows[3:6]], "behind them: the other group; no third one, nothing has been read yet"
    assert cs.routed.more() == 0
    cs(0, h, slots, w, rows=rows)
    assert [r for s in sent for r in s[0]] == rows and [s[1] for s in sent] == [0, 1, 0, 1], "every expert once, the groups in turn"
    assert sent[0][2] is None and sent[1][2] is None and all(s[2] is not None for s in sent[2:])
    done = [e for e in log if e[0] == "record" and e[2] == "cur"]               # behind each wave's compute
    assert [s[2] for s in sent[2:]] == [done[0][1], done[1][1]], "a group's next wave waits for the call that read the last one"
    last = done[-1][1]
    cs.routed.begin(1, rows, 12)                                                # the next window goes on where this one stopped: its first wave waits for that group's reader, not for the card's queue
    assert sent[4][1] == 0 and sent[4][2] == done[2][1] != last
    assert cs.stats["prefetch_hits"] == 2 and cs._iss_n["miss_waves"] == 2


def book_calls(cold, turns=2):  # noqa: F811
    """The routed windows of ``turns`` passes over the book's four layers."""
    calls = []
    for l in list(range(4)) * turns:
        h, slots, w = cold.window(l)
        calls.append(((l, h, slots, w), {"rows": sorted(int(r) for r in torch.unique(slots[slots >= 0]).tolist())}))
    return calls


@pytest.mark.parametrize("deaf", [False, True])
def test_nothing_is_read_before_it_is_there_nor_written_while_it_is_read(cold, card, monkeypatch, deaf):  # noqa: F811
    """Two passes, the first one never ends: its ring goes while its last layer may still be computed. ``deaf`` = the copies do not ask who still reads their group: then this card shows it."""
    monkeypatch.setattr(CS._pfl, "wave_slots", lambda wave: 2)

    def routed(*a, **k):
        cs = cold.make(*a, **k)
        cs.stream_all_min = 1 << 30
        if deaf:
            real = cs._copy_wave
            cs._copy_wave = lambda experts, wave, buf, consumed, **kw: real(experts, wave, buf, None, **kw)
        return cs

    def begin(cs, i):
        if i + 1 < len(calls):
            (l, h, _s, _w), k = calls[i + 1]
            cs.routed.begin(l, k["rows"], int(h.shape[0]))
            cs.routed.more()

    calls = book_calls(cold)
    cs, got = card.run(calls, make=routed, between=begin)
    if deaf and "copy" in card.card.first:
        with pytest.raises(AssertionError):
            same_bits(got, calls, routed())
        return
    same_bits(got, calls, routed())
    assert card.book.wrong == [] and cs.routed.stats["passes"] == 2 and cs.routed.stats["early"] >= 12
    assert sum(b.gone for b in card.book.blocks) == len(card.book.blocks) == 2 * 2 * 2       # two rings of two groups of two tensors, all given back


# ---------------------------------------------------------------------------------------------------------------------
# passes that end otherwise
# ---------------------------------------------------------------------------------------------------------------------
def test_a_pass_that_was_given_up_leaves_its_buffers_to_nobody(monkeypatch):
    cs, log = _card(monkeypatch)
    h, slots, w, rows = _window(1, cold=5)
    for l in (0, 1, 2):
        cs.routed.begin(l, rows, 12)
        cs(l, h, slots, w, rows=rows)
    old = cs.routed.bufs
    cs.routed.begin(2, rows, 12)                                                # the same layer begins again: another pass
    assert cs.routed.bufs is not old and cs.routed.stats["passes"] == 2 and log.count(("wait_stream", "cur", "copy")) == 1
    old = cs.routed.bufs
    _same(cs(0, h, slots, w, rows=rows), _exact(cs, 0, h, slots, w))        # .. or a call of an earlier layer nobody began for
    assert cs.routed.bufs is not old and cs.routed.stats["passes"] == 3
    # what is left of it goes with the experts a pass has lent (the give-back's own rule for the wide ring)
    from flliper.srt import formhp_worker_forward as WF

    monkeypatch.setattr(WF, "get_formhp_host_runtime", lambda: types.SimpleNamespace(cold_stream=cs))
    held = cs.held_bytes()
    assert held > 0 and cf.drop_prefill_ring() == pytest.approx(held / 2**20) and cs.held_bytes() == 0 and cf.drop_prefill_ring() == 0.0


def test_no_room_for_the_groups_the_pass_makes_its_buffers_a_call_and_the_next_one_asks_again(monkeypatch, caplog):
    cs = _stream()
    h, slots, w, rows = _window(4, cold=8)
    ref = cs(0, h, slots, w, rows=rows)
    cs.end_round()
    full, caught = [True], []
    real = torch.empty

    def empty(*a, **k):
        if full[0] and a and isinstance(a[0], tuple) and sys._getframe(1).f_code.co_name in ("_make", "<listcomp>", "<lambda>"):
            raise torch.OutOfMemoryError("not today")
        return real(*a, **k)

    monkeypatch.setattr(RR.torch, "empty", empty)
    monkeypatch.setattr(RR, "_caught", caught.append)
    monkeypatch.setattr(cs, "_routed_bufs", lambda n, T, W, a, b, f=cs._routed_bufs: (full.__setitem__(0, False), f(n, T, W, a, b), full.__setitem__(0, True))[1])
    with caplog.at_level(logging.WARNING, logger=RR.logger.name):
        for l in range(LAYERS):
            assert cs.routed.begin(l, rows, 12) == 0
            got = cs(l, h, slots, w, rows=rows)
            assert not cs.routed.bufs and (l or torch.equal(got, ref))
    assert len(caught) == 1 and len([r for r in caplog.records if "no room" in r.getMessage()]) == 1, "asked once a pass"
    cs.end_round()
    full[0] = False
    assert cs.routed.begin(0, rows, 12) == 1 and cs.routed.bufs


def test_a_copy_that_is_refused_in_front_of_the_requests_is_sent_by_the_call(monkeypatch, caplog):
    from flliper.srt import formhp_worker_forward as fw

    cs = _stream()
    host = types.SimpleNamespace(cold_stream=cs)
    h, slots, w, rows = _window(6, cold=8)
    real, bad = cs._copy_wave, [True]

    def copy(*a, **k):
        if bad[0]:
            raise CS.ColdCopyError("invalid argument")
        return real(*a, **k)

    monkeypatch.setattr(cs, "_copy_wave", copy)
    spent = types.SimpleNamespace(add=lambda k, ms: got.append((k, ms >= 0.0)))
    got = []
    with caplog.at_level(logging.WARNING, logger=fw.logger.name):
        fw.FormhpHostRuntime._routed_ahead(host, 7, 0, spent, rows, 12)
        assert not cs.routed.bufs and host._routed_failed == 1 and "FORMHP-ROUTED-RING round=7 layer=0" in caplog.text
        bad[0] = False
        fw.FormhpHostRuntime._routed_ahead(host, 7, 0, spent)                   # nothing has begun: nothing to go on with
    _same(cs(0, h, slots, w, rows=rows), _exact(cs, 0, h, slots, w))
    assert got == [("cold", True)] * 2 and cs.stats["experts"] == len(rows)
    fw.FormhpHostRuntime._routed_ahead(types.SimpleNamespace(cold_stream=lambda *a: None), 7, 0, None, rows, 12)          # a stream without a ring: as before


# ---------------------------------------------------------------------------------------------------------------------
# what is booked
# ---------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("p99,want", [(None, (2, 32)), (1, (1, 2)), (6, (1, 8)), (25, (1, 32)), (30, (2, 32)), (90, (2, 32))])
def test_the_pass_is_priced_at_the_groups_it_makes(monkeypatch, p99, want):
    from flliper.srt import formhp_plan as P

    cs = _stream(32)
    e0 = cs.arenas[0][0]
    per = int(e0.gu.numel() + e0.down.numel())
    monkeypatch.setattr(P, "expert_layer_bytes", lambda: per)
    monkeypatch.setattr(cf, "ring_bytes_geometry", lambda rows: 64 * per)
    monkeypatch.setattr(CS, "mode_for_rows", lambda rows: "routed")
    if p99 is not None:
        CS.ROUTED_MEASURED[CS._bucket(200)] = [CS.ROUTED_MIN_CALLS, [p99], p99]
    assert RR.groups(200, 32)[:2] == want
    price, src = cf.ring_parts(200)
    cs.routed.begin(0, [0, 1, 2], 200)
    assert len(cs.routed.bufs) == want[0] and cs.routed.size == want[1]
    assert price == cs.held_bytes() == want[0] * want[1] * per and src.startswith("routed-unmeasured" if p99 is None else "routed-measured")


@pytest.mark.parametrize("p99", [None, 6, 90])
@pytest.mark.parametrize("level", ["0", "1"])
def test_the_price_is_never_below_what_the_ring_takes(monkeypatch, level, p99):
    """The wide windows' ring is two waves on Qwen3.8-Flash-Next. RED before: with a group for what goes ahead the pass took three and was priced at two."""
    from flliper.srt import formhp_plan as P

    cs = _stream(32)
    e0 = cs.arenas[0][0]
    per = int(e0.gu.numel() + e0.down.numel())
    monkeypatch.setenv(LV.ENV, level)
    monkeypatch.setenv("FLLIPER_FORMHP_HEAT_AHEAD", "1")                       # (as a server starts; this file has it off elsewhere)
    monkeypatch.setattr(P, "expert_layer_bytes", lambda: per)
    monkeypatch.setattr(cf, "ring_bytes_geometry", lambda rows: 2 * 32 * per)
    monkeypatch.setattr(CS, "mode_for_rows", lambda rows: "routed")
    if p99 is not None:
        CS.ROUTED_MEASURED[CS._bucket(200)] = [CS.ROUTED_MIN_CALLS, [p99], p99]
    price, _src = cf.ring_parts(200)
    cs.routed.begin(0, [0, 1, 2], 200)
    assert price >= cs.held_bytes() > 0 and len(cs.routed.bufs) == RR.groups(200, 32)[0]
    if level == "0":
        assert price <= 2 * 32 * per                                            # (and no more than before where nothing goes ahead)
    monkeypatch.setattr(cf, "ring_bytes_geometry", lambda rows: 0)              # no expert in host RAM: no ring, and nothing is booked
    assert cf.ring_parts(200)[0] == 0


# ---------------------------------------------------------------------------------------------------------------------
# the whole window
# ---------------------------------------------------------------------------------------------------------------------
def test_a_window_begins_with_this_cards_rows_in_front_of_the_requests(monkeypatch):
    import test_formhp_pflevel_1225 as lv
    import test_formhp_worker_forward_wp11 as wp11

    rig = wp11.Rig()
    try:
        stream, _calls, _lines = lv._wire(rig, cpu_us=1e5)
        rig.host.peer_cold.no_cold_cards = frozenset(range(1, rig.host.peer_cold.n_cards))      # (three experts a window: the rig's one card that has any is this one)
        order, place, call = [], rig.host.exchange.place_request_chunk, rig.host._stream_cold
        stream.routed = types.SimpleNamespace(begin=lambda layer, rows, T: order.append(("begin", layer, list(rows), T)), more=lambda: order.append(("more",)), end_round=lambda round_no: order.append(("over",)))
        monkeypatch.setattr(rig.host.exchange, "place_request_chunk", lambda *a, **k: order.append(("request",)) or place(*a, **k))
        monkeypatch.setattr(rig.host, "_stream_cold", lambda layer, *a, **k: order.append(("call", layer, list(k["rows"]))) or call(layer, *a, **k))
        for rows in (12, 30):
            del order[:]
            rig.forward(rows)                                                   # held against the dense reference, exactly
            assert order[-1] == ("over",) and order.count(("over",)) == 1, "nothing of the pass stays behind it"
            at = [i for i, x in enumerate(order) if x[0] == "begin"]
            assert at and all(order[i][3] == rows for i in at)
            for i in at:
                _b, layer, mine, _T = order[i]
                j = next(k for k in range(i, len(order)) if order[k][0] == "call")
                assert order[j] == ("call", layer, mine), "the call finds the window that was begun for it"
                between = [x[0] for x in order[i + 1:j]]
                assert between.index("more") > between.index("request") >= 0 and between.count("more") == 1
        stream.stream_all_min = 4                                               # a wide window has its own ring
        del order[:]
        rig.forward(12)
        assert not any(x[0] in ("begin", "more") for x in order) and any(x[0] == "call" for x in order)
    finally:
        rig.close()


def test_the_switch_is_in_the_switch_file_and_on():
    from flliper.srt import formhp_pf2b_switches as sw

    assert RR.ENV in sw.NAMES and RR.on()


# ---------------------------------------------------------------------------------------------------------------------
# a pass of 64 rows or fewer: its price knows nothing of these experts (FORMHP-SHORT-STAGE)
# ---------------------------------------------------------------------------------------------------------------------
MIB, EXPERT = 1 << 20, 7_770_000


@pytest.fixture
def rtx5090(monkeypatch):
    """The main card of DeepSeek-V4.1 beside a decode: 565 MiB free, 400 of them the hard line; an expert has 7.4 MiB, a routed pass makes 3 groups of 14. ``free`` = MiB."""
    from flliper.srt import formhp_pfpool as pool
    from flliper.srt import formhp_vram_ledger as led

    c = types.SimpleNamespace(free=565, asked=0, pool=pool)

    def free(_torch):
        c.asked += 1
        return c.free * MIB, 32607 * MIB

    monkeypatch.setattr(cf, "_driver_free", free)
    monkeypatch.setattr(led, "card_floor_mib", lambda default: 400)
    for name in ("ceiling_mapup_pending_bytes", "seat_map_pending_bytes", "_return_owed_bytes", "fill_transient_bytes"):
        monkeypatch.setattr(cf, name, lambda: 0)
    monkeypatch.setattr(cf, "side_transient_bytes", lambda: (0, 0))
    monkeypatch.setattr(cf, "SHORT_TOOK", cf.collections.deque(maxlen=cf.SHORT_KEEP))
    monkeypatch.setattr(cf, "SHORT_STAGES", dict.fromkeys(cf.SHORT_STAGES, 0))
    monkeypatch.setattr(pool, "_NOW", dict.fromkeys(pool._NOW, 0))
    monkeypatch.setattr(RR, "parts_of", lambda _form: (EXPERT * 2 // 3, EXPERT - EXPERT * 2 // 3))
    c.returned, c.unused, c.drawn, c.given_back = 0, 400, None, 0                  # (``drawn``: MiB torch asks the driver for the next ring, None = for all of it)
    monkeypatch.setattr(RR, "_cache", lambda: (c.returned, c.unused * MIB))
    c.rings = 0                                                                   # (what the driver has given for rings, and torch has not given back)
    monkeypatch.setattr(RR, "_reserved", lambda: 10_000 * MIB + c.rings)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: c.__dict__.update(given_back=c.given_back + 1, rings=0))
    real = CS._slot_buf

    def slot(role, n, shape, device):
        if role == "w2":
            c.rings += n * EXPERT if c.drawn is None else c.drawn * MIB // 3
        return real(role, n, shape, device)

    monkeypatch.setattr(CS, "_slot_buf", slot)
    monkeypatch.setattr(RR, "groups", lambda _T, _wave: (3, 14, None))
    monkeypatch.setattr(RR.RoutedRing, "held_bytes", lambda self: len(self.bufs) * self.size * EXPERT)
    monkeypatch.setattr(CS, "note_routed_buffers", lambda bufs: RR._staged(sum(int(b[0].shape[0]) for b in bufs) * EXPERT, False))
    c.book = types.SimpleNamespace(scopes={}, _lock=threading.Lock(), hold=None)
    c.book.post = lambda name, mib: c.book.scopes.update({name: mib}) if mib > 0 else c.book.scopes.pop(name, None)
    monkeypatch.setitem(led._CARD, "ledger", c.book)
    return c


def _short_pass(cs, rows, cold=2, T=12):
    """A pass whose every window brings ``cold`` experts -> the most bytes its buffers had."""
    for l in range(LAYERS):
        h, slots, w, asked = _window(l, cold=cold, T=T)
        cs.routed.begin(l, asked, T)
        _same(cs(l, h, slots, w, rows=asked), _exact(cs, l, h, slots, w))
    cs.routed.end_round(1, emit=lambda _t: None)


def test_a_short_pass_brings_experts_through_what_the_card_has_over_its_price(rtx5090):
    """Eight passes that brought nobody from host RAM, then one of 31 rows with two such experts a window. MUTANT (the ring of any routed pass): 311 MiB beside a price of 88, and 242 of the card's 565 stay free, below the hard line."""
    c, cs = rtx5090, _stream(wave=14)
    for took in (4, 3, 12, 2, 10, 12, 4, 3):
        with c.pool.pass_scope(30, True):
            pass
        cf.note_short_pass(30, took * MIB)
    price = cf.short_rest_bytes(31)
    assert price == (2 * 12 + 64) * MIB and cf.short_rest_room() == 165 * MIB > price, "it goes without working out a width"
    c.asked = 0
    with c.pool.pass_scope(31, True):
        _short_pass(cs, 31)
        staged, ring = c.pool.staged_now()
        assert c.asked == 1, "the card is asked once a pass"
    assert ring and staged == 3 * 3 * EXPERT <= 77 * MIB, "three groups of three experts where 42 were asked for"
    assert c.free * MIB - 12 * MIB - staged >= 400 * MIB
    cf.note_short_pass(31, 12 * MIB + staged)
    assert cf.short_rest_bytes(31) == price, "and no short pass behind it is dearer for it"
    assert "9 short passes: experts of host RAM in the ring in 1 (at most 66 MiB), in buffers a call in 0" in cf.short_stages_text()
    c.free = 4000
    with c.pool.pass_scope(31, True):
        _short_pass(cs, 31)
        assert c.pool.staged_now() == (3 * 14 * EXPERT, True), "where there is room the ring is what it was"
    assert c.pool.rows_now() == 0


@pytest.mark.parametrize("free,size", [(400, 1), (480, 1), (488, 1), (560, 3), (700, 9), (900, 14)])
def test_the_groups_are_as_large_as_the_card_has_room_for(rtx5090, free, size):
    """However little there is, each of the three has an expert: they are in what a price has over what was taken."""
    cs, rtx5090.free = _stream(wave=14), free
    for _ in range(3):
        cf.note_short_pass(30, 8 * MIB)
    with rtx5090.pool.pass_scope(64, True):
        _short_pass(cs, 64, cold=8)
        assert rtx5090.pool.staged_now()[0] == 3 * size * EXPERT
    assert 3 * EXPERT <= cf.SHORT_STAGE_LEAST < cf.SHORT_ROOM


def test_a_wider_pass_and_one_the_formula_priced_have_the_ring_in_their_price(rtx5090):
    """The last layers of a long prompt compute a few rows: it is the pass that counts, not the window."""
    cs = _stream(wave=14)
    with rtx5090.pool.pass_scope(31, True):
        _short_pass(cs, 31)
        assert rtx5090.pool.staged_now() == (3 * 14 * EXPERT, True), "fewer than three such passes: priced by the formula"
    for _ in range(3):
        cf.note_short_pass(30, 8 * MIB)
    for rows in (65, 4097):
        with rtx5090.pool.pass_scope(rows, True):
            cs.routed.begin(0, [1, 2], 12)
            assert cs.routed.size == 14 and rtx5090.pool.staged_now() == (0, False)
            cs.routed.drop()
    assert rtx5090.asked == 0


def test_without_the_ring_a_call_has_two_buffers_that_fit(rtx5090, monkeypatch):
    monkeypatch.setenv(RR.ENV, "0")
    cs = _stream(wave=14)
    for _ in range(3):
        cf.note_short_pass(30, 8 * MIB)
    with rtx5090.pool.pass_scope(31, True):
        _short_pass(cs, 31, cold=9)
        staged, ring = rtx5090.pool.staged_now()
    assert not ring and staged == 2 * 5 * EXPERT <= (165 - 80) * MIB
    cf.note_short_pass(31, 8 * MIB + staged)
    assert "in buffers a call in 1 (at most 74 MiB)" in cf.short_stages_text() and cf.short_rest_bytes(31) == 80 * MIB


def test_a_pass_that_was_given_up_says_nothing_of_the_next_one(rtx5090):
    cs = _stream(wave=14)
    for _ in range(3):
        cf.note_short_pass(30, 8 * MIB)
    with pytest.raises(RuntimeError), rtx5090.pool.pass_scope(31, True):
        cs.routed.begin(0, [1, 2], 12)
        raise RuntimeError("aborted")
    with rtx5090.pool.pass_scope(31, True):
        pass
    cf.note_short_pass(31, 40 * MIB)
    assert max(cf.SHORT_TOOK) == 40 * MIB


def test_the_buffers_of_a_short_pass_are_booked_as_large_as_they_are_and_as_long_as_they_stand(rtx5090, monkeypatch):
    """Every allocation has its post. MUTANT (measured against the card alone): 66 MiB stand in no book; MUTANT (the post stays behind the pass): every later pass is priced beside memory nobody holds."""
    c, cs, post = rtx5090, _stream(wave=14), cf.SHORT_STAGE_POST
    for _ in range(3):
        cf.note_short_pass(30, 8 * MIB)
    with c.pool.pass_scope(31, True):
        cs.routed.begin(0, [1, 2], 12)
        assert c.book.scopes == {post: 3 * 3 * EXPERT / MIB} and cs.routed.size == 3
        monkeypatch.setattr(RR, "parts_of", lambda _form: (EXPERT, EXPERT))       # (a layer whose experts are twice as large: another ring)
        cs.routed._form = "another"
        cs.routed.begin(1, [1, 2], 12)
        assert cs.routed.size == 1 and c.book.scopes == {post: 3 * 1 * EXPERT / MIB}, "the post goes with the ring"
        cs.routed.end_round(1, emit=lambda _t: None)
        assert c.book.scopes == {}
        cs.routed.begin(0, [1, 2], 12)
        assert post in c.book.scopes
    assert c.book.scopes == {}, "given up: with the pass at the latest"
    with c.pool.pass_scope(4097, True):
        cs.routed.drop(), cs.routed.begin(0, [1, 2], 12)
        assert cs.routed.bufs and c.book.scopes == {}, "a wide pass has its ring in its own post"
        cs.routed.drop()
    monkeypatch.setenv(RR.ENV, "0")
    with c.pool.pass_scope(31, True):
        _short_pass(cs, 31)
        assert c.book.scopes[post] > 0
    assert c.book.scopes == {}


def test_what_the_last_ring_left_in_torchs_cache_is_room_for_the_next_one(rtx5090):
    """The driver counts it as taken. MUTANT (the driver's word alone): 3 experts a group in the first short question, one in every one behind it."""
    c, cs = rtx5090, _stream(wave=14)
    for _ in range(3):
        cf.note_short_pass(30, 8 * MIB)
    with c.pool.pass_scope(31, True):
        _short_pass(cs, 31)
        assert c.pool.staged_now()[0] == 3 * 3 * EXPERT
    c.free -= 67                                                                  # (it went into torch's cache, not to the driver)
    with c.pool.pass_scope(31, True):
        c.drawn = 0
        _short_pass(cs, 31)
        assert c.pool.staged_now()[0] == 3 * 3 * EXPERT and c.pool._NOW["drawn"] == 0 and not c.given_back
        c.drawn = None
    c.free, c.returned = c.free + 67 - 20, 67 * MIB                               # (torch has given it back, and somebody else has taken some)
    with c.pool.pass_scope(31, True):
        _short_pass(cs, 31)
        assert c.pool.staged_now()[0] == 3 * 2 * EXPERT, "what is gone is no room"
    c.free, c.unused, c.drawn = c.free - 45, c.unused - 5, 0                      # (some MiB more or less in use are the rounds')
    with c.pool.pass_scope(31, True):
        _short_pass(cs, 31)
        assert c.pool.staged_now()[0] == 3 * 2 * EXPERT
    c.unused, c.drawn = c.unused - 40, None
    with c.pool.pass_scope(31, True):
        _short_pass(cs, 31)
        assert c.pool.staged_now()[0] == 3 * EXPERT, "nor is what somebody uses by now"


def test_a_ring_for_layers_of_another_size_fits_into_the_blocks_of_the_one_before_it(rtx5090, monkeypatch):
    """UD-IQ1_S has layers of three kinds. A block of the cache serves a smaller one: as many experts as their larger part leaves room for, and never more bytes than were there."""
    c, cs = rtx5090, _stream(wave=14)
    c.free = 800
    for _ in range(3):
        cf.note_short_pass(30, 8 * MIB)
    with c.pool.pass_scope(31, True):
        cs.routed.begin(0, [1, 2], 12)
        size, had = cs.routed.size, RR.parts_of(None)
        assert size == (400 - 80) * MIB // (3 * EXPERT)
        c.free, c.drawn = c.free - 3 * size * EXPERT // MIB - 1, 0
        for grown in (1.2, 0.8, 3.0):
            need = tuple(int(x * grown) for x in had)
            monkeypatch.setattr(RR, "parts_of", lambda _form, need=need: need)
            cs.routed._form = "another"
            cs.routed.begin(cs.routed._at + 1, [1, 2], 12)
            assert cs.routed.size >= 1 and all(cs.routed.size * n <= size * h for n, h in zip(need, had)), grown
            size, had = cs.routed.size, need
        cs.routed.drop()


def test_what_small_groups_were_late_with_is_forgotten_with_their_pass(rtx5090):
    cs = _stream(wave=14)
    cs.routed.ahead.fit = 9.0
    for _ in range(3):
        cf.note_short_pass(30, 8 * MIB)
    with rtx5090.pool.pass_scope(31, True):
        cs.routed.begin(0, [1, 2], 12)
        cs.routed.ahead.note(1, 1, False, 1)
        assert cs.routed.ahead.fit == 1.0
        cs.routed.end_round(1, emit=lambda _t: None)
    assert cs.routed.ahead.fit == 9.0
    with rtx5090.pool.pass_scope(2000, True):
        cs.routed.begin(0, [1, 2], 12)
        cs.routed.ahead.note(9, 9, False, 14)
        cs.routed.end_round(1, emit=lambda _t: None)
    assert cs.routed.ahead.fit == 6.75, "a wide pass goes on learning"


def test_blocks_that_somebody_uses_are_asked_of_the_driver_and_go_back(rtx5090):
    """The sum of torch's unused bytes is the same, but they are other blocks: the ring that was to fit into the last one's comes from the driver. MUTANT (what the sum says is taken for granted): 66 MiB below the hard line."""
    c, cs = rtx5090, _stream(wave=14)
    for _ in range(3):
        cf.note_short_pass(30, 8 * MIB)
    with c.pool.pass_scope(31, True):
        _short_pass(cs, 31)
        assert c.pool.staged_now()[0] == 3 * 3 * EXPERT and c.pool._NOW["drawn"] == 3 * 3 * EXPERT and not c.given_back
    c.free -= 67
    with c.pool.pass_scope(31, True):
        _short_pass(cs, 31)
        assert c.given_back == 1 and c.pool.staged_now()[0] == 3 * EXPERT, "as many as the card has room for"
        assert c.pool._NOW["drawn"] == 3 * 3 * EXPERT, "the peak of the pass has the ring that went back: not a price that was short"


def test_the_buffers_of_calls_without_a_ring_are_one_pair_of_blocks(rtx5090):
    """Forty windows a pass, each with buffers of its own out of the same blocks. MUTANT (the sum of them): gigabytes are taken off what the pass took, and a price that is short is never seen."""
    c = rtx5090
    with c.pool.pass_scope(31, True):
        for _ in range(40):
            RR.note_buffers([(torch.empty(MIB, dtype=torch.uint8),) * 2] * 2)
        assert c.pool.staged_now()[0] == c.pool._NOW["drawn"] == 4 * MIB
        for part in (7, 5):
            c.pool.note_staged(20 * MIB, True, part * MIB)
        assert c.pool._NOW["drawn"] == 16 * MIB, "a ring's are measured, and one more ring asks for more"
