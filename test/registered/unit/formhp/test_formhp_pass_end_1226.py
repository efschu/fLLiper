# SPDX-License-Identifier: Apache-2.0
"""qwen-1226 (FORMHP-PASS-END): the books of a prompt pass are kept while the cards still compute, and they say the same as before.

Behind the last answer of a wide pass no card had anything to do for 28 ms: the host gave 6 500 records of its ring back one by one (21 to 23 ms), looked at the answers' headers one by one (6), counted
the routed rows (5). What changes is WHEN, and how many at a time:

  * the ring: ``FormStore.release_many`` leaves every slot as the calls one by one do, asks each event once, and a slot whose copies are on their way is no victim;
  * the relief: a window's records go back as soon as ITS cards have taken their shares, behind the end of its last collect on this card, oldest first, and nobody is waited for; what is open when the last
    window closes, or when the pass dies, is settled as before;
  * the answers: headers, arrivals and rows in one look give what the loops gave, a wrong header is named by the loop, an uneven pass goes the old way;
  * the counts: they come over beside the compute stream, in the card's order (the simulated card says so), are worked through in front of the wait for the last answers, and every line, record and heat of
    the round is the same;
  * the switch is read at every window."""
from __future__ import annotations

import logging
import os
import random
import re
import sys
import types

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

import formhp_wp11_kit as kit  # noqa: E402
from flliper.srt import formhp_pfcollect as PC  # noqa: E402
from flliper.srt import formhp_worker_forward as fw  # noqa: E402
from flliper.srt.formhp_placement import TIER_CPU, TIER_HOST  # noqa: E402
from flliper.srt.layers.moe import formhp_exchange as FX  # noqa: E402
from flliper.srt.layers.moe import formhp_formstore as FS  # noqa: E402
from flliper.srt.layers.moe import formhp_pass_end as PE  # noqa: E402
from flliper.srt.layers.moe import formhp_pfcpp  # noqa: E402
from flliper.srt.layers.moe.formhp_tier_map import ExpertTierMap  # noqa: E402
from formhp_card_sim import card  # noqa: E402
from test_formhp_qwen_relief_records_1223 import _relief, _store  # noqa: E402

try:
    from flliper.test.ci.ci_register import register_cpu_ci

    register_cpu_ci(est_time=40, suite="base-a-test-cpu")
except Exception:  # noqa: BLE001
    pass


class Ev:
    """A copy's event: ``done`` when the test says so."""

    def __init__(self, done=False):
        self.done, self.asked = done, 0

    def query(self):
        self.asked += 1
        return self.done

    def synchronize(self):
        self.done = True


# ---- the ring ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def _state(st):
    """Who still has which record: (callers, copies on their way, being read)."""
    with st.lock:
        return {st.slot_key[s]: (h.out, [id(e) for e in h.copies if not e.done], h.reading) if isinstance(h, FS._Held) else "read" for s, h in st.busy.items()}


@pytest.mark.parametrize("seed", range(6))
def test_many_records_go_back_as_they_do_one_by_one(tmp_path, monkeypatch, seed):
    (tmp_path / "a").mkdir(), (tmp_path / "b").mkdir()
    a, b = _store(tmp_path / "a", monkeypatch, L=5, E=64), _store(tmp_path / "b", monkeypatch, L=5, E=64)
    rnd, evs, out = random.Random(seed), [], []
    for step in range(60):
        if rnd.random() < 0.5 or not out:
            ks = [(rnd.randrange(4), e) for e in rnd.sample(range(64), 12)]              # (four layers of five: they all fit)
            assert all(r is not None for st in (a, b) for r in st.get_many(ks))
            out.append(ks)
        else:
            ks = out.pop(rnd.randrange(len(out)))
            ev = None if rnd.random() < 0.25 else Ev(rnd.random() < 0.3)
            evs += [ev] if ev is not None else []
            for k in ks:
                a.release_after(*k, ev) if ev is not None else a.release_now(*k)
            b.release_many(ks, ev)
        if evs and rnd.random() < 0.5:
            rnd.choice(evs).done = True
        assert _state(a) == _state(b), step
        assert a.handed_out() == b.handed_out()
    b.release_many([(0, 63), (3, 99), (9, 9)], Ev())                                      # nobody has it / there is no such record: nothing happens, as before
    for ks in out:
        b.release_many(ks)
    assert b.handed_out() == 0


@pytest.mark.parametrize("copy", ["none", "on its way", "through"])
@pytest.mark.parametrize("handed_out", [False, True])
def test_a_record_the_background_still_reads_keeps_its_slot(tmp_path, monkeypatch, handed_out, copy):
    """Somebody asked for a record its background read has not finished: giving it back frees nothing, the read ends first -- as one by one."""
    (tmp_path / "a").mkdir(), (tmp_path / "b").mkdir()
    a, b = _store(tmp_path / "a", monkeypatch, L=5, E=64), _store(tmp_path / "b", monkeypatch, L=5, E=64)
    ev, got = {"none": None, "on its way": Ev(), "through": Ev(True)}[copy], []
    for st in (a, b):
        st.get_many([(1, 7)]), st.release_now(1, 7)
        held = FS._Held(reading=True)
        held.out = 1
        st.busy[st.lru[(1, 7)]] = held if handed_out else FS._PREFETCHING
        if st is b:
            st.release_many([(1, 7)], ev)
        else:
            st.release_after(1, 7, ev) if ev is not None else st.release_now(1, 7)
        now = st.busy.get(st.lru[(1, 7)])
        got.append("read" if now is FS._PREFETCHING else (now.out, len([e for e in now.copies if not e.done]), now.reading) if now is not None else "free")
    assert [(0, 0, True) if g == "read" else g for g in got] == [(0, int(copy == "on its way"), True)] * 2


def test_an_event_is_asked_once_however_many_records_wait_for_it_and_none_is_kept_for_ever(tmp_path, monkeypatch):
    st = _store(tmp_path, monkeypatch, L=3, E=128)
    ks = [(0, e) for e in range(100)]
    first, second = Ev(), Ev()
    st.get_many(ks)
    st.release_many(ks, first)
    assert first.asked == 1
    st.get_many(ks)
    first.done, was = True, first.asked
    st.release_many(ks, second)
    assert first.asked == was + 1 and second.asked == 1
    with st.lock:
        assert all(len(st.busy[st.lru[k]].copies) == 1 for k in ks)                       # what has passed is dropped: pass after pass the list stays short
    second.done = True
    st.get_many(ks)
    st.release_many(ks)
    assert st.busy == {}


def test_a_record_a_copy_still_reads_is_nobody_s_victim(tmp_path, monkeypatch):
    st = _store(tmp_path, monkeypatch, L=8, E=64)                                          # 256 slots
    old = [(l, e) for l in range(4) for e in range(64)]
    for i in range(0, 256, 32):
        st.get_many(old[i: i + 32])
    read, ev = old[:100], Ev()                                                            # the oldest: the first anybody would take
    st.release_many(old[100:])
    st.release_many(read, ev)
    st.prefetch([(l, e) for l in range(4, 8) for e in range(64)], limit=256)
    _wait(st)
    assert all(st.ring_has(read)) and not any(st.ring_has(old[100:]))
    ev.done = True
    st.prefetch([(l, e) for l in range(4, 8) for e in range(64)], limit=256)
    _wait(st)
    assert not any(st.ring_has(read))


def _wait(st):
    import time

    for _ in range(4000):
        with st.lock:
            if not st.inflight:
                return
        time.sleep(0.002)
    raise AssertionError("a background read did not end")


# ---- the relief ------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def _closed(rl, st, monkeypatch, took, windows):
    """``windows`` = layer -> the cards that compute its share: closed, each with four records of its own. ``took`` = the (layer, card) that have taken theirs."""
    monkeypatch.setattr(rl.table, "acked", lambda layer, seq, c: (layer, c) in took, raising=False)
    ends = {}
    for layer, cards in windows.items():
        ks = [(layer, e) for e in range(4)]
        assert all(r is not None for r in st.get_many(ks))
        rl._leases[(7, layer)] = tuple((st, k) for k in ks)
        ends[layer] = Ev()
        rl._closed.append(((7, layer), rl._seq(7, layer), cards, (4,), ends[layer]))
    return ends


def test_a_window_s_records_go_back_when_its_own_cards_have_their_shares(tmp_path, monkeypatch):
    from test_formhp_pf_relief_1121 import _tier_map4

    st = _store(tmp_path, monkeypatch, L=8, E=64)
    rl, took = _relief(_tier_map4(), st), set()
    ends = _closed(rl, st, monkeypatch, took, {0: (1,), 1: (1, 2), 2: (2,)})
    assert rl.settle_some() == 0 and st.handed_out() == 12
    took |= {(0, 1), (1, 1), (2, 2)}                                                       # card 2 has not come to window 1: window 0 asks only for card 1; window 2 waits behind window 1
    assert rl.settle_some() == 1 and st.handed_out() == 8 and [c[0] for c in rl._closed] == [(7, 1), (7, 2)] and set(rl._leases) == {(7, 1), (7, 2)}
    assert _state(st)[(0, 0)] == (0, [id(ends[0])], False)                                 # given back BEHIND the end of the window's last collect: until then the ring does not write there
    took.add((1, 2))
    assert rl.settle_some() == 2 and st.handed_out() == 0 and rl._closed == [] and rl._leases == {}
    assert rl.settle_some() == 0
    assert all(_state(st)[(l, 3)] == (0, [id(ends[l])], False) for l in (0, 1, 2))


def test_nobody_is_waited_for_and_a_card_that_never_came_is_named_at_the_end(tmp_path, monkeypatch):
    from flliper.srt.layers.moe import formhp_pf_relief as pr
    from test_formhp_pf_relief_1121 import _tier_map4

    st = _store(tmp_path, monkeypatch, L=8, E=64)
    rl, took = _relief(_tier_map4(), st), {(0, 1)}
    _closed(rl, st, monkeypatch, took, {0: (1,), 1: (1, 2)})
    monkeypatch.setattr(pr.time, "sleep", lambda _s: pytest.fail("the thread waited"))
    assert rl.settle_some() == 1
    with pytest.raises(pr.PfReliefError, match=r"partner card\(s\) \[1, 2\] did not take their share"):
        rl.settle(0.0)
    assert st.handed_out() == 0 and rl._leases == {}


def test_a_pass_that_dies_leaves_nothing_behind(tmp_path, monkeypatch):
    """Window 0 went back while the pass ran, window 1 was closed, window 2 only staged: the next pass's first window clears the rest, and nothing goes back twice."""
    from test_formhp_pf_relief_1121 import _tier_map4

    st = _store(tmp_path, monkeypatch, L=8, E=64)
    rl, took = _relief(_tier_map4(), st), {(0, 1)}
    _closed(rl, st, monkeypatch, took, {0: (1,), 1: (2,)})
    assert rl.settle_some() == 1
    st.get_many([(2, 0), (0, 0)])                                                          # ... and somebody else has one of window 0's records since
    rl._leases[(7, 2)] = ((st, (2, 0)),)
    took.add((1, 2))
    rl._release_stale(8)
    assert rl._leases == {} and rl._closed == [] and st.handed_out() == 1
    st.release_now(0, 0)
    assert st.handed_out() == 0


@pytest.mark.parametrize("on", [True, False])
def test_the_switch_decides_at_every_window(tmp_path, monkeypatch, on):
    from test_formhp_pf_relief_1121 import _tier_map4

    st = _store(tmp_path, monkeypatch, L=8, E=64)
    rl, did = _relief(_tier_map4(), st), []
    monkeypatch.setattr(rl, "settle_some", lambda: did.append("some"))
    monkeypatch.setattr(rl, "settle", lambda s=0.0: did.append("all"))
    monkeypatch.setenv(PE.ENV, "1" if on else "0")
    for layer in (0, kit.L - 1):
        win = types.SimpleNamespace(key=(7, layer), peers=(4,), staged=types.SimpleNamespace(remote=True, plan=types.SimpleNamespace(owners=(1, 1, 2))))
        rl.close(win)
    assert did == (["some", "all"] if on else ["all"]) and [c[2] for c in rl._closed] == [(1, 2), (1, 2)]


# ---- the answers -----------------------------------------------------------------------------------------------------------------------------------------------------------------------
def _links(rnd, layers=5, pieces=4, seats=(0, 1, 3), sub=2048, uneven=""):
    """A pass's links as the exchange queues them, their headers, and when each answer was there."""
    links, heads, ms, t = [], [], [], 0.0
    for l in range(layers):
        for k in range(pieces):
            count = sub if k < pieces - 1 else rnd.randrange(1, sub)
            who = list(seats)
            if uneven == "a seat less" and l == 2 and k == 1:
                who.pop()
            if uneven == "another order" and l == 2 and k == 1:
                who.reverse()
            t += rnd.random() * 5
            for s in who:
                compact, seq = bool(uneven == "compact" and s == 3), FX.seq_of(11, l)
                read = not (uneven == "a header nobody reads" and s == 1)
                links.append((l, k, s, s + 1, types.SimpleNamespace(arrival=len(ms)), 0, seq, count, compact, len(heads) if read else -1, None, 2))
                if read:
                    heads.append([seq if seq < 2 ** 31 else seq - 2 ** 32, k, pieces, count])
                ms.append(t + rnd.random() * 3)
    return links, np.array(heads, dtype=np.int32), ms


def _old_arrivals(links, ms):
    pcc, per = PC.PfCollectClock(), {}
    for (layer, k, seat, _p, ln, *_r) in links:
        per.setdefault((layer, k), []).append((seat, ms[ln.arrival]))
    for arr in per.values():
        a0 = min(a for _s, a in arr)
        order = [s for s, _a in arr]
        pcc.window("device", order, [0.0] * len(order), [a - a0 for _s, a in arr], [0.0] * len(order), min(arr, key=lambda x: x[1])[0], max(arr, key=lambda x: x[1])[0])
    return pcc


def _old_rows(links):
    rows_of = {}
    for (lay, ck, *r) in links:
        rows_of.setdefault(lay, {})[ck] = r[5]
    return max(sum(d.values()) for d in rows_of.values()), len({(a, b) for a, b, *_r in links})


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("uneven", ["", "compact", "a header nobody reads"])
def test_an_even_pass_in_one_look(seed, uneven):
    links, heads, ms = _links(random.Random(seed), uneven=uneven)
    a = PE.answers(links)
    assert PE.heads_right(a, heads, 2048)
    got, new, old = PE.arrivals(a, ms), PC.PfCollectClock(), _old_arrivals(links, ms)
    new.landed("device", got.pieces, got.spread_ms, got.last, got.first_not_seat0, seats=got.seats)
    assert new.take_round(100) == old.take_round(100) != ""
    assert PE.pass_rows(a) == _old_rows(links)


@pytest.mark.parametrize("uneven", ["a seat less", "another order"])
def test_an_uneven_pass_goes_the_old_way(uneven):
    links, _heads, ms = _links(random.Random(1), uneven=uneven)
    a = PE.answers(links)
    assert PE.arrivals(a, ms) is None and PE.pass_rows(a) is None


def test_every_wrong_word_of_a_whole_answer_is_seen_and_a_compact_or_unread_one_is_not_judged():
    links, heads, _ms = _links(random.Random(2), uneven="compact")
    a = PE.answers(links)
    whole = [ln[9] for ln in links if not ln[8]]
    for word, wrong in ((0, 5), (1, 9), (3, 0), (3, 2049)):
        for row in (whole[0], whole[len(whole) // 2], whole[-1]):
            h = heads.copy()
            h[row, word] = wrong
            assert not PE.heads_right(a, h, 2048), (word, row)
    h = heads.copy()
    h[[ln[9] for ln in links if ln[8]]] = 77                                               # a compact answer's words say more: the exchange's loop reads them
    assert PE.heads_right(a, h, 2048)
    a = PE.answers([ln[:9] + (-1,) + ln[10:] for ln in links])
    assert PE.heads_right(a, heads, 2048)


@pytest.fixture
def exchange(monkeypatch):
    import test_formhp_se5_devcollect_1108 as se5

    formhp_pfcpp.prepare(("cpu",), wait=True)
    if not formhp_pfcpp.se5_available("cpu"):
        pytest.skip(f"cpu stream ops unavailable: {formhp_pfcpp._FAILED.get('cpu')}")
    monkeypatch.setattr(FX.FormhpExchangeV2, "DC_ALLOW_CPU", True)
    monkeypatch.setenv("FLLIPER_FORMHP_SE5_DEVCOLLECT", "1")
    return se5


def _round(se5, rows=20, bad=None):
    """Three pieces from four seats; ``bad`` = (piece, seat, word of its header, what stands there)."""
    geo, exs = se5._world()
    host, plan = exs[0], FX.plan_chunks(rows, geo.prefill_sub_chunk_rows)
    total = torch.zeros(rows, se5.H)
    for k in range(plan.n_chunks):
        se5._send(exs, geo, plan, 0, k, se5.PEERS)
        if bad is not None and bad[0] == k:
            base = geo.host_part_slot(bad[1], k % geo.buffer_depth)
            host.window[base: base + 16].view(torch.uint32)[bad[2]] = bad[3]
        host.collect_chunk(0, se5.LAYER, k, plan, total, deadline_s=5.0)
    return host, total


def test_the_round_s_end_says_the_same_both_ways(exchange, monkeypatch):
    said = {}
    for on in ("0", "1"):
        monkeypatch.setenv(PE.ENV, on)
        host, total = _round(exchange)
        assert torch.equal(total, torch.full_like(total, 10.0))
        said[on] = re.sub(r"_ms=[\d.]+", "_ms=x", host.devcollect_round_end())
        got = host.pass_end_said()
        assert re.fullmatch(r"heads:[\d.]+,wait:[\d.]+,dry:[\d.]+", got) and host.pass_end_said() == ""       # once a round
    assert said["0"] == said["1"] and "chunks=3 links=12 " in said["1"]


@pytest.mark.parametrize("bad", [(1, 2, 0, 4711), (2, 1, 1, 7), (0, 0, 3, 0), (2, 3, 3, 9999)])
def test_a_wrong_header_is_named_in_the_loop_s_own_words(exchange, monkeypatch, bad):
    said = {}
    for on in ("0", "1"):
        monkeypatch.setenv(PE.ENV, on)
        host, _total = _round(exchange, bad=bad)
        with pytest.raises(FX.FormhpHeaderMismatch) as e:
            host.devcollect_round_end()
        said[on] = str(e.value)
    assert said["0"] == said["1"] and f"seat {bad[1]}, rank {bad[1] + 1}, layer" in said["1"]


def _compact_round(monkeypatch):
    """The four-seat round of test_formhp_pfcompact_1106 over the device's collect: the x4 card answers its hit rows only. -> the host exchange, its answers queued."""
    import test_formhp_pfcompact_1106 as pcm

    box, world = {}, pcm._world
    monkeypatch.setattr(pcm, "_world", lambda geo, pull=False: box.setdefault("w", world(geo, pull=pull)))
    monkeypatch.setattr(pcm._Put, "flag_word", lambda self, dst, off: (int(self.fabric.windows[dst].data_ptr()) + int(off), False), raising=False)
    tmap = pcm._tier_map4()
    pcm._run_round(pcm._geo(), tmap, pcm._arenas(tmap), compact=True, pull=False, mode="random")
    return box["w"][1][0]


@pytest.mark.parametrize("word", [None, 0, 1, 3])
def test_a_compact_answer_is_still_read_word_by_word(exchange, monkeypatch, word):
    """Its header says how many of the rows it holds, and the card's own count stands beside it: no look at the whole answers stands in for that."""
    said, noted = {}, {}
    for on in ("0", "1"):
        monkeypatch.setenv(PE.ENV, on)
        host, noted[on] = _compact_round(monkeypatch), []
        host.compact_stats = types.SimpleNamespace(note=lambda *a, _n=noted[on]: _n.append(a))
        st = host._dc()
        small = [ln for ln in st["links"] if ln[8] and ln[9] >= 0]
        assert len(small) >= 4 and len(st["links"]) > len(small)
        if word is None:
            said[on] = re.sub(r"_ms=[\d.]+", "_ms=x", host.devcollect_round_end())
            assert len(noted[on]) == len(small)
            continue
        st["hdr"][small[2][9], word] += 1
        with pytest.raises(FX.FormhpHeaderMismatch) as e:
            host.devcollect_round_end()
        said[on] = str(e.value)
    assert said["0"] == said["1"] and noted["0"] == noted["1"]


# ---- the counts ------------------------------------------------------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("seed", range(4))
def test_the_tier_line_is_the_same_both_ways(monkeypatch, caplog, seed):
    g = np.random.default_rng(seed)
    tiers = g.choice([TIER_HOST, TIER_CPU, 1, 2, 5, 6], size=(48, 64), p=[0.5, 0.1, 0.15, 0.15, 0.05, 0.05]).astype(np.uint8)
    if seed == 3:
        tiers[tiers == TIER_CPU] = TIER_HOST                                               # a card with nothing in host RAM
    rows = [(l, None, None, None, 0.0, 0.0) for l in range(48)]
    ct = [torch.from_numpy(g.integers(0, 90, 64) * (g.random(64) < 0.8) * (seed != 2 or tiers[l] != 6)) for l in range(48)]      # (seed 2: a card nobody asked)
    rt = types.SimpleNamespace(tier_map=types.SimpleNamespace(host_tables=lambda: (torch.from_numpy(tiers), None, None), has_prefill_copies=lambda: False))
    for on in ("0", "1"):
        monkeypatch.setenv(PE.ENV, on)
        with caplog.at_level(logging.INFO):
            fw.FormhpHostRuntime._note_pftier(rt, 9, rows, ct)
            fw.FormhpHostRuntime._note_pftier(rt, 9, rows[5:9] + rows[2:3], ct[5:9] + ct[2:3])     # (some layers, not in order)
            fw.FormhpHostRuntime._note_pftier(rt, 9, rows[:3], [ct[0], None, ct[2]])               # (one without counts: layer by layer)
    said = [r.getMessage() for r in caplog.records if "FORMHP-PFTIER round=9" in r.getMessage()]
    assert len(said) == 6 and said[:3] == said[3:] and len(set(said)) == 3
    assert seed != 2 or f"{fw.tier_label(6, 'tier6')}=0 (0.0%)" in said[3]


def _tier_map():
    t = torch.tensor([[TIER_HOST, TIER_CPU, 1, TIER_CPU], [TIER_CPU, TIER_HOST, 2, 1]], dtype=torch.uint8)
    s = torch.tensor([[0, -1, 3, -1], [-1, 1, 0, 2]], dtype=torch.int16)
    r = torch.tensor([[-1, 0, -1, 2], [1, -1, -1, -1]], dtype=torch.int32)
    m = ExpertTierMap(t, s, r, device="cpu")
    m.host_tables(), m.host_cpu_rows()
    return m


def test_the_guard_on_the_tables_that_came_along():
    here, there = _tier_map(), _tier_map()
    assert here.verify_host_rows((here.tier_of, here.slot_of, here.cpu_row)) == 0 == there.verify_host_rows()
    for m in (here, there):
        m.cpu_row[0, 3], m.slot_of[1, 3] = 7, 9                                            # the card's tables, behind the mirror's back
    read = tuple(t.clone() for t in (here.tier_of, here.slot_of, here.cpu_row))
    here.tier_of.fill_(99)                                                                 # the card itself is not read again
    v = here.version
    assert here.verify_host_rows(read) == 1 == there.verify_host_rows() and here.version == v + 1
    assert np.array_equal(here.host_cpu_rows(), there.host_cpu_rows()) and here.host_cpu_rows()[0, 3] == 7
    assert all(torch.equal(x, y) for x, y in zip(here.host_tables(), there.host_tables())) and int(here.host_tables()[1][1, 3]) == 9


def test_an_open_switch_is_no_fault_of_the_tables_that_came_along():
    """A switch went out at the end of the RUN before: the card has it, the host's copy follows when every card has answered (FORMHP-PASS-TALLY)."""
    from flliper.srt.layers.moe.formhp_control import post_open

    m = _tier_map()
    cells = np.array([[0, 2, TIER_HOST, 2, -1], [1, 1, 1, 5, -1]], np.int64)
    assert post_open(m, 7, cells)
    tier, slot, row = (t.clone() for t in (m.tier_of, m.slot_of, m.cpu_row))
    tier[0, 2], slot[0, 2], tier[1, 1], slot[1, 1] = TIER_HOST, 2, 1, 5
    had = m.host_tables()
    assert m.verify_host_tables((tier, slot, row)) == 0 and m.host_tables() is had
    slot[1, 3] = 9                                                                         # ... a cell nobody announced beside it is one
    assert m.verify_host_tables((tier, slot, row)) > 0 and int(m.host_tables()[1][1, 3]) == 9


def _card_pass(c, cnt, side, rnd):
    """The last window of a pass on the simulated card: the block is written on the compute stream, sent, dropped, its memory is somebody else's."""
    block, tab = torch.empty((4, 6), dtype=torch.int64, device="cuda"), torch.zeros((4, 4), dtype=torch.int32, device="cuda")
    block.fill_(rnd), tab.fill_(rnd + 1)
    ok = cnt.send(rnd, (block, tab), side)
    del block
    torch.zeros((4, 6), dtype=torch.int64, device="cuda").fill_(-1)
    return ok, tab


def test_the_counts_come_beside_the_compute_stream_in_the_card_s_order(monkeypatch):
    with card(monkeypatch) as c:
        cnt, side = PE.Counts(), torch.cuda.Stream(name="the requests' stream")
        for rnd in (3, 4):
            ok, _tab = _card_pass(c, cnt, side, rnd)
            assert ok and torch.cuda.current_stream() == c.main
            got = cnt.take(rnd)
            assert got[0].tolist() == [[rnd] * 6] * 4 and got[1].tolist() == [[rnd + 1] * 4] * 4
            assert cnt.take(rnd) is None                                                   # once
        kept = got
        _card_pass(c, cnt, side, 5)
        assert cnt.take(6) is None                                                         # another round's: not that one's counts
        assert kept[0].tolist() == [[4] * 6] * 4                                           # what was taken is the caller's own
        c.check()


def test_what_cannot_be_sent_is_read_as_before(monkeypatch, caplog):
    cnt = PE.Counts()
    assert cnt.send(1, (torch.zeros(3),), None) is False and cnt.take(1) is None            # no stream / no card
    with card(monkeypatch) as c:
        side = torch.cuda.Stream()
        assert _card_pass(c, cnt, side, 1)[0]
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
        assert not _card_pass(c, cnt, side, 2)[0] and cnt.take(2) is None and cnt.take(1) is None
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
        cnt._pins = ()
        monkeypatch.setattr("flliper.srt.formhp_capture_gate.gated_pin", lambda *a, **k: 1 / 0)
        with caplog.at_level(logging.WARNING, logger=PE.logger.name):
            assert not _card_pass(c, cnt, side, 3)[0] and not _card_pass(c, cnt, side, 4)[0] and cnt.take(3) is None
    assert len([r for r in caplog.records if "could not be sent" in r.getMessage()]) == 1    # said once


# ---- the pass ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
class Sent(PE.Counts):
    """The counts' way without a card: what was sent stays as it was then."""

    def __init__(self, did):
        super().__init__()
        self.did, self.kept = did, None

    def send(self, round_no, tensors, stream):
        self.did.append("sent")
        self.kept = (round_no, tuple(t.clone() for t in tensors))
        return True

    def take(self, round_no):
        got, self.kept = self.kept, None
        return got[1] if got is not None and got[0] == round_no else None


def _pass(monkeypatch, on, rounds=2):
    import test_formhp_prefill2_1026 as p2
    import test_formhp_prefill_stream_1026 as p1
    import test_formhp_worker_forward_wp11 as wp11

    from flliper.srt.formhp_instruments import parse_round_line

    monkeypatch.setenv(PE.ENV, "1" if on else "0")
    rig, did, clock = wp11.Rig(overflow_threshold=1), [], []
    try:
        h = rig.host
        h.cold_stream = p1.FakeStream(rig)
        h.prefillclock.emit = clock.append
        h.observe = obs = p2._Observer(rig.tmap.num_experts)
        h._pf_counts = Sent(did)
        flush, end = h._flush_prefill_round, h.exchange.devcollect_round_end
        monkeypatch.setattr(h, "_flush_prefill_round", lambda *a, **k: (did.append("counted"), flush(*a, **k))[1])
        monkeypatch.setattr(h.exchange, "devcollect_round_end", lambda: (did.append("answers"), end())[1])
        outs = [rig.forward(12) for _ in range(rounds)]
        lines = [parse_round_line(x) for x in rig.collector.lines]
        return types.SimpleNamespace(outs=outs, lines=lines, rows=obs.rows, over=h.overflow_events, did=did, clock=clock)
    finally:
        rig.close()


def test_a_pass_is_counted_before_its_last_answers_are_in_and_counted_the_same(monkeypatch):
    formhp_pfcpp.prepare(("cpu",), wait=True)
    if formhp_pfcpp._FAILED.get("cpu"):
        pytest.skip(f"no C++ classification here: {formhp_pfcpp._FAILED['cpu']}")
    new, old = _pass(monkeypatch, True), _pass(monkeypatch, False)
    assert new.did == ["sent", "counted", "answers"] * 2 and old.did == ["answers", "counted"] * 2
    for a, b in zip(new.lines, old.lines):
        for key in ("cold_total", "cold_counts", "overflow", "overflow_layers"):
            assert a[key] == b[key], key
    assert new.over == old.over >= 1 and sorted(new.rows) == sorted(old.rows) == list(range(kit.L))
    assert all(torch.equal(x, y) for l in new.rows for x, y in zip(new.rows[l], old.rows[l])) and all(len(v) == 2 for v in new.rows.values())
    assert len(new.clock) >= 2 and all(re.search(r" pass_end=counts:[\d.]+", x) for x in new.clock[:2]) and not any("counts:" in x for x in old.clock)


def test_an_expert_number_out_of_range_is_still_refused_by_name(monkeypatch):
    """The verdict comes with the counts: before the last answers now, with the same words."""
    rt = types.SimpleNamespace(_prefill_deferred=[(0, fw._PfRow(0), None, None, 0.0, 0.0)], tier_map=types.SimpleNamespace(num_experts=4), observe=None, _pf_blob=None)
    block = torch.zeros((1, 6), dtype=torch.int64)
    block[0, 0] = 2
    with pytest.raises(fw.TierMapError, match="2 router ids outside 0..3 in round 5"):
        fw.FormhpHostRuntime._flush_prefill_round(rt, 5, sent=(block,))
