# SPDX-License-Identifier: Apache-2.0
"""v100-1224 (FORMHP-FLAG-WORD): "your rows are read" is written by the partner card's compute stream itself, not copied.

Start 16e, 24.12.2026, eleven marked passes of 16 384 rows: between two sub-chunks a 3080 computed nothing for 0.51 ms although the next rows had been there for milliseconds, and the next one began when the
answer before it had left the card. That answer has a stream of its own (FORMHP-PFSEND-ASIDE), but the 4 bytes of the receipt went as a copy on the compute stream, and one engine carries every copy out.

No card. Pinned on the real transport and the real exchange: which flags go which way (one behind a payload keeps its fence and its copy), on which stream and to which word; that in the exchange's own order
of calls the compute stream stands behind the answer with the copy and does not without it, on a card that is two streams and one engine; that five ranks sum the same with it; the switch."""
from __future__ import annotations

import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402
import torch  # noqa: E402

import test_formhp_einecode_la10_transport_1113 as la10  # noqa: E402
import test_formhp_pfcompact_1106 as pfc  # noqa: E402
import test_formhp_pfcpp_1026 as cpp  # noqa: E402
import test_formhp_qwen_mixed_inbox_1223 as mix  # noqa: E402
import test_formhp_qwen_send_aside_1223 as sa  # noqa: E402
from flliper.srt.layers.moe import formhp_exchange as fx  # noqa: E402
from flliper.srt.layers.moe import formhp_pfcpp as pf  # noqa: E402
from flliper.srt.layers.moe import formhp_transport as ft  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=40, suite="base-a-test-cpu")
ENV = "FLLIPER_FORMHP_FLAG_WORD"
cards = sa.cards


@pytest.fixture(autouse=True)
def _cpu_build():
    pf.reset_for_tests()
    pf.prepare(("cpu",), wait=True)


def _word(region, dst, off):
    return int(region.peers[dst].t[off: off + 4].view(torch.uint32))


# ---- which flag goes which way ----------------------------------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("switch, payload, refused, way", [("1", False, False, "written"), ("0", False, False, "copied"), (None, False, False, "written"), ("1", True, False, "copied"),
                                                           ("1", False, True, "copied")], ids=["written", "switched off", "the default", "behind a payload", "refused by the card"])
def test_which_flag_goes_which_way(monkeypatch, switch, payload, refused, way):
    monkeypatch.delenv(ENV, raising=False)
    if switch is not None:
        monkeypatch.setenv(ENV, switch)
    t, region = cpp._bar1(True)
    fences, real = [], pf.put
    monkeypatch.setattr(pf, "put", lambda *a, **k: fences.append(bool(k.get("fence_src"))) or real(*a, **k))
    if refused:
        monkeypatch.setattr(pf, "stream_write_u32", lambda *a, **k: None)
    if payload:
        assert t.put_parts(2, 0, (7, 0, 1, 1), (torch.ones(4),))
    was = dict(pf.stats)
    t.set_flag(2, 2048, (1 << 32) + 5)
    assert _word(region, 2, 2048) == 5 and int(region.peers[1].t.sum()) == 0                                  # the word of this partner, the value modulo 2^32, whichever way
    assert (pf.stats["stream_writes"] - was["stream_writes"], pf.stats["flags"] - was["flags"]) == ((1, 0) if way == "written" else (0, 1))
    assert fences == ([False] if payload else []) + ([] if way == "written" else [payload])                   # behind a payload: the read-back in front of it, as ever
    t.set_flag(2, 2052, 9)                                                                                    # the payload is fenced: the next one has nothing in front of it
    assert _word(region, 2, 2052) == 9 and pf.stats["stream_writes"] - was["stream_writes"] == (0 if switch == "0" or refused else 1 if payload else 2)


def test_it_stands_on_the_stream_the_rows_were_read_on(monkeypatch):
    monkeypatch.setenv(ENV, "1")
    t, region = cpp._bar1(True)
    said = []
    monkeypatch.setattr(t, "_pf_target", lambda dst: ("cuda", region, region.peers[dst], 4711, 3))
    monkeypatch.setattr(pf, "stream_write_u32", lambda addr, value, stream, **k: said.append((addr, value, stream, k)) or "memop")
    monkeypatch.setattr(pf, "put", lambda *a, **k: pytest.fail("nothing is copied"))
    t.set_flag(1, 64, 12)
    assert said == [(region.peers[1].dev_ptr + 64, 12, 4711, {"device": True, "kind": "cuda", "cuda_device": 3})]


@pytest.mark.parametrize("switch", ["1", "0"])
def test_the_thread_clock_names_it_either_way(monkeypatch, switch):
    """FORMHP-PFPY's ``cpp=`` lists what the library did for the thread; a written receipt is one of them as a copied one was."""
    monkeypatch.setenv(ENV, switch)
    geo = pfc._geo(sub=4)
    _fabric, ex = pfc._world(geo)
    t, region = cpp._bar1(True)
    said = []
    ex[2].pfpy = types.SimpleNamespace(note_cpp=said.append)
    monkeypatch.setattr(ex[2].transport, "set_flag", t.set_flag)
    ex[2]._write_flag(1, 128, 3)
    assert said == ["flag"] and _word(region, 1, 128) == 3


# ---- the exchange's own order of calls on a card that is two streams and one engine ---------------------------------------------------------------------------------------------------
class Card:
    """A partner card as far as it matters here: every stream has its own time, whatever leaves the card takes its turn at one engine."""

    WORK, OUT = 2.7, 0.42                                                                                     # ms a sub-chunk of 2 048 rows, ms its answer takes at the full width of the link

    def __init__(self, cards, words):
        self.cards, self.words = cards, words
        self.at, self.engine, self.begins = {"compute": 0.0, "aside": 0.0}, 0.0, []

    def leaves(self, stream, ms):
        self.at[stream] = self.engine = max(self.at[stream], self.engine) + ms

    def put(self, kind, *, dst, parts=(), flag_dst=0, flag_value=0, stream=None, **_k):
        self.leaves(stream, self.OUT if parts else 0.002)
        if flag_dst:
            self.words(flag_dst, flag_value)
        return True

    def write(self, addr, value, stream, **_k):
        self.at[stream] += 0.002
        self.words(addr, value)
        return "memop"

    def compute(self):
        self.begins.append(self.at["compute"])
        self.at["compute"] += self.WORK


def _host(fabric, geo):
    """The 5090's half of the same world, on the window the partner writes into."""
    ex0 = fx.FormhpExchangeV2(pfc._Put(fabric, 0), geo, 0, dtype=torch.bfloat16)
    ex0.window = fabric.windows[0]
    return ex0


def _pieces(monkeypatch, cards, n=4):
    """``n`` sub-chunks through the real exchange of the second 3080, its flags through the real Bar1ExchangeTransport. -> when the card began each, how long it stood in between."""
    p, geo = sa.partner(monkeypatch, cards)
    fabric = p.transport.fabric
    host, region = fabric.windows[0], types.SimpleNamespace(peers={}, closed=False, fence_word=None)
    base = host.data_ptr()
    card = Card(cards, lambda addr, v: host[addr - base: addr - base + 4].view(torch.uint32).fill_(v))
    bar1 = ft.Bar1ExchangeTransport(region, 2, lambda nb: None, put_fn=lambda *a: pytest.fail("the Python way"))
    monkeypatch.setattr(bar1, "_pf_target", lambda dst: ("cuda", region, types.SimpleNamespace(dev_ptr=base), cards.now[0], 0))
    monkeypatch.setattr(pf, "put", card.put)
    monkeypatch.setattr(pf, "stream_write_u32", card.write)
    monkeypatch.setattr(p.transport, "set_flag", bar1.set_flag)

    def answer(dst, offset, header, parts, flag=None):
        card.at["aside"] = max(card.at["aside"], card.at["compute"])                                          # (Stream.wait_stream: behind its own computation)
        return card.put("cuda", dst=dst, parts=parts, flag_dst=base + flag[0], flag_value=flag[1], stream=cards.now[0])

    p.transport.put_parts = answer
    ex0, sub = _host(fabric, geo), geo.prefill_sub_chunk_rows
    for k in range(min(n, geo.buffer_depth)):                                                                 # the rows are there before the card is free
        ex0.place_request_chunk(2, torch.ones(sub, geo.hidden_size, dtype=torch.bfloat16), torch.zeros(sub, geo.top_k, dtype=torch.int32), torch.ones(sub, geo.top_k), 0, 0, k, n, deadline_s=5.0)
    for k in range(min(n, geo.buffer_depth)):
        got = p.await_request(0, 0, k, deadline_s=5.0)
        assert got[3] == n
        card.compute()
        p.send_partial(torch.ones(sub, geo.hidden_size), 0, 0, k, n, deadline_s=5.0)
    return [b - a - card.WORK for a, b in zip(card.begins, card.begins[1:])], card, p


@pytest.mark.parametrize("switch", ["0", "1"])
def test_the_next_sub_chunk_begins_behind_the_answer_only_as_a_copy(monkeypatch, cards, switch):
    monkeypatch.setenv(ENV, switch)
    stood, card, p = _pieces(monkeypatch, cards)
    assert len(stood) >= 1 and p.stats["sent_aside"] == len(stood) + 1
    if switch == "0":
        assert all(s == pytest.approx(card.OUT + 0.002) for s in stood), stood                                # the marks of start 16e: 0.42 ms at the least
    else:
        assert all(s == pytest.approx(0.002) for s in stood), stood


# ---- never too early -----------------------------------------------------------------------------------------------------------------------------------------------------------------------
class Late:
    """The partner's compute stream as a queue that runs later than the thread fills it. ``when`` = how the receipt is written: "stream" as queued, "thread" at once from the thread, "ahead" on a stream of its
    own that waits for nobody -- the two ways it could come too early."""

    def __init__(self, when):
        self.when, self.queue = when, []

    def later(self, fn):
        self.queue.append(fn)

    def receipt(self, fn):
        if self.when == "stream":
            self.queue.append(fn)
        elif self.when == "thread":
            fn()
        else:
            self.queue.insert(0, fn)

    def run(self):
        while self.queue:
            self.queue.pop(0)()


def _rows_after_the_receipt(monkeypatch, when, switch="1", n=6):
    """``n`` sub-chunks through the real exchange; the 5090 writes over a place of the window at the very moment its receipt lands. -> the sub-chunks whose rows are not the ones that were sent."""
    monkeypatch.setenv(ENV, switch)
    geo = pfc._geo(sub=4)
    fabric, ex = pfc._world(geo)
    p, host, sub, D = ex[2], ex[0], geo.prefill_sub_chunk_rows, geo.buffer_depth
    late, words, window = Late(when), fabric.windows[0], p.window
    base, region = words.data_ptr(), types.SimpleNamespace(peers={}, closed=False, fence_word=None)

    def lands(addr, value):
        """The word is in the 5090's memory: it knows that partner 2 has read this place, and uses it again."""
        off = addr - base
        words[off: off + 4].view(torch.uint32).fill_(int(value) % (1 << 32))
        slot = next(s for s in range(D) if geo.host_req_consumed_flag(s) == off)
        at = geo.peer_req_slot(slot)
        window[at: at + geo.req_chunk_bytes] = 0xA5

    monkeypatch.setattr(pf, "stream_write_u32", lambda addr, value, stream, **k: late.receipt(lambda: lands(addr, value)) or "memop")
    monkeypatch.setattr(pf, "put", lambda kind, *, flag_dst, flag_value, **k: late.receipt(lambda: lands(flag_dst, flag_value)) or True)
    bar1 = ft.Bar1ExchangeTransport(region, 2, lambda nb: None, put_fn=lambda *a: pytest.fail("the Python way"))
    monkeypatch.setattr(bar1, "_pf_target", lambda dst: ("cuda", region, types.SimpleNamespace(dev_ptr=base), 7, 0))
    monkeypatch.setattr(p.transport, "set_flag", bar1.set_flag)
    real = fx.FormhpExchangeV2._unpack

    def copied_later(self, at, rows):
        """What the clone of :meth:`FormhpExchangeV2._unpack` is on a card: queued now, read when the stream gets there."""
        got = real(self, at, rows)
        for t in got:
            t.zero_()
        late.later(lambda: [a.copy_(b) for a, b in zip(got, real(self, at, rows))])
        return got

    monkeypatch.setattr(fx.FormhpExchangeV2, "_unpack", copied_later)
    monkeypatch.setattr(host, "_spin_flag", lambda *a, **k: None)                                             # (its credit: the test runs the stream before every reuse of a place)
    sent, read = [], []
    for k in range(n):
        if k >= D:
            late.run()
        h, ids, w = torch.randn(sub, geo.hidden_size).to(torch.bfloat16), torch.randint(0, 9, (sub, geo.top_k), dtype=torch.int32), torch.rand(sub, geo.top_k)
        host.place_request_chunk(2, h, ids, w, 0, 0, k, n, deadline_s=5.0)
        sent.append((h.clone(), ids.clone(), w.clone()))
        read.append(p.await_request(0, 0, k, deadline_s=5.0)[:3])
    late.run()
    return [k for k in range(n) if not all(torch.equal(a, b) for a, b in zip(sent[k], read[k]))]


@pytest.mark.parametrize("switch", ["1", "0"], ids=["written", "copied"])
def test_no_row_is_overwritten_before_it_was_read(monkeypatch, switch):
    assert _rows_after_the_receipt(monkeypatch, "stream", switch) == []


@pytest.mark.parametrize("when", ["thread", "ahead"])
def test_a_receipt_that_comes_too_early_is_seen(monkeypatch, when):
    """The counter-check: the same rows, the same 5090, the receipt written past the stream's order."""
    wrong = _rows_after_the_receipt(monkeypatch, when)
    assert wrong and wrong[0] == 0, wrong


# ---- five ranks -------------------------------------------------------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("device_collect", [False, True], ids=["host thread", "card"])
@pytest.mark.parametrize("switch", ["0", "1"])
def test_five_ranks_sum_the_same(tmp_path, monkeypatch, switch, device_collect):
    monkeypatch.setenv(ENV, switch)
    monkeypatch.setattr(ft.Bar1ExchangeTransport, "pf_sim", True, raising=False)
    monkeypatch.setattr(la10._Region, "peers", property(lambda self: {r: types.SimpleNamespace(dev_ptr=o.tensor.data_ptr()) for r, o in self.registry.items() if o.tensor is not None}), raising=False)
    monkeypatch.setattr(la10._Region, "fence_word", torch.zeros(1, dtype=torch.int32), raising=False)
    links, _lines, _down, _calls, regs, geo = mix._world(tmp_path)
    rows, was = mix.SUB * 4, dict(pf.stats)
    out, _exs, errs = mix._run(links, geo, rows, device_collect=device_collect, monkeypatch=monkeypatch)
    assert not errs, errs
    assert torch.equal(out[1], torch.cat([torch.full((mix.SUB, mix.H), 10.0 * (k + 1)) for k in range(4)])) and torch.equal(out[2], torch.full((3, mix.H), 10.0))
    near, words = regs[(1, 2)][0].tensor, [geo.host_req_consumed_flag(s) for s in range(geo.buffer_depth)]
    assert all(int(near[o: o + 4].view(torch.int32)) != 0 for o in words)                                     # the receipts lie in the host card's memory, every place of the window
    written = pf.stats["stream_writes"] - was["stream_writes"]
    assert written >= 2 * 5 if switch == "1" else written == (0 if not device_collect else written)           # two direct partners, four sub-chunks and one decode window each


def test_the_switch_is_registered():
    from flliper.srt import environ
    from flliper.srt import formhp_pf2b_switches as sw

    assert environ.envs.FLLIPER_FORMHP_FLAG_WORD.get() is True and ft.flag_word_on() and ENV in sw.NAMES
