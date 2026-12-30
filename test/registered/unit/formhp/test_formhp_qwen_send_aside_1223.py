# SPDX-License-Identifier: Apache-2.0
"""qwen-uebertrag-1223 (FORMHP-PFSEND-ASIDE): a partner card's answers in a prompt's window are copied to the 5090 on a stream of their own.

No card: streams and events are stand-ins that write down who waited for whom and what was copied where. Pinned: the copy stands behind the answer's own computation and nowhere else, payload and flag go in
ONE call on that stream, the buffer is held for it, a decode window and a buffer of the caller's stay on the compute stream, the switch works while the server runs, and the clock counts the copies apart."""
from __future__ import annotations

import contextlib
import dataclasses
import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402
import torch  # noqa: E402

import test_formhp_pfcompact_1106 as pfc  # noqa: E402
from flliper.srt import formhp_devorder as dv  # noqa: E402
from flliper.srt.layers.moe import formhp_exchange as fx  # noqa: E402
from flliper.srt.layers.moe import formhp_peer_cardclock as pcc  # noqa: E402

try:
    from flliper.test.ci.ci_register import register_cpu_ci

    register_cpu_ci(est_time=20, suite="base-a-test-cpu")
except Exception:  # noqa: BLE001
    pass


class Stream:
    def __init__(self, name, log):
        self.name, self.log = name, log

    def wait_stream(self, other):
        self.log.append(("wait", self.name, other.name))


class Event:
    clock = 0.0

    def __init__(self, enable_timing=False):
        assert enable_timing
        self.t = None

    def record(self, stream=None):
        Event.clock += 1.0
        self.t, self.on = Event.clock, getattr(stream, "name", "compute")

    def synchronize(self):
        assert self.t is not None

    def elapsed_time(self, other):
        return other.t - self.t


class CudaBody:
    """A tensor of a card as far as ``_aside`` looks at it."""

    is_cuda, device = True, torch.device("cuda", 0)

    def __init__(self, rows, at):
        self.shape, self.at = (rows, 8), at

    def data_ptr(self):
        return self.at


@pytest.fixture
def cards(monkeypatch):
    log, now = [], ["compute"]
    own = Stream("aside", log)

    @contextlib.contextmanager
    def on(stream):
        was, now[0] = now[0], stream.name
        try:
            yield
        finally:
            now[0] = was

    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a: Stream(now[0], log))
    monkeypatch.setattr(torch.cuda, "stream", on)
    monkeypatch.setattr(torch.cuda, "Event", Event)
    monkeypatch.setattr(dv, "named_stream", lambda device, name: log.append(("named", name)) or own)
    monkeypatch.setattr(fx._pendfree, "release", lambda tk, poll="all": log.append(("held", tk)))
    monkeypatch.setattr(fx, "_dc_hold", lambda ts, st, **k: (tuple(t.dtype for t in ts), st.name))
    return types.SimpleNamespace(log=log, now=now, own=own)


def partner(monkeypatch, cards, sub=4):
    """The exchange of the second 3080 with a transport whose one C++ call writes down the stream it ran on; its tensors claim to lie on a card."""
    geo = pfc._geo(sub=sub)
    geo = dataclasses.replace(geo, prefill_partial_bytes=2)                                        # a card's answers travel in bf16
    assert geo.partial_dtype(sub, 3) == torch.bfloat16
    _fab, ex = pfc._world(geo)
    p = ex[2]

    def put_parts(dst, offset, header, parts, flag=None):
        cards.log.append(("put", cards.now[0], dst, tuple(int(x) for x in header), tuple(parts[0].shape), flag is not None))
        return True

    p.transport.put_parts, p.transport.put_parts_flag = put_parts, True
    monkeypatch.setattr(type(p), "_glue_on", lambda self: True)
    real = fx.FormhpExchangeV2._aside
    assert real(p, torch.ones(4, 8), torch.ones(4, 8), 3) is None and not cards.log                # tensors of no card stay where they are
    monkeypatch.setattr(fx.FormhpExchangeV2, "_aside", lambda self, body, partial, n: real(self, CudaBody(int(body.shape[0]), body.data_ptr()), CudaBody(int(partial.shape[0]), partial.data_ptr()), n))
    return p, geo


def test_an_answer_leaves_on_its_own_stream_behind_its_computation(monkeypatch, cards):
    p, geo = partner(monkeypatch, cards)
    p.send_partial(torch.ones(4, geo.hidden_size), 3, 1, 0, 3, deadline_s=1.0)
    assert [x[0] for x in cards.log] == ["named", "wait", "put", "held"]
    assert cards.log[1] == ("wait", "aside", "compute") and cards.log[2][1] == "aside" and cards.log[2][5] is True and cards.log[3][1] == ((torch.bfloat16,), "aside") and cards.now[0] == "compute"
    assert p.stats["sent_aside"] == 1 and p._last_part[0][:2] == (3, 1)


def test_who_stays_on_the_compute_stream(monkeypatch, cards):
    p, geo = partner(monkeypatch, cards)
    p.send_partial(torch.ones(2, geo.hidden_size), 3, 1, 0, 1, deadline_s=1.0)                     # a decode window
    monkeypatch.setenv("FLLIPER_FORMHP_PFSEND_ASIDE", "0")
    p.send_partial(torch.ones(4, geo.hidden_size), 4, 0, 0, 3, deadline_s=1.0)                     # the switch
    monkeypatch.delenv("FLLIPER_FORMHP_PFSEND_ASIDE")
    assert [x[0] for x in cards.log] == ["put", "put"] and all(x[1] == "compute" for x in cards.log)
    b = CudaBody(4, 4096)
    assert p.geometry.is_prefill_window(4, 3) and fx.FormhpExchangeV2._aside(p, b, b, 3) is None   # the caller's own buffer: the next sub-chunk may write it
    assert "sent_aside" not in p.stats


def test_a_refused_call_goes_the_python_way(monkeypatch, cards):
    p, geo = partner(monkeypatch, cards)
    p.transport.put_parts = lambda *a, **k: False
    p.send_partial(torch.ones(4, geo.hidden_size), 3, 1, 0, 3, deadline_s=1.0)
    host = p.transport.fabric.windows[0]
    seat = geo.seat_of(2)
    assert int(host[geo.host_part_arrive_flag(seat, 0):][:4].view(torch.uint32)) == p._use(3, 1, 0) and cards.log[-1][0] == "held"


def test_the_clock_counts_the_copies_apart(monkeypatch, cards):
    said = []
    p, geo = partner(monkeypatch, cards)
    cc = pcc.CardClock(2, 1, True, emit=said.append)
    cc.ex = p
    cc.open(3, 4, 3)
    for k in range(2):
        for phase in ("req", "gap", "mid", "relief"):
            cc.mark(phase)
        p.send_partial(torch.ones(4, geo.hidden_size), 3, 1, k, 3, deadline_s=1.0)
        cc.mark("send")
    cc.close()
    assert "aside_ms=2.0" in said[0] and "send_ms=" in said[0] and p.aside_spans is None           # two copies of one tick each
    cc.open(3, 4, 3)
    cc.mark("mid")
    cc.mark("send")
    cc.close()
    assert "aside_ms" not in said[1]                                                               # nothing left aside: the line as before
    p.send_partial(torch.ones(4, geo.hidden_size), 4, 0, 0, 3, deadline_s=1.0)
    assert p.aside_spans is None                                                                   # nobody reads: nothing is kept
    p.aside_spans = [(None, None)] * 4096
    p.send_partial(torch.ones(4, geo.hidden_size), 4, 0, 1, 3, deadline_s=1.0)
    assert p.aside_spans is None


def test_the_switch_is_registered():
    from flliper.srt import environ
    from flliper.srt import formhp_pf2b_switches as sw

    assert environ.envs.FLLIPER_FORMHP_PFSEND_ASIDE.get() is True and "FLLIPER_FORMHP_PFSEND_ASIDE" in sw.NAMES
