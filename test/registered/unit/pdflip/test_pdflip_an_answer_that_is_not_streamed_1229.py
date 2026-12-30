# SPDX-License-Identifier: Apache-2.0
"""A short request whose answer is not streamed decodes on D like any other, once D has read its prompt.

WHAT WAS SEEN. The front closes D's open prompt of a request at the first content of its answer. An answer that is not streamed has none before its end, so its prompt stayed open for the whole decode: the rules took D for one that
still reads, R2 held the change of the group back for it, and a big prompt waited until the short answer was over instead of T_halb (R4).

WHAT SAYS IT. D does: every rank writes how many tokens of a request it has not computed yet, 0 behind the last chunk (pdflip/d_extend_beacon.py). That number never came down, because the length of a chunk was asked under a name the
request no longer has, and the exception was swallowed.

Real are the request, the writers of D's record (three ranks), the front and its rules; in the last test also its controller and its HTTP side. CPU only, plain pytest."""
from __future__ import annotations

import asyncio
import importlib.util
import json
import logging
import os
import sys
import time
from array import array

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import pytest  # noqa: E402

from flliper.srt.environ import envs  # noqa: E402
from flliper.srt.pdflip import d_extend_beacon as dxb  # noqa: E402
from flliper.srt.pdflip import front as F  # noqa: E402
from flliper.srt.pdflip import phase_policy  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402
from test_pdflip_arrival_seat_rule_0929 import _front as _bare_front  # noqa: E402
from test_pdflip_set_scheduler_1017 import _on  # noqa: E402

register_cpu_ci(est_time=40, suite="base-a-test-cpu")

SID, X, HALF_X, T_HALF = 7, 4096, 2048, 4.5
SHORT, BIG = "pdflip-2-7", "pdflip-2-8"


def request(rid, prompt, cached=0):
    """A request as D's scheduler holds it: ``cached`` tokens of its prompt lie in the tree."""
    import torch

    from flliper.srt.managers.schedule_batch import Req
    from flliper.srt.sampling.sampling_params import SamplingParams

    r = Req(rid, "", array("q", range(prompt)), SamplingParams(max_new_tokens=64))
    r.prefix_indices = torch.arange(cached)
    return r


class D:
    """The writers of group D's ranks, driven the way its scheduler drives them: the start of a chunk with what ``req_rest`` and ``req_extend_len`` read of the request, its end when the card says so."""

    def __init__(self, folder, ranks=3, now=None):
        self.now = time.time() if now is None else now
        self.w = [dxb.DExtendBeacon(str(folder / f"D-pid{r + 1}.bin"), clock_ns=lambda: int(self.now * 1e9)) for r in range(ranks)]
        self.folder, self.n, self.over = folder, 0, {}

    def recv(self, *reqs):
        for w in self.w:
            for r in reqs:
                w.note_recv(rid=r.rid)

    def chunk(self, req, tokens):
        """The next ``tokens`` of the prompt are given to the card. -> the number of this batch"""
        import torch

        at = len(req.prefix_indices)
        req.set_extend_range(at, at + tokens)
        self.n += 1
        self.over[self.n] = [False] * len(self.w)
        for i, w in enumerate(self.w):
            w.note_extend(rids=[req.rid], rests=[dxb.req_rest(req)], extend_lens=[dxb.req_extend_len(req)])
            w.arm_done(key=self.n, rids=[req.rid], ready=lambda n=self.n, i=i: self.over[n][i])
        req.prefix_indices = torch.arange(at + tokens)
        return self.n

    def ends(self, n, ranks=None):
        for i, w in enumerate(self.w):
            self.over[n][i] = ranks is None or i in ranks
            w.poll_done()

    def read(self):
        return dxb.read_group_full(str(self.folder), "D", SID, session_of=lambda pid: SID)


# ------------------------------------------------------------------------------------------------------------------ D's record
def test_nothing_is_left_behind_the_last_chunk_of_a_real_request(tmp_path):
    """Two chunks of a prompt whose beginning is cached. MUTANT (the old name of the chunk's length): both ends leave the number of the start."""
    d, req = D(tmp_path), request(SHORT, 1394, cached=300)
    left = lambda: dxb.rest_of(d.read(), SHORT, d.now)
    free = lambda: dxb.free_of(d.read(), SHORT, d.now)
    d.recv(req)
    a = d.chunk(req, 768)
    assert (left(), free()) == (1094, 326), "it computes; 326 of it could still go to P"
    d.ends(a)
    assert (left(), free()) == (326, 326)
    b = d.chunk(req, 326)
    assert (left(), free()) == (326, 0)
    d.ends(b, ranks=(0, 2))
    assert left() == 326, "one rank is not through"
    d.ends(b)
    assert (left(), free()) == (0, 0)


def test_what_cannot_be_read_is_unknown_and_said_once(tmp_path, monkeypatch, caplog):
    """A field that has gone leaves no plausible number behind, and it is heard. MUTANTS (as it was: silent, and the rest of the start stays as if the batch had computed nothing)."""
    import types

    monkeypatch.setattr(dxb, "_UNREAD", {})
    d, odd = D(tmp_path), types.SimpleNamespace(rid=SHORT, origin_input_ids=[1] * 100, output_ids=[], prefix_indices=[])
    with caplog.at_level(logging.ERROR, logger=dxb.logger.name):
        for w in d.w:
            w.note_recv(rid=SHORT)
            w.note_extend(rids=[SHORT], rests=[dxb.req_rest(odd)], extend_lens=[dxb.req_extend_len(odd)])
            w.note_extend_done(rids=[SHORT])
    assert dxb.req_extend_len(odd) == -1 and dxb.rest_of(d.read(), SHORT, d.now) is None
    said = [r.getMessage() for r in caplog.records]
    assert len(said) == 1 and "the length of the chunk of rid=pdflip-2-7 cannot be read (AttributeError" in said[0]


# ------------------------------------------------------------------------------------------------------------------ the front
def front(d, now, streamed, waited, granted=0.5, others=()):
    """D runs one short request that was granted at once (R2) ``granted`` s ago; a big prompt has waited ``waited`` s."""
    f = _bare_front(running=[*others], n=6, kv={"available": 400000, "evictable": 0})
    f.tp_prefill_max_tokens, f.t_awake = X, now - 60.0
    f._sync_batch_gate = lambda: None
    f._d_ext_reading = d.read
    f._d_pf_book().grant(rid=SHORT, tokens=500, now=now - granted)
    f._d_pf_book().enter_leg2(rid=SHORT)
    f.groups["D"].outstanding[SHORT] = now - granted
    F.Front._r6k_note_class(f, SHORT, phase_policy.CLASS_SHORT, "arrival", HALF_X)
    if streamed is not None:
        f.__dict__["_ipc_stream_of"] = {SHORT: (streamed, now)}
    g = F.Pending(BIG, "/v1/messages", {}, "t", now - waited, asyncio.new_event_loop().create_future(), est_prompt=20000, est_uncached=20000)
    g.x_set = X
    f.queue.append(g)
    return f


def on_d(folder, now, done, began=0.4):
    """D has the short prompt's one chunk on the card, or behind it."""
    d, req = D(folder, now=now - began), request(SHORT, 500)
    d.recv(req)
    n = d.chunk(req, 500)
    if done:
        d.ends(n)
    return d


def test_an_answer_that_is_not_streamed_is_a_decode_once_its_prompt_is_read(monkeypatch, tmp_path, caplog):
    _on(monkeypatch)
    now = time.time()
    d = on_d(tmp_path, now, done=False)
    f = front(d, now, False, waited=1.0)
    assert not f._dc_decoding() and f._r2_short_grants_open(now) == [SHORT] and f._d_pf_pending_tokens() == 500, "D reads it"
    d.ends(1)
    with caplog.at_level(logging.INFO, logger="pdflip.front"):
        assert f._dc_decoding() and f._r2_short_grants_open(now) == [] and f._d_pf_pending_tokens() == 0, "D writes its answer"
    assert f.counters["d_prefill_over_by_beacon"] == 1 and sum("D-PREFILL-OVER rid=" + SHORT in m for m in caplog.messages) == 1


@pytest.mark.parametrize("streamed", [True, None], ids=["streamed", "nobody knows"])
def test_a_streamed_answer_keeps_its_first_content_as_the_sign(monkeypatch, tmp_path, streamed):
    """Its client has not seen a token yet: a change of the group in between would hold that one back."""
    _on(monkeypatch)
    now = time.time()
    f = front(on_d(tmp_path, now, done=True), now, streamed, waited=1.0)
    assert not f._dc_decoding() and f._r2_short_grants_open(now) == [SHORT]
    f._d_pf_book().done(rid=SHORT)                                  # (the front's own place: leg 2's first content)
    assert f._dc_decoding() and f._r2_short_grants_open(now) == []


@pytest.mark.parametrize("why", ["a record of an earlier try", "one rank still computes", "D says nothing", "the record is switched off"])
def test_nothing_is_guessed(monkeypatch, tmp_path, why):
    _on(monkeypatch)
    now = time.time()
    if why == "a record of an earlier try":
        d = on_d(tmp_path, now, done=True, began=9.0)               # (it was granted anew half a second ago)
    elif why == "D says nothing":
        d = D(tmp_path, now=now)
    else:
        d = on_d(tmp_path, now, done=why == "the record is switched off")
        if why == "one rank still computes":
            d.ends(1, ranks=(0, 1))
    f = front(d, now, False, waited=1.0)
    with envs.FLLIPER_PDFLIP_D_EXTEND_BEACON.override(why != "the record is switched off"):
        assert not f._dc_decoding() and f._r2_short_grants_open(now) == [SHORT]


def test_a_big_prompt_waits_t_halb_beside_it_no_longer_and_no_shorter(monkeypatch, tmp_path, caplog):
    """RULES R4: D decodes, so a big prompt waits T_halb for company, then the group changes. MUTANTS (its prompt stays open: held by R2 as long as it answers; taken off R2's list only: R8 would change at once, as if nobody decoded)."""
    _on(monkeypatch)
    now = time.time()
    said = lambda: [m for m in caplog.messages if "PDFLIP SET-VERDICT" in m]
    with envs.FLLIPER_PDFLIP_DECIDER.override(True), caplog.at_level(logging.INFO, logger="pdflip.front"):
        d = on_d(tmp_path, now, done=True)
        assert front(d, now, False, waited=1.0)._decode_collect(now) == "hold"
        assert "d_decoding=1" in said()[-1] and "verdict=COLLECT" in said()[-1] and "R4" in said()[-1], said()
        assert front(d, now, False, waited=T_HALF + 0.2)._decode_collect(now) == "P"
        assert "verdict=FLIP_P" in said()[-1] and "R4 T_halb over" in said()[-1], said()


def test_while_d_reads_the_short_prompt_the_change_still_waits_for_it(monkeypatch, tmp_path, caplog):
    """RULES R2: the short prompt is read to its end on D first. That stays as it is."""
    _on(monkeypatch)
    now = time.time()
    with envs.FLLIPER_PDFLIP_DECIDER.override(True), caplog.at_level(logging.INFO, logger="pdflip.front"):
        d = on_d(tmp_path, now, done=False)
        f = front(d, now, False, waited=T_HALF + 0.2, others=("dec",))
        assert f._decode_collect(now) == "hold"
        assert any("R2-KURZ-BEFORE-FLIP outcome=hold rids=" + SHORT in m for m in caplog.messages)
        d.ends(1)
        assert f._decode_collect(now + 0.05) == "P"
    assert any("R2-KURZ-BEFORE-FLIP outcome=done" in m for m in caplog.messages)


def test_a_d_that_only_answers_reads_nothing_more(monkeypatch, tmp_path):
    """RULES R6, R6k: what D has computed is in no set's sum and holds no change, streamed or not, and the front asks D again what lies in its cache. MUTANT (the old name of the chunk's length)."""
    _on(monkeypatch)
    now = time.time()
    for streamed in (True, False):
        f = front(on_d(tmp_path, now, done=True), now, streamed, waited=1.0)
        assert f._dc_carried_running() == 0 and F.Front._r6k_running_short(f, now) == [] and f._d_extending_rids() == []


# ------------------------------------------------------------------------------------------------------------------ the whole way
def _harness():
    spec = importlib.util.spec_from_file_location("_unstreamed_h91c", os.path.join(HERE, "test_pdflip_phase_policy_h91c.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("stream", [True, False], ids=["streamed", "not streamed"])
def test_the_big_prompt_reaches_p_while_the_short_answer_is_being_written(monkeypatch, tmp_path, stream):
    """The served front with its controller, a group D that writes its record like the real one and answers over HTTP, and a client that wants the answer in one piece. Before, P got the big prompt when that answer was over."""
    from aiohttp import web

    from flliper.srt.pdflip import form as FM
    from flliper.srt.pdflip import front_health

    monkeypatch.setenv(FM.FORM_ENV, FM.PdFlipForm(arch="dense", experts="none", draft="dflash", p_draft="none", kv="paged_dcp", flip="family", vision="off", profile="qwen27b", model="m").env_value())
    monkeypatch.setenv("FLLIPER_PDFLIP_LEG1_INPUT_IDS", "0")
    monkeypatch.setenv("FLLIPER_HICACHE_ARENA_DIR", str(tmp_path))
    monkeypatch.setattr(front_health, "pid_session", lambda pid: SID)
    H = _harness()
    folder = tmp_path / dxb.SUBDIR
    folder.mkdir()

    class GroupD(H.FakeGroup):
        record = None

        async def _generate(self, req):
            payload = await req.json()
            rid = payload.get("rid") or self._mark(payload)
            r = request(rid, 500)
            self.record.now = time.time()
            self.record.recv(r)
            self.record.ends(self.record.chunk(r, 500))
            if not payload.get("stream"):
                return await super()._generate(req)
            mark = self._mark(payload)
            self.timeline.append(f"gen:{mark}")
            self.running[rid] = mark
            out = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await out.prepare(req)
            meta = {"prompt_tokens": 100, "completion_tokens": 1, "cached_tokens": 100, "finish_reason": None}
            await out.write(b"data: " + json.dumps({"text": "x", "meta_info": meta}).encode() + b"\n\n")
            await self.hold.setdefault(mark, asyncio.Event()).wait()
            await out.write(b"data: " + json.dumps({"text": "xy", "meta_info": {**meta, "completion_tokens": 2, "finish_reason": {"type": "stop"}}}).encode() + b"\n\n")
            await out.write(b"data: [DONE]\n\n")
            self.running.pop(rid, None)
            self.timeline.append(f"done:{mark}")
            return out

    async def body():
        h = H.Harness(awake="D", p_concurrency=4, d_bs=4, d_park_immediate=True, tp_prefill_max_tokens=100_000, decode_sid=SID)
        h.d = GroupD("D", park="ok")
        h.d.record = D(folder)
        async with h:
            h.d.hold = {}
            ask = {"prompt": "MARKs0 " + "s0" * 3000, **({"stream": True} if stream else {})}
            short = asyncio.create_task(h._post(ask))
            h.posts.append(short)
            assert await H._until(lambda: h.d.running, 20)
            big = h.post("L0", chars=400_000)
            reached = await H._until(lambda: any(e.startswith("gen:") for e in h.p.timeline), 15)
            assert reached and not short.done(), (h.p.timeline, h.d.timeline, h.front._r2_short_grants_open())
            assert h.d.park_bodies, "the short answer rests while P reads"
            h.d.release_all()
            (code, text), _ = await asyncio.wait_for(asyncio.gather(short, big), 40)
            assert code == 200 and text

    asyncio.run(body())
