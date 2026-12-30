# SPDX-License-Identifier: Apache-2.0
"""qwen-1224 (FORMHP-POOL-REBUILD): every boot shows the way once, behind its own hold: a finding that is only said ends the running answer by name, tree and lists are made anew, a fresh question and the
conversation from before are answered right. The proof itself, the orders at the scheduler's intake, the step and the counts are the real ones over the real tree and lists (test_formhp_pool_rebuild_1224); the server between
them -- a loop that rounds, answers and copies -- is this file's."""
from __future__ import annotations

import importlib.util
import inspect
import os
import re
import threading
import time
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest
import torch

from flliper.srt import formhp_pool_rebuild as R
from flliper.srt import formhp_scheduler_hooks as H
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=30, suite="base-a-test-cpu")
_spec = importlib.util.spec_from_file_location("_t_pool_rebuild_world", os.path.join(os.path.dirname(__file__), "test_formhp_pool_rebuild_1224.py"))
W = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(W)
NT = W.NT


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    monkeypatch.delenv(R.ENV, raising=False), monkeypatch.delenv(R.PROOF_ENV, raising=False)
    R.reset_for_tests()
    yield
    R.reset_for_tests()


class Server:
    """What the proof meets: requests are taken in between rounds, a short one is answered from its sheet, a long one runs until somebody ends it."""

    def __init__(self, wrong=lambda rid: False, deaf=False, copies_hang=False, reset_breaks=False, thinks=lambda rid, new, want: None):
        self.s, _toks, _own = W._world()
        self.s.running_batch.reqs.clear(), self.s.waiting_queue.clear()
        self.wrong, self.deaf, self.copies_hang, self.reset_breaks, self.thinks = wrong, deaf, copies_hang, reset_breaks, thinks
        self.lock, self.in_, self.all, self.seen, self.resets, self.stop = threading.Lock(), [], [], [], 0, False
        reset, abort = self.s.tree_cache.reset, self.s.abort_request

        def reset_(*a):
            self.resets += 1
            if self.reset_breaks:
                raise RuntimeError("a table that is not there")
            reset(*a)

        def abort_(recv):
            abort(recv)
            for r in self.s.running_batch.reqs:
                if r.rid == recv.rid:
                    r.to_finish = recv.finished_reason

        self.s.tree_cache.reset, self.s.abort_request = reset_, abort_
        self.t = threading.Thread(target=self.loop, daemon=True)
        self.t.start()

    def loop(self):
        s = self.s
        while not self.stop:
            with self.lock:
                taken, self.in_ = self.in_, []
            for job in taken:                                                            # the intake
                R.note_request_in(job.rid)
                self.seen.append(job.rid)
                r = NT._req(job.rid, NT.array("q", range(10)))
                r.job = job
                self.all.append(r), s.waiting_queue.append(r)
            H._pool_rebuild_step(s)                                                      # between two rounds
            for r in [r for r in s.running_batch.reqs if r.to_finish is not None and not self.deaf]:      # the round: who has a reason to end is gone, his rows go back
                s.running_batch.reqs.remove(r)
                r._fin = True
                if self.copies_hang:
                    s.under_way = ["hicache_backup(1)"]
            why = {a.rid: a.finished_reason["message"] for a in s.aborts}
            for r in self.all:
                if r.rid in why and r not in s.running_batch.reqs and not r.job.out:
                    r.job.end(503, {}, '{"detail": "%s"}' % why[r.rid])
            for r in [] if H.pool_closed() else list(s.waiting_queue):                   # the admission
                s.waiting_queue.remove(r)
                if r.job.new > 1000:
                    s.running_batch.reqs.append(r)
                else:
                    r.job.answer(self.wrong(r.rid))
            time.sleep(0.002)

    def ask(self, body, seconds):
        job = types.SimpleNamespace(rid=body["rid"], text=body["text"], new=body["sampling_params"]["max_new_tokens"], out=[], done=threading.Event())

        def end(code, js, raw):
            job.out.append((code, js, raw))
            job.done.set()

        def answer(wrong):
            want = re.findall(r"Koffer (\d+):$", job.text)
            nums = dict(re.findall(r"Koffer (\d+): (\d+)", job.text))
            said = " " + (nums.get(want[-1], "0") if want else "0")
            js = {"text": " 11111\nKoffer 118: 22222" if wrong else said + "\nKoffer 118: 22222", "meta_info": {"cached_tokens": 2560 if "back" in job.rid else 0, "prompt_tokens": 3000, "cached_tokens_details": {"storage": 2560}}}
            aloud = self.thinks(job.rid, job.new, nums.get(want[-1]) if want else None)      # what this model says instead
            if aloud is not None:
                js["text"] = aloud
            end(200, js, str(js))

        job.end, job.answer = end, answer
        with self.lock:
            self.in_.append(job)
        assert job.done.wait(seconds), "no answer in time"
        return job.out[0]

    def state(self):
        return R.status(self.s)

    def prove(self, **kw):
        try:
            return R.prove(self.ask, self.state, sleep=lambda s: time.sleep(min(s, 0.01)), **kw)
        finally:
            self.stop = True
            self.t.join(5)


def test_the_boot_shows_the_whole_way_and_the_lists_are_new(caplog):
    v = Server()
    with caplog.at_level("INFO"):
        assert v.prove() == "ok"
    kinds = [re.sub(r"[\d-]+$", "", r[len(R.PROOF):]) for r in v.seen]
    assert kinds == ["first", "long", "finding", "fresh", "back"] and v.resets == 1 and W._as_new(v.s)
    ended = {a.rid: a.finished_reason for a in v.s.aborts}
    assert len(ended) == 2 and all(int(f["status_code"]) == 503 and f["message"].startswith(R.MARK) and "made up by the boot's own proof" in f["message"] for f in ended.values())      # the long answer and the order itself
    line = next(r.getMessage() for r in caplog.records if "PROOF PASSED" in r.getMessage())
    kv, st = v.s.token_to_kv_pool_allocator, v.s.req_to_token_pool.mamba_allocator
    assert f"({kv.size} pages, {st.size} state slots, none twice, none foreign)" in line and "with 2560 of its 3000 tokens from the store" in line and "file(s)" not in line
    assert R.on() and not R.closed() and R.status(v.s)["n"] == 1


@pytest.mark.parametrize("counted", [True, False], ids=["the lists were counted", "not yet"])
def test_the_line_names_the_files_that_went_with_it(caplog, counted):
    """Where a file store tells what it writes: how many, from when to when, and whether they are gone or locked."""
    v, asked = Server(), []
    store = types.SimpleNamespace(drop_named=lambda names, lock: (asked.append((names, lock)), (list(names), []))[1])
    for what in ("pages", "states") if counted else ():
        R.note_clean(what)
    for name in ("a", "b"):
        R.note_written(store, name)
    with caplog.at_level("INFO"):
        assert v.prove() == "ok"
    line = next(r.getMessage() for r in caplog.records if "PROOF PASSED" in r.getMessage())
    assert asked == [(["a", "b"], not counted)] and re.search(r"taken out of host RAM; 2 file\(s\) this server wrote from \S+Z to \S+Z " + ("off the disk" if counted else "LOCKED on the disk"), line)


@pytest.mark.parametrize("how, why", [({"deaf": True}, "did not end by name"), ({"copies_hang": True}, "lists made anew not within"), ({"wrong": lambda rid: "first" in rid}, "the first question")])
def test_what_does_not_get_to_the_reset_is_switched_off_and_the_server_goes_on(how, why, caplog, monkeypatch):
    v = Server(**how)
    n = v.s.token_to_kv_pool_allocator.available_size()
    with caplog.at_level("INFO"):
        assert v.prove(limit_s=4.0) == "off"
    said = [r.getMessage() for r in caplog.records]
    assert any("PROOF FAILED before the reset" in x and why in x for x in said) and any("SWITCHED OFF for this run" in x for x in said)
    assert not R.on() and not R.closed() and v.resets == 0 and v.s.token_to_kv_pool_allocator.available_size() == n
    assert R.lost("a real one") is False and not H.pool_closed()                                                     # from here on a finding is said and mended, as before


@pytest.mark.parametrize("how, why", [({"wrong": lambda rid: "fresh" in rid}, "a fresh question behind the reset"), ({"wrong": lambda rid: "back" in rid}, "the first conversation come back"),
                                      ({"reset_breaks": True}, "lists made anew not within")])
def test_what_goes_wrong_behind_the_reset_keeps_the_server_off_the_air(how, why, caplog):
    v = Server(**how)
    with caplog.at_level("INFO"):
        assert v.prove(limit_s=4.0) == "stop"
    assert any("PROOF FAILED behind the reset" in r.getMessage() and why in r.getMessage() and f"{R.ENV}=0" in r.getMessage() for r in caplog.records)
    if "reset_breaks" in how:
        assert R.closed() and v.resets == 1 and R.status(v.s)["failed"] == 1                                         # (tried again after AGAIN_S, not once a loop)
        R.order(R.SWITCH_OFF + "x")
        assert R.closed()                                                                                            # half a reset is never opened


def test_lists_that_come_out_unclean_are_no_new_lists():
    s, _toks, _own = W._world()
    s.running_batch.reqs.clear(), s.waiting_queue.clear()
    kv, clear = s.token_to_kv_pool_allocator, s.token_to_kv_pool_allocator.clear
    kv.clear = lambda: (clear(), setattr(kv, "free_pages", torch.cat((kv.free_pages, kv.free_pages[:2], torch.tensor([kv.size + 7])))))
    R.lost("x")
    with pytest.raises(RuntimeError, match="not clean"):
        R.tick(s, now=50.0)
    assert R.closed() and R.count(s)["twice"] == 2 and R.count(s)["foreign"] == 1
    kv.clear = clear
    assert R.tick(s, now=52.0) is False and R.closed()                                                               # not before AGAIN_S
    assert R.tick(s, now=56.0) is True and R.count(s) == {"pages": kv.size, "slots": s.req_to_token_pool.mamba_allocator.size, "twice": 0, "foreign": 0}


def test_an_order_is_taken_from_the_boot_only():
    R.note_request_in("formhp-cxxwarm-rec-go-1"), R.note_request_in("HEALTH_CHECK_1"), R.note_request_in(None if False else "boot-warmup-1")
    R.note_request_in(R.FINDING + "1")
    assert R.closed()
    R.reset_for_tests()
    R.note_request_in("chatcmpl-1")                                                                                  # the first foreign request is in
    R.note_request_in(R.FINDING + "2"), R.note_request_in(R.SWITCH_OFF + "3")
    assert not R.closed() and R.on()
    R.reset_for_tests()
    R.note_request_in(None)                                                                                          # (a request without a rid of its own is a foreign one)
    R.note_request_in(R.FINDING + "4")
    assert not R.closed()


def test_where_it_stands_in_the_boot_and_what_the_boot_makes_of_it(monkeypatch):
    from flliper.srt import formhp_cxxwarm as cw
    from flliper.srt.entrypoints import http_server as hs
    from flliper.srt.managers.scheduler import Scheduler

    assert R.PROOF.startswith(cw.RID_PREFIX) and cw.is_warm_rid(R.FINDING + "1")                                     # the hold lets them through
    src = inspect.getsource(hs._wait_and_warmup)
    assert src.index("_formhp_cxxwarm_standalone(server_args) and _formhp_pool_proof(server_args)") < src.index("boot_hold_end(")
    assert "_pool_rebuild_mod.note_request_in(" in inspect.getsource(Scheduler.handle_generate_request.__wrapped__ if hasattr(Scheduler.handle_generate_request, "__wrapped__") else Scheduler.handle_generate_request)
    args = types.SimpleNamespace(api_key="k", url=lambda: "http://x", ssl_verify=lambda: True)
    asked = []
    monkeypatch.setattr(cw, "enabled", lambda: True), monkeypatch.setattr(cw, "drafter_kind", lambda a: "dflash"), monkeypatch.setattr(cw, "warming", lambda: True)
    for verdict, goes_on in (("ok", True), ("off", True), ("stop", False)):
        monkeypatch.setattr(R, "prove", lambda ask, state, v=verdict: asked.append(v) or v)
        assert hs._formhp_pool_proof(args) is goes_on
    assert asked == ["ok", "off", "stop"]
    monkeypatch.setattr(R, "prove", lambda ask, state: 1 / 0)
    assert hs._formhp_pool_proof(args) is True                                                                       # it could not even begin: said, the boot goes on
    monkeypatch.setattr(R, "prove", lambda ask, state: asked.append("no") or "stop")
    monkeypatch.setenv(R.PROOF_ENV, "0")
    assert hs._formhp_pool_proof(args) is True
    monkeypatch.delenv(R.PROOF_ENV), monkeypatch.setattr(cw, "warming", lambda: False)                               # no hold: somebody may be in
    assert hs._formhp_pool_proof(args) is True and asked == ["ok", "off", "stop"]


def test_the_requests_it_sends_over_http(monkeypatch):
    from flliper.srt import formhp_cxxwarm as cw
    from flliper.srt.entrypoints import http_server as hs

    v, sent = Server(), []

    class Res:
        def __init__(self, code, js, raw):
            self.status_code, self._js, self.text = code, js, raw

        def json(self):
            if self._js is None:
                raise ValueError("no JSON")
            return self._js

    def post(url, json, headers, timeout, verify):
        sent.append((url, headers["Authorization"], json["rid"]))
        code, js, raw = v.ask(json, timeout)
        return Res(code, js if code == 200 else None, raw)

    monkeypatch.setattr(hs.requests, "post", post)
    monkeypatch.setattr(hs.requests, "get", lambda url, headers, timeout, verify: Res(200, {"internal_states": [{"formhp_pool_rebuild": v.state()}]}, ""))
    monkeypatch.setattr(cw, "enabled", lambda: True), monkeypatch.setattr(cw, "drafter_kind", lambda a: "dflash"), monkeypatch.setattr(cw, "warming", lambda: True)
    assert hs._formhp_pool_proof(types.SimpleNamespace(api_key="k", url=lambda: "http://x", ssl_verify=lambda: True)) is True
    v.stop = True
    assert len(sent) == 5 and {u for u, _a, _r in sent} == {"http://x/generate"} and {a for _u, a, _r in sent} == {"Bearer k"} and v.resets == 1 and R.on()


# -- 24.12.2026: a server that was right, sent off the air by its own proof
ALOUD = "\n\n<think>\nThe user is asking me to recall the number"


def _kinds(v):
    return [re.sub(r"[\d-]+$", "", r[len(R.PROOF):]) for r in v.seen]


@pytest.mark.parametrize("where", ["first", "fresh", "back"])
def test_an_answer_that_begins_to_think_is_no_finding(where, caplog):
    """The very words of that start: twelve tokens gone, no number. Another number is asked for with more room."""
    v = Server(thinks=lambda rid, new, want: ALOUD if where in rid and new == 12 else None)
    with caplog.at_level("INFO"):
        assert v.prove() == "ok"
    kinds = _kinds(v)
    assert kinds.count(where) == 2 and len(kinds) == 6 and v.resets == 1
    assert any("no answer in 12 tokens" in r.getMessage() and "recall the number" in r.getMessage() for r in caplog.records)
    assert "EXCEPT" not in caplog.text


def test_a_model_that_thinks_aloud_may_name_others_first():
    """Every answer thinks; the numbers it goes through are not its answer, the right one at the end is."""
    def thinks(rid, new, want):
        return ALOUD + " of a suitcase. Koffer 001: 33333, Koffer 002: 44444" + (f" ... it is {want}.\n</think>\n\n{want}" if new >= 600 else "")

    v = Server(thinks=thinks)
    assert v.prove() == "ok" and _kinds(v) == ["first"] * 3 + ["long", "finding"] + ["fresh"] * 3 + ["back"] * 3


@pytest.mark.parametrize("where", ["first", "fresh", "back"])
def test_a_model_that_never_stops_thinking_is_named_and_goes_on_the_air(where, caplog):
    """Only a wrong number counts against the server. The lists were counted, the answer said nothing wrong."""
    v = Server(thinks=lambda rid, new, want: ALOUD + ", let me see. Koffer 001: 33333" if where in rid else None)
    with caplog.at_level("INFO"):
        assert v.prove() == "ok"
    line = next(r.getMessage() for r in caplog.records if "PROOF PASSED" in r.getMessage())
    what = {"first": "the first question", "fresh": "a fresh question behind the reset", "back": "the first conversation come back"}[where]
    assert _kinds(v).count(where) == 3 and v.resets == 1 and line.endswith(f"-- EXCEPT, without a number: {what}")
    assert any(r.levelname == "WARNING" and "thought aloud each time and came to no number" in r.getMessage() for r in caplog.records) and R.on()


@pytest.mark.parametrize("where, how", [("first", "off"), ("fresh", "stop")])
def test_three_times_nothing_is_not_right(where, how, caplog):
    """No number at all is what broken K/V say, too: three askings, not more."""
    v = Server(thinks=lambda rid, new, want: "!!!!!!!!" if where in rid else None)
    with caplog.at_level("INFO"):
        assert v.prove(limit_s=6.0) == how
    assert _kinds(v).count(where) == 3 and any("asked 3 times, no number came back" in r.getMessage() for r in caplog.records)


def test_a_wrong_number_is_one_at_once():
    v = Server(wrong=lambda rid: "fresh" in rid)
    assert v.prove(limit_s=4.0) == "stop" and _kinds(v).count("fresh") == 1


@pytest.mark.parametrize("text, says", [(" 41979\nKoffer 046: 11111", True), (" 11111\nKoffer 046: 41979", False), (ALOUD, None), ("", None), (None, None), (" 041", None), (ALOUD + " for Koffer 045.", None),
                                        (ALOUD + ". 11111, 22222", None), (ALOUD + ": 11111 ... 41979", True), (" 419790", None)])
def test_what_an_answer_says(text, says):
    assert R._verdict(text, 41979) is says
