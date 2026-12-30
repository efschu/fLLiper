# SPDX-License-Identifier: Apache-2.0
"""A request whose body is no JSON object gets a 400 that says what is wrong, in the wire of its path. It was an HTTP 500 without a word on it: ``json.JSONDecodeError`` went up through every wrapper of the
handler. Over HTTP: the front's own handlers behind the wrappers ``main`` puts around them."""

import asyncio
import collections
import json
import logging

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from flliper.srt.pdflip import front as fr
from flliper.srt.pdflip import handoff_seam as hs
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

BROKEN = {
    "cut off": (b'{"model": "m", "messages": [{"role": "user", "content": "quince', "Unterminated string starting at (line 1, column 57)"),
    "a comma too many": (b'{"model": "quince",}', "(line 1, column 20)"),
    "single quotes": (b"{'model': 'quince'}", "Expecting property name enclosed in double quotes (line 1, column 2)"),
    "two objects": (b'{"model": "quince"}\n{}', "Extra data (line 2, column 1)"),
    "nothing": (b"", "Expecting value (line 1, column 1)"),
    "no text": (b'{"model": "quince \xff"}', "its bytes are not text"),
    "nested without end": (b'{"a": ' + b"[" * 200000, "it is nested too deeply"),
    "a list": (b'["quince"]', "has to be a JSON object"),
    "a word": (b'"quince"', "has to be a JSON object"),
    "null": (b"null", "has to be a JSON object"),
}


def ask(bodies, monkeypatch=None):
    """{(path, name): (status, answer)}: every body to every path of the front that takes one"""
    front = fr.Front.__new__(fr.Front)
    front.state, front.stop, front.counters = "SERVING", None, collections.Counter()
    handler = front.stop_guard(front.ipc_out_wrap(hs.wrap_handler(front.handle_generate)))

    async def run():
        app = web.Application(client_max_size=1024**3)
        for path in fr.FORWARD_PATHS:
            app.router.add_post(path, handler)
        app.router.add_post("/abort_request", front.handle_abort)
        out = {}
        async with TestClient(TestServer(app)) as http:
            for path in (*fr.FORWARD_PATHS, "/abort_request"):
                for name, body in bodies.items():
                    r = await http.post(path, data=body, headers={"Content-Type": "application/json"})
                    out[path, name] = (r.status, await r.text())
        return out

    return asyncio.run(run())


def test_a_body_that_is_no_json_object_gets_a_400_that_says_why(caplog):
    with caplog.at_level(logging.WARNING):
        got = ask({n: b for n, (b, _) in BROKEN.items()})
    assert {"/v1/chat/completions", "/v1/messages", "/abort_request"} <= {p for p, _ in got}
    for (path, name), (status, text) in got.items():
        assert status == 400, (path, name, status, text[:200])
        d = json.loads(text)
        if path == "/v1/messages":
            assert (d["type"], d["error"]["type"]) == ("error", "invalid_request_error")
        else:
            assert {k: d["error"][k] for k in ("type", "param", "code")} == {"type": "BadRequestError", "param": None, "code": 400}
        assert d["error"]["message"].startswith("The request body ") and BROKEN[name][1] in d["error"]["message"], (name, d)
    said = [r.getMessage() for r in caplog.records if "BAD-BODY" in r.getMessage()]
    assert len(said) == len(got)
    assert not [x for x in said + [t for _, t in got.values()] if "quince" in x], "what the client wrote is not repeated"


def test_a_whole_body_goes_on(monkeypatch):
    seen = []

    def next_step(payload):
        seen.append(payload)
        raise web.HTTPNotImplemented()

    monkeypatch.setattr(fr, "_image_parts", next_step)
    body = {"model": "m", "messages": [{"role": "user", "content": "Grüße"}]}
    got = ask({"whole": json.dumps(body, ensure_ascii=False).encode()})
    paths = list(fr.FORWARD_PATHS)
    assert [got[p, "whole"][0] for p in paths] == [501] * len(paths) and seen == [body] * len(paths)


@pytest.mark.parametrize("path", ["/v1/messages", "/v1/chat/completions"])
def test_a_stop_is_said_first(path):
    """(as before: nobody reads the body of a request that comes behind the STOP)"""
    front = fr.Front.__new__(fr.Front)
    front.state, front.stop = "STOP", "test"

    async def run():
        app = web.Application()
        app.router.add_post(path, front.handle_generate)
        async with TestClient(TestServer(app)) as http:
            return (await http.post(path, data=b"{")).status

    assert asyncio.run(run()) == 503
