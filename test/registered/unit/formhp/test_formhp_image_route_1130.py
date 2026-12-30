# SPDX-License-Identifier: Apache-2.0
"""(384) formhp-image-phase-1129, step 3a: the image request's way -- the surface's EXISTING ``/v1/images/generations`` adapter -> tokenizer manager ->
scheduler process (queue at the intake, phase at the next fully idle point) -> answer (CPU).

Pinned:
  * the two pure halves of the route (OpenAI body -> request with named 400 reasons; answer -> 200 with ``b64_json`` / 503 with the reason);
  * the request / answer structs cross the IPC as they are (msgpack round trip, the image's bytes intact);
  * the adapter: no lane configured -> the server's own image part; an explicitly configured lane keeps its requests; switch off / no manager ->
    the lane's honest rejection as before; a client that hangs up does NOT cancel the call to the scheduler (the next caller would get this
    request's image);
  * the scheduler side over the card model of test_formhp_image_exec_1130: only the rank that answers the front queues, refused by name where the
    process cannot run a phase, one phase serves every queued request and the card is as before, a short plan answers its request and changes nothing,
    the rows wait for the exchange (the request stays queued), a failed image answers its request and the phase still ends, a way back that
    stopped is finished before the next phase;
  * the wiring in the source: dispatcher entry, the idle hook behind the fully-idle test, the communicator, ONE route."""
from __future__ import annotations

import asyncio
import base64
import os
import types

import pytest

from flliper.srt import formhp_image_exec as IX
from flliper.srt import formhp_image_phase as IP
from flliper.srt import formhp_image_route as IR
from flliper.srt import formhp_image_sched as IS
from flliper.srt.managers import io_struct as IO

try:
    from flliper.test.ci.ci_register import register_cpu_ci

    register_cpu_ci(est_time=10, suite="base-a-test-cpu")
except Exception:  # noqa: BLE001
    pass

from test_formhp_image_exec_1130 import HOME, Card  # noqa: E402

SRT = os.path.join(os.path.dirname(IP.__file__))


# ------------------------------------------------------------------------------------------------------------------------- the pure halves
def test_an_open_webui_body_becomes_the_request():
    r = IR.request_from_body({"model": "qwen-image", "prompt": "a red fox", "n": 1, "size": "1024x1024"})
    assert (r.prompt, r.width, r.height, r.seed, r.num_inference_steps) == ("a red fox", 1024, 1024, None, None)
    r = IR.request_from_body({"prompt": "x", "size": "2048x1024", "seed": 7, "steps": 8, "negative_prompt": "blur", "response_format": "b64_json"})
    assert (r.width, r.height, r.seed, r.num_inference_steps, r.negative_prompt) == (2048, 1024, 7, 8, "blur")
    assert IR.request_from_body({"prompt": "x"}).width == 1024 and IR.request_from_body({"prompt": "x", "size": "auto"}).height == 1024


@pytest.mark.parametrize("body,why", [
    ([], "JSON object"), ({}, "prompt"), ({"prompt": "  "}, "prompt"), ({"prompt": "x", "n": 4}, "one image per request"),
    ({"prompt": "x", "response_format": "url"}, "only 'b64_json'"), ({"prompt": "x", "size": "big"}, "must look like"),
    ({"prompt": "x", "size": "1000x1000"}, "multiple of 16"), ({"prompt": "x", "size": "4096x4096"}, "between 256 and 2048"),
])
def test_a_body_that_cannot_be_served_is_refused_with_the_reason(body, why):
    with pytest.raises(ValueError, match=why):
        IR.request_from_body(body)


def test_the_answer_becomes_the_openai_response():
    body, status = IR.response_of(IO.ImageGenReqOutput(success=True, image=b"\x89PNG-bytes", seconds=2.1, phase_ms={"begin": 900.0}))
    assert status == 200 and base64.b64decode(body["data"][0]["b64_json"]) == b"\x89PNG-bytes"
    assert body["flliper"]["phase_ms"] == {"begin": 900.0} and isinstance(body["created"], int)
    body, status = IR.response_of(IO.ImageGenReqOutput(success=False, message="FORMHP-IMAGE-PHASE: SHORT by 167 MiB"))
    assert status == 503 and "SHORT by 167 MiB" in body["error"]["message"] and body["error"]["code"] == "image_phase_refused"
    assert IR.response_of(IO.ImageGenReqOutput(success=True, image=None))[1] == 503, "success without an image is no image"


def test_the_structs_cross_the_ipc():
    q = IO.msgpack_decode(IO.msgpack_encode(IO.ImageGenReqInput(prompt="p", width=512, height=768, seed=3, rid="r1", http_worker_ipc="w0")))
    assert isinstance(q, IO.ImageGenReqInput) and (q.prompt, q.width, q.height, q.seed, q.rid, q.http_worker_ipc) == ("p", 512, 768, 3, "r1", "w0")
    img = bytes(range(256)) * 4096                                  # 1 MiB
    a = IO.msgpack_decode(IO.msgpack_encode(IO.ImageGenReqOutput(success=True, image=img, seconds=2.0, phase_ms={"begin": 1.5})))
    assert isinstance(a, IO.ImageGenReqOutput) and a.image == img and a.phase_ms == {"begin": 1.5} and a.format == "png"


# ------------------------------------------------------------------------------------------------------------------------- the adapter
class _TM:
    def __init__(self, out=None, gate=None):
        self.asked, self.done, self.out, self.gate = [], 0, out, gate

    async def image_gen(self, obj):
        self.asked.append(obj)
        if self.gate is not None:
            await self.gate.wait()
        self.done += 1
        return self.out or IO.ImageGenReqOutput(success=True, image=b"IMG:" + obj.prompt.encode())


class _View:
    def of_class(self, cls):
        return []

    def to_extension(self):
        return {}


def _adapter(tm, lane=""):
    from flliper.srt.entrypoints.openai.serving_images import OpenAIServingImages

    return OpenAIServingImages(lane_url_resolver=lambda: lane, view_resolver=_View, inprocess_resolver=(lambda: tm) if tm is not None else None)


def _run(coro):
    return asyncio.new_event_loop().run_until_complete(coro)


def test_without_a_lane_the_servers_own_image_part_serves():
    import orjson

    tm = _TM()
    resp = _run(_adapter(tm).generations({"prompt": "a cat", "size": "1024x1024", "n": 1}, None))
    assert resp.status_code == 200 and base64.b64decode(orjson.loads(resp.body)["data"][0]["b64_json"]) == b"IMG:a cat"
    assert len(tm.asked) == 1 and tm.asked[0].width == 1024
    resp = _run(_adapter(tm).generations({"prompt": "x", "size": "999x1"}, None))
    assert resp.status_code == 400 and len(tm.asked) == 1, "a body that cannot be served never reaches the scheduler"
    tm.out = IO.ImageGenReqOutput(success=False, message="FORMHP-IMAGE-PHASE: the image part is not installed in this server")
    resp = _run(_adapter(tm).generations({"prompt": "x"}, None))
    assert resp.status_code == 503 and b"not installed" in resp.body


def test_a_configured_lane_keeps_its_requests(monkeypatch):
    from fastapi.responses import ORJSONResponse

    tm = _TM()
    ad = _adapter(tm, lane="http://lane:1")
    seen = []

    async def fwd(url, body):
        seen.append(url)
        return ORJSONResponse({"lane": True})

    monkeypatch.setattr(ad, "_forward_json", fwd)
    resp = _run(ad.generations({"prompt": "x"}, None))
    assert resp.status_code == 200 and seen == ["http://lane:1/v1/images/generations"] and tm.asked == []


def test_switch_off_or_no_manager_is_the_lanes_rejection_as_before(monkeypatch):
    from flliper.srt.entrypoints.openai.errors import LaneUnavailable

    with pytest.raises(LaneUnavailable):
        _run(_adapter(None).generations({"prompt": "x"}, None))
    with pytest.raises(LaneUnavailable):
        _run(_adapter(types.SimpleNamespace()).generations({"prompt": "x"}, None))      # a manager without the call
    monkeypatch.setenv(IP.ENV, "0")
    tm = _TM()
    with pytest.raises(LaneUnavailable):
        _run(_adapter(tm).generations({"prompt": "x"}, None))
    assert tm.asked == []


def test_metal_a_client_that_hangs_up_does_not_cancel_the_call_to_the_scheduler():
    """DANGER DIRECTION: FanOutCommunicator keeps ONE in-flight request and hands whatever arrives to whoever waits. A cancelled call would leave
    its late answer to the next caller -- another prompt's image. The call is shielded: it runs to its end and keeps its place in the queue."""
    async def scenario():
        gate = asyncio.Event()
        tm = _TM(gate=gate)
        ad = _adapter(tm)
        outer = asyncio.ensure_future(ad._inprocess(tm, {"prompt": "first"}))
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        assert len(tm.asked) == 1 and tm.done == 0
        outer.cancel()                                  # the liveness guard's cancel when the client left
        with pytest.raises(asyncio.CancelledError):
            await outer
        assert tm.done == 0
        gate.set()
        for _ in range(5):
            await asyncio.sleep(0)
        return tm.done

    assert _run(scenario()) == 1, "the call to the scheduler was cancelled with the HTTP request"


# ------------------------------------------------------------------------------------------------------------------------- the scheduler side
class _Sender:
    def __init__(self, socket=object()):
        self.socket, self.sent = socket, []

    def send_output(self, out, recv=None):
        self.sent.append((out, recv))


def _sched(front=True):
    return types.SimpleNamespace(ipc_channels=types.SimpleNamespace(send_to_tokenizer=_Sender(object() if front else None)))


def _req(prompt="a cat", w=1024, h=1024, rid="r"):
    return IO.ImageGenReqInput(prompt=prompt, width=w, height=h, rid=rid, http_worker_ipc="w0")


@pytest.fixture
def card():
    c = Card()
    IS.install_hands(lambda sched: c.hands())
    yield c
    IS.install_hands(None)


def test_only_the_rank_that_answers_the_front_queues(card):
    follower = _sched(front=False)
    assert IS.handle(follower, _req()) is None and "_image_gen_queue" not in follower.__dict__
    s = _sched()
    assert IS.handle(s, _req()) is None and len(s._image_gen_queue) == 1, "queued: the answer comes from the idle point"


def test_a_process_that_cannot_run_the_phase_refuses_by_name_at_the_intake(monkeypatch):
    """No test hands installed: the real ones are asked -- a process without the KVELASTIC executor (this CPU test, a worker rank) says so."""
    IS.install_hands(None)
    s = _sched()
    out = IS.handle(s, _req(rid="r9"))
    assert out is not None and out.success is False and out.rid == "r9" and out.http_worker_ipc == "w0"
    assert "the image phase cannot run in this server -- no KVELASTIC executor" in out.message
    assert not s.__dict__.get("_image_gen_queue")
    IS.install_hands(lambda sched: Card().hands())
    monkeypatch.setenv(IP.ENV, "0")
    assert "switched off" in IS.handle(s, _req()).message
    IS.install_hands(None)


def test_one_phase_serves_every_queued_request_and_the_card_is_as_before(card):
    s = _sched()
    IS.handle(s, _req("one", rid="r1"))
    IS.handle(s, _req("two", rid="r2"))
    IS.on_idle(s)
    sent = s.ipc_channels.send_to_tokenizer.sent
    assert [(o.success, o.image, o.rid) for o, _r in sent] == [(True, b"PNG:one", "r1"), (True, b"PNG:two", "r2")]
    assert all(r is not None and o.http_worker_ipc == "w0" for o, r in sent) and sent[0][0].phase_ms["begin"] > 0.0
    assert card.ev.count(("load",)) == 1 and card.ev.count(("unload",)) == 1, "ONE phase"
    assert card.home() == HOME and s._image_gen_queue == [] and s._image_phase_exec.state == IX.ImagePhaseExec.IDLE
    IS.on_idle(s)
    assert len(sent) == 2, "nothing queued: nothing happens"


def test_a_short_plan_answers_its_request_and_changes_nothing(card):
    card.need = 40000.0
    s = _sched()
    IS.handle(s, _req(rid="big"))
    IS.on_idle(s)
    (out, _r), = s.ipc_channels.send_to_tokenizer.sent
    assert out.success is False and "SHORT by" in out.message and out.rid == "big"
    assert card.ev == [] and card.home() == HOME and s._image_gen_queue == []


def test_the_request_stays_queued_while_the_exchange_has_loads_in_flight(card):
    card.idle_after = 2
    s = _sched()
    IS.handle(s, _req())
    IS.on_idle(s)
    IS.on_idle(s)
    assert s.ipc_channels.send_to_tokenizer.sent == [] and len(s._image_gen_queue) == 1 and card.ev == [("hold", True)]
    IS.on_idle(s)
    assert len(s.ipc_channels.send_to_tokenizer.sent) == 1 and card.home() == HOME


def test_an_exchange_that_does_not_end_is_the_requests_answer_and_the_next_one_gets_its_phase(card, monkeypatch):
    monkeypatch.setattr(IX, "EXCHANGE_WAIT_S", 0.0)                          # the second look is one too many
    card.idle_after = 2
    s = _sched()
    IS.handle(s, _req("one", rid="r1"))
    IS.handle(s, _req("two", rid="r2"))
    IS.on_idle(s)
    sent = s.ipc_channels.send_to_tokenizer.sent
    assert sent == [] and card.held
    IS.on_idle(s)
    (out, _r), = sent
    assert out.rid == "r1" and out.success is False and "the exchange of experts between the cards has not come to its end" in out.message
    body, status = IR.response_of(out)
    assert status == 503 and body["error"]["message"] == out.message
    assert not card.held and card.home() == HOME and [q[0].rid for q in s._image_gen_queue] == ["r2"], "the exchange goes on, the next one waits its turn"
    IS.on_idle(s)
    assert sent[1][0].rid == "r2" and sent[1][0].success and card.home() == HOME and s._image_gen_queue == []


def test_a_failed_image_answers_its_request_and_the_phase_still_ends(card):
    card.fail["model_generate"] = ValueError("bad prompt")
    s = _sched()
    IS.handle(s, _req("bad", rid="r1"))
    IS.handle(s, _req("good", rid="r2"))
    IS.on_idle(s)
    (o1, _), (o2, _) = s.ipc_channels.send_to_tokenizer.sent
    assert o1.success is False and "ValueError: bad prompt" in o1.message and o2.success is True and o2.image == b"PNG:good"
    assert card.home() == HOME


def test_a_way_back_that_stopped_is_finished_before_the_next_phase(card):
    card.fail["dense_reload"] = [RuntimeError("set_spans rc=2")]
    s = _sched()
    IS.handle(s, _req("one"))
    IS.on_idle(s)
    assert s._image_phase_exec.state == IX.ImagePhaseExec.RESTORING and card.room == 12578.0, "the rows stay out while the dense weights are missing"
    IS.handle(s, _req("two", rid="r2"))
    n_load = card.ev.count(("load",))
    IS.on_idle(s)                                                       # this tick: only the way back
    assert card.home() == HOME and card.ev.count(("load",)) == n_load and len(s._image_gen_queue) == 1
    IS.on_idle(s)
    assert s.ipc_channels.send_to_tokenizer.sent[-1][0].image == b"PNG:two" and card.home() == HOME


def test_386_the_dry_phase_gives_the_card_and_takes_it_back_and_answers_with_the_times(card):
    """The instrument for the two ways' times: N MiB free and booked, no image model, everything back; the answer carries the measurements."""
    r = IR.request_from_body({"flliper_dry_run_mib": 6000})
    assert r.dry_run_mib == 6000 and r.dry_hold_ms == 0 and r.prompt == ""
    for bad in ({"flliper_dry_run_mib": 0}, {"flliper_dry_run_mib": "x"}, {"flliper_dry_run_mib": True}, {"flliper_dry_run_mib": 5, "flliper_dry_hold_ms": -1}):
        with pytest.raises(ValueError):
            IR.request_from_body(bad)
    s = _sched()
    IS.handle(s, IO.ImageGenReqInput(dry_run_mib=6000, rid="dry", http_worker_ipc="w0"))
    IS.on_idle(s)
    (out, _r), = s.ipc_channels.send_to_tokenizer.sent
    assert out.success is True and out.image is None and out.rid == "dry" and "given and taken back" in out.message
    m = out.phase_ms
    assert m["room_mib"] == pytest.approx(6000.0 + 1024.0 - 1119.0) and m["dense_released_mib"] == 0.0 and m["free_held_mib"] >= 6400.0
    assert m["begin"] > 0.0 and m["end"] >= 0.0 and "step:room out" in m and "step:back:room" in m
    assert ("load",) not in card.ev and card.home() == HOME
    body, status = IR.response_of(out)
    assert status == 200 and body["flliper"]["dry"] is True and body["data"] == [] and body["flliper"]["phase_ms"]["room_mib"] == m["room_mib"]


def test_386_a_larger_image_behind_a_smaller_one_gets_its_own_phase(card):
    """DANGER DIRECTION: the standing phase booked 17576 MiB (1024 x 1024); a 2048 x 2048 request needs 19562 -- it must not be computed in it."""
    s = _sched()
    IS.handle(s, _req("small", rid="a"))
    IS.handle(s, _req("large", 2048, 2048, rid="b"))
    IS.handle(s, _req("small2", rid="c"))
    IS.on_idle(s)
    sent = s.ipc_channels.send_to_tokenizer.sent
    assert [o.rid for o, _r in sent] == ["a"] and [r.rid for r, _t in s._image_gen_queue] == ["b", "c"], "the larger one keeps its place"
    assert card.home() == HOME
    card.need = 19562.0                                  # the card model loads what the next phase books
    IS.on_idle(s)
    assert [o.rid for o, _r in sent] == ["a", "b", "c"] and ("book", 19562.0) in card.ev, "its own phase, and the smaller one behind it rides along"
    assert card.home() == HOME


def test_386_nothing_but_an_answer_leaves_a_begin_that_raises(card):
    """Whatever a hand raises in BEGIN (here: the image part's packages are missing), the request is answered and the loop goes on."""
    card.fail["model_need_mib"] = ModuleNotFoundError("No module named 'diffusers'")
    s = _sched()
    IS.handle(s, _req(rid="x"))
    IS.on_idle(s)
    (out, _r), = s.ipc_channels.send_to_tokenizer.sent
    assert out.success is False and "ModuleNotFoundError" in out.message and "diffusers" in out.message and s._image_gen_queue == []
    assert card.home() == HOME


def test_hands_that_cannot_be_built_answer_every_queued_request():
    IS.install_hands(lambda sched: (_ for _ in ()).throw(RuntimeError("no arena on this rank")))
    try:
        s = _sched()
        IS.handle(s, _req(rid="a"))
        IS.handle(s, _req(rid="b"))
        IS.on_idle(s)
        outs = [o for o, _r in s.ipc_channels.send_to_tokenizer.sent]
        assert [o.rid for o in outs] == ["a", "b"] and all("no arena on this rank" in o.message and not o.success for o in outs)
        assert s._image_gen_queue == []
    finally:
        IS.install_hands(None)


# ------------------------------------------------------------------------------------------------------------------------- the wiring
def _src(rel):
    return open(os.path.join(SRT, rel), encoding="utf-8").read()


def test_the_wiring_in_the_source():
    sch = _src("managers/scheduler.py")
    assert "(ImageGenReqInput, self.handle_image_gen)" in sch and "def handle_image_gen(self, recv_req" in sch
    idle = sch[sch.index("    def on_idle(self):"):]
    hook = idle.index('self.__dict__.get("_image_gen_queue")')
    assert idle.index("if not self.is_fully_idle():") < hook < idle.index("_ac_idle.idle_pass(self, _tc_ad)"), \
        "the phase must begin only behind the fully-idle test"
    tcm = _src("managers/tokenizer_control_mixin.py")
    assert '("image_gen", ImageGenReqOutput),' in tcm and "async def image_gen(self: TokenizerManager, obj: ImageGenReqInput)" in tcm
    http = _src("entrypoints/http_server.py")
    assert http.count('"/v1/images/generations"') == 1, "ONE route: the surface's existing adapter"
    assert "inprocess_resolver=lambda: _global_state.tokenizer_manager" in http


# ------------------------------------------------------------------------------------------------------------------------- (401) editing
PNG = b"\x89PNG\r\n\x1a\n" + b"x" * 64          # stands for an encoded image: the route never decodes it


def test_401_an_open_webui_edit_form_becomes_the_request():
    """Open WebUI 0.11.4 (routers/images.py, engine 'openai'): model, prompt, response_format=b64_json, n / size only when set, the file as 'image'."""
    r = IR.request_from_form({"model": "qwen-image-2.1-turbo", "prompt": "make the fox blue", "response_format": "b64_json", "n": "1", "size": "1024x1024"}, [PNG])
    assert (r.prompt, r.width, r.height, r.images) == ("make the fox blue", 1024, 1024, [PNG])
    r = IR.request_from_form({"prompt": "x"}, [PNG])
    assert (r.width, r.height) == (0, 0), "no size: the output follows the reference image"
    assert IR.request_from_form({"prompt": "x", "size": "auto", "user": None, "n": None}, [PNG]).width == 0
    assert IR.request_from_form({"prompt": "x", "size": "1376x768", "seed": "7"}, [PNG]).seed == 7


@pytest.mark.parametrize("form,images,mask,why", [
    ({"prompt": "x"}, [], False, "an image file is required"),
    ({"prompt": "x"}, [PNG, PNG, PNG], False, "at most 2 reference images per request"),
    ({"prompt": "x"}, [PNG, b""], False, "image 2 of 2: the file is empty"),
    ({"prompt": "x"}, [b""], False, "the file is empty"),
    ({"prompt": "x"}, [PNG], True, "takes no mask"),
    ({"prompt": " "}, [PNG], False, "prompt"),
    ({"prompt": "x", "n": "2"}, [PNG], False, "one image per request"),
    ({"prompt": "x", "response_format": "url"}, [PNG], False, "only 'b64_json'"),
    ({"prompt": "x", "size": "1000x1000"}, [PNG], False, "multiple of 16"),
    ([], [PNG], False, "must carry fields"),
])
def test_401_an_edit_that_cannot_be_served_is_refused_with_the_reason(form, images, mask, why):
    with pytest.raises(ValueError, match=why):
        IR.request_from_form(form, images, mask=mask)


def test_401_a_file_beyond_the_limit_is_refused(monkeypatch):
    monkeypatch.setattr(IR, "MAX_IMAGE_BYTES", 16)
    with pytest.raises(ValueError, match="at most 16"):
        IR.request_from_form({"prompt": "x"}, [PNG])


def test_401_the_form_s_images_in_order_image_then_image_list():
    one = ("a.png", PNG, "image/png")
    assert IR.form_images({"image": one}) == [PNG]
    assert IR.form_images({"image[]": [("b.png", b"B", "image/png"), ("c.png", b"C", "image/png")]}) == [b"B", b"C"]
    assert IR.form_images({"image": one, "image[]": [("b.png", b"B", "image/png")]}) == [PNG, b"B"]
    assert IR.form_images({}) == [] and IR.form_images(None) == []


def test_401_the_edit_request_crosses_the_ipc_with_its_image():
    img = bytes(range(256)) * 4096                                  # 1 MiB
    q = IO.msgpack_decode(IO.msgpack_encode(IO.ImageGenReqInput(prompt="p", width=0, height=0, images=[img], rid="r1", http_worker_ipc="w0")))
    assert isinstance(q, IO.ImageGenReqInput) and q.images == [img] and (q.width, q.height) == (0, 0)
    assert IO.msgpack_decode(IO.msgpack_encode(IO.ImageGenReqInput(prompt="p"))).images is None


def test_401_without_a_lane_the_servers_own_image_part_edits():
    import orjson

    tm = _TM()
    files = {"image": ("in.png", PNG, "image/png")}
    resp = _run(_adapter(tm).edits({"prompt": "blue fox", "model": "qwen-image-2.1-turbo", "n": 1, "size": None, "response_format": "b64_json", "user": None}, files, "qwen-image-2.1-turbo", None))
    assert resp.status_code == 200 and base64.b64decode(orjson.loads(resp.body)["data"][0]["b64_json"]) == b"IMG:blue fox"
    assert len(tm.asked) == 1 and tm.asked[0].images == [PNG] and tm.asked[0].width == 0
    # several images (Open WebUI: 'image[]'), a mask, no image: named, never FastAPI's 422, never the scheduler
    for bad, why in (({"image[]": [("a.png", PNG, "image/png"), ("b.png", PNG, "image/png"), ("c.png", PNG, "image/png")]}, b"at most 2 reference images"),
                     ({"image": ("in.png", PNG, "image/png"), "mask": ("m.png", PNG, "image/png")}, b"takes no mask"), ({}, b"image file is required")):
        resp = _run(_adapter(tm).edits({"prompt": "x"}, bad, None, None))
        assert resp.status_code == 400 and why in resp.body, resp.body
    assert len(tm.asked) == 1


def test_414_two_reference_images_reach_the_scheduler_in_order(monkeypatch):
    """Two reference images must work. The image part computes them since (413); the route no longer stops the second one."""
    import orjson

    PNG2 = PNG + b"-second"
    r = IR.request_from_form({"prompt": "fox and cat in the snow"}, [PNG, PNG2])
    assert r.images == [PNG, PNG2] and (r.width, r.height) == (0, 0)
    assert IR.form_images({"image[]": [("a.png", PNG, "image/png"), ("b.png", PNG2, "image/png")]}) == [PNG, PNG2]
    tm = _TM()
    files = {"image[]": [("a.png", PNG, "image/png"), ("b.png", PNG2, "image/png")]}
    resp = _run(_adapter(tm).edits({"prompt": "both in one picture"}, files, None, None))
    assert resp.status_code == 200 and orjson.loads(resp.body)["data"][0]["b64_json"]
    assert len(tm.asked) == 1 and tm.asked[0].images == [PNG, PNG2], "both files, in the form's order"
    # the switch: one (the behaviour of before) and three (the image part's extrapolated need)
    monkeypatch.setenv(IR.MAX_REFS_ENV, "1")
    with pytest.raises(ValueError, match="at most 1 reference image per request"):
        IR.request_from_form({"prompt": "x"}, [PNG, PNG2])
    monkeypatch.setenv(IR.MAX_REFS_ENV, "3")
    assert len(IR.request_from_form({"prompt": "x"}, [PNG, PNG2, PNG]).images) == 3
    monkeypatch.setenv(IR.MAX_REFS_ENV, "nonsense")
    assert IR.max_reference_images() == IR.MAX_REFS_DEFAULT


def test_401_a_configured_lane_keeps_its_edits(monkeypatch):
    from flliper.srt.entrypoints.openai.serving_images import OpenAIServingImages

    sent = []

    async def fwd(self, url, form, files):
        sent.append((url, form, files))
        from fastapi.responses import ORJSONResponse

        return ORJSONResponse({"data": []})

    monkeypatch.setattr(OpenAIServingImages, "_forward_multipart", fwd)
    tm = _TM()
    files = {"image": ("in.png", PNG, "image/png")}
    resp = _run(_adapter(tm, lane="http://lane:1").edits({"prompt": "x"}, files, None, None))
    assert resp.status_code == 200 and tm.asked == [] and sent == [("http://lane:1/v1/images/edits", {"prompt": "x"}, files)]
    resp = _run(_adapter(tm, lane="http://lane:1").edits({"prompt": "x"}, {}, None, None))
    assert resp.status_code == 400 and b"image file is required" in resp.body and len(sent) == 1


class _EditCard(Card):
    """The card double with hands that know editing: a reference image costs EXTRA MiB, the size rule answers (1152, 896)."""

    EXTRA = 662.0

    def hands(c):
        import dataclasses as _dc

        h = Card.hands(c)
        c.sized, c.gen = [], []

        def need(w, h_, refs=0):
            return float(h.model_need_mib(w, h_)) + c.EXTRA * int(refs)

        def out_size(images):
            c.sized.append(list(images))
            if images[-1] == b"BROKEN":
                raise ValueError("cannot identify image file")
            return 1152, 896

        def generate(prompt, width, height, **kw):
            c.gen.append((prompt, width, height, dict(kw)))
            return h.model_generate(prompt, width, height)

        return _dc.replace(h, model_need_mib=need, model_output_size=out_size, model_generate=generate)


@pytest.fixture
def ecard():
    c = _EditCard()
    hands = c.hands()
    IS.install_hands(lambda sched: hands)
    yield c
    IS.install_hands(None)


def _edit(prompt="blue", w=0, h=0, rid="e", img=PNG):
    return IO.ImageGenReqInput(prompt=prompt, width=w, height=h, images=[img], rid=rid, http_worker_ipc="w0")


def test_401_an_edit_without_a_size_follows_its_reference_image(ecard, monkeypatch):
    monkeypatch.setattr(ecard, "need", ecard.need)          # (the double's load asserts the booking equals its need: book what the edit asks)
    s = _sched()
    IS.handle(s, _edit(rid="e1"))
    seen = {}
    real = IX.ImagePhaseExec.begin

    def begin(self, width, height, need_mib=None, load=True):
        seen.update(w=width, h=height, need=need_mib)
        ecard.need = float(need_mib)                         # the card's model needs what was planned
        return real(self, width, height, need_mib=need_mib, load=load)

    monkeypatch.setattr(IX.ImagePhaseExec, "begin", begin)
    base = Card().need
    IS.on_idle(s)
    out = s.ipc_channels.send_to_tokenizer.sent[0][0]
    assert out.success is True and out.rid == "e1", out.message
    assert (seen["w"], seen["h"]) == (1152, 896) and seen["need"] == pytest.approx(base + _EditCard.EXTRA), "planned with the reference image's need at the size it will produce"
    assert ecard.sized and ecard.sized[0] == [PNG]
    prompt, w, h, kw = ecard.gen[0]
    assert (prompt, w, h) == ("blue", 1152, 896) and kw == {"images": [PNG], "size_from_reference": True}
    assert s._image_phase_exec.state == IX.ImagePhaseExec.IDLE


def test_401_an_edit_with_a_size_is_computed_at_that_size(ecard, monkeypatch):
    s = _sched()
    IS.handle(s, _edit(w=1024, h=1024, rid="e2"))
    real = IX.ImagePhaseExec.begin
    monkeypatch.setattr(IX.ImagePhaseExec, "begin", lambda self, w, h, need_mib=None, load=True: (setattr(ecard, "need", float(need_mib)), real(self, w, h, need_mib=need_mib, load=load))[1])
    IS.on_idle(s)
    assert s.ipc_channels.send_to_tokenizer.sent[0][0].success is True
    assert ecard.sized == [], "a size was named: the rule is not asked"
    assert ecard.gen[0][1:3] == (1024, 1024) and ecard.gen[0][3] == {"images": [PNG]}


def test_401_text_to_image_is_planned_and_called_as_before(ecard):
    s = _sched()
    IS.handle(s, _req("a cat", rid="t1"))
    IS.on_idle(s)
    assert s.ipc_channels.send_to_tokenizer.sent[0][0].success is True
    assert ecard.sized == [] and ecard.gen == [("a cat", 1024, 1024, {})]


def test_401_an_edit_behind_a_text_to_image_gets_its_own_phase(ecard, monkeypatch):
    """The standing phase booked the text-to-image need; the edit needs more -> it keeps its place and opens its own phase."""
    s = _sched()
    IS.handle(s, _req("a cat", rid="t1"))
    IS.handle(s, _edit(w=1024, h=1024, rid="e1"))
    IS.on_idle(s)
    sent = s.ipc_channels.send_to_tokenizer.sent
    assert [o.rid for o, _r in sent] == ["t1"] and len(s._image_gen_queue) == 1, "served: the text-to-image; the edit waits for its own phase"
    real = IX.ImagePhaseExec.begin
    monkeypatch.setattr(IX.ImagePhaseExec, "begin", lambda self, w, h, need_mib=None, load=True: (setattr(ecard, "need", float(need_mib)) if need_mib else None, real(self, w, h, need_mib=need_mib, load=load))[1])
    IS.on_idle(s)
    assert [o.rid for o, _r in sent] == ["t1", "e1"] and sent[1][0].success is True


def test_401_an_image_that_cannot_be_read_answers_its_request_by_name(ecard):
    s = _sched()
    IS.handle(s, _edit(img=b"BROKEN", rid="bad"))
    IS.on_idle(s)
    out = s.ipc_channels.send_to_tokenizer.sent[0][0]
    assert out.success is False and out.rid == "bad" and "cannot identify image file" in out.message
    assert s._image_gen_queue == [] and ecard.home() == HOME, "nothing was changed on the card"


def test_401_hands_that_cannot_size_an_edit_say_so():
    c = Card()
    IS.install_hands(lambda sched: c.hands())               # the plain double: no model_output_size
    try:
        s = _sched()
        IS.handle(s, _edit(rid="e9"))
        IS.on_idle(s)
        out = s.ipc_channels.send_to_tokenizer.sent[0][0]
        assert out.success is False and "cannot size an edit" in out.message
    finally:
        IS.install_hands(None)



def test_405_the_edit_handler_hands_the_forms_seed_on():
    """(405) The form field 'seed' was read by the route since (401), but the HTTP handler did not declare it: FastAPI dropped it and every
    edit ran with the image part's default seed (boot Z1E36: 'seed=1' and no seed gave the same bytes). Declared and handed on."""
    import ast

    path = os.path.join(os.path.dirname(IR.__file__), "entrypoints", "http_server.py")
    src = open(path, encoding="utf-8").read()
    fn = next(n for n in ast.walk(ast.parse(src)) if isinstance(n, ast.AsyncFunctionDef) and n.name == "openai_v1_images_edits")
    assert "seed" in [a.arg for a in fn.args.args], "the form field 'seed' is declared (else FastAPI drops it)"
    assert 'form["seed"] = seed' in ast.get_source_segment(src, fn)
    assert IR.request_from_form({"prompt": "x", "seed": "1"}, [PNG]).seed == 1
    assert IR.request_from_form({"prompt": "x", "seed": ""}, [PNG]).seed is None and IR.request_from_form({"prompt": "x"}, [PNG]).seed is None
    with pytest.raises(ValueError):
        IR.request_from_form({"prompt": "x", "seed": "abc"}, [PNG])
