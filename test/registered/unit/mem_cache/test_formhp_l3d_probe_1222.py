"""A probe's prompt is not written to the disk tier (formhp_l3d._queue_path).

The store of the operation is full (148 of its 150 GiB): whatever is written takes the place of the oldest conversations. One morning's cold test prompts
(1a35351800, 14 x 59k and 4 x 209k tokens) were 12 GB of it. A probe names itself by its own cache salt (formhp_pdv100_adopt.PROBE_SALT);
every other request -- without a salt or with a salt of its user -- is written as before. On the harness of test_formhp_l3d_1221 (real tree, real store).

nemochonk-1225: so does every other request of our own, by its rid or its salt (mem_cache/l3_own_requests), unless the switch asks for it."""

from __future__ import annotations

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_formhp_l3d_1221 import _Server  # noqa: E402

from flliper.srt import formhp_l3d as L3  # noqa: E402
from flliper.srt.formhp_pdv100_adopt import PROBE_SALT  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=8, suite="base-a-test-cpu")


def _run(monkeypatch, tmp_path, salt, rid="a", s=None, out=(9001, 9002, 9003, 9004, 9005, 9006)):
    (tmp_path / "l3").mkdir(parents=True, exist_ok=True)
    s = s or _Server(monkeypatch, tmp_path / "l3" / "nc-direct")
    prompt, out = [1000 + (i * 37) % 911 for i in range(200)], list(out)
    r = s.req(rid, prompt)
    r.extra_key = salt
    for end, track in ((64, 64), (130, 128), (200, 192)):
        if end > len(r.prefix_indices):
            s.chunk(r, end, track)
    s.finish(r, prompt, out, track=len(prompt) + len(out) - 1)
    s.write_states()
    n = s.drain_persist()
    return s, n


@pytest.mark.parametrize("salt", [None, "tenant-a", "pdv100", "x-" + PROBE_SALT])
def test_a_request_of_a_user_is_written_with_or_without_a_salt(monkeypatch, tmp_path, salt):
    s, n = _run(monkeypatch, tmp_path, salt)
    assert n >= 1 and s.l3._count("persist_probe") == 0
    assert os.listdir(tmp_path / "l3" / "nc-direct" / "st")


@pytest.mark.parametrize("side", ["D-1", "P-x"])
def test_a_probe_leaves_nothing_on_the_disk(monkeypatch, tmp_path, side):
    s, n = _run(monkeypatch, tmp_path, PROBE_SALT + side)
    assert n == 0 and s.l3._count("persist_probe") >= 1 and s.l3._count("persist_queued") == 0
    assert not os.listdir(tmp_path / "l3" / "nc-direct" / "st")
    assert s.path_states(), "the card keeps it as any prefix (its chain goes on there)"


@pytest.mark.parametrize("rid, salt", [("probe-cache-01ab", None), ("2b05e2e5", "probe-sammler-77"), ("2b05e2e5", "pdv100-tkurz-5f"), ("formhp-cxxwarm-rec-1", None)])
def test_no_request_of_our_own_leaves_anything_on_the_disk_but_where_the_switch_asks_for_it(monkeypatch, tmp_path, rid, salt):
    s, n = _run(monkeypatch, tmp_path, salt, rid)
    assert n == 0 and s.l3._count("persist_probe") >= 1 and not os.listdir(tmp_path / "l3" / "nc-direct" / "st") and s.path_states()
    monkeypatch.setenv(L3.ENV_PERSIST, "2")                               # a measurement that reads back from the disk
    _s, n = _run(monkeypatch, tmp_path / "2", salt, rid)
    assert n >= 1 and os.listdir(tmp_path / "2" / "l3" / "nc-direct" / "st")


def test_a_conversation_that_goes_on_from_a_measurement_is_whole_on_the_disk(monkeypatch, tmp_path):
    s, n = _run(monkeypatch, tmp_path, None, "probe-cache-01ab")
    assert n == 0
    s, n = _run(monkeypatch, tmp_path, None, "chatcmpl-7f3a", s, (8001, 8002, 8003))
    assert n >= 1
    s2 = _Server(monkeypatch, tmp_path / "l3" / "nc-direct")
    prompt = [1000 + (i * 37) % 911 for i in range(200)]
    _req, lk, rj = s2.arrive_and_restore("next", prompt + [8001, 8002, 8003] + [7001 + i for i in range(40)])
    assert lk.answer is not None and rj.ok and rj.d >= 192, rj and rj.why
