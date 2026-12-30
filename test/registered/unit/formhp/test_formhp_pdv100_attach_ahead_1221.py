"""(plan 1 + 2 after the boot's first pass ran 3.5x slow on s1): rank 0 names its K/V host copy in the
P group's mailbox (<group>/kvshm.json, after every buffer), a V100 stage attaches it AHEAD of its first job once every buffer is listed (2
per attention layer) -- once, also when a job comes first (the lock) -- and every pass names its blocks' compute ms.

Pinned: the marker follows the list buffer by buffer; no group, no marker; the early attach waits for the full list, attaches once and the
first job finds it; a stop ends the wait; two attaches racing make one; the pass line's block line."""

from __future__ import annotations

import json
import threading
import time

import torch

from flliper.srt import formhp_kvstream as KS
from flliper.srt import formhp_pdv100_kvshm as KV
from flliper.srt import formhp_pdv100_proc as PR
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class _Stage:
    dev = torch.device("cpu")


def _proc(root, attach, log):
    return PR.Proc(str(root), "s1", _Stage(), lambda *a: None, 8, kv_attach=attach, log=log)


def _lists(root, idx, n):
    with open(idx, "w") as f:
        json.dump({"magic": KV.MARK, "pid": 61, "regions": [{"path": f"r{i}", "shape": [2, 2], "nbytes": 1 << 20} for i in range(n)]}, f)
    with open(root / KV.GROUP_MARKER, "w") as f:
        json.dump({"index": str(idx), "regions": n}, f)


def test_rank0_names_its_host_copy_in_the_group(tmp_path, monkeypatch):
    g, pfx = tmp_path / "group", str(tmp_path / "pdv100-kvhost")
    monkeypatch.setenv(KV.ENV, pfx)
    monkeypatch.setenv(KV.GROUP_ENV, str(g))
    monkeypatch.setattr(KV, "_REGIONS", [])
    monkeypatch.setattr(KV, "_SWEPT", False)
    for j in range(3):
        KS._host_copy_alloc((16, 272), 8)
        with open(g / KV.GROUP_MARKER) as f:
            body = json.load(f)
        assert body["index"] == KV._index_path(pfx) and body["regions"] == j + 1
    with open(body["index"]) as f:
        assert len(json.load(f)["regions"]) == 3


def test_no_group_no_marker(tmp_path):
    assert KV._write_group_marker(str(tmp_path / "x.json"), 2, env={}) is None
    assert KV._write_group_marker(str(tmp_path / "x.json"), 2, env={KV.GROUP_ENV: str(tmp_path / "g")}) == str(tmp_path / "g" / KV.GROUP_MARKER)


def test_attach_ahead_waits_for_every_buffer_then_attaches_once(tmp_path):
    root = tmp_path / "group"
    root.mkdir()
    idx = tmp_path / "kvhost-61.json"
    calls, lines = [], []

    def attach(p):
        calls.append(p)
        return ({}, {})

    pr = _proc(root, attach, lines.append)
    pr.kv_expect = 4
    stop, out = threading.Event(), {}
    _lists(root, idx, 2)
    th = threading.Thread(target=lambda: out.setdefault("r", pr.attach_ahead(stop, poll_s=0.02)))
    th.start()
    time.sleep(0.3)
    assert calls == [] and th.is_alive()                      # 2 of 4 buffers listed: not yet
    _lists(root, idx, 4)
    th.join(5)
    assert out["r"] == str(idx) and calls == [str(idx)]
    assert any("attached ahead of the first job: 4 buffer(s), 0.00 GiB" in ln for ln in lines)
    assert pr._kv_bufs(str(idx), []) == ({}, {}) and calls == [str(idx)]      # the first job: no second attach


def test_attach_ahead_stops_and_a_job_first_attaches_once(tmp_path):
    root = tmp_path / "group"
    root.mkdir()
    calls, lines = [], []
    pr = _proc(root, lambda p: calls.append(p) or ({}, {}), lines.append)
    stop = threading.Event()
    stop.set()
    assert pr.attach_ahead(stop, expect=2, poll_s=0.01) is None
    idx = tmp_path / "kvhost-61.json"
    _lists(root, idx, 2)
    pr._kv_bufs(str(idx), [])                                  # a job came first
    assert pr.attach_ahead(threading.Event(), expect=2, poll_s=0.01) == str(idx) and calls == [str(idx)]
    assert not any("attached ahead" in ln for ln in lines)     # nothing claimed that the job did


def test_two_attaches_racing_make_one(tmp_path):
    calls = []

    def slow(p):
        calls.append(p)
        time.sleep(0.2)
        return ({}, {})

    pr = _proc(tmp_path, slow, lambda s: None)
    th = [threading.Thread(target=pr._kv_bufs, args=("/x.json", [])) for _ in range(4)]
    for t in th:
        t.start()
    for t in th:
        t.join(5)
    assert calls == ["/x.json"]


def test_without_a_host_copy_nothing_waits(tmp_path):
    pr = _proc(tmp_path, None, lambda s: None)
    assert pr.attach_ahead(threading.Event(), expect=2, poll_s=0.01) is None


def test_pass_line_names_its_blocks(tmp_path):
    lines = []
    pr = _proc(tmp_path, None, lines.append)
    pr._pass_line(3, [], 100, 35, {"block_ms": {0: 12.4, 5: 300.2}, "compute_ms": 312.6, "wait_ms": 1.0}, 0.32)
    assert any(ln.endswith("pass 3 blocks ms: 0:12 5:300") for ln in lines)
    lines.clear()
    pr._pass_line(4, [], 100, 35, {"compute_ms": 1.0}, 0.01)
    assert not any("blocks ms" in ln for ln in lines)
