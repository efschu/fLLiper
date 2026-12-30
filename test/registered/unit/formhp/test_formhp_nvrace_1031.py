# SPDX-License-Identifier: Apache-2.0
"""formhp-nvrace-1031: NVFP4 (mode gpu) ``slots_to_cpu_into`` and the shared staging keys ``"gu"`` / ``"down"``.

Review 5 proved the race for the GGUF direct path (``_fdev_slots_direct``): the KV-AHEAD copy-down thread (``formhp-kv-ahead``,
``HostKvElastic._ahead_run`` -> ``slots_to_cpu_into``) and a cascade job's host -> CPU lane run on ONE mover (``store.mover``); a shared
pinned staging pair lets one caller's D2H land in the other's buffer between its sync and its clone / sink (another expert's bytes in
a CPU row). Audit for NVFP4 (formhp-nvrace-1031): the cascade's NVFP4 host -> CPU lane (``slots_to_cpu`` / ``slots_to_cpu_groups`` /
``slots_into_rows``) never touches ``_staging`` (fresh pinned landing, the locked ``PinnedRing``, thread-local rings); the only other
``slots_to_cpu_into`` caller is ``HostKvElastic.grow``, which calls ``ahead_stop`` (join of the KV-AHEAD thread) first and raises when the
thread has not ended. So no second caller exists TODAY -- these tests pin that, and the method takes the checkout pool anyway (cheap,
byte equal, one caller = set 0 = the old pair). CPU only, plain pytest, one file, never -n."""

from __future__ import annotations

import ast
import os
import threading
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt import formhp_kv_elastic as ke  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_cascade as SC  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _mover(batch=2):
    mv = SC.ExpertLayoutMover.__new__(SC.ExpertLayoutMover)
    mv.mode, mv.batch, mv.experts = "gpu", batch, 0
    mv._count = lambda **k: None

    def to_ggml(block, ids):
        n = len(ids)
        # an expert's bytes are a function of its slot id: any foreign byte is visible
        w13 = torch.stack([torch.cat((torch.full((2, 3), 100 + a, dtype=torch.uint8),  # up half
                                      torch.full((2, 3), a, dtype=torch.uint8))) for a in ids])  # gate half
        w2 = torch.stack([torch.full((2, 3), 200 - a, dtype=torch.uint8) for a in ids])
        sc = torch.tensor([float(a) for a in ids])
        return types.SimpleNamespace(w13=w13, w2=w2, gs13=sc, gs2=sc + 0.5)

    mv._block_to_ggml = to_ggml
    return mv


def _key(g):
    return (g.gu.clone(), g.down.clone(), g.sg, g.sd)


def _want(ids):
    return [_key(g) for g in _ref(ids)]


def _ref(ids):
    """The per-field reference landing of the same experts (``_ggml_to_experts``, the path ``slots_to_cpu`` takes without bulk)."""
    mv = _mover()
    mv.bulk = False
    return mv._ggml_to_experts(mv._block_to_ggml(None, list(ids)))


def _race(mv, double="1", monkeypatch=None):
    """Thread A (the KV-AHEAD copy-down) stands inside its first sink with row 0 / 1 still views of its staging; thread B (any second
    caller on the same mover) runs a whole copy-down meanwhile; A then reads its views. Deterministic: Events, no sleeps."""
    monkeypatch.setenv("FLLIPER_FORMHP_COPYDOWN_DOUBLE", double)
    a_in_sink, b_done = threading.Event(), threading.Event()
    got_a, got_b, errs = {}, {}, []

    def sink_a(i, g):
        if i == 0:
            a_in_sink.set()
            assert b_done.wait(20)
        got_a[i] = _key(g)

    def run_a():
        try:
            mv.slots_to_cpu_into(None, [3, 4], sink_a)
        except BaseException as exc:  # noqa: BLE001
            errs.append(exc)
            a_in_sink.set()

    def run_b():
        try:
            assert a_in_sink.wait(20)
            mv.slots_to_cpu_into(None, [7, 8], lambda i, g: got_b.__setitem__(i, _key(g)))
        except BaseException as exc:  # noqa: BLE001
            errs.append(exc)
        finally:
            b_done.set()

    ts = [threading.Thread(target=run_a), threading.Thread(target=run_b)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert not errs, errs
    for got, ids in ((got_a, [3, 4]), (got_b, [7, 8])):
        for i, w in enumerate(_want(ids)):
            assert all((torch.equal(x, y) if isinstance(x, torch.Tensor) else x == y) for x, y in zip(got[i], w)), \
                f"row {i} of {ids}: another caller's bytes"


@pytest.mark.parametrize("double", ["1", "0"])
def test_two_threads_on_one_mover_never_share_a_staging_pair(monkeypatch, double):
    mv = _mover()
    _race(mv, double, monkeypatch)
    assert mv._fds_n == 2 and sorted(mv._fds_free) == [0, 1]  # one set per concurrent caller, both returned


@pytest.mark.parametrize("double", ["1", "0"])
def test_mutant_shared_staging_goes_red(monkeypatch, double):
    """The old behaviour (fixed keys ``"gu"`` / ``"down"``) = every caller takes set 0: the second caller's landing overwrites the
    first caller's views."""
    mv = _mover()
    monkeypatch.setattr(mv, "_fds_checkout", lambda: 0)
    monkeypatch.setattr(mv, "_fds_release", lambda s: None)
    with pytest.raises(AssertionError, match="another caller's bytes"):
        _race(mv, double, monkeypatch)


def test_sole_caller_is_byte_equal_to_the_reference_and_uses_set_zero_only(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_COPYDOWN_DOUBLE", "1")
    mv = _mover(batch=2)
    ids = [3, 4, 5, 6, 7]
    got = {}
    mv.slots_to_cpu_into(None, ids, lambda i, g: got.__setitem__(i, _key(g)))
    for i, w in enumerate(_want(ids)):
        assert all((torch.equal(x, y) if isinstance(x, torch.Tensor) else x == y) for x, y in zip(got[i], w)), f"row {i}"
    assert mv.experts == 5
    assert sorted(mv._stage) == ["nv0down0", "nv0down1", "nv0gu0", "nv0gu1"]  # the pair the method always used (x2 for the double buffer)
    mv.slots_to_cpu_into(None, ids, lambda i, g: None)
    assert sorted(mv._stage) == ["nv0down0", "nv0down1", "nv0gu0", "nv0gu1"]  # released sets are reused, nothing grows per call
    assert mv._fds_n == 1 and mv._fds_free == [0]


def test_a_failing_sink_returns_its_staging_set(monkeypatch):
    mv = _mover()

    def bad(i, g):
        raise RuntimeError("sink failed")

    with pytest.raises(RuntimeError):
        mv.slots_to_cpu_into(None, [1, 2], bad)
    assert mv._fds_free == [0]


# ---- inventory: no fixed-name staging key may come back ----------------------------------------------------------------------
def test_every_staging_call_of_the_mover_takes_a_checked_out_set():
    """Every ``self._staging(key, ...)`` in formhp_swap_cascade.py names its key from a checked-out set (``sset``): a fixed name would be
    a staging pair shared by every thread on the mover (the review-5 race)."""
    path = SC.__file__
    tree = ast.parse(open(path).read())
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "_staging"]
    assert len(calls) == 4, "an unexpected number of _staging users: classify the new one (thread, lock) before extending this test"
    for c in calls:
        key = c.args[0]
        assert isinstance(key, ast.JoinedStr), f"fixed staging key at line {c.lineno}"
        assert any(isinstance(n, ast.Name) and n.id == "sset" for n in ast.walk(key)), f"staging key without a set at line {c.lineno}"


def test_the_cascade_nvfp4_host_to_cpu_leg_never_uses_the_named_staging():
    """The legs the cascade's host -> CPU lane runs on an NVFP4 mover (``slots_to_cpu``, ``slots_to_cpu_groups``, ``slots_into_rows`` and
    what they call in mode gpu) take no ``_staging``: only ``slots_to_cpu_into`` (KV-AHEAD / grow) and ``_fdev_land`` (fdev formats) do."""
    src = open(SC.__file__).read()
    tree = ast.parse(src)
    users = set()
    for fn in ast.walk(tree):
        if isinstance(fn, ast.FunctionDef):
            for n in ast.walk(fn):
                if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "_staging":
                    users.add(fn.name)
    assert users == {"_slots_to_cpu_into_gpu", "_fdev_land"}, users


# ---- the serialization that makes a second caller impossible today ------------------------------------------------------------
def _ex(job):
    ex = ke.HostKvElastic.__new__(ke.HostKvElastic)
    ex._ahead_broken = None
    ex._ahead_job = job
    ex._ahead = None
    ex._decoding = False
    ex.counters = {}
    ex.room_copy = None
    ex._ahead_reserved = {}
    return ex


def _running_job():
    release = threading.Event()
    job = {"items": [], "done": [], "written": [], "stop": threading.Event(), "finished": threading.Event(), "error": None,
           "t0": 0.0, "bytes": 0, "dropped": 0, "ms": 0.0, "k": None, "standing": False}

    def run():  # the KV-AHEAD thread inside a batch (slots_to_cpu_into)
        release.wait(20)
        job["finished"].set()

    th = threading.Thread(target=run, daemon=True)
    job["thread"] = th
    th.start()
    return job, release, th


def test_no_second_copy_down_starts_while_the_kv_ahead_thread_runs():
    job, release, th = _running_job()
    try:
        ex = _ex(job)
        assert ex.ahead_pump(now=0.0) == "running"
        assert ex._ahead_job is job  # not replaced, not adopted
    finally:
        release.set()
        th.join(5)


def test_grow_cannot_pass_ahead_stop_while_the_kv_ahead_thread_is_inside_a_batch(monkeypatch):
    """``grow`` calls ``ahead_stop`` before its own ``slots_to_cpu_into``; a thread that has not ended within AHEAD_JOIN_S makes it
    return the refusal (grow raises ``ElasticRefused``) -- the grow's copy-down and the AHEAD thread never overlap."""
    monkeypatch.setattr(ke, "AHEAD_JOIN_S", 0.05)
    job, release, th = _running_job()
    try:
        ex = _ex(job)
        why = ex.ahead_stop()
        assert why and why.startswith(ke.AHEAD_REFUSAL)
        assert job["stop"].is_set() and not job["finished"].is_set() and ex._ahead_job is job
    finally:
        release.set()
        th.join(5)


def test_grow_calls_ahead_stop_before_its_copy_down_and_raises_on_a_refusal():
    import inspect

    src = inspect.getsource(ke.HostKvElastic._grow)
    i_stop, i_into = src.index('stop = self.ahead_stop("grow")'), src.index('into = getattr(mv, "slots_to_cpu_into"')
    assert i_stop < i_into
    assert "raise ElasticRefused(stop)" in src[i_stop:i_into]
