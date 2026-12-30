# SPDX-License-Identifier: Apache-2.0
"""§78 FORMHP-OOM-RETRY (crash 230ee): an OOM in a prefill pass's own allocation (kvstream gather_rows / the persistent stage buffer) waits for the room
coming back (bounded by a quarter of the peer deadline) and retries instead of killing the rank; out of budget the original OOM stands."""

import logging

import pytest
import torch

from flliper.srt import formhp_oom_retry as oomr


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    oomr.reset_for_tests()
    monkeypatch.delenv("FLLIPER_FORMHP_OOM_RETRY_S", raising=False)
    yield
    oomr.reset_for_tests()


def _oom():
    return torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 206.00 MiB. GPU 0 has a total capacity of 31.36 GiB of which 119.06 MiB is free.")


class _Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t

    def sleep(self, s):
        self.t += s


def test_an_oom_that_the_returning_room_cures_is_retried_without_an_exception(caplog):
    c = _Clock()
    calls = {"n": 0, "free": 100 << 20}

    def fn():
        calls["n"] += 1
        if calls["n"] == 1:
            raise _oom()
        return "buf"

    def free(_d):
        calls["free"] += 100 << 20      # a side thread hands room back
        return calls["free"]

    with caplog.at_level(logging.WARNING):
        out = oomr.alloc(fn, 206 << 20, "t", budget=2.5, free_fn=free, empty_fn=lambda: None, sleep=c.sleep, clock=c)
    assert out == "buf" and calls["n"] == 2
    assert oomr.STATS["caught"] == 1 and oomr.STATS["recovered"] == 1 and oomr.STATS["failed"] == 0
    assert any("RECOVERED" in m for m in caplog.messages) and "oom_retry=1/1/0" in oomr.stats_text()


def test_the_original_oom_stands_when_the_room_never_comes():
    c = _Clock()

    def fn():
        raise _oom()

    with pytest.raises(torch.OutOfMemoryError):
        oomr.alloc(fn, 206 << 20, "t", budget=0.05, free_fn=lambda d: 1 << 20, empty_fn=lambda: None, sleep=c.sleep, clock=c)
    assert oomr.STATS["failed"] == 1 and oomr.STATS["recovered"] == 0
    assert c.t >= 0.05 and c.t < 0.06      # bounded by the budget, no endless wait


def test_the_retry_waits_for_the_driver_free_bytes_before_it_tries_again():
    c = _Clock()
    calls = {"n": 0}
    seq = iter([10, 10, 10, 300 << 20])

    def fn():
        calls["n"] += 1
        if calls["n"] == 1:
            raise _oom()
        return 1

    last = {"v": 10}

    def free(_d):
        last["v"] = next(seq, 300 << 20)
        return last["v"]

    oomr.alloc(fn, 206 << 20, "t", budget=2.5, free_fn=free, empty_fn=lambda: None, sleep=c.sleep, clock=c)
    assert calls["n"] == 2      # fn ran once more only after the free bytes covered the request (no hammering of a full card)


def test_a_non_oom_error_is_not_swallowed_and_the_budget_zero_is_off(monkeypatch):
    with pytest.raises(ValueError):
        oomr.alloc(lambda: (_ for _ in ()).throw(ValueError("x")), 1, "t", budget=1.0)
    monkeypatch.setenv("FLLIPER_FORMHP_OOM_RETRY_S", "0")
    with pytest.raises(torch.OutOfMemoryError):
        oomr.alloc(lambda: (_ for _ in ()).throw(_oom()), 1, "t")
    assert oomr.STATS["off"] == 1 and oomr.STATS["caught"] == 0


def test_the_budget_is_a_quarter_of_the_peer_deadline(monkeypatch):
    from flliper.srt.layers.moe import formhp_exchange as fx

    monkeypatch.setattr(fx, "PEER_DEADLINE_S", 10.0)
    assert oomr.budget_s() == pytest.approx(2.5)


def test_the_oom_is_reported_to_the_ledger_as_caught(monkeypatch):
    from flliper.srt import formhp_vram_ledger as fvl

    seen = []
    monkeypatch.setattr(fvl, "oom_caught", lambda why, exc=None: seen.append(why))
    c = _Clock()
    n = {"n": 0}

    def fn():
        n["n"] += 1
        if n["n"] == 1:
            raise _oom()
        return 1

    oomr.alloc(fn, 1, "kvstream.x", budget=1.0, free_fn=lambda d: 1 << 30, empty_fn=lambda: None, sleep=c.sleep, clock=c)
    assert seen == ["FORMHP-OOM-RETRY kvstream.x"]


# -- the wiring in formhp_kvstream (the 230ee site) ---------------------------------------------------------------------------------------------
@pytest.fixture()
def ks_pool():
    from flliper.srt import formhp_kvstream as ks

    ks._reset_for_tests()
    ks.configure(8, 2051)
    p = ks.pool_class()(size=60, page_size=4, dtype=torch.float16, head_num=2, head_dim=256, layer_num=2, device="cpu", enable_memory_saver=False)
    yield p
    ks._reset_for_tests()


def test_gather_rows_survives_one_oom(ks_pool, monkeypatch):
    real = torch.empty
    n = {"hit": 0}

    def flaky(*a, **kw):
        if a and isinstance(a[0], tuple) and len(a[0]) == 2 and a[0][0] == 8 and n["hit"] == 0:
            n["hit"] += 1
            raise _oom()
        return real(*a, **kw)

    monkeypatch.setattr(torch, "empty", flaky)
    monkeypatch.setenv("FLLIPER_FORMHP_OOM_RETRY_S", "1")
    out = ks_pool.stream(0).gather_rows(torch.arange(4, 12, dtype=torch.int32), "k")
    assert n["hit"] == 1 and tuple(out.shape)[0] == 8
    assert oomr.STATS["recovered"] == 1


def test_gather_rows_without_the_retry_dies_on_the_same_oom(ks_pool, monkeypatch):
    """The mutant: the retry switched off (budget 0) -> the OOM propagates, exactly the 230ee death."""
    real = torch.empty

    def flaky(*a, **kw):
        if a and isinstance(a[0], tuple) and len(a[0]) == 2 and a[0][0] == 8:
            raise _oom()
        return real(*a, **kw)

    monkeypatch.setattr(torch, "empty", flaky)
    monkeypatch.setenv("FLLIPER_FORMHP_OOM_RETRY_S", "0")
    with pytest.raises(torch.OutOfMemoryError):
        ks_pool.stream(0).gather_rows(torch.arange(4, 12, dtype=torch.int32), "k")
