# SPDX-License-Identifier: Apache-2.0
"""The exchange with the host's RAM without threads of its own (``formhp_ram_refill``): what they read and copy is done when it is asked for. How many of their reads are through at a boundary is the
machine's speed, and a test that counts who has moved would count that."""

from __future__ import annotations

from concurrent.futures import Future

from flliper.srt.layers.moe import formhp_ram_refill as RF


class AtOnce:
    """Stands in for the pool of threads."""

    def __init__(self, *_a, **_k):
        pass

    def submit(self, fn, *a, **k):
        f = Future()
        try:
            f.set_result(fn(*a, **k))
        except BaseException as exc:  # noqa: BLE001 -- the future's, as in a thread
            f.set_exception(exc)
        return f


def no_threads(monkeypatch):
    """In front of the world that is made."""
    monkeypatch.setattr(RF, "ThreadPoolExecutor", AtOnce)
    monkeypatch.setitem(RF._COPIER, "pool", AtOnce())
