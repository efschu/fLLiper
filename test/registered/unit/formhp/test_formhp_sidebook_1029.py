"""formhp-sidebook-1029: FORMHP-CHUNK-FIT books the side streams beside a prefill pass.

formb173 (c4e6989e07, boot_weg2_dkrnfnvfp4bbar1sw310282342_c4e6989e07_1028_234239.D.log): TP0 torch.OutOfMemoryError
"Tried to allocate 90.00 MiB ... 89.06 MiB is free" in the eager 3776-row pass (chunk_delta_h). Its decision, line 27232:
"CHUNK-FIT rows=3776 need=1862 MiB avail=2275 MiB (free 1065 + cache 2377 - graph-private 1130) ... fill-booked 36 MiB" --
right before it "FORMHP-BG-PIN thread=formhp-kv-ahead" (a KV-AHEAD copy-down converting victims ON THE CARD on its own
stream) and the swap cascade (jobs 744/745 staged beside the 3008/4864-row passes) were not in avail. The two passes before
ran with "standing yield" (no copy-down) and lived.

1. the fit's avail books the KV-AHEAD copy-down and the swap staging's booked room (red before: only the fill);
2. ``HostKvElastic.ahead_transient_bytes``: estimate while a job runs on a card mover, the measured pool once the stream
   exists, 0 off CUDA / without a card mover / before any copy-down;
3. ``_ahead_run`` measures the batch transient of the card conversion;
4. FLLIPER_FORMHP_CHUNK_FIT_SIDE_BOOK=0: only the fill, as before.
"""

import sys
import threading
from types import SimpleNamespace

import pytest

from flliper.srt import formhp_chunk_fit as cf
from flliper.srt import formhp_kv_elastic as KE
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

MIB = 1 << 20


class _Torch:
    class cuda:
        free = 1065 * MIB
        alloc = 35797 * MIB
        reserved = alloc + 2377 * MIB
        peak = alloc

        @staticmethod
        def mem_get_info():
            return _Torch.cuda.free, 32111 * MIB

        @staticmethod
        def memory_reserved():
            return _Torch.cuda.reserved

        @staticmethod
        def memory_allocated():
            return _Torch.cuda.alloc

        @staticmethod
        def max_memory_reserved():
            return max(_Torch.cuda.peak, _Torch.cuda.reserved)

        @staticmethod
        def max_memory_allocated():
            return _Torch.cuda.peak

        @staticmethod
        def reset_peak_memory_stats():
            _Torch.cuda.peak = _Torch.cuda.alloc


AHEAD = 3 * 8 * 2_764_824  # one copy-down batch of 8 on the card


@pytest.fixture
def fit173(monkeypatch):
    """The formb173 decision: free 1065 + cache 2377 - graph-private 1130 - fill 36; a KV-AHEAD job runs, the cascade is on."""
    monkeypatch.setitem(sys.modules, "torch", _Torch)
    monkeypatch.setattr(cf, "graph_private_free_bytes", lambda: 1130 * MIB)
    monkeypatch.setattr(cf, "fill_transient_bytes", lambda: 36 * MIB)
    monkeypatch.setattr(cf, "fit_rows", lambda *a, **k: 3776)
    monkeypatch.setattr(cf, "_swap_installed", lambda: True)
    monkeypatch.setattr(cf, "_stage_book_mib", lambda: 256)
    ex = SimpleNamespace(ahead_transient_bytes=lambda: AHEAD)
    monkeypatch.setattr(KE, "installed", lambda: ex)
    monkeypatch.delenv("FLLIPER_FORMHP_CHUNK_FIT_SIDE_BOOK", raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_HANDBACK_KEEP_RESERVE", raising=False)
    monkeypatch.setitem(cf._USER_RESERVE, "bytes", 0)
    return cf.ChunkFit(16384, 64)


def test_the_side_streams_are_booked_in_avail(fit173):
    fit173.decide(1)
    assert fit173._avail == (1065 + 2377 - 1130 - 36 - 256) * MIB - AHEAD


def test_the_user_reserve_stays_free(fit173, monkeypatch):
    # formb174 (db0068606f): driver_free 311 MiB with the reserve at 896 -- the pass had planned through it
    cf.set_user_reserve_mib(896)
    fit173.decide(1)
    assert fit173._avail == (1065 + 2377 - 1130 - 36 - 256 - 896) * MIB - AHEAD


def test_switch_off_books_only_the_fill(fit173, monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_CHUNK_FIT_SIDE_BOOK", "0")
    cf.set_user_reserve_mib(896)
    monkeypatch.setattr(KE, "installed", lambda: None)
    monkeypatch.setattr(cf, "_swap_installed", lambda: False)
    fit173.decide(1)
    assert fit173._avail == (1065 + 2377 - 1130 - 36) * MIB  # the formb173 line: avail=2275 MiB (+1 rounding)


def test_no_cascade_no_executor_books_nothing(monkeypatch):
    monkeypatch.setattr(cf, "_swap_installed", lambda: False)
    monkeypatch.setattr(KE, "installed", lambda: None)
    monkeypatch.delenv("FLLIPER_FORMHP_CHUNK_FIT_SIDE_BOOK", raising=False)
    assert cf.side_transient_bytes() == (0, 0)


def _ex(**kw):
    ex = SimpleNamespace(ahead_pool_bytes=0, _ahead_stream=None, _ahead_job=None, store=SimpleNamespace())
    for k, v in kw.items():
        setattr(ex, k, v)
    return ex


def test_ahead_transient_bytes(monkeypatch):
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    mv = SimpleNamespace(batch=8)
    monkeypatch.setattr(KE, "fill_mover", lambda store: mv)
    f = KE.HostKvElastic.ahead_transient_bytes
    assert f(_ex()) == 0  # no copy-down ever ran
    assert KE.ahead_transient_estimate(8) == AHEAD
    assert f(_ex(_ahead_job={"items": []})) == AHEAD  # a job runs, not measured yet
    assert f(_ex(_ahead_job={"items": []}, ahead_pool_bytes=70 * MIB, _ahead_stream=object())) == 70 * MIB
    assert f(_ex(ahead_pool_bytes=70 * MIB, _ahead_stream=object())) == 70 * MIB  # the stream's pool keeps it
    monkeypatch.setattr(KE, "fill_mover", lambda store: None)
    assert f(_ex(_ahead_job={"items": []})) == 0  # host converters: nothing on the card
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert f(_ex(_ahead_job={"items": []}, ahead_pool_bytes=70 * MIB, _ahead_stream=object())) == 0


def test_ahead_run_measures_the_card_batch(monkeypatch):
    import contextlib

    row = 2_700_000

    class _Mover:
        batch = 4

        def slots_to_cpu_into(self, blk, slots, sink):
            for i, _s in enumerate(slots):
                sink(i, SimpleNamespace(sg=1.0, su=1.0, sd=1.0))

    monkeypatch.setattr(KE, "fill_mover", lambda store: _Mover())
    monkeypatch.setattr(KE, "_copy_row_bytes", lambda store, l, r, g: row)
    said = []      # the end of the copy-down is an event for the ask that waits for it (formhp-kvahead-1110)
    ex = SimpleNamespace(store=SimpleNamespace(host=SimpleNamespace(blocks={3: object()})), ahead_pool_bytes=0,
                         commits=lambda: 0, _ahead_cuda=lambda l: contextlib.nullcontext(), kv_ahead_deliver=lambda *a, **k: said.append((a, k)))
    job = {"items": [(3, e, 10 + e, 100 + e) for e in range(6)], "done": [], "written": [], "stop": threading.Event(),
           "finished": threading.Event(), "error": None, "t0": 0.0, "bytes": 0, "dropped": 0, "ms": 0.0}
    KE.HostKvElastic._ahead_run(ex, job)
    assert job["error"] is None and len(job["done"]) == 6
    assert ex.ahead_pool_bytes == 3 * 4 * row  # the larger batch (4 of 6) x the factor
    assert said == [(("copies",), {"key": None})]


def test_swap_installed_asks_sys_modules_and_never_imports_the_cascade(monkeypatch):
    """v3.3: the first ``decide()`` of a CPU test imported ``formhp_swap_cascade`` -> ``formhp_control`` under a stub ``torch`` and both kept the stub for the
    whole process (17 foreign kv_elastic tests failed in a 21-file run). An installed cascade has its module loaded, so the answer is unchanged in production."""
    name = "flliper.srt.layers.moe.formhp_swap_cascade"
    monkeypatch.delitem(sys.modules, name, raising=False)
    assert cf._swap_installed() is False and name not in sys.modules      # not loaded = not installed, and nothing was imported to find out
    fake = SimpleNamespace(_INSTALLED=None)
    monkeypatch.setitem(sys.modules, name, fake)
    assert cf._swap_installed() is False
    fake._INSTALLED = object()
    assert cf._swap_installed() is True
