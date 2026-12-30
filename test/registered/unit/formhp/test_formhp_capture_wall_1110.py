# SPDX-License-Identifier: Apache-2.0
"""formhp-capwall-1110 (V1): the capture wall. CPU only, one file, plain pytest (never -n).

Pinned: a cached device buffer's first creation INSIDE a capture throws with the buffer's name, the key and the call site (never an unfilled tensor); outside a capture the
cache builds once and hits afterwards; the prebuild list runs outside a capture only, names every item, propagates a failing builder; a capture's except raises the
no-eager-fallback error with the original cause chained; the PLE tables' bases_on (safetensors and GGUF) are cached device buffers behind the wall and the adoption puts
them on the prebuild list. MUTANT 'wall gone' (the capture check removed) must be red.
"""

from __future__ import annotations

import os
import re

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest
import torch

from flliper.srt import formhp_capture_wall as W
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

SRT = os.path.dirname(W.__file__)


@pytest.fixture(autouse=True)
def _clean():
    W._PREBUILD.clear()
    W._BUILT.clear()
    yield
    W._PREBUILD.clear()


def test_a_miss_inside_a_capture_throws_with_the_name_the_key_and_the_site():
    cache = {}
    with W.capture("decode graph rows 8"):
        assert W.capturing() and W.active_captures() == ("decode graph rows 8",)
        with pytest.raises(W.CaptureWallError) as ei:
            W.device_cache(cache, "cuda:0", "PLE bases[cuda:0]", lambda: pytest.fail("built inside a capture"))
    msg = str(ei.value)
    assert "PLE bases[cuda:0]" in msg and "'cuda:0'" in msg and "decode graph rows 8" in msg and "test_formhp_capture_wall_1110.py" in msg
    assert cache == {} and not W.capturing() and W.active_captures() == ()


def test_outside_a_capture_it_builds_once_and_hits_afterwards_also_inside_a_capture():
    cache, calls = {}, []
    v = W.device_cache(cache, "k", "buf", lambda: calls.append(1) or object())
    assert W.device_cache(cache, "k", "buf", lambda: calls.append(2)) is v and calls == [1]
    with W.capture("c"):
        assert W.device_cache(cache, "k", "buf", lambda: calls.append(3)) is v      # a HIT inside a capture is fine: the buffer exists
    assert calls == [1]


def test_captures_nest_and_are_per_thread():
    import threading

    seen = []
    with W.capture("outer"):
        with W.capture("inner"):
            assert W.active_captures() == ("outer", "inner")
        assert W.capturing()
        t = threading.Thread(target=lambda: seen.append(W.capturing()))     # another thread is not in this thread's capture
        t.start()
        t.join()
    assert seen == [False] and not W.capturing()


def test_a_capture_that_raises_still_clears_the_flag():
    with pytest.raises(ValueError):
        with W.capture("x"):
            raise ValueError("boom")
    assert not W.capturing() and W.active_captures() == ()


def test_prebuild_runs_every_item_outside_a_capture_and_names_them():
    cache, lines = {}, []
    W.register_prebuild("PLE bases", lambda dev: (W.device_cache(cache, str(dev), "PLE bases", lambda: torch.zeros(4)), 4096)[1])
    W.register_prebuild("solo hs", lambda dev: 0)
    assert W.prebuild_list() == ("PLE bases", "solo hs")
    out = W.run_prebuild("cpu", emit=lines.append)
    assert [o[0] for o in out] == ["PLE bases", "solo hs"] and out[0][2] == 4096 and "cpu" in cache
    assert len(lines) == 1 and "PREBUILD 2 item(s) before the capture" in lines[0] and "PLE bases" in lines[0] and "solo hs" in lines[0]
    with W.capture("c"):
        assert W.device_cache(cache, "cpu", "PLE bases", lambda: pytest.fail("rebuilt")) is cache["cpu"]   # after the prebuild the capture finds it


def test_prebuild_inside_a_capture_throws_and_a_failing_builder_is_named_and_propagates():
    W.register_prebuild("a", lambda dev: 0)
    with W.capture("c"):
        with pytest.raises(W.CaptureWallError):
            W.run_prebuild("cpu")
    W.register_prebuild("bad", lambda dev: (_ for _ in ()).throw(MemoryError("no room")))
    lines = []
    with pytest.raises(MemoryError):
        W.run_prebuild("cpu", emit=lines.append)
    assert any("PREBUILD FAIL 'bad'" in l and "MemoryError" in l for l in lines)


def test_no_eager_fallback_keeps_the_cause_and_names_the_site():
    lines = []

    def failing_capture():
        raise RuntimeError("cudaErrorStreamCaptureInvalidated")

    try:
        failing_capture()
    except RuntimeError as exc:
        err = W.no_eager_fallback("decode graph rows 8", exc, emit=lines.append)
        with pytest.raises(W.CaptureWallError) as ei:
            raise err from exc
    assert ei.value.__cause__ is not None and "cudaErrorStreamCaptureInvalidated" in str(ei.value)
    assert len(lines) == 1 and lines[0].startswith("FORMHP-CAPTURE-WALL FAIL 'decode graph rows 8'") and "failing_capture" in lines[0] and "no eager fallback" in lines[0]


def test_mutant_wall_gone_is_red(monkeypatch):
    """MUTANT 'Wand weg': the capture check removed -> the miss builds inside the capture. The first test must catch it."""
    monkeypatch.setattr(W, "capturing", lambda: False)
    cache = {}
    with W.capture("c"):
        built = W.device_cache(cache, "k", "buf", lambda: "built inside a capture")
    assert built == "built inside a capture"      # the mutant lets it through ...
    monkeypatch.undo()
    with W.capture("c"):
        with pytest.raises(W.CaptureWallError):   # ... the real wall does not
            W.device_cache({}, "k", "buf", lambda: "x")


def test_the_ple_tables_bases_are_cached_device_buffers_behind_the_wall():
    from flliper.srt.models import qwen4_exp_ple_gguf as G
    from flliper.srt.models import qwen4_exp_ple_table as T

    for mod, cls_name in ((T, "CheckpointMappedPleTable"), (G, "GgufMappedPleTable")):
        src = open(mod.__file__).read()
        body = src[src.index("    def bases_on(self, device)"):]
        body = body[:body.index("    def row_ptr")]
        assert "device_cache(self._device_bases" in body and "is_current_stream_capturing" not in body, mod.__name__
        assert re.search(r"PLE bases\[\{key\}\]", body)
    tbl = object.__new__(T.CheckpointMappedPleTable)
    tbl._device_bases, tbl.bases = {}, [1, 2, 3]
    t = tbl.bases_on(torch.device("cpu"))
    assert t.tolist() == [1, 2, 3] and tbl.bases_on(torch.device("cpu")) is t
    other = object.__new__(T.CheckpointMappedPleTable)
    other._device_bases, other.bases = {}, [7]
    with W.capture("decode graph"):
        with pytest.raises(W.CaptureWallError, match=r"PLE bases\[cpu\]"):
            other.bases_on(torch.device("cpu"))
        assert other._device_bases == {}


def test_adoption_registers_the_ple_bases_on_the_prebuild_list():
    src = open(os.path.join(SRT, "models", "qwen4_exp.py")).read()
    body = src[src.index("    def _adopt_row_table(self, table)"):]
    body = body[:body.index("self._ckpt_prefetcher = ")]
    assert 'register_prebuild("PLE bases"' in body and body.index("register_prebuild") < body.index("table.bases_on(torch.device")


def test_the_module_imports_nothing_heavy_at_import_time():
    src = open(W.__file__).read()
    assert not re.search(r"^import torch|^from flliper", src, re.M)         # torch is imported lazily inside capturing()
