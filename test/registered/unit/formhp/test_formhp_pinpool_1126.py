"""formhp-pinpool-1126 (279): a pinned allocation under the capture gate falls back to pageable memory when the pinned host pool is exhausted.

Z1D66 (b7e98e2b82), the host at 2.9-5.6 GiB available: "dense release not done: AcceleratorError: CUDA error: out of memory",
"FORMHP-PIN-FALLBACK #1 at _compute_mrope_positions: pin_memory() of 3145728 bytes failed", then "episode=71 END reason=abort:
AcceleratorError: CUDA error: out of memory" inside a 64-block stage pass, "WIDE-REFUSED rows=131072", the server ended."""
from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt import formhp_capture_gate as CG  # noqa: E402
from flliper.srt import formhp_pin_fallback as PF  # noqa: E402

OOM = "CUDA error: out of memory\nSearch for `cudaErrorMemoryAllocation' in https://docs.nvidia.com/..."


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.delenv(PF.POOL_FALLBACK_ENV, raising=False)
    monkeypatch.setitem(PF.PIN_FALLBACK, "n", 0)
    monkeypatch.setitem(PF.PIN_FALLBACK, "by", {})
    monkeypatch.setitem(PF.PIN_FALLBACK, "bytes", 0)
    yield


def _ctor(fail_with):
    calls = []

    def ctor(*args, pin_memory=False, **kwargs):
        calls.append(bool(pin_memory))
        if pin_memory and fail_with is not None:
            raise fail_with
        return torch.empty(*args, **kwargs)

    return ctor, calls


def test_279_an_exhausted_pinned_pool_is_answered_with_the_same_tensor_pageable(monkeypatch):
    lines = []
    monkeypatch.setattr(PF.logger, "warning", lambda fmt, *a: lines.append(fmt % a))
    ctor, calls = _ctor(RuntimeError(OOM))
    t = CG.gated_pin(ctor, (4, 8), dtype=torch.int16, what="pf2b.auxpieces.park")
    assert tuple(t.shape) == (4, 8) and t.dtype == torch.int16 and calls == [True, False]
    assert PF.PIN_FALLBACK["n"] == 1 and PF.PIN_FALLBACK["by"] == {"pf2b.auxpieces.park": 1} and PF.PIN_FALLBACK["bytes"] == 64
    assert len(lines) == 1 and "FORMHP-PIN-FALLBACK #1 at pf2b.auxpieces.park" in lines[0] and "64 bytes" in lines[0]
    t = CG.gated_pin_if(True, ctor, 16, dtype=torch.uint8, what="x")
    assert int(t.numel()) == 16 and calls[-2:] == [True, False] and PF.PIN_FALLBACK["n"] == 2 and len(lines) == 1
    # a falsy flag is the plain call, as before
    t = CG.gated_pin_if(False, ctor, 16, dtype=torch.uint8, what="x")
    assert calls[-1] is False and PF.PIN_FALLBACK["n"] == 2
    # pinned_empty: the same
    real = torch.empty

    def empty(*args, pin_memory=False, **kwargs):
        if pin_memory:
            raise MemoryError("cudaHostAlloc")
        return real(*args, **kwargs)

    monkeypatch.setattr(torch, "empty", empty)
    t = CG.pinned_empty((3, 5), torch.float32, what="kv.stage")
    assert tuple(t.shape) == (3, 5) and PF.PIN_FALLBACK["by"]["kv.stage"] == 1


def test_279_every_other_error_and_the_switch_off_raise_as_before(monkeypatch):
    ctor, calls = _ctor(RuntimeError("CUDA error: invalid argument"))
    with pytest.raises(RuntimeError, match="invalid argument"):
        CG.gated_pin(ctor, 4, what="x")
    assert calls == [True] and PF.PIN_FALLBACK["n"] == 0
    ctor, calls = _ctor(ValueError("negative dimension"))
    with pytest.raises(ValueError):
        CG.gated_pin(ctor, 4, what="x")
    monkeypatch.setenv(PF.POOL_FALLBACK_ENV, "0")
    ctor, calls = _ctor(RuntimeError(OOM))
    with pytest.raises(RuntimeError, match="out of memory"):
        CG.gated_pin(ctor, 4, what="x")
    assert calls == [True] and PF.PIN_FALLBACK["n"] == 0
    # a pool that gives: one call, nothing counted
    monkeypatch.delenv(PF.POOL_FALLBACK_ENV)
    ctor, calls = _ctor(None)
    CG.gated_pin(ctor, 4, what="x")
    assert calls == [True] and PF.PIN_FALLBACK["n"] == 0


def test_279_the_dense_release_backs_up_through_pageable_memory(monkeypatch):
    import inspect

    from flliper.srt import formhp_pf2b_densefree as DF

    src = inspect.getsource(DF)
    assert "pin_memory=True" not in src and src.count("gated_pin(torch.empty") == 2      # (the gate asks alloc_pinned_or_pageable: test_formhp_capgate_pinsites_1103)


def test_279_the_abort_names_where_it_was_raised():
    from flliper.srt import formhp_pf2b_exec as EX

    def park():
        raise RuntimeError(OOM)

    def piece():
        park()

    try:
        piece()
    except RuntimeError as exc:
        site = EX.abort_site(exc)
    assert site.endswith("park") and " > " in site and "test_formhp_pinpool_1126.py:" in site and "piece" in site
    assert EX.abort_site(RuntimeError("never raised")) == "-"
    import inspect

    src = inspect.getsource(EX)
    i = src.index("_abort_site_line(run, pb.pass_no, exc)")
    assert src.index("except Exception as exc:  # noqa: BLE001 -- after GO: a NAMED abort") < i < src.index("{type(exc).__name__}: {str(exc)[:160]} -- the peers ran this pass as a stage pass", i)


def test_279_the_parking_buffer_says_what_it_is():
    from flliper.srt import formhp_pf2b_auxpieces as AP

    ctor, _calls = _ctor(RuntimeError(OOM))
    t = CG.gated_pin_if(True, ctor, 4, what="pf2b.auxpieces.park")
    assert PF.was_fallback(t) and AP._is_pinned(t) is False, "the gate answered pageable: the buffer is not called pinned"
    assert AP._is_pinned(torch.empty(4)) is True and AP._is_pinned(object()) is True and not PF.was_fallback(torch.empty(4))
    import inspect

    assert "bool(pin) and _is_pinned(b)" in inspect.getsource(AP)
