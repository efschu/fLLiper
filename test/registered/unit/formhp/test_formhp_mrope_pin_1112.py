"""formhp-bs32-hf7d5-1112 (hf6b 185511): a failed ``pin_memory()`` of the mRoPE staging no longer kills the rank (CPU only, plain pytest, never -n).

The pinned staging is an optimisation; with the pinned host pool exhausted the same values go through the pageable tensor, named once and every 64th time, counted."""
from __future__ import annotations

import logging

import pytest
import torch

from flliper.srt.model_executor import forward_batch_info as FB
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


@pytest.fixture(autouse=True)
def _clean():
    FB.MROPE_PIN_FALLBACK.update(n=0, last="")
    yield
    FB.MROPE_PIN_FALLBACK.update(n=0, last="")


def _boom(self, *a, **k):
    raise RuntimeError("CUDA out of memory. Tried to allocate 2.00 MiB (pin_memory)")


def test_1_a_pin_failure_returns_the_same_values_pageable_and_counts(monkeypatch, caplog):
    t = torch.arange(12, dtype=torch.int64).reshape(3, 4)
    monkeypatch.setattr(torch.Tensor, "pin_memory", _boom)
    with caplog.at_level(logging.WARNING):
        out = FB.pin_or_pageable(t, "_compute_mrope_positions")
    assert out is t and torch.equal(out, torch.arange(12).reshape(3, 4)) and not out.is_pinned()
    assert FB.MROPE_PIN_FALLBACK["n"] == 1 and "out of memory" in FB.MROPE_PIN_FALLBACK["last"]
    assert any("FORMHP-PIN-FALLBACK #1 at _compute_mrope_positions" in r.getMessage() and "the rank lives" in r.getMessage() for r in caplog.records)


def test_2_the_line_is_written_the_first_and_every_64th_time(monkeypatch, caplog):
    t = torch.zeros(3, 2, dtype=torch.int64)
    monkeypatch.setattr(torch.Tensor, "pin_memory", _boom)
    with caplog.at_level(logging.WARNING):
        for _ in range(130):
            FB.pin_or_pageable(t, "x")
    nums = [r.getMessage().split("#")[1].split(" ")[0] for r in caplog.records if "FORMHP-PIN-FALLBACK" in r.getMessage()]
    assert nums == ["1", "64", "128"] and FB.MROPE_PIN_FALLBACK["n"] == 130


def test_3_a_working_pin_is_untouched(monkeypatch):
    t = torch.ones(2, 2, dtype=torch.int64)
    calls = []
    monkeypatch.setattr(torch.Tensor, "pin_memory", lambda self, *a, **k: calls.append(1) or self)
    assert FB.pin_or_pageable(t, "x") is t and calls == [1] and FB.MROPE_PIN_FALLBACK["n"] == 0


def test_4_a_foreign_error_is_not_swallowed(monkeypatch):
    monkeypatch.setattr(torch.Tensor, "pin_memory", lambda self, *a, **k: (_ for _ in ()).throw(ValueError("not an allocation error")))
    with pytest.raises(ValueError):
        FB.pin_or_pageable(torch.zeros(1), "x")


@pytest.mark.parametrize("text", ["CUDA error: out of memory", "cudaErrorMemoryAllocation: cudaHostAlloc failed", "cudaHostRegister error 2", "CUDA out of memory. Tried to allocate 2.00 MiB"])
def test_4b_only_the_pinned_pools_allocation_failure_falls_back(monkeypatch, text):
    """Review A2: the text names the allocation failure (out of memory / cudaErrorMemoryAllocation / error 2)."""
    monkeypatch.setattr(torch.Tensor, "pin_memory", lambda self, *a, **k: (_ for _ in ()).throw(RuntimeError(text)))
    t = torch.zeros(2)
    assert FB.pin_or_pageable(t, "x") is t and FB.MROPE_PIN_FALLBACK["n"] == 1


@pytest.mark.parametrize("text", ["CUDA error: an illegal memory access was encountered", "CUDA error: device-side assert triggered", "invalid argument"])
def test_4c_any_other_runtime_error_is_raised(monkeypatch, text):
    monkeypatch.setattr(torch.Tensor, "pin_memory", lambda self, *a, **k: (_ for _ in ()).throw(RuntimeError(text)))
    with pytest.raises(RuntimeError, match=text.split(":")[0].split(" ")[0]):
        FB.pin_or_pageable(torch.zeros(2), "x")
    assert FB.MROPE_PIN_FALLBACK["n"] == 0


def test_4d_a_memory_error_falls_back(monkeypatch):
    monkeypatch.setattr(torch.Tensor, "pin_memory", lambda self, *a, **k: (_ for _ in ()).throw(MemoryError()))
    t = torch.zeros(2)
    assert FB.pin_or_pageable(t, "x") is t


def test_5_the_pin_sites_go_through_the_one_helper():
    import inspect
    import pathlib

    from flliper.srt import formhp_pin_fallback as PF

    assert FB.pin_or_pageable is PF.pin_or_pageable and FB.MROPE_PIN_FALLBACK is PF.PIN_FALLBACK
    src = inspect.getsource(FB)
    body = src.split("class ForwardBatch(")[1]
    assert ".pin_memory()" not in body, "no bare pin_memory() left in the batch class / the delta helper"
    assert "to_card(_mp.to(dtype=torch.int64)" in src and 'to_card(host, device, "mrope_deltas")' in src and 'to_card(d, device, "mrope_deltas_row")' in src
    ac = (pathlib.Path(FB.__file__).parent.parent / "speculative" / "adaptive_chain.py").read_text()
    assert "pin_or_pageable(host," in ac and "host.pin_memory()" not in ac


def test_6_mutant_no_fallback_is_caught(monkeypatch):
    """MUTANT: the bare ``pin_memory()`` -- the rank-killing form. Test 1's body is red against it."""
    monkeypatch.setattr(torch.Tensor, "pin_memory", _boom)
    with pytest.raises(RuntimeError):
        torch.zeros(2).pin_memory()
