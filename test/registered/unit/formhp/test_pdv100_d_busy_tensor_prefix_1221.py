"""21.12.: the combined candidate 065bf30c03 died on its first waiting request --
formhp_pdv100_adopt._d_busy summed `len(prefix_indices or [])`, and on the real scheduler prefix_indices is a torch
tensor: an empty tensor in a boolean context raises. The test feeds the real type (torch tensors, empty and not)."""
import types

import pytest

torch = pytest.importorskip("torch")

from flliper.srt import formhp_pdv100_adopt as adopt


def _sched(queue, budget):
    return types.SimpleNamespace(
        waiting_queue=queue,
        chunked_req=None,
        running_batch=None,
        last_batch=None,
        server_args=types.SimpleNamespace(chunked_prefill_size=budget),
    )


def _req(n_ids, n_pre):
    return types.SimpleNamespace(origin_input_ids=list(range(n_ids)),
                                 prefix_indices=torch.arange(n_pre, dtype=torch.int64))


def test_empty_tensor_prefix_does_not_raise(monkeypatch):
    monkeypatch.setattr(adopt, "_d_decoding", lambda s: False)
    me = _req(100, 0)
    s = _sched([_req(5000, 0), me], budget=8192)
    busy, why = adopt._d_busy(s, me)
    assert busy is False and why == ""


def test_tensor_prefix_counts_uncached_ahead(monkeypatch):
    monkeypatch.setattr(adopt, "_d_decoding", lambda s: False)
    me = _req(100, 0)
    # 9000 ids ahead, 500 of them cached -> 8500 uncached >= 8192 -> busy
    s = _sched([_req(9000, 500), me], budget=8192)
    busy, why = adopt._d_busy(s, me)
    assert busy is True and "8500" in why
