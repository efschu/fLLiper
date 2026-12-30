"""nemochonk-1220 (k37): the GDP prefill's small index tables are built ONCE for a length and read by every layer of the pass, by
kernels on the card or from the host length (pinned, non-blocking) -- never ``torch.tensor(..., device=)`` (a pageable host->device
copy synchronises the stream) or ``.tolist()`` per layer.
Profile 20.12. (pf14k, 3 chunks): 1 112 cudaStreamSynchronize on the forward thread, 516 ms;
the conv's query_start_loc 352 ms, fla's offsets 137 ms, cu / chunk indices / has_initial_state the rest of ~495 ms.

Pinned: the tables equal the ones the code built before (the conv's three tensors, fla's cu_seqlens, its chunk indices and offsets
against the stock computation with ``.tolist()``); every layer of a pass gets the SAME objects (fla's tensor cache keys its tables by
the cu_seqlens object); after the first layer nothing touches the host (``torch.tensor`` / ``.tolist()`` / ``.item()`` raise).
Mutant: a table built per layer (the code before) -- other objects for every layer, and the host is touched every time. CPU."""
import os
from unittest import mock

import pytest
import torch

from flliper.srt.models import mistral_large_5 as M
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

CPU = torch.device("cpu")


@pytest.fixture(autouse=True)
def _fresh():
    M._PASS_TABLES.clear()
    yield
    M._PASS_TABLES.clear()


def _stock_tables(n):
    """fla's tables the way the code computed them before: a fresh, unregistered cu_seqlens through the stock path (``.tolist()``)."""
    from flliper.srt.layers.attention.fla.index import _prepare_chunk_indices, _prepare_chunk_offsets

    cu = torch.tensor([0, n], dtype=torch.long)
    return cu, _prepare_chunk_indices.__wrapped__(cu, 64), _prepare_chunk_offsets.__wrapped__(cu, 64)


@pytest.mark.parametrize("n", [1, 63, 64, 65, 769, 12288, 12290])
def test_fla_tables_are_the_stock_tables(n):
    from flliper.srt.layers.attention.fla.index import prepare_chunk_offsets

    cu, ci, idx = M.fla_tables(n, CPU)
    s_cu, s_ci, s_off = _stock_tables(n)
    assert cu.dtype == torch.long and torch.equal(cu, s_cu)
    assert ci.dtype == s_ci.dtype and torch.equal(ci, s_ci)
    assert torch.equal(prepare_chunk_offsets(cu, 64), s_off)
    assert idx.dtype == torch.int32 and torch.equal(idx, torch.zeros(1, dtype=torch.int32))


@pytest.mark.parametrize("t_n,tail", [(1, False), (4096, False), (4096, True), (13, True)])
def test_conv_tables_are_the_tensors_built_before(t_n, tail):
    qsl, line, init = M.conv_tables(t_n, tail, CPU)
    assert qsl.dtype == torch.int32 and torch.equal(qsl, torch.tensor([0, t_n], dtype=torch.int32))
    assert line.dtype == torch.int32 and torch.equal(line, torch.zeros(1, dtype=torch.int32))
    assert init.dtype == torch.bool and torch.equal(init, torch.tensor([tail], dtype=torch.bool))


def _no_host(*a, **k):
    raise AssertionError("a host round trip inside the pass")


def test_every_layer_of_a_pass_reads_the_same_tables_without_the_host():
    from flliper.srt.layers.attention.fla import index as fi

    first = M.fla_tables(12288, CPU)
    conv = M.conv_tables(4096, True, CPU)
    off = fi.prepare_chunk_offsets(first[0], 64)
    builds = []
    real = fi.prepare_chunk_indices
    with mock.patch.object(torch, "tensor", _no_host), mock.patch.object(torch.Tensor, "tolist", _no_host), \
            mock.patch.object(torch.Tensor, "item", _no_host), \
            mock.patch.object(fi, "prepare_chunk_indices", lambda *a, **k: builds.append(a) or real(*a, **k)):
        for _layer in range(32):
            got = M.fla_tables(12288, CPU)
            assert all(a is b for a, b in zip(got, first))
            assert all(a is b for a, b in zip(M.conv_tables(4096, True, CPU), conv))
            assert fi.prepare_chunk_offsets(got[0], 64) is off              # fla's own call inside chunk_gated_delta_rule_fwd_h: a cache hit
            assert fi.prepare_chunk_indices(got[0], 64) is first[1]         # chunk_fwd_o / recompute_w_u: a cache hit
    assert len(builds) == 32                                                 # only the direct calls above, every one a cache hit


def test_mutant_tables_built_per_layer_are_new_objects_and_touch_the_host():
    """The code before: every layer built its tables -- ``torch.tensor(..., device=)`` per layer (a stream synchronisation on the card)."""
    first = M.fla_tables(12288, CPU)
    M._PASS_TABLES.clear()                                                   # the mutant: nothing kept between layers
    calls = []
    real = torch.tensor
    with mock.patch.object(torch, "tensor", lambda *a, **k: calls.append(1) or real(*a, **k)):
        again = M.fla_tables(12288, CPU)
    assert again[0] is not first[0] and again[1] is not first[1]
    assert calls                                                             # the host table went over again


def test_a_capture_keeps_nothing(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    got = M._pass_table(("x", "cuda:0", 1), lambda: object())
    assert ("x", "cuda:0", 1) not in M._PASS_TABLES and got is not None
    assert M._pass_table(("x", "cpu", 1), lambda: 5) == 5 and ("x", "cpu", 1) in M._PASS_TABLES


def test_the_kept_tables_are_bounded():
    for t in range(M._PASS_TABLES_CAP + 10):
        M.conv_tables(t + 1, False, CPU)
    assert len(M._PASS_TABLES) <= M._PASS_TABLES_CAP


def test_the_gdp_prefill_takes_the_pass_tables():
    import inspect

    fla = inspect.getsource(M._delta_rule_fla_chunk)
    assert "fla_tables(n, dev)" in fla and "torch.tensor(" not in fla and "prepare_chunk_indices(" not in fla
    conv = inspect.getsource(M.GDPMixer._conv_kernel)
    assert "conv_tables(" in conv and "torch.tensor(" not in conv
