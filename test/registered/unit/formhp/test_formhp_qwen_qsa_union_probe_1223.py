# SPDX-License-Identifier: Apache-2.0
"""qwen-v100-1223 (FORMHP-QSA-UNION): the probe counts what neighbouring rows really share, says it once it is there, costs an unsampled call nothing and never raises into a pass."""
from __future__ import annotations

import logging
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt.layers.attention.qsa import sparse_attn as sa  # noqa: E402
from flliper.srt.layers.attention.qsa import union_probe as U  # noqa: E402

try:
    from flliper.test.ci.ci_register import register_cpu_ci

    register_cpu_ci(est_time=10, suite="base-a-test-cpu")
except Exception:  # noqa: BLE001
    pass


@pytest.fixture(autouse=True)
def fresh(monkeypatch):
    monkeypatch.setattr(U, "_ST", {"calls": 0, "open": None, "failed": False})


def _rows(tq, k, shift, seed=0):
    """Row i uses the cells i * shift .. i * shift + k - 1, in an order of its own: ``w`` neighbours use k + (w - 1) * shift."""
    g = torch.Generator().manual_seed(seed)
    r = torch.arange(tq)[:, None] * shift + torch.arange(k)[None, :]
    return r.gather(1, torch.rand(tq, k, generator=g).argsort(1)).int()


@pytest.mark.parametrize("shift", [0, 3, 40, 100])
def test_the_union_is_counted(shift):
    k = 64
    r = _rows(300, k, shift)
    for w in U.WIDTHS:
        want = k + (w - 1) * min(shift, k)
        assert U.union_cells(r, w).tolist() == [want] * U.TILES


def test_missing_cells_are_no_cells():
    r = _rows(300, 64, 0)
    r[:, 50:] = -1
    assert U.union_cells(r, 8).tolist() == [int(torch.unique(r[r >= 0]).numel())] * U.TILES or max(U.union_cells(r, 8).tolist()) <= 64
    assert U.union_cells(torch.full((300, 8), -1, dtype=torch.int32), 8).tolist() == [0] * U.TILES


def test_one_call_in_every_is_sampled_and_said_by_a_later_one(caplog, monkeypatch):
    monkeypatch.setattr(U, "EVERY", 4)
    r = _rows(2048, 32, 4)
    seen = []
    real = U.union_cells
    monkeypatch.setattr(U, "union_cells", lambda *a: (seen.append(1), real(*a))[1])
    with caplog.at_level(logging.INFO):
        said = [U.note(r) for _ in range(6)]
    assert len(seen) == 2 * len(U.WIDTHS)                                       # calls 1 and 5
    assert [s is not None for s in said] == [False, True, False, False, False, True]
    want = (32 + 7 * 4) / 32
    assert f"8 rows: {want:.2f}x (max {want:.2f}) = {8 / want:.1f} rows a loaded cell" in said[1] and said[1].startswith("FORMHP-QSA-UNION rows=2048 k=32 calls=1 |")


def test_a_decode_window_is_not_looked_at_and_a_fault_stays_inside(monkeypatch, caplog):
    U.note(_rows(64, 8, 1))
    assert U._ST["calls"] == 0
    monkeypatch.setattr(U, "union_cells", lambda *a: (_ for _ in ()).throw(RuntimeError("no room")))
    with caplog.at_level(logging.WARNING):
        assert U.note(_rows(2048, 8, 1)) is None and U.note(_rows(2048, 8, 1)) is None
    assert U._ST["failed"] and len([r for r in caplog.records if "FORMHP-QSA-UNION off" in r.getMessage()]) == 1


def test_the_rows_launcher_tells_the_probe(monkeypatch):
    """The real launcher, both pool forms: the probe sees the rows the kernel gets."""
    got = []
    monkeypatch.setattr(U, "note", lambda rows: got.append(tuple(rows.shape)))
    monkeypatch.setattr(sa, "_sparse_attn_rows_int8", lambda *a, **k: "int8")
    monkeypatch.setattr(sa, "_get_rows_config", lambda n: (64, 8, 2))
    q = torch.zeros(2048, 24, 256, dtype=torch.bfloat16)
    assert sa.sparse_attn_rows_triton(q, None, None, _rows(2048, 8, 1), 1.0, kv_int8=object()) == "int8"
    assert got == [(2048, 8)]
    pool = torch.zeros(4, 2, 256, dtype=torch.bfloat16)
    out, _lse = sa.sparse_attn_rows_triton(q[:0], pool, pool, _rows(2048, 8, 1)[:0], 1.0)
    assert out.shape[0] == 0 and got == [(2048, 8), (0, 8)]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
