# SPDX-License-Identifier: Apache-2.0
"""formhp-landraw-1123 (94): land_records issues its H2D copies as raw cudaMemcpyAsync calls (one per field and expert, as before -- but without a
tensor slice, a view and a dispatcher trip each). Z1C16: 13.3 s of an 85 s window of the 5090's scheduler thread stood on that one line.
CPU only: a stand-in for the runtime copies with memmove, the bytes must equal the torch path's."""
from __future__ import annotations

import ctypes
from types import SimpleNamespace

import torch

from flliper.srt.layers.moe import formhp_swap_cascade as SC


class _Ops:
    cpu_ok = True          # the test's stand-in may write CPU rows (the real runtime only ever sees device rows)
    held_gil = True

    def __init__(self):
        self.calls = []

    def memcpy_async_held(self, dst, src, n, stream):
        self.calls.append((int(dst), int(src), int(n), int(stream)))
        ctypes.memmove(dst, src, n)

    memcpy_async = memcpy_async_held


def _case(seed=0, n_slots=9, n_recs=5):
    g = torch.Generator().manual_seed(seed)
    fields = [(0, 48), (48, 16), (64, 8)]                                  # (offset in the record, bytes): three fields of one record of 80 bytes
    recs = [torch.randint(0, 255, (80,), dtype=torch.uint8, generator=g) for _ in range(n_recs)]
    addrs = [7, 0, 3, 8, 1][:n_recs]
    rows = [torch.zeros(n_slots, nb, dtype=torch.uint8) for _off, nb in fields]
    plan = [(rows[i], off, nb) for i, (off, nb) in enumerate(fields)]
    return recs, addrs, rows, plan


def test_the_raw_copies_write_the_bytes_the_torch_copies_write(monkeypatch):
    block, codec = SimpleNamespace(), SimpleNamespace(exact_off=0)
    recs, addrs, rows_t, plan_t = _case()
    monkeypatch.setitem(SC._LAND_RAW, "ops", None)                         # the torch copies of before
    assert SC.land_records(block, plan_t, recs, addrs, codec) == 5 * 72
    recs2, addrs2, rows_r, plan_r = _case()
    ops = _Ops()
    monkeypatch.setitem(SC._LAND_RAW, "ops", ops)
    assert SC.land_records(block, plan_r, recs2, addrs2, codec) == 5 * 72
    assert len(ops.calls) == 5 * 3 and all(c[3] == 0 for c in ops.calls)   # one call per field and expert, in the order of before
    assert [c[2] for c in ops.calls[:3]] == [48, 16, 8]
    for a, b in zip(rows_t, rows_r):
        assert torch.equal(a, b)
    assert int(rows_r[0][7].sum()) == int(recs2[0][:48].sum()) and int(rows_r[0][2].sum()) == 0   # slot 7 carries record 0, an unnamed slot stays


def test_what_is_not_a_plain_byte_record_takes_the_torch_copies(monkeypatch):
    block, codec = SimpleNamespace(), SimpleNamespace(exact_off=0)
    ops = _Ops()
    monkeypatch.setitem(SC._LAND_RAW, "ops", ops)
    recs, addrs, rows, plan = _case()
    recs[2] = recs[2].to(torch.int16).view(torch.uint8)[::2]                # not contiguous: the path of before decides
    SC.land_records(block, plan, recs, addrs, codec)
    assert ops.calls == []
    assert torch.equal(rows[0][addrs[2]], recs[2][:48])
    recs, addrs, rows, plan = _case()
    ops.cpu_ok = False                                                      # the real runtime never writes host rows
    SC.land_records(block, plan, recs, addrs, codec)
    assert ops.calls == [] and torch.equal(rows[1][addrs[0]], recs[0][48:64])


def test_the_switch_and_a_process_without_the_runtime(monkeypatch):
    monkeypatch.setenv(SC.LAND_RAW_ENV, "0")
    monkeypatch.delitem(SC._LAND_RAW, "ops", raising=False)
    assert SC._land_raw_ops() is None                                       # switched off: the torch copies
    monkeypatch.delitem(SC._LAND_RAW, "ops", raising=False)
    monkeypatch.delenv(SC.LAND_RAW_ENV, raising=False)
    from flliper.srt.pdflip import weight_exchange_transport as WX

    def boom(path=""):
        raise OSError("no libcudart here")

    monkeypatch.setattr(WX, "CudartDeviceOps", boom)
    assert SC._land_raw_ops() is None and SC._LAND_RAW["ops"] is None       # asked once, remembered


def test_100_the_runtimes_entry_is_called_directly_and_its_return_code_is_checked(monkeypatch):
    block, codec = SimpleNamespace(), SimpleNamespace(exact_off=0)
    calls, checked = [], []

    def raw(dst, src, n, kind, stream):
        calls.append((int(n), int(kind), int(stream)))
        ctypes.memmove(dst, src, n)
        return 0

    ops = _Ops()
    ops.lib_held = SimpleNamespace(cudaMemcpyAsync=raw)
    ops._check = lambda rc, what: checked.append((rc, what))
    monkeypatch.setitem(SC._LAND_RAW, "ops", ops)
    recs, addrs, rows, plan = _case()
    recs_t, addrs_t, rows_t, plan_t = _case()
    assert SC.land_records(block, plan, recs, addrs, codec) == 5 * 72
    assert ops.calls == [] and len(calls) == 15 and calls[0] == (48, 4, 0) and checked == []     # the wrapper is not on the path; cudaMemcpyDefault
    monkeypatch.setitem(SC._LAND_RAW, "ops", None)
    SC.land_records(block, plan_t, recs_t, addrs_t, codec)
    for a, b in zip(rows, rows_t):
        assert torch.equal(a, b)
    # a refused copy is named through the transport's check (which raises on the rig)
    ops.lib_held = SimpleNamespace(cudaMemcpyAsync=lambda *a: 2)
    monkeypatch.setitem(SC._LAND_RAW, "ops", ops)
    recs, addrs, rows, plan = _case()
    SC.land_records(block, plan, recs, addrs, codec)
    assert checked and checked[0] == (2, "cudaMemcpyAsync")


def test_109_records_at_one_stride_go_as_one_2d_copy_per_field(monkeypatch):
    block, codec = SimpleNamespace(), SimpleNamespace(exact_off=0)
    monkeypatch.setenv(SC.LAND_RUNS_ENV, "1")                             # (109c) the runs are an experiment: default off
    one, two = [], []

    def raw(dst, src, n, kind, stream):
        one.append(int(n))
        ctypes.memmove(dst, src, n)
        return 0

    def raw2d(dst, dpitch, src, spitch, width, height, kind, stream):
        two.append((int(dpitch), int(spitch), int(width), int(height)))
        for h in range(int(height)):
            ctypes.memmove(dst + h * dpitch, src + h * spitch, width)
        return 0

    ops = _Ops()
    ops.lib_held = SimpleNamespace(cudaMemcpyAsync=raw, cudaMemcpy2DAsync=raw2d)
    ops._check = lambda rc, what: (_ for _ in ()).throw(AssertionError(what))
    monkeypatch.setitem(SC._LAND_RAW, "ops", ops)
    g = torch.Generator().manual_seed(1)
    ring = torch.randint(0, 255, (6 * 96,), dtype=torch.uint8, generator=g)             # six records of 80 bytes at a stride of 96
    recs = [ring[i * 96: i * 96 + 80] for i in (0, 1, 2, 4, 5)]                         # slots 0-2 and 4-5 lie consecutively, 3 is missing
    addrs = [2, 3, 4, 5, 6]
    fields = [(0, 48), (48, 16), (64, 8)]
    rows = [torch.zeros(9, nb, dtype=torch.uint8) for _off, nb in fields]
    plan = [(rows[i], off, nb) for i, (off, nb) in enumerate(fields)]
    before = dict(SC.LAND_STATS)
    assert SC.land_records(block, plan, recs, addrs, codec) == 5 * 72
    assert SC._land_runs(recs, addrs, 72) == [(0, 3, 96), (3, 2, 96)]
    assert one == [] and two == [(48, 96, 48, 3), (16, 96, 16, 3), (8, 96, 8, 3), (48, 96, 48, 2), (16, 96, 16, 2), (8, 96, 8, 2)]      # 6 calls for 15 copies
    assert SC.LAND_STATS["records"] - before["records"] == 5 and SC.LAND_STATS["runs"] - before["runs"] == 2 and SC.LAND_STATS["calls"] - before["calls"] == 6
    for r, a in zip(recs, addrs):
        for (off, nb), row in zip(fields, rows):
            assert torch.equal(row[a], r[off: off + nb])
    assert int(rows[0][0].sum()) == 0 and int(rows[0][8].sum()) == 0
    # slots that do not rise by one, records closer than their bytes, a single record, the switch: no run
    assert SC._land_runs(recs, [2, 4, 6, 8, 10], 72) is None
    # (109b) only NEIGHBOURS form a run: records two strides apart (192 >= 2 x 72) are two host ranges for the runtime, not one 2D source
    assert SC._land_runs(recs, [2, 4, 6, 7, 9], 72) is None
    far = [ring[0:80], ring[96:176], torch.zeros(80, dtype=torch.uint8), torch.zeros(80, dtype=torch.uint8)]   # the ring + two records elsewhere
    assert SC._land_runs(far, [0, 1, 2, 3], 72) == [(0, 2, 96), (2, 1, 0), (3, 1, 0)]
    assert SC._land_runs([ring[0:80], ring[40:120]], [0, 1], 72) is None
    assert SC._land_runs(recs[:1], [0], 72) is None
    mixed = SC._land_runs([ring[0:80], ring[96:176], ring[480:560]], [0, 1, 2], 72)
    assert mixed == [(0, 2, 96), (2, 1, 0)]
    monkeypatch.delenv(SC.LAND_RUNS_ENV, raising=False)               # (109c) the default: no runs
    assert not SC.land_runs_on()
    one.clear(); two.clear()
    rows2 = [torch.zeros(9, nb, dtype=torch.uint8) for _off, nb in fields]
    SC.land_records(block, [(rows2[i], off, nb) for i, (off, nb) in enumerate(fields)], recs, addrs, codec)
    assert two == [] and len(one) == 15 and all(torch.equal(a, b) for a, b in zip(rows, rows2))


# -- formhp-exactpairs-1124 (112): the records' exact scale pairs are read in ONE pass over their bytes ---------------------------------------------------
def _scaled(n_recs=5, bad=()):
    recs, addrs, rows, plan = _case(seed=3, n_recs=n_recs)
    vals = []
    for i, r in enumerate(recs):
        pair = torch.tensor([1.5 + i, -0.25 * (i + 1)], dtype=torch.float32)
        if i in bad:
            pair[1] = float("nan") if i % 2 else float("inf")
        r[64:72] = pair.view(torch.uint8)                                  # the exact pair lies at offset 64 of the record
        vals.append(pair)
    return recs, addrs, plan, vals


def test_112_the_exact_pairs_of_a_wave_are_one_array(monkeypatch):
    import numpy as np

    recs, _addrs, _plan, vals = _scaled()
    got = SC.exact_pairs(recs, 64)
    assert got.shape == (5, 2) and got.dtype == np.float32
    assert np.array_equal(got, torch.stack(vals).numpy())
    assert SC.exact_pairs([], 64) is None
    assert SC.exact_pairs(recs[:2] + [recs[2].to(torch.float32)], 64) is None        # not a byte record: the caller reads record by record
    assert SC.exact_pairs(recs[:2] + [recs[2][:70]], 64) is None                      # too short for the pair
    assert SC.exact_pairs([recs[0][::2]], 0) is None                                  # not contiguous


def test_112_the_side_tensors_get_what_the_per_record_read_gave_them(monkeypatch):
    monkeypatch.setitem(SC._LAND_RAW, "ops", None)
    for bad in ((), (1,), (0, 3)):
        out = []
        for vector in (True, False):
            recs, addrs, plan, _vals = _scaled(bad=bad)
            block = SimpleNamespace(gs13_f32=torch.full((9,), -7.0), gs2_f32=torch.full((9,), -7.0))
            if not vector:
                monkeypatch.setattr(SC, "exact_pairs", lambda recs, ex_off: None)     # the read record by record of before
            SC.land_records(block, plan, recs, addrs, SimpleNamespace(exact_off=64))
            monkeypatch.undo()
            monkeypatch.setitem(SC._LAND_RAW, "ops", None)
            out.append((block.gs13_f32.clone(), block.gs2_f32.clone()))
        assert torch.equal(out[0][0], out[1][0]) and torch.equal(out[0][1], out[1][1])
        # slot 7 carries record 0; a record whose second scale is not finite leaves ITS gs2 slot untouched, its gs13 is written
        assert float(out[0][0][7]) == 1.5 and float(out[0][0][2]) == -7.0
        for i in bad:
            a = [7, 0, 3, 8, 1][i]
            assert float(out[0][1][a]) == -7.0 and float(out[0][0][a]) == 1.5 + i


def test_109b_a_2d_copy_the_runtime_refuses_is_copied_record_by_record(monkeypatch):
    """Z1C29: "RuntimeError: cudaMemcpy2DAsync rc=1 invalid argument" ended the episode (and every second one after it)."""
    block, codec = SimpleNamespace(), SimpleNamespace(exact_off=0)
    monkeypatch.setenv(SC.LAND_RUNS_ENV, "1")                             # (109c) the runs are an experiment: default off
    one, two, cleared = [], [], []

    def raw(dst, src, n, kind, stream):
        one.append(int(n))
        ctypes.memmove(dst, src, n)
        return 0

    def raw2d(dst, dpitch, src, spitch, width, height, kind, stream):
        two.append(int(height))
        return 1                                           # cudaErrorInvalidValue: nothing was copied

    ops = _Ops()
    ops.lib_held = SimpleNamespace(cudaMemcpyAsync=raw, cudaMemcpy2DAsync=raw2d, cudaGetLastError=lambda: cleared.append(1) or 1)
    ops._check = lambda rc, what: (_ for _ in ()).throw(AssertionError(what))
    monkeypatch.setitem(SC._LAND_RAW, "ops", ops)
    monkeypatch.setitem(SC.LAND_STATS, "refused", 0)
    g = torch.Generator().manual_seed(5)
    ring = torch.randint(0, 255, (4 * 96,), dtype=torch.uint8, generator=g)
    recs = [ring[i * 96: i * 96 + 80] for i in range(4)]
    addrs = [1, 2, 3, 4]
    fields = [(0, 48), (48, 16), (64, 8)]
    rows = [torch.zeros(6, nb, dtype=torch.uint8) for _off, nb in fields]
    plan = [(rows[i], off, nb) for i, (off, nb) in enumerate(fields)]
    assert SC.land_records(block, plan, recs, addrs, codec) == 4 * 72
    assert two == [4, 4, 4] and len(one) == 12 and SC.LAND_STATS["refused"] == 3 and len(cleared) == 3
    for r, a in zip(recs, addrs):
        for (off, nb), row in zip(fields, rows):
            assert torch.equal(row[a], r[off: off + nb])


# ---------------------------------------------------------------------------------------------------------------------- (269) which library the raw landing binds
_MAPS_3080 = [
    "7f10a0000000-7f10a0021000 r--p 00000000 00:2f 1234 /opt/venv/lib/python3.12/site-packages/tilelang/lib/libcudart_stub.so\n",
    "7f10b0000000-7f10b0021000 r-xp 00000000 00:2f 1235 /opt/venv/lib/python3.12/site-packages/nvidia/cuda_runtime/lib/libcudart.so.12\n",
    "7f10c0000000-7f10c0021000 r--p 00000000 00:2f 1236 /opt/venv/lib/python3.12/site-packages/nvidia/cu13/lib/libcudart.so.13\n",
    "7f10c0021000-7f10c0041000 r-xp 00021000 00:2f 1236 /opt/venv/lib/python3.12/site-packages/nvidia/cu13/lib/libcudart.so.13\n",
    "7f10d0000000-7f10d0001000 rw-p 00000000 00:00 0 \n",
]


def test_269_the_raw_landing_binds_torchs_runtime_never_a_stub():
    """Z1D61 TP1 / TP2: "FORMHP-LANDRAW off: AttributeError: .../tilelang/lib/libcudart_stub.so: undefined symbol:
    cudaStreamGetFlags" -- the first mapped path that CONTAINED "libcudart" was a stub on both 3080 ranks; their records landed through six
    torch copies each (5.8-7.1 GiB/s a card out of the pinned ring) in every boot since (94)."""
    got = SC.land_raw_candidates(_MAPS_3080, "13.0")
    assert got == ["/opt/venv/lib/python3.12/site-packages/nvidia/cu13/lib/libcudart.so.13",
                   "/opt/venv/lib/python3.12/site-packages/nvidia/cuda_runtime/lib/libcudart.so.12", ""], got
    assert SC.land_raw_candidates(_MAPS_3080, "12.8")[0].endswith("libcudart.so.12")       # torch's own major first
    assert not any("stub" in p for p in got)
    assert SC.land_raw_candidates([], "13.0") == [""]                                      # nothing mapped: the transport's search
    assert SC.land_raw_candidates(_MAPS_3080[:1], "13.0") == [""]                          # only the stub mapped: never the stub


def test_269_a_library_that_does_not_serve_is_passed_over_and_the_one_taken_is_named(monkeypatch, caplog):
    import logging

    from flliper.srt.pdflip import weight_exchange_transport as WX

    monkeypatch.delenv(SC.LAND_RAW_ENV, raising=False)
    monkeypatch.delitem(SC._LAND_RAW, "ops", raising=False)
    monkeypatch.setattr(SC, "land_raw_candidates", lambda *a, **k: ["/x/libcudart.so.13", "/x/libcudart.so.12", ""])
    tried = []

    def ops(path=""):
        tried.append(path)
        if path.endswith(".13"):
            raise AttributeError("undefined symbol: cudaStreamGetFlags")
        return SimpleNamespace(path=path)

    monkeypatch.setattr(WX, "CudartDeviceOps", ops)
    with caplog.at_level(logging.INFO):
        got = SC._land_raw_ops()
    assert got.path == "/x/libcudart.so.12" and tried == ["/x/libcudart.so.13", "/x/libcudart.so.12"]
    line = [r.getMessage() for r in caplog.records if "FORMHP-LANDRAW on" in r.getMessage()]
    assert len(line) == 1 and "/x/libcudart.so.12" in line[0] and "passed over" in line[0] and "cudaStreamGetFlags" in line[0]
    assert SC._land_raw_ops() is got and tried == ["/x/libcudart.so.13", "/x/libcudart.so.12"]      # asked once, remembered
    monkeypatch.delitem(SC._LAND_RAW, "ops", raising=False)
