# SPDX-License-Identifier: Apache-2.0
"""formhp-v100-lanebw-1107: the V100 lane's DOWN unit moves a chunk as ONE write, not row by row -- CPU only, plain pytest.

Boot 230v7b (FORMHP-SWAP-STEPS): ``down_v100lane_seat2`` 44.3 MB in 60.8 ms (0.73 GB/s) and 197.5 ms (0.22 GB/s) on a ~12 GB/s link; the unit's
thread CPU was 0.50 ms per half (95 jobs) -- ~10 tiny torch kernels per row for the end-to-end checksum, a ring call + a stream wait + a fence
read per 2.64 MiB row, two host waits. Pinned here:
  * the batched checksum words (Triton kernel, run under TRITON_INTERPRET=1 in a subprocess; the torch reference) are bit-for-bit
    ``payload_checksum_row`` -- also for a payload that is no multiple of the kernel block;
  * ``PeerBar1Mapping.put_batch`` (the C++ ring, CPU build): ONE payload call for the chunk, the fence in the FIRST flag call (never a flag before its
    payload), the other flags, a closing fence-only call; bytes and flags land exactly; a refusing ring is False (nothing marked valid);
  * ``ring_lane`` ``put_runs`` (the ring / zone lane profile) makes ZERO ``put_parts`` calls and exactly one payload call per chunk (a row-by-row mutant is red), the step recorder gets
    prep / wait, the rows are what the peer verifies;
  * the STEPS line carries the rate in % of the link (``link=``) without touching the ``GBps@thread`` tokens.
"""
from __future__ import annotations

import ctypes
import os
import subprocess
import types
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest
import torch

from flliper.srt.layers.moe import formhp_pfcpp as PC
from flliper.srt.layers.moe import formhp_swap_cascade as sc
from flliper.srt.layers.moe import formhp_v100_host as vh
from flliper.srt.layers.moe import formhp_swap_lane_profile as vl
from flliper.srt.layers.moe import formhp_swap_rowck as ck
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

PC.prepare(("cpu",), wait=True)

HERE = os.path.dirname(os.path.abspath(__file__))


def _rows(m: int, nb: int, base: int = 64, stride: int = 8192, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    r = torch.zeros((m, stride), dtype=torch.uint8)
    r[:, base:base + nb] = torch.randint(0, 256, (m, nb), dtype=torch.uint8, generator=g)
    return r


# ----------------------------------------------------------------------------------------------------------------- the checksum words
def test_batched_checksum_reference_equals_the_per_row_definition():
    r = _rows(5, 6000)
    got = ck.rows_checksum(r, 64, 6000)           # CPU tensor, no interpreter: the torch reference
    assert got.dtype == torch.int64 and tuple(got.shape) == (5, 2)
    for j in range(5):
        assert got[j].tolist() == sc.payload_checksum_row(r[j], 6000).tolist()


def test_the_triton_kernel_is_bit_equal_to_the_per_row_words_under_the_interpreter():
    """The kernel itself, on CPU tensors under TRITON_INTERPRET=1 (a subprocess: the flag is read at the import of triton). Odd sizes: a payload that is
    no multiple of the block (4096 words) and bigger than one block, extreme int32 words (sign extension, products near 2^41)."""
    code = r'''
import os, sys
os.environ["TRITON_INTERPRET"] = "1"; os.environ["CUDA_VISIBLE_DEVICES"] = ""
import torch
from flliper.srt.layers.moe import formhp_swap_rowck as ck, formhp_swap_cascade as sc
assert ck._HAVE_TRITON, "no triton"
g = torch.Generator().manual_seed(3)
for m, nb, stride in ((3, 4 * 9000, 4 * 9000 + 64 + 64), (2, 4 * 100, 1024), (1, 4 * 4096, 4 * 4096 + 64)):
    r = torch.randint(0, 256, (m, stride), dtype=torch.uint8, generator=g)
    r[0, 64:64 + 8] = torch.tensor([255, 255, 255, 127, 0, 0, 0, 128], dtype=torch.uint8)   # INT32_MAX, INT32_MIN words
    got = ck.rows_checksum(r, 64, nb)
    assert ck._STATE["launches"] >= 1 and not ck._STATE["triton_failed"], ck._STATE
    for j in range(m):
        want = sc.payload_checksum_row(r[j], nb).tolist()
        assert got[j].tolist() == want, (m, nb, j, got[j].tolist(), want)
print("OK", ck._STATE)
'''
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in sys.path if p))
    p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=600)
    if "no triton" in (p.stderr + p.stdout):
        pytest.skip("triton is not installed on this box")
    assert p.returncode == 0 and "OK" in p.stdout, p.stdout + p.stderr


def test_an_unaligned_payload_takes_the_reference_not_a_wrong_kernel():
    r = _rows(2, 6000)
    with pytest.raises(Exception):   # nbytes % 4 != 0: the definition itself (a int32 view) refuses; the kernel is not asked
        ck.rows_checksum(r, 64, 6001)


# ----------------------------------------------------------------------------------------------------------------- put_batch on the ring
class _MockCuda:
    def register_io(self, address, length):
        pass

    def dev_ptr(self, host_address):
        return host_address

    def memcpy_async(self, dst, src, n, stream):
        ctypes.memmove(dst, src, n)

    def memcpy(self, dst, src, n):
        ctypes.memmove(dst, src, n)

    def unregister(self, address):
        return True

    def sync(self):
        pass


class _Mapped:
    def __init__(self, n):
        self.buf = ctypes.create_string_buffer(n)
        self.address = ctypes.addressof(self.buf)

    def close(self):
        pass


def _mapping(size=1 << 16, fence=True):
    m = _Mapped(size)
    rw = {"kind": "bar1", "bdf": "0000:14:00.0", "bar1_offset": 0, "size": size, "runs": 1}
    r = vh.PeerBar1Mapping.map(rw, cuda=_MockCuda(), mapper=lambda path, length, offset: m, stream=None, pf_sim=True, quiet=True)
    r.ring_on, r.fence_on = True, fence
    return r


@pytest.fixture(autouse=True)
def _fresh():
    PC.reset_for_tests()
    for d in (vh.PF1_STATS, vh.LANE_PF_STATS):
        for k in d:
            d[k] = 0
        d["traced"] = vh.TRACE_FIRST       # the first calls of a process run in single traced steps (their own test); here the plain calls
    vh._PF1_NAMED.clear()
    yield
    PC.reset_for_tests()


def _record_ring(monkeypatch):
    calls = []
    real = PC.put

    def spy(kind, **kw):
        calls.append({k: (bool(v) if k in ("fence_src", "flag_dst") else v) for k, v in kw.items() if k in ("parts", "fence_src", "flag_dst", "flag_value")})
        return real(kind, **kw)

    monkeypatch.setattr(PC, "put", spy)
    return calls


def test_put_batch_one_payload_call_fence_in_the_first_flag_a_closing_fence(monkeypatch):
    r = _mapping()
    calls = _record_ring(monkeypatch)
    g = torch.Generator().manual_seed(1)
    payload = torch.randint(0, 256, (4, 1024), dtype=torch.uint8, generator=g)
    flags = [(1024 * j + 12, 1) for j in range(4)]
    assert r.put_batch(0, payload, flags) is True
    kinds = [("payload" if c.get("parts") else "") + ("F" if c.get("fence_src") else "") + ("flag" if c.get("flag_dst") else "") for c in calls]
    assert kinds == ["payload", "Fflag", "flag", "flag", "flag", "F"]       # ONE payload call; the fence comes BEFORE the first flag; the closing fence last
    got = bytearray(r.read(0, 4 * 1024))
    want = bytearray(payload.numpy().tobytes())
    for o, v in flags:                                                      # the flag words are the only bytes that differ from the payload
        want[o:o + 4] = int(v).to_bytes(4, "little")
    assert bytes(got) == bytes(want)
    assert vh.LANE_PF_STATS["ring_puts"] == 1 and vh.LANE_PF_STATS["ring_flags"] == 4 and vh.LANE_PF_STATS["fences"] == 2


def test_put_batch_without_flags_is_payload_and_a_closing_fence(monkeypatch):
    r = _mapping()
    calls = _record_ring(monkeypatch)
    assert r.put_batch(0, torch.arange(64, dtype=torch.uint8), []) is True
    assert [bool(c.get("parts")) for c in calls] == [True, False] and bool(calls[1].get("fence_src")) and not calls[1].get("flag_dst")


def test_put_batch_with_the_fence_switched_off_writes_no_fence(monkeypatch):
    r = _mapping(fence=False)
    calls = _record_ring(monkeypatch)
    assert r.put_batch(0, torch.zeros(64, dtype=torch.uint8), [(8, 1)]) is True
    assert not any(c.get("fence_src") for c in calls) and len(calls) == 2


def test_put_batch_declines_what_the_caller_must_name(monkeypatch):
    r = _mapping(size=4096)
    assert not r.put_batch(0, torch.zeros(8192, dtype=torch.uint8), [])                    # overruns the window
    assert not r.put_batch(0, torch.zeros(64, dtype=torch.uint8), [(4094, 1)])           # flag outside the window
    assert not r.put_batch(0, torch.zeros(4, 64, dtype=torch.uint8)[:, :32], [])         # not contiguous
    monkeypatch.setattr(PC, "put", lambda *a, **k: False)
    assert r.put_batch(0, torch.zeros(64, dtype=torch.uint8), [(8, 1)]) is False         # the ring refuses: False, the caller drops the job
    assert vh.LANE_PF_STATS["fallback_puts"] == 1


def test_a_ring_that_fails_after_the_payload_writes_no_flag(monkeypatch):
    r = _mapping()
    real = PC.put
    n = {"i": 0}

    def flaky(kind, **kw):
        n["i"] += 1
        return False if n["i"] == 2 else real(kind, **kw)         # the call with the fence + the first flag is refused

    monkeypatch.setattr(PC, "put", flaky)
    assert r.put_batch(0, torch.ones(64, dtype=torch.uint8), [(8, 7), (12, 7)]) is False
    assert int.from_bytes(r.read(8, 4), "little") == 0x01010101 and int.from_bytes(r.read(12, 4), "little") == 0x01010101   # payload only, no valid word


# ----------------------------------------------------------------------------------------------------------------- the lane's unit
def _lane(tmp_path, slots=4):
    sys.path.insert(0, HERE)
    import test_formhp_v100_directlane_1107 as dl

    return dl._lane(tmp_path, slots=slots) + (dl,)


def test_put_runs_is_one_payload_call_per_chunk_and_never_a_put_parts_call(tmp_path):
    lane, blk, codec, win, _z, _dl = _lane(tmp_path)
    calls = {"put_parts": 0}

    class _M(vl.ShmLaneMapping):
        def put_parts(self, *a, **k):          # the row-by-row form of 230v7b: a mutant that comes back is red
            calls["put_parts"] += 1
            return True

    lane.mapping = _M(win)
    vl.ShmLaneMapping.log.clear()
    seen = []
    lane.put_runs(2, 9, [(0, 0, 10, 3), (1, 0, 11, 0), (2, 0, 12, 2)], {0: blk}, rec=lambda *a: seen.append(a))
    assert calls["put_parts"] == 0
    assert vl.ShmLaneMapping.log.count("payload") == 1 and vl.ShmLaneMapping.log == ["payload", "fence", "flag", "flag", "flag", "fence"]
    assert [a[0] for a in seen[:2]] == ["prep", "wait"] and all(a[2] >= 0.0 for a in seen)


def test_the_rows_are_what_the_peer_verifies_header_checksum_flag_payload(tmp_path):
    lane, blk, codec, win, _z, dl = _lane(tmp_path)
    lane.put_runs(2, 9, [(0, 0, 10, 3), (1, 0, 11, 0), (2, 0, 12, 2)], {0: blk})
    rows = dl._rows(win, lane.stride, 0, 3)
    assert rows[:, :16].contiguous().view(torch.int32).reshape(3, 4).tolist() == [[9, 0, 10, 1], [9, 0, 11, 1], [9, 0, 12, 1]]
    for j in range(3):
        assert rows[j, 16:32].contiguous().view(torch.int64).tolist() == sc.payload_checksum_row(rows[j], codec.nbytes).tolist()
        assert int(rows[j, 32:36].contiguous().view(torch.int32)) == 1
    # a flipped payload byte is caught by the same words (the V100 recomputes them)
    bad = rows[1].clone()
    bad[100] ^= 0x10
    assert sc.payload_checksum_row(bad, codec.nbytes).tolist() != rows[1, 16:32].contiguous().view(torch.int64).tolist()


def test_chunks_are_split_by_the_staging_room_and_each_chunk_is_one_payload_call(tmp_path, monkeypatch):
    lane, blk, codec, win, _z, dl = _lane(tmp_path, slots=6)
    monkeypatch.setattr(sc, "staging_room_bytes", lambda dev: 2 * lane.stride + 7)    # two rows a chunk
    vl.ShmLaneMapping.log.clear()
    lane.put_runs(2, 5, [(k, 0, 20 + k, k % 4) for k in range(5)], {0: blk})
    assert vl.ShmLaneMapping.log.count("payload") == 3 and vl.ShmLaneMapping.log.count("flag") == 5
    rows = dl._rows(win, lane.stride, 0, 5)
    assert rows[:, 12:16].contiguous().view(torch.int32).reshape(-1).tolist() == [1] * 5 and rows[:, 8:12].contiguous().view(torch.int32).reshape(-1).tolist() == [20, 21, 22, 23, 24]


# ----------------------------------------------------------------------------------------------------------------- the instrument
def test_steps_show_the_rate_in_percent_of_the_link_and_keep_the_tokens():
    job = sc._Job.__new__(sc._Job)
    job.steps = {}
    job.step("down_v100lane_seat2", 44_300_000, 0.0608, 0.006, link_gbps=12.0)
    job.step("down_v100lane_seat2_dev", 44_300_000, 0.0050, None, 12.0)
    job.step("down_direct_seat0", 100_000_000, 0.0121, 0.0035)
    s = job.steps_str()
    assert s.count("GBps@") == len(job.steps)                                    # the parsers' tokens are unchanged
    link = job.steps_link_str()
    assert "down_v100lane_seat2:0.73of12=6%" in link and "down_v100lane_seat2_dev:8.86of12=74%" in link and "down_direct_seat0" not in link
    assert job.steps_cpu_str().startswith("down_v100lane_seat2:6.0")
    rec = sc._lane_rec(job, "down_v100lane_seat3")
    rec("dev", 22_000_000, 0.0065, 3.7)
    assert "down_v100lane_seat3_dev:3.38of3.7=91%" in job.steps_link_str()


def test_the_soll_is_the_users_link_rate_defined_in_one_place():
    from flliper.srt import formhp_v100_lane_effect as fx

    assert fx.SOLL_GBPS == {"x16": 12.0, "x4": 3.7}
    assert vl.SOLL_GBPS is fx.SOLL_GBPS and sc._V100_LINK_SOLL is fx.SOLL_GBPS      # imported, not copied
    from flliper.srt import environ
    assert not hasattr(environ.envs, "FLLIPER_FORMHP_V100_LANE_PIPE_MIB")           # a size, not a switch


def test_the_verdict_names_the_share_of_the_link_and_is_harm_only_under_the_named_share(monkeypatch):
    from flliper.srt import feature_effect as fe
    from flliper.srt import formhp_v100_lane_effect as fx

    monkeypatch.setenv("FLLIPER_FEATURE_EFFECT", "1")
    t = {"now": 1000.0}
    monkeypatch.setattr(fe, "_clock", lambda: t["now"])
    fe.reset_for_tests()
    fe.tick()
    try:
        fx.note_down(2, "x16", 16, 16 * 2_700_000, 16 * 2_700_000 / 10.0e9)    # 10 GB/s = 83 % of 12: not harm
        fx.note_down(3, "x4", 4, 4 * 2_700_000, 4 * 2_700_000 / 3.0e9)         # 3.0 GB/s = 81 % of 3.7: not harm
        t["now"] += fe.window_s() + 1.0
        (ln,) = [x for x in fe.tick() if f"name={fx.NAME} " in x]
        assert "HARM" not in ln.upper().replace("HARM_", "") or "verdict=OK" in ln
        assert "down_x16_p50_pct_of_link=83" in ln and "down_x4_p50_pct_of_link=81" in ln
        fx.note_down(2, "x16", 16, 16 * 2_700_000, 16 * 2_700_000 / 8.0e9)     # 8 GB/s = 67 %: harm, with the share named
        t["now"] += fe.window_s() + 1.0
        (ln,) = [x for x in fe.tick() if f"name={fx.NAME} " in x]
        assert "verdict=HARM" in ln.replace(" ", "") or "HARM" in ln.upper()
        assert "67_%_of_the_12_GB/s_link" in ln or "67 % of the 12 GB/s link" in ln
    finally:
        fe.reset_for_tests()


def test_the_reference_fallbacks_are_counted_and_named(monkeypatch):
    monkeypatch.setenv("TRITON_INTERPRET", "0")
    monkeypatch.setattr(ck, "_HAVE_TRITON", True)
    monkeypatch.setitem(ck._STATE, "triton_failed", "")
    ck._STATE["fallbacks"] = 0
    ck._STATE["fallback_why"].clear()
    r = _rows(2, 6000)
    ck.rows_checksum(r, 64, 6000)                     # CPU tensor
    assert ck._STATE["fallbacks"] == 1 and "CPU tensor" in ck._STATE["fallback_why"]
    nc = torch.zeros((2, 8192), dtype=torch.uint8).t().contiguous().t()          # not contiguous
    ck.rows_checksum(nc, 64, 4096)
    assert any("contiguous" in k for k in ck._STATE["fallback_why"])


def test_the_kernel_is_not_specialised_on_the_sizes_and_the_warm_up_uses_the_lanes_geometry():
    import inspect

    src = inspect.getsource(ck)
    assert 'do_not_specialize=["row_stride_w", "base_w", "n_w", "nch"]' in src          # the first real job compiles nothing new
    assert "with torch.cuda.device(rows.device)" in src                                   # launched on the rows' card
    sig = inspect.signature(ck.warm)
    assert {"stride", "base", "nbytes", "m"} <= set(sig.parameters)


def test_the_lane_warms_the_kernel_with_its_own_geometry(tmp_path, monkeypatch):
    lane, blk, codec, win, _z, dl = _lane(tmp_path)
    assert lane.warm() == ""                                                              # CPU lane: nothing to compile
    seen = {}
    monkeypatch.setattr(ck, "warm", lambda dev, **kw: seen.update(dev=dev, **kw) or "")
    monkeypatch.setattr(lane, "_lane_device", lambda: torch.device("cuda", 0))
    assert lane.warm() == ""
    assert seen == {"dev": torch.device("cuda", 0), "stride": lane.stride, "base": 64, "nbytes": lane.nb, "m": 2}
