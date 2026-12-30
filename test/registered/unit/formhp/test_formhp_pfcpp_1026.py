# SPDX-License-Identifier: Apache-2.0
"""formhp-pfcpp-1026: the prefill MoE window's Python control in C++ (Basalt's prefill is eager C++).

Etappe 1: FORMHP-PFPY -- one line per prefill round per rank with the host-thread ms of every Python section of the MoE windows
(host and peers), none for decode rounds; the exchange times its put / collect / await / send parts only while a prefill round
runs.
"""

import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from flliper.srt import formhp_pfpy as PF  # noqa: E402


@pytest.fixture
def rig_factory():
    import test_formhp_worker_forward_wp11 as wp11

    rigs = []

    def make(**kw):
        r = wp11.Rig(**kw)
        rigs.append(r)
        return r

    yield make
    for r in rigs:
        r.stop.set()
        for t in r.threads:
            t.join(10.0)


def _parse(line):
    out = {}
    for tok in line.split(" (")[0].split():
        if "=" in tok:
            k, v = tok.split("=", 1)
            out[k] = v
    return out


def test_pfpy_clock_line_classes_and_cover():
    lines = []
    c = PF.PfPyClock(0, "host", PF.HOST_SECTIONS, emit=lines.append)
    c.add("wire", 5.0)  # inactive: dropped
    c.begin(3, 57)
    c.window_start()
    c.add("classify", 2.0)
    c.add("put_pack", 1.0)
    c.add("coll_spin", 4.0)  # wait
    c.add("cold", 3.0)       # opaque
    c.window_end(chunks=1)
    c.note_cpp("classify")
    line = c.end()
    assert lines == [line] and line.startswith("FORMHP-PFPY rank=0 role=host round=3 tokens=57 windows=1 chunks=1 ")
    d = _parse(line)
    assert d["py_ms"] == "3.0" and d["wait_ms"] == "4.0" and d["opaque_ms"] == "3.0" and d["cpp"] == "classify"
    assert d["wire_ms"] == "0.0" and d["top"].startswith("classify:2.0")
    assert c.end() == ""  # one line per round
    assert c.cpp == []    # cpp names reset per round


def test_pfpy_off_by_env(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_PFPY", "0")
    assert PF.host_pfpy_from_env(0) is None and PF.peer_pfpy_from_env(1) is None
    monkeypatch.setenv("FLLIPER_FORMHP_PFPY", "1")
    assert PF.host_pfpy_from_env(0) is not None


def test_prefill_round_emits_one_pfpy_line_per_rank_decode_none(rig_factory):
    rig = rig_factory()
    host_lines, peer_lines = [], {}
    assert rig.host.pfpy is not None
    rig.host.pfpy.emit = host_lines.append
    for r, p in rig.peers.items():
        peer_lines[r] = []
        p.pfpy.emit = peer_lines[r].append
    rig.host.prefillclock.emit = lambda line: None
    rig.forward(12)  # prefill (beyond the door's 4 rows), 2 sub-chunks of 8
    rig.forward(3)   # decode: no line
    rig.forward(12)
    rig.close()
    assert not rig.errors, rig.errors
    assert len(host_lines) == 2
    d = _parse(host_lines[0])
    assert d["role"] == "host" and d["tokens"] == "12" and int(d["windows"]) == len(rig.host.layer_ids)
    assert int(d["chunks"]) == 2 * int(d["windows"])
    for s in PF.HOST_SECTIONS:
        assert f"{s}_ms" in d
    assert float(d["put_pack_ms"]) > 0 and float(d["coll_hdr_ms"]) > 0 and float(d["classify_ms"]) > 0
    for r, ls in peer_lines.items():
        assert len(ls) == 2, (r, ls)
        p = _parse(ls[0])
        assert p["role"] == "peer" and p["tokens"] == "12" and int(p["windows"]) == len(rig.host.layer_ids)
        assert float(p["unpack_ms"]) > 0 and float(p["send_pack_ms"]) > 0 and float(p["classify_ms"]) > 0
    # the exchanges stop timing when the round ends
    assert all(e.pfpy is None for e in rig.ex.values())


# =====================================================================================================================
# Etappe 2: the C++ classify / spin / read (formhp_pfcpp) -- bit-identical to the Python path
# =====================================================================================================================
import logging  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

from flliper.srt.formhp_placement import TIER_CPU, TIER_HOST, TIER_PEER1, TIER_PEER2  # noqa: E402
from flliper.srt.layers.moe import formhp_pfcpp as PC  # noqa: E402
from flliper.srt.layers.moe.formhp_exchange import seq_is_stale, seq_not_older  # noqa: E402
from flliper.srt.layers.moe.formhp_tier_map import ExpertTierMap, TierMapError  # noqa: E402

PC.prepare(("cpu",), wait=True)  # the CPU build (g++), once per source hash; the runtimes then load it from the cache


def big_tier_map(seed=0, L=3, E=256, counts=(40, 30, 30)):
    rng = np.random.default_rng(seed)
    tier_of = np.full((L, E), TIER_CPU, np.uint8)
    slot_of = np.full((L, E), -1, np.int16)
    cpu_row = np.full((L, E), -1, np.int32)
    for layer in range(L):
        order = rng.permutation(E)
        pos = 0
        for tier, c in zip((TIER_HOST, TIER_PEER1, TIER_PEER2), counts):
            chunk = order[pos : pos + c]
            tier_of[layer, chunk] = tier
            slot_of[layer, chunk] = np.arange(c, dtype=np.int16)
            pos += c
        cold = order[pos:]
        cpu_row[layer, cold] = rng.permutation(cold.size).astype(np.int32)  # any row order
    return ExpertTierMap(torch.from_numpy(tier_of), torch.from_numpy(slot_of), torch.from_numpy(cpu_row), device="cpu")


def bits(t):
    return t.contiguous().view(torch.int32) if t.dtype == torch.float32 else t


def python_host_chain(tmap, layer, ids, weights):
    """FormhpHostRuntime's no-sync Python chain: wire conversion, _classify_device, the heat bincount, two tier_inputs."""
    from flliper.srt import formhp_worker_forward as fw

    ids32 = ids.to(torch.int32).contiguous()
    w32 = weights.to(torch.float32).contiguous()
    rt = object.__new__(fw.FormhpHostRuntime)
    rt.tier_map = tmap
    cls, n_cold, bad = fw.FormhpHostRuntime._classify_device(rt, layer, ids32)
    E = tmap.num_experts
    counts = torch.bincount(ids32.reshape(-1).long().clamp(0, E - 1), minlength=E)
    hs, hw = fw.tier_inputs(cls, TIER_HOST, w32)
    cs, cw = fw.tier_inputs(cls, TIER_CPU, w32)
    return ids32, w32, hs, hw, cs, cw, int(n_cold), int(bad), counts


@pytest.mark.parametrize("ids_dtype", [torch.int64, torch.int32])
@pytest.mark.parametrize("w_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("T", [1, 57, 300])
def test_host_classify_is_bit_identical_to_the_python_chain(ids_dtype, w_dtype, T):
    tmap = big_tier_map(seed=T)
    E, k = tmap.num_experts, 8
    g = torch.Generator().manual_seed(T)
    for layer in range(tmap.num_layers):
        ids = torch.randint(0, E, (T, k), generator=g).to(ids_dtype)
        if T > 1:  # out-of-range ids (counted, clamped for the lookup) -- incl. one that only the int32 truncation makes valid
            ids[0, 0] = -3
            ids[T - 1, k - 1] = E + 5
            if ids_dtype == torch.int64:
                ids[1 % T, 1] = (1 << 32) + 7  # .to(int32) -> 7
        w = torch.randn((T, k), generator=g).to(w_dtype)
        w[0, 1] = -0.0
        blob = torch.full((PC.stats_words(tmap),), 99, dtype=torch.int64)
        got = PC.host_classify(tmap, layer, ids, w, blob, counts=True)
        assert got is not None, PC.describe()
        ref = python_host_chain(tmap, layer, ids, w)
        for a, b in zip(got, ref[:6]):
            assert a.shape == b.shape and a.dtype == b.dtype
            assert torch.equal(bits(a), bits(b))
        assert int(blob[1]) == ref[6] and int(blob[0]) == ref[7]
        assert torch.equal(blob[2 : 2 + E], ref[8])


def test_host_classify_without_counts_and_its_named_refusals(caplog):
    tmap = big_tier_map()
    E = tmap.num_experts
    ids = torch.randint(0, E, (9, 4))
    blob = torch.zeros(PC.stats_words(tmap), dtype=torch.int64)
    assert PC.host_classify(tmap, 1, ids, torch.rand(9, 4), blob, counts=False) is not None
    assert int(blob[2 : 2 + E].sum()) == 0 and int(blob[2 + E :].sum()) == int(blob[1])
    with caplog.at_level(logging.WARNING):
        assert PC.host_classify(tmap, 1, ids.to(torch.int16), torch.rand(9, 4), blob, counts=False) is None
        assert PC.host_classify(tmap, 1, ids, torch.rand(9, 4, dtype=torch.float64), blob, counts=False) is None
    assert any("FORMHP-PFCPP FALLBACK python" in r.getMessage() for r in caplog.records)


@pytest.mark.parametrize("my_tier", [TIER_PEER1, TIER_PEER2])
def test_peer_classify_is_bit_identical_and_counts_bad_ids(my_tier):
    from flliper.srt import formhp_worker_forward as fw

    tmap = big_tier_map(seed=3)
    E = tmap.num_experts
    ids = torch.randint(0, E, (70, 8), dtype=torch.int32)
    w = torch.rand(70, 8)
    bad = torch.zeros(1, dtype=torch.int64)
    got = PC.peer_classify(tmap, 2, ids, w, my_tier, bad)
    cls = tmap.classify(2, ids)
    ref = (*fw.tier_inputs(cls, my_tier, w), *fw.tier_inputs(cls, TIER_CPU, w))
    for a, b in zip(got, ref):
        assert torch.equal(bits(a), bits(b))
    assert int(bad) == 0
    ids[3, 3], ids[4, 4] = E, -1
    PC.peer_classify(tmap, 2, ids, w, my_tier, bad)
    PC.peer_classify(tmap, 2, ids, w, my_tier, bad)
    assert int(bad) == 4  # accumulates over the round's chunks


@pytest.mark.parametrize("a", [0, 1, 5, 2**31 - 1, 2**31, 2**31 + 1, 2**32 - 2, 2**32 - 1])
@pytest.mark.parametrize("want", [-1, 0, 1, 5, 6, 2**31, 2**32 - 1])
def test_flag_spin_serial_arithmetic_equals_python(a, want):
    win = torch.zeros(64, dtype=torch.uint8)
    win[8:12].view(torch.uint32).fill_(a)
    ready, value, polls, stale = PC.wait_u32(win, 8, want, 0.0)
    assert value == a and polls == 1
    assert ready == seq_not_older(a, want)
    assert stale == (0 if ready else int(seq_is_stale(a, want)))


def test_flag_spin_waits_for_a_late_writer_and_times_out_by_budget():
    win = torch.zeros(16, dtype=torch.uint8)
    w = win[4:8].view(torch.uint32)
    t0 = time.monotonic()
    ready, *_ = PC.wait_u32(win, 4, 3, 0.02)
    assert not ready and time.monotonic() - t0 >= 0.019

    def late():
        time.sleep(0.03)
        w.fill_(3)

    th = threading.Thread(target=late)
    th.start()
    ready, value, polls, _ = PC.wait_u32(win, 4, 3, 2.0)  # the GIL is released while C++ spins
    th.join()
    assert ready and value == 3 and polls > 1


def test_read_words_of_a_host_window():
    win = torch.arange(32, dtype=torch.uint8)
    assert PC.read_words(win, 8, 2) == tuple(int(v) for v in win[8:16].view(torch.uint32).tolist())


def test_switch_off_and_a_failed_build_run_python_by_name(monkeypatch, caplog):
    tmap = big_tier_map()
    ids = torch.randint(0, tmap.num_experts, (5, 4))
    blob = torch.zeros(PC.stats_words(tmap), dtype=torch.int64)
    monkeypatch.setenv("FLLIPER_FORMHP_PF_CPP", "0")
    PC.reset_for_tests()  # formhp-pfcppenv-1105: the switch is read once per process
    assert PC.host_classify(tmap, 0, ids, torch.rand(5, 4), blob, counts=True) is None
    assert PC.wait_u32(torch.zeros(8, dtype=torch.uint8), 0, 0, 0.0) is None
    monkeypatch.setenv("FLLIPER_FORMHP_PF_CPP", "1")
    PC.reset_for_tests()
    saved = dict(PC._LIBS), dict(PC._FAILED)
    PC._LIBS.clear()
    PC._FAILED.clear()
    monkeypatch.setattr(PC, "build_library", lambda kind, force=False: (_ for _ in ()).throw(RuntimeError("no compiler (test)")))
    try:
        with caplog.at_level(logging.WARNING):
            assert PC.host_classify(tmap, 0, ids, torch.rand(5, 4), blob, counts=True) is None
        assert any("FALLBACK python" in r.getMessage() and "no compiler (test)" in r.getMessage() for r in caplog.records)
        assert "failed=cpu:" in PC.describe()
    finally:
        PC._LIBS.clear()
        PC._FAILED.clear()
        PC._LIBS.update(saved[0])
        PC._FAILED.update(saved[1])


def test_cuda_library_compiles_werror_sm86_sm120():
    import shutil as _sh

    if not (os.path.exists("/usr/local/cuda/bin/nvcc") or _sh.which("nvcc")):
        pytest.skip("no nvcc")
    path = PC.build_library("cuda")
    assert os.path.exists(path) and path.endswith(".so")


# ---------------------------------------------------------------------------------------------------------------------
# the rig: host + two peer threads, a streamed (no-sync) prefill -- C++ on vs off gives the same bits
# ---------------------------------------------------------------------------------------------------------------------
class _Stream:
    runs_on_gpu = True

    def __init__(self, rig):
        from flliper.srt import formhp_worker_forward as fw

        self.fw, self.apply = fw, rig.arenas[fw.TIER_CPU].apply
        self.stats = {"experts": 0, "bytes": 0}

    def __call__(self, layer, h, slots, w):
        return self.fw.reference_masked_partial(self.apply, layer, h, slots, w)

    def take_times(self):
        return {}


class _Heat:
    def __init__(self):
        self.seen = []

    def __call__(self, layer, ids):
        self.seen.append((layer, "ids", ids.clone()))

    def counts(self, layer, cnt):
        self.seen.append((layer, "counts", cnt.clone()))


def _run_rig(rig_factory, monkeypatch, on, T=12):
    monkeypatch.setenv("FLLIPER_FORMHP_PF_CPP", "1" if on else "0")
    PC.reset_for_tests()  # formhp-pfcppenv-1105: the switch is read once per process
    rig = rig_factory()
    rig.host.cold_stream = _Stream(rig)
    heat = _Heat()
    rig.host.observe = heat
    lines = []
    rig.host.pfpy.emit = lines.append
    for p in rig.peers.values():
        p.pfpy.emit = lines.append
    rig.host.prefillclock.emit = lambda line: None
    outs = [rig.forward(T), rig.forward(3), rig.forward(T)]
    rig.close()
    return outs, heat.seen, lines, rig


def test_rig_prefill_with_cpp_equals_python_bit_for_bit(rig_factory, monkeypatch):
    c0 = dict(PC.stats)
    outs_c, heat_c, lines_c, rig_c = _run_rig(rig_factory, monkeypatch, True)
    assert PC.stats["classify_host"] > c0["classify_host"] and PC.stats["classify_peer"] > c0["classify_peer"]
    assert PC.stats["waits"] > c0["waits"]
    outs_p, heat_p, lines_p, rig_p = _run_rig(rig_factory, monkeypatch, False)
    for a, b in zip(outs_c, outs_p):
        for x, y in zip(a, b):
            assert torch.equal(x, y)
    # the heat observer and the FORMHP-ROUND layer records see the same numbers
    assert len(heat_c) == len(heat_p)
    for (la, ka, ta), (lb, kb, tb) in zip(heat_c, heat_p):
        assert la == lb and ka == kb and torch.equal(ta, tb)
    def cold_fields(line):  # FORMHP-ROUND: the per-round cold census (timing fields differ run to run)
        return [t for t in line.split() if t.startswith(("cold_total=", "cold_max=", "overflow="))]

    assert len(rig_c.collector.lines) == len(rig_p.collector.lines) == 3
    assert [cold_fields(x) for x in rig_c.collector.lines] == [cold_fields(x) for x in rig_p.collector.lines]
    assert all(cold_fields(x) for x in rig_c.collector.lines)
    host_c = [l for l in lines_c if "role=host" in l]
    # formhp-pfglue-1028: the collect's flag wait reads the header in the same call (spinhdr)
    assert host_c and all(" cpp=classify,spin,spinhdr " in l for l in host_c)
    assert all(" cpp=" in l and "classify" in l.split(" cpp=")[1].split()[0] for l in lines_c if "role=peer" in l)
    assert all(" cpp=- " in l for l in lines_p)


def test_rig_peer_out_of_range_id_raises_by_name_at_the_round_end(rig_factory, monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_PF_CPP", "1")
    PC.reset_for_tests()
    rig = rig_factory()
    peer = rig.peers[min(rig.peers)]
    real = peer._pf_peer_classify

    def poisoned(layer, ids, w, round_no):
        ids = ids.clone()
        ids[0, 0] = 10_000
        return real(layer, ids, w, round_no)

    peer._pf_peer_classify = poisoned
    rig.host.prefillclock.emit = lambda line: None
    rig.host.pfpy.emit = lambda line: None
    rig.forward(12, check=False)  # the peer computed every chunk (clamped lookup) and raises after its last partial
    rig.stop.set()
    for t in rig.threads:
        t.join(10.0)
    assert any(isinstance(e, TierMapError) and "C++ classify" in str(e) for e in rig.errors), rig.errors


def test_a_missing_library_builds_in_the_background_and_python_runs_meanwhile(monkeypatch, tmp_path):
    saved = dict(PC._LIBS), dict(PC._FAILED), dict(PC._BUILDING)
    PC._LIBS.clear()
    PC._FAILED.clear()
    PC._BUILDING.clear()
    gate = threading.Event()
    real = PC.build_library

    def slow(kind, force=False):
        gate.wait(10.0)
        return real(kind, force)

    monkeypatch.setattr(PC, "_cached_path", lambda kind: None)
    monkeypatch.setattr(PC, "build_library", slow)
    try:
        assert PC.lib("cpu") is None  # building: the window must not wait for the compiler
        th = PC._BUILDING["cpu"]
        gate.set()
        th.join(30.0)
        assert "cpu" not in PC._BUILDING  # a finished build is no longer in progress
        assert PC.lib("cpu") is not None
    finally:
        gate.set()
        PC._LIBS.clear()
        PC._FAILED.clear()
        PC._BUILDING.clear()
        PC._LIBS.update(saved[0])
        PC._FAILED.update(saved[1])
        PC._BUILDING.update(saved[2])


# ---------------------------------------------------------------------------------------------------------------------
# etappe 3: the routed window's CPU split reads its inputs with ONE wait
# ---------------------------------------------------------------------------------------------------------------------
def test_split_helpers_equal_the_old_reads():
    from flliper.srt import formhp_worker_forward as fw
    from flliper.srt.layers.moe.formhp_peer_cold import restrict_slots

    g = torch.Generator().manual_seed(5)
    slots = torch.randint(-1, 9, (13, 4), generator=g, dtype=torch.int32)
    w = torch.rand((13, 4), generator=g)
    h = torch.randn((13, 16), generator=g).to(torch.bfloat16)
    a, b, c = fw._read_to_host(slots, w, h)
    assert torch.equal(a, slots) and torch.equal(b, w) and torch.equal(c, h)
    assert fw._read_to_host(slots, None)[1] is None
    for rows in ([], [0, 3, 8], list(range(9))):
        x = fw._restrict_slots_async(slots, w, rows, 9)
        y = restrict_slots(slots, w, rows, 9)
        assert torch.equal(x[0], y[0]) and torch.equal(bits(x[1]), bits(y[1]))



# ---------------------------------------------------------------------------------------------------------------------
# etappe 4: the BAR1 request put + fence + flag in C++ (CPU build over a fake region in host memory) == the Python path's bytes
# ---------------------------------------------------------------------------------------------------------------------
import ctypes as _ct  # noqa: E402


class _Z:
    def __init__(self, t):
        self.t = t
        self.dev_ptr = t.data_ptr()


class _FakeRegion:
    """A DirectedRegion over host memory: put = memmove into the destination's buffer, fence = 4-byte read of its base."""

    def __init__(self, nbytes=4096):
        self.peers = {1: _Z(torch.zeros(nbytes, dtype=torch.uint8)), 2: _Z(torch.zeros(nbytes, dtype=torch.uint8))}
        self.sizes = {1: nbytes, 2: nbytes}
        self.fence_word = torch.zeros(1, dtype=torch.int32)
        self.closed = False
        self.ops = []

    def put(self, dst, src, n, off, stream=None):
        self.ops.append(("put", dst, off, n))
        _ct.memmove(self.peers[dst].dev_ptr + off, src, n)

    def fence(self, dst, stream=None):
        self.ops.append(("fence", dst))
        _ct.memmove(self.fence_word.data_ptr(), self.peers[dst].dev_ptr, 4)


def _bar1(sim):
    from flliper.srt.layers.moe.formhp_transport import Bar1ExchangeTransport

    reg = _FakeRegion()
    t = Bar1ExchangeTransport(reg, 0, lambda n: torch.zeros(n, dtype=torch.uint8), put_fn=reg.put, fence_fn=reg.fence)
    t.pf_sim = sim
    return t, reg


@pytest.mark.parametrize("rows", [1, 7])
def test_bar1_put_parts_and_flags_write_the_python_bytes(rows):
    from flliper.srt.layers.moe.formhp_exchange import FormhpExchangeV2

    g = torch.Generator().manual_seed(rows)
    h = torch.randn((rows, 16), generator=g).to(torch.bfloat16)
    ids = torch.randint(0, 99, (rows, 4), generator=g, dtype=torch.int32)
    w = torch.rand((rows, 4), generator=g)
    seq, chunk, n_chunks, off, flag_off = (1 << 32) - 3, 1, 3, 0, 2048  # payload at the base: the fence reads its header
    c, rc = _bar1(True)
    p, rp = _bar1(False)
    assert c.put_parts(2, off, (seq, chunk, n_chunks, rows), (h, ids, w))
    c.set_flag(2, flag_off, (1 << 32) + 5)   # the flag after the payload: fenced
    c.set_flag(2, flag_off + 4, 9)           # a flag with no payload before it: no fence
    payload = FormhpExchangeV2._pack(object.__new__(FormhpExchangeV2), seq, chunk, n_chunks, (h, ids, w))
    p.stage(payload)
    p.put(2, payload.data_ptr(), payload.numel(), off)
    p.set_flag(2, flag_off, (1 << 32) + 5)
    p.set_flag(2, flag_off + 4, 9)
    assert torch.equal(rc.peers[2].t, rp.peers[2].t) and int(rc.peers[1].t.sum()) == 0
    assert [o[0] for o in rp.ops] == ["put", "fence", "put", "put"]  # the Python order the C++ call mirrors
    assert rc.ops == []                                              # nothing went through the Python region calls
    assert torch.equal(rc.fence_word, rp.fence_word) and int(rc.fence_word) != 0
    assert c._fence_dirty[2] is False and p._fence_dirty[2] is False


def test_bar1_put_parts_declines_what_python_must_name():
    c, rc = _bar1(True)
    big = torch.zeros(4096, dtype=torch.uint8)
    assert not c.put_parts(1, 100, (0, 0, 1, 1), (big,))            # overruns the region: the Python put raises by name
    assert not c.put_parts(1, 0, (0, 0, 1, 1), (torch.zeros(4, 4)[:, :2],))  # not contiguous
    assert not c.put_parts(3, 0, (0, 0, 1, 1), (torch.zeros(4),))   # no edge to rank 3
    off, _ = _bar1(False)
    assert not off.put_parts(1, 0, (0, 0, 1, 1), (torch.zeros(4),))  # a CPU transport without the test hook: Python


def test_stream_flag_off_and_without_cuda_runs_python(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_PF_STREAM_FLAG", "off")
    assert PC.stream_flag(0x1000, 1, 0) is None
    monkeypatch.setenv("FLLIPER_FORMHP_PF_STREAM_FLAG", "auto")
    if not torch.cuda.is_available():
        assert PC.stream_flag(0x1000, 1, 0) is None
