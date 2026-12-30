# SPDX-License-Identifier: Apache-2.0
"""formhp-peeroom-1029 (Befund 1): the peer's prefill transient is booked AND held, the ring's third blob is booked. CPU only.

formb190 (4cf36229e, boot_..._1029_114223) TP2, first 4065-token prefill chunk:
  fused_marlin_moe.py ``intermediate_cache13 = torch.empty(...)`` -> OutOfMemoryError: Tried to allocate 100.00 MiB ...
  93.44 MiB is free ... 1.30 GiB is reserved by PyTorch but unallocated
100 MiB = 2048 sub-chunk rows x top_k 10 x max(2 x 640, 2560) x 2 B: in the plan's peer transient post, but never HELD -- the
call asked the allocator for it at the spike. The ring post booked 2 blobs a row while the runtime holds 3 (raw l, Marlin l,
raw l + 1 prefetched; formhp_peer_cold.PEER_RING_BLOBS_PER_ROW, the count its own lender books).

Pinned (one file, plain pytest, never -n):
  * repro of the number: the plan's sub-chunk geometry gives exactly the 100.00 MiB of the OOM line, and the held scratch is
    the first two terms of the plan's own post (booked == held, never more);
  * the scratch hands out views of ONE buffer allocated at booking -- no allocation inside a window (mutant guard, danger
    direction: the spike allocates again), refuses by name what does not fit (rows / dtype / device / other stream);
  * the peer serve loop (WP11 rig, two peer threads) opens the scratch for every prefill window -- resident experts AND the cold
    share's apply -- and never for a decode window;
  * construct books it before the capture; FLLIPER_FORMHP_PEER_PF_BOOK=0 = the old per-call caches and the 2-blob ring post;
  * the plan's ring post equals the bytes the runtime's lender books for the wave (3 blobs).
"""

from __future__ import annotations

import inspect
import os
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")

import pytest  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))

from flliper.srt import formhp_plan as fp  # noqa: E402
from flliper.srt.layers.moe import formhp_peer_cold as PC  # noqa: E402
from flliper.srt.layers.moe import formhp_peer_scratch as S  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=40, suite="base-a-test-cpu")

MIB = float(1 << 20)
# formb190 geometry: FORMHP-PLAN post peer_runtime_gib "computed sub-chunk transient 155 MiB", Qwen3.8-Flash-Next config
ROWS, TOPK, HIDDEN, INTER = 2048, 10, 2560, 640


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_PEER_PF_BOOK", raising=False)
    yield


# ---------------------------------------------------------------------------------------------------------------------
# the number and the booking
# ---------------------------------------------------------------------------------------------------------------------
def test_repro_the_oom_line_is_cache13_of_one_sub_chunk():
    n13, n2 = S.cache_numels(ROWS, TOPK, HIDDEN, INTER)
    assert n13 * 2 / MIB == pytest.approx(100.00)  # "Tried to allocate 100.00 MiB"
    assert n2 * 2 / MIB == pytest.approx(25.0)


def test_the_held_scratch_is_what_the_plan_books_never_more():
    held = S.scratch_bytes(ROWS, TOPK, HIDDEN, INTER) / MIB
    post = fp.peer_prefill_transient_mib(ROWS, top_k=TOPK, hidden=HIDDEN, moe_intermediate=INTER)
    assert held == pytest.approx(125.0)
    assert held <= post  # booked == held: the scratch is the first two terms of the post (155 MiB), it adds nothing to the plan
    assert post - held == pytest.approx(30.0 + (ROWS * TOPK + 512 * 64) * 8 / MIB)  # io + align terms, unchanged


def test_the_plan_ring_post_equals_the_runtime_lenders_booking():
    eb = fp.EXPERT_LAYER_BYTES
    wave = PC.peer_wave()  # formhp-pfbal2-1031: the 3080s' own wave (default 64)
    lender_booked = PC.PEER_RING_BLOBS_PER_ROW * eb * wave / MIB  # PeerColdExecutor._lender's stand-in in-use bytes
    assert fp.peer_cold_ring_blobs() == PC.PEER_RING_BLOBS_PER_ROW == 3
    assert fp.peer_cold_ring_mib() == pytest.approx(lender_booked)


def test_the_peer_post_grows_by_exactly_the_third_blob(monkeypatch):
    on = fp.peer_runtime_measured_mib()
    monkeypatch.setenv("FLLIPER_FORMHP_PEER_PF_BOOK", "0")
    off = fp.peer_runtime_measured_mib()
    assert fp.peer_cold_ring_blobs() == 2
    assert on - off == pytest.approx(PC.peer_wave() * fp.EXPERT_LAYER_BYTES / MIB)


def test_the_prefetch_off_holds_two_blobs(monkeypatch):
    monkeypatch.setattr(PC, "_peer_prefetch_enabled", lambda: False)
    assert fp.peer_cold_ring_blobs() == 2


# ---------------------------------------------------------------------------------------------------------------------
# the scratch
# ---------------------------------------------------------------------------------------------------------------------
def _scratch(rows=8, topk=2, hidden=16, inter=4):
    return S.PeerPrefillScratch(rows, topk, hidden, inter, device="cpu")


def _inside(t, buf):
    a, b = buf.data_ptr(), buf.data_ptr() + buf.numel() * buf.element_size()
    return a <= t.data_ptr() and t.data_ptr() + t.numel() * t.element_size() <= b


def test_views_of_one_buffer_and_no_allocation_inside_the_window(monkeypatch):
    s = _scratch()
    n13, n2 = S.cache_numels(8, 2, 16, 4)
    monkeypatch.setattr(torch, "empty", lambda *a, **k: (_ for _ in ()).throw(AssertionError("allocated at the spike")))
    with s.active():
        c13, c2 = S.take_caches(n13, n2, torch.bfloat16, "cpu")
        small = S.take_caches(n13 // 2, n2 // 2, torch.bfloat16, "cpu")  # the final, shorter sub-chunk
    assert _inside(c13, s.buf) and _inside(c2, s.buf) and small is not None
    assert c13.data_ptr() + c13.numel() * 2 <= c2.data_ptr()  # cache2 never overlaps cache13
    assert c13.numel() == n13 and c2.numel() == n2
    assert s.stats == {"hits": 2, "misses": 0}


def test_outside_a_window_nothing_is_taken():
    s = _scratch()
    assert S.take_caches(1, 1, torch.bfloat16, "cpu") is None and S.current() is None
    with s.active():
        assert S.current() is s
    assert S.current() is None


@pytest.mark.parametrize("args,why", [
    ((10_000, 10_000, torch.bfloat16, "cpu"), "rows above the booked"),
    # nemochonk-1222: the booked rows, but a first cache the scratch was sized without (planned_marlin_call: the epilogue activation)
    ((10_000, 1, torch.bfloat16, "cpu"), "cache13 10000 above the booked"),
    ((1, 1, torch.float16, "cpu"), "dtype"),
    ((1, 1, torch.bfloat16, "meta"), "device"),
])
def test_what_does_not_fit_allocates_as_before_by_name(args, why, caplog):
    s = _scratch()
    with caplog.at_level("WARNING"), s.active():
        assert S.take_caches(*args) is None
        assert S.take_caches(*args) is None
    assert s.stats["misses"] == 2
    said = [r.getMessage() for r in caplog.records if "FORMHP-PEER-PFBOOK miss" in r.getMessage()]
    assert len(said) == 1 and why in said[0]


def test_a_capture_never_takes_the_scratch(monkeypatch):
    s = _scratch()
    monkeypatch.setattr(S, "_capturing", lambda: True)
    with s.active():
        assert S.take_caches(1, 1, torch.bfloat16, "cpu") is None


def test_the_scratch_stays_on_the_stream_of_its_first_take(monkeypatch):
    s = _scratch()
    key = {"v": 1}
    monkeypatch.setattr(S, "_stream_key", lambda dev: key["v"])
    with s.active():
        assert S.take_caches(1, 1, torch.bfloat16, "cpu") is not None
        key["v"] = 2
        assert S.take_caches(1, 1, torch.bfloat16, "cpu") is None


def test_the_marlin_calls_take_the_held_caches_first():
    from flliper.srt.layers.moe import formhp_moe_lean as lean
    from flliper.srt.layers.moe.fused_moe_triton import fused_marlin_moe as fm

    for fn in (fm.fused_marlin_moe_impl, lean.lean_marlin_moe):
        src = inspect.getsource(fn)
        assert "_take_caches(" in src, fn.__name__
        assert src.index("_take_caches(") < src.index("intermediate_cache13 = torch.empty("), fn.__name__


# ---------------------------------------------------------------------------------------------------------------------
# booking at construction
# ---------------------------------------------------------------------------------------------------------------------
def test_book_holds_the_scratch_and_names_it():
    peer, lines = types.SimpleNamespace(pf_scratch=None), []
    s = S.book_peer_scratch(peer, device="cpu", rows=8, top_k=2, hidden=16, moe_intermediate=4, emit=lines.append)
    assert peer.pf_scratch is s and s is not None
    assert len(lines) == 1 and "FORMHP-PEER-PFBOOK held" in lines[0] and "booked AND held" in lines[0]


def test_switch_off_is_the_old_per_call_path(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_PEER_PF_BOOK", "0")
    assert S.peer_pf_book_enabled() is False
    peer, lines = types.SimpleNamespace(pf_scratch=None), []
    assert S.book_peer_scratch(peer, device="cpu", rows=8, top_k=2, hidden=16, moe_intermediate=4, emit=lines.append) is None
    assert peer.pf_scratch is None and "off" in lines[0]


def test_env_switch_default_on():
    assert S.peer_pf_book_enabled() is True


def test_intermediate_from_the_marlin_arena():
    blk = types.SimpleNamespace(w2=torch.empty(3, 40, 8))  # N = w2.shape[1] * 16, as fused_marlin_moe reads it
    experts = types.SimpleNamespace(arenas=types.SimpleNamespace(blocks={0: blk}))
    assert S.moe_intermediate_of(experts) == 640
    assert S.moe_intermediate_of(object()) == 0


def test_construct_books_before_the_peer_graph_capture():
    from flliper.srt import formhp_construct as fc

    src = inspect.getsource(fc.construct_rank)
    assert "book_peer_scratch(" in src
    assert src.index("book_peer_scratch(") < src.index("attach_peer_graph(parts.peer")


# ---------------------------------------------------------------------------------------------------------------------
# the serve loop opens it for prefill windows only (WP11 rig: host + two peer threads)
# ---------------------------------------------------------------------------------------------------------------------
class _Seen:
    def __init__(self, inner, log):
        self.inner, self.log = inner, log

    def __call__(self, layer, h, slots, weights):
        self.log.append((int(h.shape[0]), S.current()))
        return self.inner(layer, h, slots, weights)


def test_the_peer_serve_loop_opens_the_scratch_for_prefill_windows_only():
    import test_formhp_peercold_1026 as pct
    import test_formhp_worker_forward_wp11 as wp11

    rig = wp11.Rig()
    try:
        _stream, _sh, _lines = pct._wire(rig)
        rig.host.prefillclock.emit = lambda line: None
        seen, cold_seen = {1: [], 2: []}, {1: [], 2: []}
        for rank, peer in rig.peers.items():
            peer.pf_scratch = _scratch()
            peer.experts = _Seen(peer.experts, seen[rank])
            inner = peer.cold.stager

            def stager(layer, rows, inner=inner, log=cold_seen[rank]):
                apply, n, nb = inner(layer, rows)

                def seen_apply(h, slots, w):
                    log.append(S.current())
                    return apply(h, slots, w)

                return seen_apply, n, nb

            peer.cold.stager = stager
        rig.forward(12)  # prefill: T > 4 decode rows, two sub-chunks -- checked against the dense reference
        n_pf = {r: len(seen[r]) for r in seen}
        rig.forward(3)   # decode
    finally:
        rig.close()
    assert rig.errors == []
    for rank, peer in rig.peers.items():
        pf, dec = seen[rank][: n_pf[rank]], seen[rank][n_pf[rank]:]
        assert pf and all(cur is peer.pf_scratch for _rows, cur in pf), (rank, pf[:3])
        assert dec and all(cur is None for _rows, cur in dec), (rank, dec[:3])
        assert cold_seen[rank] and all(cur is peer.pf_scratch for cur in cold_seen[rank])
    assert S.current() is None
