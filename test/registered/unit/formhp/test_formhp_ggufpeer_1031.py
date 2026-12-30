# SPDX-License-Identifier: Apache-2.0
"""formhp-ggufpeer-1031: the live-lane MMVQ of the GGUF decode-size tier calls. CPU only (no card): the routing / verdict / gate logic with
fake kernels, the finite-scale test data of every type, the kernel source facts the shim rests on.

Why the kernel exists: formb228 (GGUF 35.5 ms/round at bs1 vs NVFP4 20.0) -- the host (5090) GGUF tier is the critical path (peers 28 %
busy, host_tier_ms 20.1 of the round, ~151 us fixed + 7.2 us per expert per layer against ~1.3 us of weight bytes), not the 3080 peers.
llama.cpp's mmvq loop (vecdotq.cuh vec_dot_*_q8_1, one warp per output row and lane) over a compacted live-lane list is the decode-size
kernel; the card's load-time self-test compares it with the old kernel (value + cold-weight time) and serves a size only if it is faster.

What is pinned:
* ``compare``: ok / bad / nodata, the finite pattern, the all-zero reference;
* ``synth_weights``: every type's fp16 scale fields finite (so the check is not NaN-vs-NaN), the shape;
* ``mv_race``: a faster-and-equal kernel serves up to the largest passing size, a slow one is off, a wrong one is off (named), a size that
  fails stops the walk, a raising kernel is off;
* ``_mv_run``: the kernel serves exactly the (card, type, form, size) the verdict names, never a shape it cannot take, the Notaus
  (FLLIPER_FORMHP_GGUF_LIVE_MMVQ=0) restores the old kernels, a raising launch switches it off and the old kernel serves;
* ``_any_mmq`` / ``_mul_mat_id`` wiring; the kernel source: the mmvq loop of llama.cpp's mul_mat_vec_q_moe, the live-lane compaction.
One file, plain pytest, never -n.
"""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pathlib  # noqa: E402
import re  # noqa: E402
from types import SimpleNamespace  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.jit_kernel import gguf_llama_mmq as gl  # noqa: E402
from flliper.srt.expfmt.kernel_impl import gguf_arena as ga  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

IQ3_S, IQ4_NL, Q8_0, IQ4_XS = 21, 20, 8, 23
CUH = pathlib.Path(gl.__file__).resolve().parent / "csrc" / "gguf_llama_mmq" / "gguf_llama_mmq.cuh"


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.delenv(gl.MV_ENV, raising=False)
    gl.reset_state()
    yield
    gl.reset_state()


def _ok_rec(tmax=48, kind="mmvq"):
    return {"verdict": "ok", "tmax": tmax, "us": {}, "win": {8: kind, 48: kind} if tmax >= 48 else {8: kind}}


# ---------------------------------------------------------------------------------------------------------------------------
# compare
# ---------------------------------------------------------------------------------------------------------------------------
def test_compare_states():
    a = torch.randn(16, 8)
    assert gl.compare(IQ3_S, a, a.clone(), None)[0] == "ok"
    assert gl.compare(IQ3_S, a * 1.5, a, None)[0] == "bad"
    assert gl.compare(IQ3_S, a + 1e-6 * a.abs(), a, None)[0] == "ok"
    z = torch.zeros(4, 4)
    assert gl.compare(IQ3_S, z, z, None)[0] == "nodata"
    live = torch.zeros(16, dtype=torch.bool)
    assert gl.compare(IQ3_S, a, a, live)[0] == "nodata"
    n = a.clone()
    n[0, 0] = float("nan")
    assert gl.compare(IQ3_S, n, a, None)[0] == "bad"
    # only the live rows are compared: a wrong dead row is not looked at
    w = a.clone()
    w[3] = 99.0
    live = torch.ones(16, dtype=torch.bool)
    live[3] = False
    assert gl.compare(IQ3_S, w, a, live)[0] == "ok"


def test_verify_still_keeps_its_verdict_contract():
    a = torch.randn(8, 8)
    assert gl.verify(IQ3_S, a, a.clone(), None, form="token") is True
    assert gl.verdict(IQ3_S) == "ok"
    assert gl.verify(IQ4_NL, a * 2, a, None, form="token") is False
    assert gl.verdict(IQ4_NL) != "ok"
    z = torch.zeros(4, 4)
    assert gl.verify(Q8_0, z, z, None) is True and gl.verdict(Q8_0) is None  # no data: no verdict


# ---------------------------------------------------------------------------------------------------------------------------
# the self-test data
# ---------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("t", sorted(gl.SCALE_FIX))
def test_synth_weights_have_finite_scales(t):
    qk, bb = gl.TYPES[t]
    cols = 2 * 256 if qk == 256 else 4 * qk
    w = gl.synth_weights(t, 3, 5, cols, torch.device("cpu"))
    assert w.dtype == torch.uint8 and tuple(w.shape) == (3, 5, (cols // qk) * bb)
    blocks = w.view(3, 5, cols // qk, bb)
    for off in gl.SCALE_FIX[t]:
        sc = blocks[..., off:off + 2].contiguous().view(torch.float16)
        assert bool(torch.isfinite(sc).all()) and float(sc.abs().max()) > 0.0


def test_every_type_with_a_scale_fix_is_a_module_type():
    assert set(gl.SCALE_FIX) <= set(gl.TYPES)


# ---------------------------------------------------------------------------------------------------------------------------
# the race (load-time gate) with fake kernels
# ---------------------------------------------------------------------------------------------------------------------------
def _fake_pair(wrong=False, raises=False):
    def old(x, w, ids, ids_live, rows, form):
        return torch.ones(int(ids.shape[0]) * int(ids.shape[1]), rows)

    def new(x, w, ids, ids_live, rows, form):
        if raises:
            raise RuntimeError("boom")
        return old(x, w, ids, ids_live, rows, form) * (1.7 if wrong else 1.0)

    return old, new


def _timer(monkeypatch, plan):
    """Fake timings: ``plan`` = microseconds popped in call order (per size: the old kernel, then each candidate that passed its value check)."""
    seq = list(plan)
    monkeypatch.setattr(ga, "_mv_time_us", lambda fn, dev, flush, **k: (fn(), seq.pop(0))[1])


CPU = torch.device("cpu")


def test_race_faster_at_every_size_serves_all(monkeypatch):
    _timer(monkeypatch, [100, 50, 200, 120])
    old, new = _fake_pair()
    r = ga.mv_race(IQ4_NL, "token", CPU, old_fn=old, cands={"mmvq": new})
    assert r["verdict"] == "ok" and r["tmax"] == 48 and set(r["us"]) == {8, 48} and r["win"] == {8: "mmvq", 48: "mmvq"}


def test_race_picks_the_faster_candidate_per_size(monkeypatch):
    # T=8: old 100, mmvq 40, mmq 60 -> mmvq; T=48: old 200, mmvq 190 (over the gate 0.95 x 200), mmq 120 -> mmq
    _timer(monkeypatch, [100, 40, 60, 200, 190, 120])
    old, new = _fake_pair()
    r = ga.mv_race(IQ4_NL, "token", CPU, old_fn=old, cands={"mmvq": new, "mmq": new})
    assert r["win"] == {8: "mmvq", 48: "mmq"} and r["tmax"] == 48


def test_race_slow_at_the_second_size_serves_only_the_first(monkeypatch):
    _timer(monkeypatch, [100, 50, 200, 210])
    old, new = _fake_pair()
    r = ga.mv_race(IQ4_NL, "lane", CPU, old_fn=old, cands={"mmvq": new})
    assert r["verdict"] == "ok" and r["tmax"] == 8 and r["win"] == {8: "mmvq"}


def test_race_slow_at_the_first_size_is_off(monkeypatch):
    _timer(monkeypatch, [100, 99])
    old, new = _fake_pair()
    r = ga.mv_race(IQ3_S, "token", CPU, old_fn=old, cands={"mmvq": new})
    assert r["tmax"] == 0 and "slower than the old kernel" in r["verdict"]


def test_race_wrong_values_are_off_and_named(monkeypatch):
    _timer(monkeypatch, [100, 100])
    old, new = _fake_pair(wrong=True)
    r = ga.mv_race(IQ3_S, "token", CPU, old_fn=old, cands={"mmvq": new})
    assert r["tmax"] == 0 and "value check bad at T=8" in r["verdict"]


def test_race_a_wrong_candidate_does_not_stop_a_right_one(monkeypatch):
    _timer(monkeypatch, [100, 30, 200, 90])
    old, good = _fake_pair()
    _, bad = _fake_pair(wrong=True)
    r = ga.mv_race(IQ3_S, "token", CPU, old_fn=old, cands={"mmq": bad, "mmvq": good})
    assert r["win"] == {8: "mmvq", 48: "mmvq"} and "mmq" in r["dead"]


def test_race_a_raising_candidate_is_off_and_named(monkeypatch):
    _timer(monkeypatch, [100])
    old, new = _fake_pair(raises=True)
    r = ga.mv_race(Q8_0, "token", CPU, old_fn=old, cands={"mmvq": new})
    assert r["tmax"] == 0 and "raised RuntimeError" in r["verdict"]


def test_race_geometry_is_the_nf_tier_call():
    assert ga._mv_geometry(IQ3_S, "token") == (1280, 2560)
    assert ga._mv_geometry(IQ4_NL, "lane") == (2560, 640)  # qk 32 divides I = 640
    assert ga._mv_geometry(IQ3_S, "lane") == (1280, 2560)  # qk 256 does not: the K = 2560 stand-in
    assert ga._mv_geometry(Q8_0, "lane") == (2560, 640)


# ---------------------------------------------------------------------------------------------------------------------------
# the per-call take
# ---------------------------------------------------------------------------------------------------------------------------
class _Fake:
    def __init__(self):
        self.calls = []

    def live_lanes(self, ids, num_slots, type_id):
        self.calls.append(("live", tuple(ids.shape)))
        return torch.zeros(1 + ids.numel(), dtype=torch.int32)

    def gemv(self, x, w, ids, lanes, type_id, lane_rows):
        self.calls.append(("gemv", bool(lane_rows)))
        return torch.full((int(ids.shape[0]) * int(ids.shape[1]), int(w.shape[1])), 3.0)

    def route(self, ids, num_slots, type_id):
        self.calls.append(("route", tuple(ids.shape)))
        return torch.zeros(4, dtype=torch.int32)

    def gemm(self, x, w, rt, type_id, tokens, top_k, lane_rows):
        self.calls.append(("gemm", bool(lane_rows)))
        return torch.full((int(tokens) * int(top_k), int(w.shape[1])), 5.0)


def _setup(monkeypatch, tmax=48, forms=("token", "lane"), t=IQ4_NL, kind="mmvq"):
    fake = _Fake()
    monkeypatch.setattr(gl, "live_lanes", fake.live_lanes)
    monkeypatch.setattr(gl, "gemv", fake.gemv)
    monkeypatch.setattr(gl, "route", fake.route)
    monkeypatch.setattr(gl, "gemm", fake.gemm)
    for f in forms:
        gl.mv_record(t, f, _ok_rec(tmax, kind))
    return fake


def _call(t=IQ4_NL, T=8, K=10, rows=4, cols=64, form="token", strided=False):
    qk, bb = gl.TYPES[t]
    rb = (cols // qk) * bb
    w = torch.zeros(6, rows, rb, dtype=torch.uint8)
    ids = torch.randint(0, 6, (T, K), dtype=torch.int32)
    ids_live = torch.where(torch.rand(T, K) < 0.5, ids, torch.full_like(ids, -1)).contiguous()
    rt = ga._Routing(ids, 6, ids_live)
    x = torch.zeros(T * K if form == "lane" else T, cols)
    return x, w, t, rows, (1 if form == "lane" else K), (T * K if form == "lane" else T), rt


def test_run_serves_the_named_form_and_size(monkeypatch):
    fake = _setup(monkeypatch)
    y = ga._mv_run(*_call(form="token"), False)
    assert y is not None and float(y[0, 0]) == 3.0
    assert ("gemv", False) in fake.calls
    y = ga._mv_run(*_call(form="lane"), False)
    assert y is not None and ("gemv", True) in fake.calls
    # the lane list is built once per tier call and shared by the GEMMs
    x, w, t, rows, k, tok, rt = _call(form="token")
    fake.calls.clear()
    ga._mv_run(x, w, t, rows, k, tok, rt, False)
    ga._mv_run(x, w, t, rows, k, tok, rt, False)
    assert [c for c in fake.calls if c[0] == "live"] == [("live", (8, 10))]


def test_run_takes_the_mmq_winner_over_a_guarded_or_aligned_stack(monkeypatch):
    fake = _setup(monkeypatch, kind="mmq", t=IQ4_NL)
    x, w, t, rows, k, tok, rt = _call(t=IQ4_NL, cols=256)  # K a whole MMQ step: no guard needed
    y = ga._mv_run(x, w, t, rows, k, tok, rt, False)
    assert y is not None and float(y[0, 0]) == 5.0 and ("gemm", False) in fake.calls and ("route", (8, 10)) in fake.calls
    # K = 640: the MMQ step reads past the row -> only over a guarded stack, else the call keeps the old kernel
    x, w, t, rows, k, tok, rt = _call(t=IQ4_NL, cols=640)
    assert ga._mv_run(x, w, t, rows, k, tok, rt, False) is None
    g = ga.guard_rows(IQ4_NL, 640)
    assert g > 0
    wg = ga.alloc_slots(6, rows, w.shape[2], g, torch.device("cpu"))
    assert ga._mv_run(x, wg, t, rows, k, tok, rt, False) is not None
    # the MMVQ winner needs no guard
    fake = _setup(monkeypatch, kind="mmvq", t=IQ4_NL)
    assert ga._mv_run(x, w, t, rows, k, tok, rt, False) is not None


def test_kind_follows_the_smallest_size_that_covers_the_call(monkeypatch):
    gl.mv_record(IQ4_NL, "token", {"verdict": "ok", "tmax": 48, "us": {}, "win": {8: "mmvq", 48: "mmq"}})
    assert gl.mv_kind(IQ4_NL, "token", 1, 10) == "mmvq" and gl.mv_kind(IQ4_NL, "token", 8, 10) == "mmvq"
    assert gl.mv_kind(IQ4_NL, "token", 9, 10) == "mmq" and gl.mv_kind(IQ4_NL, "token", 48, 10) == "mmq"
    assert gl.mv_kind(IQ4_NL, "token", 49, 10) is None
    assert gl.mv_kind(IQ4_NL, "lane", 8, 10) is None


def test_run_refuses_what_the_verdict_does_not_cover(monkeypatch):
    _setup(monkeypatch, tmax=8, forms=("token",))
    assert ga._mv_run(*_call(T=16), False) is None  # above tmax
    assert ga._mv_run(*_call(form="lane"), False) is None  # form without a verdict
    assert ga._mv_run(*_call(t=IQ3_S, cols=256), False) is None  # type without a verdict
    assert ga._mv_run(*_call(T=120, K=10), False) is None  # more lanes than the compaction block
    assert ga._mv_run(*_call(T=8), False) is not None


def test_run_refuses_a_shape_the_kernel_cannot_take(monkeypatch):
    _setup(monkeypatch, t=IQ3_S, forms=("token",))
    x, w, t, rows, k, tok, rt = _call(t=IQ3_S, cols=512)
    assert ga._mv_run(x, w, t, rows, k, tok, rt, False) is not None
    x2 = torch.zeros(8, 512 - 32)  # K not a whole number of IQ3_S blocks
    assert ga._mv_run(x2, w, t, rows, k, tok, rt, False) is None
    wnc = w.transpose(1, 2)  # rows not contiguous
    assert ga._mv_run(x, wnc, t, rows, k, tok, rt, False) is None


def test_notaus_restores_the_old_kernels(monkeypatch):
    fake = _setup(monkeypatch)
    monkeypatch.setenv(gl.MV_ENV, "0")
    assert ga.mv_on() is False
    assert ga._mv_run(*_call(), False) is None and fake.calls == []
    assert gl.mv_ok(IQ4_NL, "token", 8, 10) is False and gl.mv_serving() is False


def test_a_raising_launch_switches_the_form_off_and_the_old_kernel_serves(monkeypatch):
    _setup(monkeypatch)

    def boom(*a, **k):
        raise RuntimeError("launch refused")

    monkeypatch.setattr(gl, "gemv", boom)
    assert ga._mv_run(*_call(form="token"), False) is None
    assert gl.mv_ok(IQ4_NL, "token", 8, 10) is False
    assert gl.mv_ok(IQ4_NL, "lane", 8, 10) is True  # the other form keeps its verdict
    assert "launch refused" in gl.mv_state()["verdict"][next(k for k in gl.mv_state()["verdict"] if k[2] == "token")]["verdict"]


def test_mul_mat_id_takes_the_mv_result_before_the_prefill_kernels(monkeypatch):
    _setup(monkeypatch)
    monkeypatch.setattr(ga, "_llama_mmq_take", lambda *a, **k: (_ for _ in ()).throw(AssertionError("MMQ consulted")))
    monkeypatch.setattr(ga, "_mul_mat_id_old", lambda *a, **k: (_ for _ in ()).throw(AssertionError("old kernel consulted")))
    x, w, t, rows, k, tok, rt = _call(form="token")
    y = ga._mul_mat_id(x, w, t, rows, k, tok, rt)
    assert float(y[0, 0]) == 3.0


def test_mul_mat_id_falls_through_without_a_verdict(monkeypatch):
    got = []
    monkeypatch.setattr(ga, "_llama_mmq_take", lambda *a, **k: False)
    monkeypatch.setattr(ga, "_mul_mat_id_old", lambda *a, **k: got.append("old") or torch.zeros(1))
    ga._mul_mat_id(*_call())
    assert got == ["old"]


def test_any_mmq_counts_the_mv_kernel_for_a_masked_call(monkeypatch):
    _setup(monkeypatch, t=IQ4_NL)
    blk = SimpleNamespace(hidden=64, inter=64, w13=object(), t1=IQ4_NL, t2=IQ4_NL, t3=IQ4_NL, num_experts=6)
    assert ga._any_mmq(blk, 8, 10, masked=True) is True
    assert ga._any_mmq(blk, 8, 10, masked=False) in (True, False)  # unmasked: the old rule decides
    monkeypatch.setenv(gl.MV_ENV, "0")
    assert ga.mv_take_any(blk, 8, 10) is False


def test_selftest_without_a_card_does_nothing():
    ga.mv_selftest(IQ4_NL)
    assert gl.mv_state()["verdict"] == {}


def test_lane_form_is_the_lane_row_form():
    x, w, t, rows, k, tok, rt = _call(form="lane")
    assert ga.mv_form(x, rt) == "lane"
    x, w, t, rows, k, tok, rt = _call(form="token")
    assert ga.mv_form(x, rt) == "token"


# ---------------------------------------------------------------------------------------------------------------------------
# kernel source facts
# ---------------------------------------------------------------------------------------------------------------------------
def test_kernel_source_is_the_mmvq_loop_with_a_live_lane_list():
    s = CUH.read_text()
    # llama.cpp mul_mat_vec_q_moe's loop, verbatim in structure
    assert "for (int kbx = threadIdx.x / (qi_ / vdr); kbx < blocks_per_row; kbx += blocks_per_iter)" in s
    assert "const int kby = kbx * (qk_ / QK8_1);" in s
    assert "const int kqs = vdr * (threadIdx.x % (qi_ / vdr));" in s
    assert "constexpr int blocks_per_iter = vdr * 32 / qi_;" in s
    assert "warp_reduce_sum<32>(tmp)" in s
    # the activations are quantised by llama.cpp's own q8_1 kernel, the dots are the vendored vecdotq ones
    assert "quantize_row_q8_1_cuda(" in s
    for name in ("iq3_s", "iq4_nl", "iq4_xs", "q8_0"):
        assert f"vec_dot_{name}_q8_1(vx, y, kbx, iqs)" in s
    # dead lanes: compaction by ballot, one launch; the gemv grid walks the list
    assert "__ballot_sync" in s and "for (int j = blockIdx.y; j < n_live; j += gridDim.y)" in s


def test_kernel_vdr_table_matches_upstream_for_every_module_type():
    s = CUH.read_text()
    vendored = (CUH.parent / "ggml" / "src" / "ggml-cuda" / "vecdotq.cuh").read_text()
    names = {2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0", 10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K",
             16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS", 20: "IQ4_NL", 21: "IQ3_S", 22: "IQ2_S", 23: "IQ4_XS"}
    for t, n in names.items():
        assert f"case GGML_TYPE_{n}: return VDR_{n}_Q8_1_MMVQ;" in s, n
        assert re.search(rf"#define VDR_{n}_Q8_1_MMVQ\s+\d", vendored), n
        assert f"case GGML_TYPE_{n}: return vec_dot_{n.lower() if not n.endswith('_K') else n[:-1].lower() + 'K'}_q8_1(vx, y, kbx, iqs);" in s, n
    assert "case GGML_TYPE_IQ1_S: return vec_dot_iq1_s_q8_1(vx, y, kbx, iqs);" in s  # upstream's default vdr 1


def test_switch_defaults_on_and_registered():
    from flliper.srt.environ import envs

    assert envs.FLLIPER_FORMHP_GGUF_LIVE_MMVQ.get() is True
    assert gl.mv_env_on() is True and ga.mv_on() is True
