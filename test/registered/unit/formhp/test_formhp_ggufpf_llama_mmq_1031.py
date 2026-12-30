# SPDX-License-Identifier: Apache-2.0
"""formhp-ggufpf-1031: llama.cpp's MoE MMQ for the Form B GGUF tier call at prefill sizes -- vendoring, dispatch, real-data check, price.

The GGUF tier call ran its mul_mat_id with the PR #36122 / vLLM moe_q kernels (dp4a, 4 assignments x 32 rows per CTA). formb225
GGUF ``FORMHP-PREFILLCLOCK rank=0 round=1 tokens=3008 host_tier_ms=1021.6`` against NVFP4 10752-row rounds at 114-162 ms on the
same 5090 (~27x per row). jit_kernel/gguf_llama_mmq.py builds llama.cpp's mmq.cuh (0ec4027a2a, MIT, vendored byte-identical) per
ggml type; gguf_arena._mul_mat_id takes it for eager prefill-size calls and checks it once per card and type against the old
kernel on the real data. What is pinned here (CPU only, no card):

* the vendored tree is byte-identical to the pinned llama.cpp revision (sha256), LICENSE present;
* the type table (values / bytes per block) equals gguf_types (the engine's ggml block geometry);
* the dispatch rule: env switch, built + not failed, never in a capture (decode / graph windows unchanged), prefill sizes only,
  K and the expert stride whole blocks;
* the first call per (card, type) runs the old kernel beside it and keeps the module only if the live lanes agree -- a mismatch
  returns the OLD result and switches the module off for that card / type (mutant: skip the check -> fails);
* dead lanes (-1) are excluded from the comparison (their rows are unwritten by both families);
* the planner books the stream-k fixup bound only while the module may serve (price key carries it).

The kernels themselves are compiled for sm_86 and sm_120 by test_formhp_ggufpf_llama_mmq_compile_1031.py. One file, plain pytest, never -n.
"""

from __future__ import annotations

import hashlib
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pathlib  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.jit_kernel import gguf_llama_mmq as gl  # noqa: E402
from flliper.srt import formhp_expert_format as E  # noqa: E402
from flliper.srt.expfmt.formats import gguf_types as gt  # noqa: E402
from flliper.srt.expfmt.kernel_impl import gguf_arena as ga  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

ROOT = pathlib.Path(gl.__file__).resolve().parent / "csrc" / "gguf_llama_mmq"

#: ggml-org/llama.cpp 0ec4027a2a0183de87c007069adddc06e665f7de (2026-10-30), the files the launcher's TU includes (nvcc -M)
PINS = {
    "LICENSE": "94f29bbed6a22c35b992c5c6ebf0e7c92f13b836b90f36f461c9cf2f0f1d010d",
    "ggml/include/ggml-alloc.h": "d114067f9099c4a0e2bbc0625c676d4894d9cf0ea27168ee072c7de0e71bb51d",
    "ggml/include/ggml-backend.h": "6926bee0487ed349cce290466bbd4b24e2f9af2758f6fac3cd77adef3a421799",
    "ggml/include/ggml-cuda.h": "9cbfcea49f6da4d07f41dc22fa8dbf870825faaa2a68e34e65fe30ea6c41e042",
    "ggml/include/ggml.h": "61d3ab0de171dc5c5d2b8d627c1d59224c28fc1b759d5a4a24c7d122f9f11b91",
    "ggml/include/gguf.h": "e56714aab702e5ce62ee587a409643c08f7e93e8fbb77f48ef7cc85075f96fa4",
    "ggml/src/ggml-common.h": "0061131b615c5721fc88a78feeb22c1f8c450f1c2646a317d80796a653bf595c",
    "ggml/src/ggml-cuda/common.cuh": "37f3dac063d6319d2ed99aba4ba3b38bc61713544389af53d4fa1b4cd8fbf135",
    "ggml/src/ggml-cuda/mma.cuh": "86e43e369ebea395bb7f7bf7abea3fb8edd407238ca1d983c4d913f30f1e8ad1",
    "ggml/src/ggml-cuda/mmid.cu": "41b1c571da649b80f438e9ee7ded5cebc035cd0003a152ce81fb54462c3cab5b",
    "ggml/src/ggml-cuda/mmid.cuh": "236962648e49c0faa2d76f505c781e36a99c833b27ff3a871111d9de135803ed",
    "ggml/src/ggml-cuda/mmq-config-ampere.cuh": "6de9336a6c2f65c0ad83cbe9303dcd03e8cbb6185d15346133a31421000f6408",
    "ggml/src/ggml-cuda/mmq-config-blackwell.cuh": "8bec1e65a3a2a58fab1f406225f6ba2f1a4c38a19793dfa255baff69bc044d70",
    "ggml/src/ggml-cuda/mmq-config-cdna.cuh": "314eeb8453834723d5224012f692f70673f86ecc42d2b6d6f2005a0fad124dbc",
    "ggml/src/ggml-cuda/mmq-config-gcn.cuh": "f669a723fc19d1e650de33a2852a10472a5773b0c8a3cd5b96662bc4fe6ebfe3",
    "ggml/src/ggml-cuda/mmq-config-pascal-dp4a.cuh": "67a93b6d26d3e16e77fd285dd77e7cca7848fb0b0d68897c2ff1e8cc47102263",
    "ggml/src/ggml-cuda/mmq-config-pascal-older.cuh": "48bae44f1f0e667fa02fb898859eb18c03961bdbadf53c1e22d98801ed70affe",
    "ggml/src/ggml-cuda/mmq-config-rdna2.cuh": "758be2a33b89018841f432c15cd63009ad212d71eae888a04b4535cb64941aa7",
    "ggml/src/ggml-cuda/mmq-config-rdna3-5.cuh": "0b6298eb94c563d3f81f345331fe8bfc2ec79c11ea2162d88dfcfaf403c9d53b",
    "ggml/src/ggml-cuda/mmq-config-rdna3.cuh": "a1ac4f4fa799f2fb200ead23f3403bb0f729d41109b8967c6d76216768aae0cf",
    "ggml/src/ggml-cuda/mmq-config-rdna4.cuh": "e40c9c5fe85607db07ae351dd6ca13c92caaa238e2a62d5134877d9fbcb5c645",
    "ggml/src/ggml-cuda/mmq-load-tiles.cuh": "c17216917108e4f4e39bd6d747f3b7c0166a8935e8f4d57c8a4ae6b5b3a4c105",
    "ggml/src/ggml-cuda/mmq-vec-dot.cuh": "c038cf45ca87552e8c7c81f71f8c908c7d07460a55a571522abd562640c692b3",
    "ggml/src/ggml-cuda/mmq.cuh": "724a24512bace8b23924ed76a667c4259199cbb5d144a9494dd7aded376cf74f",
    "ggml/src/ggml-cuda/quantize.cu": "ff7a578d98937554775931f696e25d171eec9d763c445115fc6ef0b119601a0a",
    "ggml/src/ggml-cuda/quantize.cuh": "112e190a096e1fa68d4c72ca2a450cb202586e3f2919c884f3e3316a8d5c57cd",
    "ggml/src/ggml-cuda/unary.cuh": "a8c7e041000ba4e90b37842a3d21003a6d4f83808a118bcb96f86c183ba84e52",
    "ggml/src/ggml-cuda/vecdotq.cuh": "5e6882fe30b86f2f1ba294542ec88866c962e8f90500d4e035882eff3942f975",
    "ggml/src/ggml-cuda/vendors/cuda.h": "e7847065d5d741f892d2f1f7aaaa8f418a41e3b983d1e6f09010055d4d1c38d1",
    "ggml/src/ggml-impl.h": "c84c8f9e3c246504602f5cd388ba54e36691e46bf150e4d70ae857bb823c985f",
}


def test_vendored_tree_is_byte_identical_and_complete():
    for rel, sha in PINS.items():
        p = ROOT / rel
        assert p.is_file(), rel
        assert hashlib.sha256(p.read_bytes()).hexdigest() == sha, f"{rel} differs from llama.cpp 0ec4027a2a"
    extra = sorted(str(p.relative_to(ROOT)) for p in (ROOT / "ggml").rglob("*") if p.is_file())
    assert extra == sorted(k for k in PINS if k.startswith("ggml/")), "a vendored file without a pin (or a pin without a file)"
    assert (ROOT / "LICENSE").read_text().startswith("MIT License")


def test_launcher_carries_provenance_and_the_dead_lane_rule():
    src = (ROOT / "gguf_llama_mmq.cuh").read_text()
    assert "0ec4027a2a0183de87c007069adddc06e665f7de" in src
    assert "INT_MAX" in src and "write_inverse=*/false" in src  # dead lanes never counted below an expert; no scatter dedup
    assert "mul_mat_q_case<FLLIPER_LLAMA_MMQ_GGML_TYPE, GGML_PREC_Q8>" in src


def test_type_table_equals_the_engine_block_geometry():
    for t, (qk, bb) in gl.TYPES.items():
        assert gt.row_bytes(t, qk) == bb, f"ggml type {t}"
    # the NF checkpoint's types are all served
    for t in (8, 20, 21, 23):  # Q8_0, IQ4_NL, IQ3_S, IQ4_XS
        assert t in gl.TYPES


def test_shape_rule():
    assert gl.shape_ok(21, 128, 2560, 1280 * 2560 // 256 * 110)
    assert not gl.shape_ok(21, 127, 2560, 0)  # decode / verify sizes keep their kernels
    assert not gl.shape_ok(21, gl.MAX_TOKENS + 1, 2560, 0)  # the helper's shared memory
    assert not gl.shape_ok(23, 4096, 640, 0)  # IQ4_XS (256 per block) cannot take K = 640
    # formhp-review5-1031: IQ4_NL / Q8_0 (32 per block) at K = 640 -- 20 blocks in K steps of 8: the last step reads 4 blocks past
    # every row (llama.cpp pads the tensor tail, a Form B slot stack does not) -> the old kernel (mutant "blocks only" -> fails)
    assert not gl.shape_ok(20, 4096, 640, 0) and not gl.shape_ok(8, 4096, 640, 0)
    assert gl.shape_ok(20, 4096, 2560, 0) and gl.shape_ok(8, 4096, 2560, 0)  # the gate / up K = H: whole steps
    assert not gl.shape_ok(8, 4096, 2560, 35)  # an expert stride that is no whole number of Q8_0 blocks
    assert not gl.shape_ok(99, 4096, 2560, 0)


@pytest.fixture
def fake(monkeypatch):
    for env in ("FLLIPER_FORMHP_GGUF_LLAMA_MMQ",):
        monkeypatch.delenv(env, raising=False)
    gl.reset_state()
    calls = {"gemm": 0, "old": 0, "route": 0}
    out = {}

    monkeypatch.setattr(gl, "ready", lambda t: gl._VERDICT.get((gl._dev(), int(t))) in (None, "ok"))

    def route(ids, E_, t):
        calls["route"] += 1
        return torch.zeros(1, dtype=torch.int32)

    def gemm(x, w, rt, t, T, K, lane_rows):
        calls["gemm"] += 1
        out["lane_rows"] = lane_rows
        return out["new"].clone()

    def old(x, w, t, rows, top_k, tokens, rt, strided=False):
        calls["old"] += 1
        return out["ref"].clone()

    monkeypatch.setattr(gl, "route", route)
    monkeypatch.setattr(gl, "gemm", gemm)
    monkeypatch.setattr(ga, "_mul_mat_id_old", old)
    yield calls, out
    gl.reset_state()


def _call(T=256, K=4, rows=8, cols=256, t=21, dead=True, lane=False):
    ids = torch.randint(0, 6, (T, K), dtype=torch.int32)
    live = ids.clone()
    if dead:
        live[:, 1] = -1
    rt = ga._Routing(ids, 6, live if dead else None)
    x = torch.randn(T * K if lane else T, cols)
    qk, bb = gl.TYPES[t]
    w = torch.zeros((6, rows, cols // qk * bb), dtype=torch.uint8)
    return ga._mul_mat_id(x, w, t, rows, 1 if lane else K, T * K if lane else T, rt, False), rt


def test_first_call_checks_against_the_old_kernel_and_keeps_the_module(fake):
    calls, out = fake
    ref = torch.randn(256 * 4, 8)
    new = ref * (1 + 1e-5)
    new.view(256, 4, 8)[:, 1] = float("nan")  # the dead lane's rows: unwritten garbage, excluded from the check
    out["ref"], out["new"] = ref, new
    y, rt = _call()
    assert calls == {"gemm": 1, "old": 1, "route": 1}
    assert gl.verdict(21) == "ok"
    assert y.data_ptr() != ref.data_ptr() and torch.equal(torch.nan_to_num(y), torch.nan_to_num(new))  # the module's result serves
    y2, _ = _call()  # verified: no second old-kernel run
    assert calls["old"] == 1 and calls["gemm"] == 2


def test_a_mismatch_returns_the_old_result_and_switches_the_module_off(fake):
    # mutant "no real-data check": the wrong rows would be served and the module would stay on
    calls, out = fake
    ref = torch.randn(256 * 4, 8)
    out["ref"], out["new"] = ref, ref.flip(0)  # an indexing defect: right numbers, wrong rows
    y, _ = _call()
    assert torch.equal(y, ref)
    assert gl.verdict(21) not in (None, "ok")
    y2, _ = _call()
    assert calls["gemm"] == 1 and calls["old"] == 2  # off for this card and type: the old kernel serves
    # another type keeps its own verdict
    out["new"] = ref.clone()
    _call(t=20, cols=256)
    assert gl.verdict(20) == "ok"


def test_nan_pattern_mismatch_fails(fake):
    calls, out = fake
    ref = torch.randn(256 * 4, 8)
    new = ref.clone()
    new[0, 0] = float("nan")  # a live row
    out["ref"], out["new"] = ref, new
    y, _ = _call()
    assert torch.equal(y, ref) and gl.verdict(21).startswith("finite pattern")


def test_down_projection_reads_lane_rows(fake):
    calls, out = fake
    out["ref"] = out["new"] = torch.randn(256 * 4, 8)
    _call(lane=True)
    assert out["lane_rows"] is True
    _call(lane=False)
    assert out["lane_rows"] is False


def test_decode_sizes_capture_and_switch_keep_the_old_kernels(fake, monkeypatch):
    calls, out = fake
    out["ref"] = out["new"] = torch.randn(64 * 4, 8)
    _call(T=64)
    assert calls["gemm"] == 0 and calls["old"] == 1
    monkeypatch.setenv("FLLIPER_FORMHP_GGUF_LLAMA_MMQ", "0")
    out["ref"] = out["new"] = torch.randn(256 * 4, 8)
    _call()
    assert calls["gemm"] == 0
    monkeypatch.delenv("FLLIPER_FORMHP_GGUF_LLAMA_MMQ")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    _call()
    assert calls["gemm"] == 0


def test_routing_is_shared_by_both_gemms(fake):
    calls, out = fake
    out["ref"] = out["new"] = torch.randn(256 * 4, 8)
    ids = torch.randint(0, 6, (256, 4), dtype=torch.int32)
    rt = ga._Routing(ids, 6, ids)
    w = torch.zeros((6, 8, 110), dtype=torch.uint8)
    ga._mul_mat_id(torch.randn(256, 256), w, 21, 8, 4, 256, rt)
    ga._mul_mat_id(torch.randn(1024, 256), w, 21, 8, 1, 1024, rt)
    assert calls["route"] == 1 and calls["gemm"] == 2


def test_not_built_means_old_kernels(monkeypatch):
    gl.reset_state()
    monkeypatch.delenv("FLLIPER_FORMHP_GGUF_LLAMA_MMQ", raising=False)
    assert not gl.ready(21) and not gl.serving()


def test_refusals(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_GGUF_LLAMA_MMQ", "0")
    assert gl.refusal(21, 12).startswith("FORMHP-GGUF-LLAMA-MMQ-OFF")
    monkeypatch.delenv("FLLIPER_FORMHP_GGUF_LLAMA_MMQ")
    assert "TYPE" in gl.refusal(39, 12)


def test_planner_books_the_fixup_only_while_serving(monkeypatch):
    cur = E.current() if E._entry._CURRENT is not None else None
    E.set_current(E.FORMATS["gguf"])
    try:
        for env in ("FLLIPER_FORMHP_GGUF_LANE_SKIP", "FLLIPER_FORMHP_GGUF_ARITH", "FLLIPER_FORMHP_GGUF_LLAMA_MMQ"):
            monkeypatch.delenv(env, raising=False)
        f = E.FORMATS["gguf"]
        base = f.prefill_tier_transient_bytes(2048, 2560, 640, 10)
        monkeypatch.setattr(gl, "serving", lambda: True)
        assert f.prefill_tier_transient_bytes(2048, 2560, 640, 10) == base + gl.FIXUP_BOUND_BYTES
        assert f.prefill_tier_transient_bytes(0, 2560, 640, 10) == 0
        assert f.prefill_tier_price_key()[1] is True
        monkeypatch.setattr(gl, "serving", lambda: False)
        assert f.prefill_tier_transient_bytes(2048, 2560, 640, 10) == base
        assert f.prefill_tier_price_key()[1] is False
        assert E.FORMATS["nvfp4"].prefill_tier_price_key() is None
    finally:
        E.set_current(cur)


# ---- formhp-review5-1031: per-form check, bounded check transient, refusal fallback, degenerate reference -------------------------
@pytest.fixture
def model(monkeypatch):
    """gemm / old kernel as an actual per-lane product (fp32 weights per slot): rows depend only on their own lane, as both kernel
    families do -- so a token subset of the old kernel must equal the same rows of the whole call."""
    monkeypatch.delenv("FLLIPER_FORMHP_GGUF_LLAMA_MMQ", raising=False)
    gl.reset_state()
    st = {"old_tokens": [], "defect": None, "raise": None, "gemm": 0, "old": 0}
    torch.manual_seed(0)
    Wf = torch.randn(6, 8, 256)
    monkeypatch.setattr(gl, "ready", lambda t: gl._VERDICT.get((gl._dev(), int(t))) in (None, "ok"))
    monkeypatch.setattr(gl, "route", lambda ids, E_, t: torch.zeros(1, dtype=torch.int32))

    def product(x, rt, lane_rows):
        T, K = rt.ids_live.shape
        ids = rt.ids_live.reshape(-1).long()
        xr = x if lane_rows else x.repeat_interleave(K, 0)
        y = torch.full((T * K, Wf.shape[1]), float("nan"))  # dead lanes' rows unwritten
        m = ids >= 0
        y[m] = torch.einsum("rc,roc->ro", xr[m], Wf[ids[m]])
        return y

    def gemm(x, w, r, t, T, K, lane_rows):
        st["gemm"] += 1
        if st["raise"] is not None:
            raise st["raise"]
        y = product(x, st["rt"], lane_rows)
        d = st["defect"]
        if d is not None and d[0] == ("lane" if lane_rows else "token"):
            y.view(T, K, -1)[d[1]] += 1.0  # a wrong token row (e.g. the last one: helper / tail tile)
        return y

    def old(x, w, t, rows, top_k, tokens, rt, strided=False):
        st["old"] += 1
        T, K = rt.ids.shape
        st["old_tokens"].append(int(T))
        return product(x, rt, int(x.shape[0]) == T * K and K > 1)

    monkeypatch.setattr(gl, "gemm", gemm)
    monkeypatch.setattr(ga, "_mul_mat_id_old", old)
    yield st
    gl.reset_state()


def _tier(st, T, K=4, t=21, rows=8, cols=256, dead=True):
    ids = torch.randint(0, 6, (T, K), dtype=torch.int32)
    live = ids.clone()
    if dead:
        live[:, 1] = -1
    rt = ga._Routing(ids, 6, live if dead else None)
    st["rt"] = rt
    qk, bb = gl.TYPES[t]
    w = torch.zeros((6, rows, cols // qk * bb), dtype=torch.uint8)
    x = torch.randn(T, cols)
    gu = ga._mul_mat_id(x, w, t, rows, K, T, rt)
    h = torch.randn(T * K, cols)
    y = ga._mul_mat_id(h, w, t, rows, 1, T * K, rt)
    return gu, y, rt, x, h


def test_down_form_is_checked_on_its_own(model):
    # mutant "one verdict per type": the gate/up form passes and the down form (lane rows) would serve unchecked
    st = model
    st["defect"] = ("lane", 3)
    gu, y, rt, x, h = _tier(st, 256)
    assert gl.verdict(21) not in (None, "ok") and "lane" in gl.verdict(21)
    ref = ga._mul_mat_id_old(h, None, 21, 8, 1, 256 * 4, rt)
    m = (rt.ids_live >= 0).reshape(-1)
    assert torch.equal(y[m], ref[m])  # the old kernel's rows serve
    assert not gl.ready(21)


def test_both_forms_pass_once_each(model):
    st = model
    _tier(st, 256)
    assert gl.verdict(21) == "ok" and gl.state()["forms"][(gl._dev(), 21)] == ["lane", "token"]
    n_old = st["old"]
    _tier(st, 256)
    assert st["old"] == n_old  # verified: no further old-kernel runs


def test_check_transient_is_bounded_and_the_sample_reaches_the_last_token(model):
    # mutant "prefix sample": a defect in the LAST token would pass; mutant "whole-call reference": old runs on 4096 tokens
    st = model
    T = 4096
    st["defect"] = ("token", T - 1)
    gu, y, rt, x, h = _tier(st, T)
    assert st["old_tokens"][0] == gl.VERIFY_TOKENS  # the check's old-kernel run: the subset only
    assert gl.verdict(21) not in (None, "ok")
    assert T in st["old_tokens"]  # after the mismatch the old kernel served the whole call
    idx = gl.verify_tokens(T)
    assert int(idx[0]) == 0 and int(idx[-1]) == T - 1 and idx.numel() == gl.VERIFY_TOKENS
    assert torch.equal(idx, idx.unique())


def test_subset_check_passes_a_correct_module(model):
    st = model
    gu, y, rt, x, h = _tier(st, 3000)
    assert gl.verdict(21) == "ok"
    assert st["old_tokens"] == [gl.VERIFY_TOKENS, gl.VERIFY_TOKENS]  # one subset run per form, never the whole call


def test_refusal_serves_the_old_kernel_and_switches_off(model):
    st = model
    st["raise"] = RuntimeError("route: 30000 tokens exceed the helper's shared memory")
    gu, y, rt, x, h = _tier(st, 256)
    assert gl.verdict(21).startswith("token call raised RuntimeError")
    assert not gl.ready(21)
    g0 = st["gemm"]
    _tier(st, 256)
    assert st["gemm"] == g0  # off: the module is not called again on this card / type


def test_all_zero_reference_gives_no_verdict(model):
    st = model
    ids = torch.randint(0, 6, (256, 4), dtype=torch.int32)
    rt = ga._Routing(ids, 6, None)
    st["rt"] = rt
    w = torch.zeros((6, 8, 110), dtype=torch.uint8)
    ga._mul_mat_id(torch.zeros(256, 256), w, 21, 8, 4, 256, rt)
    assert gl.verdict(21) is None and gl.needs_check(21, "token")


def test_build_flags_carry_the_vendored_digest(monkeypatch):
    """formhp-review5-1031: load_jit's source hash does not follow the -I vendored headers; the digest of the vendored tree is a
    build flag, so a re-vendored tree never reuses a stale cached module (mutant "type flag only" -> fails)."""
    seen = {}

    def fake_load_jit(*args, **kw):
        seen["flags"] = list(kw.get("extra_cuda_cflags") or [])
        return object()

    monkeypatch.setattr(gl, "load_jit", fake_load_jit)
    monkeypatch.setattr(gl, "get_jit_cuda_arch", lambda: type("A", (), {"target_name": "sm_86", "major": 8, "minor": 6})())
    gl.reset_state()
    try:
        gl._module(21)
        d = hashlib.sha256()
        root = ROOT / "ggml"
        for f in sorted(p for p in root.rglob("*") if p.is_file()):
            d.update(str(f.relative_to(root)).encode())
            d.update(b"\0")
            d.update(f.read_bytes())
        assert f"-DFLLIPER_LLAMA_MMQ_VENDOR=0x{d.hexdigest()[:16]}ull" in seen["flags"]
        assert "-DFLLIPER_LLAMA_MMQ_TYPE=21" in seen["flags"]
    finally:
        gl.reset_state()
