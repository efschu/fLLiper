"""formhp-draftq-1030: FLLIPER_FORMHP_DRAFT_QUANT -- the DFlash2 drafter's linears in 8 bit, for measurement.

CPU only: the spec (modes, quantisers and their error
bounds, the emulation the offline KLD uses), the construction seam per mode, the REAL DFlash2 loader under every mode
(codes + derived scales land, the unloaded-parameter check exempts only derived scales), the GPTQ 8-bit packing against
the tree's ``pack_rows``, census + boot line, the DSTEP tag, and the default ``bf16`` = nothing armed, nothing changed.
The CUDA kernels themselves (cutlass fp8_scaled_mm, Marlin FP8, GPTQ-Marlin 8 bit, int8_scaled_mm) are finished in-tree
kernels; no new kernel is compiled by this change.
"""

import contextlib
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

import flliper.srt.layers.linear as linear_mod
import flliper.srt.layers.vocab_parallel_embedding as vpe_mod
from flliper.srt import formhp_draft_quant as dq
from flliper.srt.distributed.utils import set_tp_partition_ratios
from flliper.srt.layers.quantization import formhp_draft_quant_methods as dqm
from flliper.srt.runtime_context import get_context, get_parallel

QUANT_MODES = ("fp8_w8a8", "fp8_w8a16", "int8_w8a16", "int8_w8a8")
FP = torch.float32

# Tiny DFlash2 sized so every linear fits every kernel rule (Marlin n%64 / k%128, int8_scaled_mm n%8 / k%16).
HIDDEN, LAYERS, VOCAB, HEAD_DIM, Q_HEADS, KV_HEADS, INTERMEDIATE = 256, 2, 1152, 128, 2, 1, 384
SELECTOR_RANK, GROUP_SIZE, TAPS, TARGET_LAYER_IDS = 8, 16, 2, [0, 1, 2]
FEATURES, NUM_GROUPS = len(TARGET_LAYER_IDS), HIDDEN // GROUP_SIZE


def _config():
    return SimpleNamespace(
        hidden_size=HIDDEN, num_hidden_layers=LAYERS, vocab_size=VOCAB, num_attention_heads=Q_HEADS,
        num_key_value_heads=KV_HEADS, head_dim=HEAD_DIM, intermediate_size=INTERMEDIATE, hidden_act="silu",
        attention_bias=False, rms_norm_eps=1e-6, max_position_embeddings=128, rope_theta=10000.0, rope_scaling=None,
        layer_types=["full_attention"] * LAYERS,
        dflash_config={"selector_rank": SELECTOR_RANK, "selector_top_k": 4, "block_size": 8,
                       "conv_group_size": GROUP_SIZE, "conv_kernel_size": TAPS, "target_layer_ids": TARGET_LAYER_IDS},
    )


def _checkpoint(seed=0):
    g = torch.Generator().manual_seed(seed)
    r = lambda *s: torch.randn(*s, generator=g, dtype=FP)  # noqa: E731
    w = {
        "fc.weight": r(HIDDEN, FEATURES * HIDDEN), "hidden_norm.weight": r(HIDDEN), "norm.weight": r(HIDDEN),
        "candidate_selector.predecessor_codebook": r(VOCAB, SELECTOR_RANK),
        "candidate_selector.successor_codebook": r(VOCAB, SELECTOR_RANK),
        "candidate_selector.hidden_projection.weight": r(SELECTOR_RANK, HIDDEN),
    }
    for i in range(LAYERS):
        p = f"layers.{i}"
        w.update({
            f"{p}.input_layernorm.weight": r(HIDDEN), f"{p}.post_attention_layernorm.weight": r(HIDDEN),
            f"{p}.self_attn.q_proj.weight": r(Q_HEADS * HEAD_DIM, HIDDEN),
            f"{p}.self_attn.k_proj.weight": r(KV_HEADS * HEAD_DIM, HIDDEN),
            f"{p}.self_attn.v_proj.weight": r(KV_HEADS * HEAD_DIM, HIDDEN),
            f"{p}.self_attn.o_proj.weight": r(HIDDEN, Q_HEADS * HEAD_DIM),
            f"{p}.self_attn.q_norm.weight": r(HEAD_DIM), f"{p}.self_attn.k_norm.weight": r(HEAD_DIM),
            f"{p}.mlp.gate_proj.weight": r(INTERMEDIATE, HIDDEN), f"{p}.mlp.up_proj.weight": r(INTERMEDIATE, HIDDEN),
            f"{p}.mlp.down_proj.weight": r(HIDDEN, INTERMEDIATE),
        })
        for conv in ("attention_conv", "mlp_conv"):
            w[f"{p}.{conv}.base_kernel"] = r(2, TAPS, HIDDEN)
            w[f"{p}.{conv}.kernel_projection.weight"] = r(2 * TAPS * NUM_GROUPS, HIDDEN)
    return w


@pytest.fixture(autouse=True)
def _ctx():
    set_tp_partition_ratios(None)
    sa = get_context().override_server_args()
    sa.install()
    dq.disarm()
    yield
    dq.disarm()
    dq.set_effective("bf16")
    sa.restore()
    set_tp_partition_ratios(None)


@contextlib.contextmanager
def _build(mode=None):
    from flliper.srt.models.dflash import DFlash2DraftModel

    with contextlib.ExitStack() as stack:
        for mod in (vpe_mod, linear_mod):
            stack.enter_context(patch.object(mod, "get_tp_group", lambda: None))
        stack.enter_context(get_parallel().override(tp_size=1, tp_rank=0, attn_tp_size=1, attn_tp_rank=0))
        a = dq.arm(mode) if mode else None
        try:
            model = DFlash2DraftModel(_config())
        finally:
            if a is not None:
                dq.disarm()
        yield model, a


# ------------------------------------------------------------------------------------------------------------ spec
def test_env_default_is_bf16_and_modes_parse():
    from flliper.srt.environ import envs

    assert str(envs.FLLIPER_FORMHP_DRAFT_QUANT.get()) == "bf16"
    assert dq.current_mode() == "bf16"
    assert dq.parse_mode(None) == dq.parse_mode("") == dq.parse_mode("unquant") == dq.parse_mode("none") == "bf16"
    for m in dq.MODES:
        assert dq.parse_mode(m.upper()) == m
        assert m in dq.KERNELS
    with pytest.raises(ValueError, match="FLLIPER_FORMHP_DRAFT_QUANT"):
        dq.parse_mode("fp8")  # ambiguous on purpose: a typo must not measure BF16 silently


def test_fp8_quantiser_is_bit_identical_to_the_dense_spec():
    from flliper.srt.formhp_dense_quant import quantize_dense_e4m3_per_channel

    w = torch.randn(300, 512, dtype=torch.bfloat16) * 0.03
    c1, s1 = dq.quantize_fp8_rows(w)
    c2, s2 = quantize_dense_e4m3_per_channel(w)
    assert torch.equal(c1.view(torch.uint8), c2.view(torch.uint8)) and torch.equal(s1, s2)
    # chunking does not change a code
    c3, s3 = dq._chunked(w, lambda x: dq.quantize_fp8_rows(x), torch.float8_e4m3fn, chunk_rows=64)
    assert torch.equal(c3.view(torch.uint8), c1.view(torch.uint8)) and torch.equal(s3, s1)


@pytest.mark.parametrize("scale_dtype", [None, torch.bfloat16])
def test_int8_quantiser_bound(scale_dtype):
    w = torch.randn(257, 384, dtype=FP) * torch.logspace(-3, 0, 257).unsqueeze(1)
    w[5].zero_()
    q, s = dq.quantize_int8_rows(w, scale_dtype)
    assert q.dtype == torch.int8 and int(q.abs().max()) <= 127
    if scale_dtype is not None:
        assert torch.equal(s, s.to(torch.bfloat16).to(FP))  # the codes are formed against the kernel's bf16 scale
    err = (dq.dequantize_rows(q, s) - w).abs()
    # half a step, plus (bf16 scale only) the clamp of an extreme code that the rounded-down scale pushed past 127
    bound = s.unsqueeze(1) * (0.5 + (0.5 if scale_dtype is not None else 0.0)) + 1e-12
    assert bool((err <= bound).all())
    assert torch.isfinite(dq.dequantize_rows(q, s)).all() and float(dq.dequantize_rows(q, s)[5].abs().max()) == 0.0


def test_fp8_bf16_scale_bound():
    w = torch.randn(128, 256, dtype=FP) * 0.05
    q, s = dq.quantize_fp8_rows(w, torch.bfloat16)
    assert torch.equal(s, s.to(torch.bfloat16).to(FP))
    err = (dq.dequantize_rows(q, s) - w).abs()
    assert bool((err <= w.abs() * (2**-4 + 2**-8) + s.unsqueeze(1) * 2**-9 + 1e-12).all())


def test_emulation_per_mode():
    w = torch.randn(64, 128, dtype=FP)
    x = torch.randn(5, 128, dtype=torch.bfloat16)
    assert torch.equal(dq.emulate_weight(w, "bf16"), w.to(torch.bfloat16))
    for m in ("bf16", "fp8_w8a16", "int8_w8a16"):
        assert torch.equal(dq.fake_quant_act(x, m), x)
    for m in ("fp8_w8a8", "int8_w8a8"):
        xq = dq.fake_quant_act(x, m)
        assert xq.shape == x.shape and xq.dtype == x.dtype and not torch.equal(xq, x)
        rel = float((xq.float() - x.float()).norm() / x.float().norm())
        assert rel < (0.04 if m == "fp8_w8a8" else 0.01)
    for m in QUANT_MODES:
        we = dq.emulate_weight(w, m)
        assert we.dtype == torch.bfloat16 and 0 < float((we.float() - w).norm() / w.norm()) < 0.05


def test_gptq_8bit_pack_matches_the_tree_pack_rows():
    from flliper.srt.layers.quantization.utils import pack_rows

    q, _s = dq.quantize_int8_rows(torch.randn(192, 256))
    ours = dqm.pack_int8_codes_gptq(q)
    ref = pack_rows((q.to(torch.int32) + 128).t().contiguous(), 8, 256, 192)
    assert ours.dtype == torch.int32 and tuple(ours.shape) == (64, 192)
    assert torch.equal(ours, ref)
    # decode: byte j of row r = K index 4r + j, value code + 128
    u = ours.view(torch.uint8).reshape(64, 192, 4)  # little-endian bytes
    back = u.permute(0, 2, 1).reshape(256, 192).t().to(torch.int32) - 128
    assert torch.equal(back.to(torch.int8), q)


def test_weight_bytes_and_shape_rules():
    assert dq.weight_bytes(2560, 7680, "bf16") == 2 * 2560 * 7680
    assert dq.weight_bytes(2560, 7680, "fp8_w8a8") == 2560 * 7680 + 4 * 2560
    assert dq.weight_bytes(2560, 7680, "int8_w8a16") == 2560 * 7680 + 2 * 2560
    # the real DFlash2 linears fit every kernel
    for n, k in ((6144, 2560), (2560, 4096), (15360, 2560), (2560, 7680), (640, 2560), (2560, 12800)):
        for m in QUANT_MODES:
            assert dq.shape_ok(m, n, k), (m, n, k)
    assert not dq.shape_ok("fp8_w8a16", 100, 256) and not dq.shape_ok("int8_w8a8", 64, 20)


# ------------------------------------------------------------------------------------------------------------ seam
def test_seam_identity_unarmed_and_bf16():
    with _build(None) as (model, _a):
        assert all(type(m.quant_method).__name__ == "UnquantizedLinearMethod"
                   for m in model.modules() if isinstance(m, linear_mod.LinearBase))
    with _build("bf16") as (model, a):
        assert dict(a.decisions) == {}
        assert all(type(m.quant_method).__name__ == "UnquantizedLinearMethod"
                   for m in model.modules() if isinstance(m, linear_mod.LinearBase))
    sentinel = SimpleNamespace()
    assert dq.draft_quant_method(object(), "x", sentinel) is sentinel


EXPECTED_CLASS = {
    "fp8_w8a8": dqm.FormhpDraftFp8W8A8Method, "fp8_w8a16": dqm.FormhpDraftFp8MarlinMethod,
    "int8_w8a16": dqm.FormhpDraftInt8MarlinMethod, "int8_w8a8": dqm.FormhpDraftInt8W8A8Method,
}


@pytest.mark.parametrize("mode", QUANT_MODES)
def test_every_drafter_linear_takes_the_mode_and_nothing_else_does(mode):
    with _build(mode) as (model, a):
        linears = {n: m for n, m in model.named_modules() if isinstance(m, linear_mod.LinearBase)}
        # qkv, o, gate_up, down, 2 x kernel_projection per layer + fc
        assert len(linears) == 6 * LAYERS + 1
        for n, m in linears.items():
            assert type(m.quant_method) is EXPECTED_CLASS[mode], n
            assert m._formhp_draft_quant == mode
        assert a.decisions[mode] == len(linears) and len(a.modules) == len(linears)
        # untouched: selector codebooks (embedding modules) and the bare nn.Linear hidden_projection
        sel = model.candidate_selector
        assert type(sel.predecessor_codebook.quant_method).__name__ == "UnquantizedEmbeddingMethod"
        assert sel.hidden_projection.weight.dtype == FP


def test_seam_skips_checkpoint_methods_and_off_shape_and_tp():
    a = dq.arm("int8_w8a16")
    other = SimpleNamespace()  # not an unquantised method: a checkpoint quant config claimed it
    layer = SimpleNamespace(output_size=512, input_size=256)
    assert dq.draft_quant_method(layer, "p", other) is other
    from flliper.srt.layers.quantization.unquant import UnquantizedLinearMethod

    cur = UnquantizedLinearMethod()
    assert dq.draft_quant_method(SimpleNamespace(output_size=100, input_size=256), "p", cur) is cur
    with get_parallel().override(tp_size=3, tp_rank=0):
        assert dq.draft_quant_method(layer, "p", cur) is cur
    assert dq.draft_quant_method(layer, "p", cur).__class__ is dqm.FormhpDraftInt8MarlinMethod
    assert a.decisions["skip:SimpleNamespace"] == 1 and a.decisions["keep:shape"] == 1 and a.decisions["keep:tp"] == 1


@pytest.mark.parametrize("mode", QUANT_MODES)
def test_real_dflash2_loader_quantises_and_exempts_only_derived_scales(mode):
    ck = _checkpoint()
    with _build(mode) as (model, _a):
        model.load_weights(list(ck.items()))  # raises if any parameter (other than a derived scale) is unwritten
        params = dict(model.named_parameters())
        code_dtype = torch.float8_e4m3fn if mode.startswith("fp8") else torch.int8
        cases = {
            "layers.0.self_attn.qkv_proj": torch.cat([ck["layers.0.self_attn.q_proj.weight"],
                                                      ck["layers.0.self_attn.k_proj.weight"],
                                                      ck["layers.0.self_attn.v_proj.weight"]]),
            "layers.1.mlp.gate_up_proj": torch.cat([ck["layers.1.mlp.gate_proj.weight"],
                                                    ck["layers.1.mlp.up_proj.weight"]]),
            "layers.1.mlp.down_proj": ck["layers.1.mlp.down_proj.weight"],
            "fc": ck["fc.weight"],
            "layers.0.mlp_conv.kernel_projection": ck["layers.0.mlp_conv.kernel_projection.weight"],
        }
        for prefix, w in cases.items():
            codes, scales = dq.quantize_for_mode(w, mode)
            got_w, got_s = params[prefix + ".weight"], params[prefix + ".weight_scale"]
            assert got_w.dtype == code_dtype, prefix
            assert torch.equal(got_w.view(torch.uint8), codes.view(torch.uint8)), prefix
            assert torch.equal(got_s.reshape(-1), scales), prefix
            assert getattr(got_s, "formhp_derived", False)
        # BF16 side tensors untouched
        assert torch.equal(params["candidate_selector.hidden_projection.weight"],
                           ck["candidate_selector.hidden_projection.weight"])


@pytest.mark.parametrize("mode", QUANT_MODES)
def test_a_missing_weight_still_raises_under_quant(mode):
    ck = _checkpoint()
    ck.pop("layers.1.mlp.down_proj.weight")
    with _build(mode) as (model, _a):
        with pytest.raises(ValueError, match="unloaded"):
            model.load_weights(list(ck.items()))


def test_census_and_boot_line_fp8_w8a8_after_processing():
    with _build("fp8_w8a8") as (model, a):
        model.load_weights(list(_checkpoint().items()))
        for m in model.modules():
            if isinstance(m, linear_mod.LinearBase):
                m.quant_method.process_weights_after_loading(m)  # CPU: transposes only (serialized FP8)
        c = dq.draft_quant_census(model)
    lin = [(Q_HEADS * HEAD_DIM + 2 * KV_HEADS * HEAD_DIM, HIDDEN), (HIDDEN, Q_HEADS * HEAD_DIM),
           (2 * INTERMEDIATE, HIDDEN), (HIDDEN, INTERMEDIATE), (2 * TAPS * NUM_GROUPS, HIDDEN),
           (2 * TAPS * NUM_GROUPS, HIDDEN)] * LAYERS + [(HIDDEN, FEATURES * HIDDEN)]
    mib = 2.0**20
    assert c["modules"] == len(lin) and c["kept_linears"] == 0
    assert c["weights_mib"] == pytest.approx(sum(dq.weight_bytes(n, k, "fp8_w8a8") for n, k in lin) / mib)
    assert c["linear_bf16_mib"] == pytest.approx(sum(2 * n * k for n, k in lin) / mib)
    line = dq.boot_line("fp8_w8a8", c, rank=0, fused_kv=False, decisions=dict(a.decisions))
    assert line.startswith("FORMHP-DRAFT-QUANT mode=fp8_w8a8 weights_mib=")
    assert " kernel=cutlass-fp8_scaled_mm" in line and " fused_kv=off" in line and "saves_mib=" in line
    assert dq.boot_line("bf16", None).startswith("FORMHP-DRAFT-QUANT mode=bf16 weights_mib=0.0 kernel=cublas-bf16")


def test_fused_kv_gate_sees_a_quantised_qkv():
    from flliper.srt.speculative.dflash_utils import can_dflash_use_fused_qkv_proj

    with _build("fp8_w8a16") as (model, _a):
        ok, why = can_dflash_use_fused_qkv_proj(model.layers[0].self_attn.qkv_proj)
    assert not ok and "FormhpDraftFp8MarlinMethod" in why
    with _build(None) as (model, _a):
        assert can_dflash_use_fused_qkv_proj(model.layers[0].self_attn.qkv_proj)[0]


# ------------------------------------------------------------------------------------------------------- the scope
class _Runner(SimpleNamespace):
    pass


def _scope_env(monkeypatch, mode, drafter="dflash2"):
    from flliper.srt import formhp_construct as fc

    monkeypatch.setenv("FLLIPER_FORMHP_DRAFT_QUANT", mode)
    monkeypatch.setenv("FLLIPER_FORMHP_DRAFTER", drafter)
    monkeypatch.setattr(fc.fw, "formhp_active", lambda: True)
    monkeypatch.setattr(fc, "role_of_current_process", lambda: "host")
    monkeypatch.setattr(fc, "_draft_quant_refusal", lambda mr, m: None)
    return fc


def test_scope_default_bf16_arms_nothing_and_names_the_mode(monkeypatch, caplog):
    fc = _scope_env(monkeypatch, "bf16")
    with _build(None) as (model, _a):
        r = _Runner(is_draft_worker=True, tp_rank=0, model=model)
        with caplog.at_level("INFO"):
            with fc.draft_quant_load_scope(r) as arm:
                assert arm is None and dq.armed() is None
    assert any("FORMHP-DRAFT-QUANT mode=bf16 weights_mib=0.0 kernel=cublas-bf16" in m for m in caplog.messages)
    assert dq.effective_mode() == "bf16"


def test_scope_arms_on_the_host_draft_runner_only(monkeypatch, caplog):
    fc = _scope_env(monkeypatch, "int8_w8a8")
    for runner in (_Runner(is_draft_worker=False, tp_rank=0), _Runner(is_draft_worker=True, is_draft_solo_shadow=True)):
        with fc.draft_quant_load_scope(runner) as arm:
            assert arm is None and dq.armed() is None
    monkeypatch.setattr(fc, "role_of_current_process", lambda: "peer")
    with fc.draft_quant_load_scope(_Runner(is_draft_worker=True)) as arm:
        assert arm is None
    monkeypatch.setattr(fc, "role_of_current_process", lambda: "host")
    r = _Runner(is_draft_worker=True, tp_rank=0)
    with caplog.at_level("INFO"):
        with fc.draft_quant_load_scope(r) as arm:
            assert arm is not None and dq.armed() is arm and arm.mode == "int8_w8a8"
            with _build(None) as (model, _a):  # _build(None) does not touch the arm
                pass
            r.model = model
        assert dq.armed() is None
    assert any("FORMHP-DRAFT-QUANT mode=int8_w8a8" in m for m in caplog.messages)
    assert dq.effective_mode() == "int8_w8a8"


def test_scope_refusals_are_named_and_load_bf16(monkeypatch, caplog):
    fc = _scope_env(monkeypatch, "fp8_w8a16", drafter="mtp")
    with _build(None) as (model, _a):
        with caplog.at_level("INFO"):
            with fc.draft_quant_load_scope(_Runner(is_draft_worker=True, tp_rank=0, model=model)) as arm:
                assert arm is None
    assert any("requested mode=fp8_w8a16 NOT armed: drafter=mtp" in m for m in caplog.messages)
    assert any("FORMHP-DRAFT-QUANT mode=bf16" in m and "requested=fp8_w8a16 refused" in m for m in caplog.messages)
    monkeypatch.setenv("FLLIPER_FORMHP_DRAFT_QUANT", "w8a8")
    with pytest.raises(ValueError, match="unknown mode"):
        with fc.draft_quant_load_scope(_Runner(is_draft_worker=True, tp_rank=0)):
            pass


def test_dstep_line_carries_the_mode_only_off_default():
    from flliper.srt import formhp_dstep as ds

    lines = []
    st = ds.FormhpDStep(1000, rank=0, emit=lines.append, cpu_clock=None, census=None, pace=0)
    for _ in range(3):
        st.begin(1)
        st.end()
    st._line()
    assert lines and lines[-1].startswith("FORMHP-DSTEP rank=0 ") and " dq=" not in lines[-1]
    dq.set_effective("fp8_w8a8")
    for _ in range(3):
        st.begin(1)
        st.end()
    st._line()
    assert " dq=fp8_w8a8 " in lines[-1]
    assert ds.parse_dstep_line(lines[-1]).get("dq") == "fp8_w8a8"


def test_window_bench_builds_the_production_method_on_cpu_and_refuses_without_cuda(monkeypatch):
    import importlib.util
    import os

    path = os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "devtools", "formhp_draft_quant_bench.py")
    spec = importlib.util.spec_from_file_location("formhp_draft_quant_bench", os.path.abspath(path))
    bench = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bench)
    w = (torch.randn(256, 384) * 0.05).to(torch.bfloat16)
    # fp8_w8a8 is the one mode whose process_weights_after_loading is device-free (a transpose); the others repack on CUDA
    layer, _method = bench.build("fp8_w8a8", w, torch.device("cpu"))
    codes, scales = dq.quantize_for_mode(w, "fp8_w8a8")
    assert torch.equal(layer.weight.t().contiguous().view(torch.uint8), codes.view(torch.uint8))
    assert torch.equal(layer.weight_scale.reshape(-1), scales)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr("sys.argv", ["bench"])
    assert bench.main() == 2
