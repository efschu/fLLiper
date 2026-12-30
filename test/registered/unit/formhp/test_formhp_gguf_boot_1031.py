"""formhp-gguf-boot-1031 -- the first metal boot of Form B with a GGUF checkpoint, closed CPU-side.

1. The GGUF weight stream asks the model BEFORE it copies a routed-expert slice (``gguf_quant_weights_iterator``
   ``expert_filter``; ``GGUFModelLoader`` passes ``weight_name_needed`` under Form B only). Before: every rank copied all
   48 x 512 x 3 expert slices of the checkpoint (~85 GiB) through ``torch.tensor`` and the loader dropped the foreign
   tiers afterwards -- the host keeps 10 224 of 73 728 slices. Synthetic GGUF (gguf-py ``GGUFWriter``), no checkpoint.
2. The REAL checkpoint (header only, skipped when the rig's sibling directory is absent): the Form B model of each role
   built on the META device with the GGUF quant config the server resolves for the metadata ``.gguf`` FILE
   (``ModelConfig.from_server_args`` -> ``GGUFConfig``, the sibling ``config.json``'s modelopt block does not leak in),
   tier modules sized to the plan, and the expert stream in ``gguf_quant_weights_iterator``'s names (pass 1 type
   markers, pass 2 payload, META tensors of the header's shapes) landing through ``load_weights`` ->
   ``expert_slot_for_load`` -> ``FusedMoE._load_gguf_weight``: every expert of the tier once in its slot, none of
   another tier, and the stream filter vetoes exactly the slices that would not land.
"""

from __future__ import annotations

import collections
import contextlib
import os
import socket

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import pytest
import torch

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=90, suite="base-a-test-cpu")

SIBLING = os.environ.get(
    "FLLIPER_FORMHP_GGUF_SIBLING",
    "/models/Qwen3.8-Flash-Next-GGUF-unsloth-sibling",
)
GGUF_FILE = os.path.join(SIBLING, "Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00003.gguf")


# ============================================================================== 1. the stream asks before it copies
def _write_tiny_moe_gguf(path: str, experts: int = 4, rows: int = 8, cols: int = 64) -> dict:
    """blk.0.ffn_{gate,down}_exps (Q8_0, stacked [E, rows, row_bytes]) + one dense F32 norm; returns the raw expert bytes."""
    import gguf

    w = gguf.GGUFWriter(path, "llama")
    rng = np.random.default_rng(0)
    bs, ts = gguf.GGML_QUANT_SIZES[gguf.GGMLQuantizationType.Q8_0]
    raw = {}
    for proj in ("gate", "down"):
        b = rng.integers(0, 255, size=(experts, rows, cols // bs * ts), dtype=np.uint8)
        raw[proj] = b
        w.add_tensor(f"blk.0.ffn_{proj}_exps.weight", b, raw_dtype=gguf.GGMLQuantizationType.Q8_0)  # byte shape
    w.add_tensor("blk.0.attn_norm.weight", np.ones(cols, dtype=np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return raw


@pytest.fixture()
def tiny_gguf(tmp_path):
    p = str(tmp_path / "tiny.gguf")
    return p, _write_tiny_moe_gguf(p)


def _stream(path, expert_filter=None):
    from flliper.srt.model_loader.weight_utils import gguf_quant_weights_iterator

    m = {"blk.0.attn_norm.weight": "model.layers.0.input_layernorm.weight"}
    if expert_filter is None:
        return list(gguf_quant_weights_iterator(path, m))
    return list(gguf_quant_weights_iterator(path, m, expert_filter=expert_filter))


def test_stream_without_filter_is_unchanged(tiny_gguf):
    path, raw = tiny_gguf
    got = _stream(path)
    names = [n for n, _ in got]
    assert sum(1 for n in names if n.endswith(".qweight_type")) == 8
    assert sum(1 for n in names if n.endswith(".qweight")) == 8
    assert "model.layers.0.input_layernorm.weight" in names
    for n, t in got:
        if n.endswith(".qweight"):
            e, proj = int(n.split(".")[5]), n.split(".")[6].split("_")[0]
            assert np.array_equal(t.numpy(), raw[proj][e])


def test_stream_filter_skips_vetoed_experts_before_the_copy(tiny_gguf, monkeypatch):
    """A vetoed slice yields neither its type marker nor its payload, and its bytes are never taken out of the mapping
    (``repacked_gguf_bytes`` -- the one place a payload slice is read -- is not called for it)."""
    from flliper.srt.model_loader import gguf_mxfp4_repack as rp

    path, raw = tiny_gguf
    read = []
    orig = rp.repacked_gguf_bytes

    def spy(source_type, weight, name):
        read.append(name)
        return orig(source_type, weight, name)

    monkeypatch.setattr(rp, "repacked_gguf_bytes", spy)
    keep = {1, 3}
    asked = []

    def flt(name):
        asked.append(name)
        return int(name.split(".")[5]) in keep

    got = _stream(path, flt)
    names = [n for n, _ in got]
    ex = [n for n in names if ".experts." in n]
    assert {int(n.split(".")[5]) for n in ex} == keep
    assert len([n for n in ex if n.endswith(".qweight_type")]) == 4 and len([n for n in ex if n.endswith(".qweight")]) == 4
    assert "model.layers.0.input_layernorm.weight" in names  # the dense set is never filtered
    # the filter is asked with the PAYLOAD name in both passes (one decision per slice)
    assert all(n.endswith(".qweight") for n in asked)
    # payload reads: the 4 kept expert slices + the dense tensor, never a vetoed slice
    assert len([n for n in read if "_exps" in n]) == 4
    for n, t in got:
        if n.endswith(".qweight"):
            e, proj = int(n.split(".")[5]), n.split(".")[6].split("_")[0]
            assert np.array_equal(t.numpy(), raw[proj][e])


def test_loader_filter_only_under_form_b(monkeypatch):
    from flliper.srt.model_loader.loader import gguf_expert_filter

    class M:
        def weight_name_needed(self, name):
            return False if ".experts.0." in name else ("meta" if ".experts.1." in name else True)

    monkeypatch.setenv("FLLIPER_FORMHP", "0")
    assert gguf_expert_filter(M()) is None  # Form A / classic GGUF boots: the stream is byte-identical
    monkeypatch.setenv("FLLIPER_FORMHP", "1")
    f = gguf_expert_filter(M())
    assert f("model.layers.0.mlp.experts.0.gate_proj.qweight") is False
    assert f("model.layers.0.mlp.experts.1.gate_proj.qweight") is True  # only an explicit False vetoes
    assert f("model.layers.0.mlp.experts.2.gate_proj.qweight") is True
    assert gguf_expert_filter(object()) is None  # a model without the veto


# ============================================================================== 2. the real checkpoint, META build
FORM_ENV = {
    "FLLIPER_FORMHP": "1", "FLLIPER_FORMHP_EXPERT_FORMAT": "gguf", "FLLIPER_FORMHP_GGUF": "1",
    "FLLIPER_FORMHP_GGUF_ARITH": "llama", "FLLIPER_HC_MIXER_INT8": "0", "FLLIPER_FORMHP_DENSE_QUANT": "bf16",
    "FLLIPER_FORMHP_HEAD_QUANT": "bf16", "FLLIPER_FORMHP_SHARED_HC_QUANT": "bf16",
    # carried inert by the profile (Form A words the launcher still hands group D)
    "FLLIPER_UNEVEN_MOE_EXPERT_SHARD": "1", "FLLIPER_MOE_RESIDENT_EXPERT_FRACTION": "0.06,0.462,0.389",
    "FLLIPER_MOE_SCRATCH_SLOTS": "66,48,48",
}
CARD_MIB = (32607, 20480, 20480)
PROJ = {"gate": "gate_proj", "up": "up_proj", "down": "down_proj"}

needs_ckpt = pytest.mark.skipif(not os.path.exists(GGUF_FILE), reason=f"rig checkpoint {GGUF_FILE} absent")


@pytest.fixture(scope="module")
def rig():
    from flliper.srt import formhp_construct as fc
    from flliper.srt import formhp_expert_format as ef

    st = contextlib.ExitStack()
    for k, v in FORM_ENV.items():
        old = os.environ.get(k)
        os.environ[k] = v
        st.callback(lambda k=k, old=old: os.environ.pop(k, None) if old is None else os.environ.__setitem__(k, old))
    from flliper.srt.runtime_context import get_context

    ov = get_context().override_server_args(
        model_path=GGUF_FILE, tokenizer_path=SIBLING, json_model_override_args='{"language_model_only":true}',
        device="cpu", tp_size=3, rank_role=["host", "worker", "worker"], rank_tp_ratio=[1, 0, 0],
        quantization="gguf", load_format="gguf",
    )
    sa = ov.install()
    st.callback(ov.restore)
    old_cd = torch.cuda.current_device
    torch.cuda.current_device = lambda: torch.device("meta")
    st.callback(lambda: setattr(torch.cuda, "current_device", old_cd))
    old_dt = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    st.callback(lambda: torch.set_default_dtype(old_dt))
    import torch.distributed as dist

    from flliper.srt.distributed import init_distributed_environment, initialize_model_parallel
    from flliper.srt.distributed import parallel_state as ps

    if not dist.is_initialized():
        s = socket.socket()
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
        s.close()
        init_distributed_environment(backend="gloo", world_size=1, rank=0, local_rank=0,
                                     distributed_init_method=f"tcp://127.0.0.1:{port}")
        initialize_model_parallel(tensor_model_parallel_size=1)
        st.callback(ps.destroy_distributed_environment)
        st.callback(ps.destroy_model_parallel)
    from flliper.srt.configs.load_config import LoadConfig, LoadFormat
    from flliper.srt.configs.model_config import ModelConfig
    from flliper.srt.model_loader.loader import _get_quantization_config

    mc = ModelConfig.from_server_args(sa)
    lc = LoadConfig(load_format=LoadFormat.GGUF)
    qc = _get_quantization_config(mc, lc)
    ef.activate_from_checkpoint(SIBLING)
    st.callback(lambda: ef.set_current(None))
    boot = fc.solve_boot_plan(fc.BootInputs(budgets_mib=CARD_MIB, vision_built=False, model_dir=SIBLING))
    st.callback(lambda: fc.set_process_boot(None))
    try:
        yield dict(sa=sa, mc=mc, lc=lc, qc=qc, boot=boot)
    finally:
        st.close()


@contextlib.contextmanager
def _rank(rig, rank):
    from flliper.srt import formhp_construct as fc
    from flliper.srt.distributed.utils import set_tp_partition_ratios
    from flliper.srt.managers.scheduler import uneven_family_plans
    from flliper.srt.rank_role import set_form_a_role_plan
    from flliper.srt.runtime_context import get_parallel

    from test_formhp_load_seams_wp11c_p1025 import _parallel_kwargs

    sa = rig["sa"]
    fc.set_process_boot(rig["boot"], fc.ROLES[rank])
    set_tp_partition_ratios(sa.rank_tp_ratio, families=uneven_family_plans(sa) or None, allow_zero=True)
    set_form_a_role_plan(sa.form_a_role_plan(), rank)
    try:
        with get_parallel().override(**_parallel_kwargs(rank)):
            yield
    finally:
        set_tp_partition_ratios(None)
        set_form_a_role_plan(None)
        fc.set_process_boot(None)


def _expert_stream(ck):
    """``gguf_quant_weights_iterator``'s expert names and order (pass 1 markers, pass 2 payload); payload = META tensors of
    one expert's [rows, row_bytes] from the header, tagged with (layer, expert, proj)."""
    import gguf

    for (layer, p), r in sorted(ck.refs.items()):
        for e in range(r.experts):
            yield f"model.layers.{layer}.mlp.experts.{e}.{PROJ[p]}.qweight_type", torch.tensor(r.ggml_type)
    for (layer, p), r in sorted(ck.refs.items()):
        bs, ts = gguf.GGML_QUANT_SIZES[gguf.GGMLQuantizationType(r.ggml_type)]
        for e in range(r.experts):
            t = torch.empty((r.rows, r.cols // bs * ts), dtype=torch.uint8, device="meta")
            t._fh = (layer, e, p)
            yield f"model.layers.{layer}.mlp.experts.{e}.{PROJ[p]}.qweight", t


@needs_ckpt
def test_server_resolves_gguf_config_not_the_sibling_modelopt_block(rig):
    from flliper.srt.layers.quantization.gguf import GGUFConfig

    assert rig["sa"].quantization == "gguf" and rig["mc"].quantization == "gguf"
    assert isinstance(rig["qc"], GGUFConfig)


@needs_ckpt
def test_expert_format_is_gguf_with_the_checkpoint_types(rig):
    from flliper.srt import formhp_expert_format as ef

    assert ef.current().name == "gguf"
    g = rig["boot"].inputs.geometry if hasattr(rig["boot"], "inputs") else None
    if g is not None and getattr(g, "layer_bytes", None):
        assert len(g.layer_bytes) == 48 and max(g.layer_bytes) > min(g.layer_bytes)  # layer 2 (IQ4_XS + Q8_0) is dearer


@needs_ckpt
def test_each_role_builds_gguf_tier_modules_sized_to_the_plan_and_loads_only_its_experts(rig):
    from flliper.srt import formhp_construct as fc
    from flliper.srt.expfmt.loaders.gguf import open_checkpoint
    from flliper.srt.layers.moe.fused_moe_triton.layer import FusedMoE
    from flliper.srt.layers.quantization.gguf import GGUFMoEMethod
    from flliper.srt.model_loader.loader import _initialize_model, gguf_expert_filter

    boot = rig["boot"]
    t = boot.tables
    ck = open_checkpoint(SIBLING)
    total = sum(r.experts for r in ck.refs.values())
    for rank, role in enumerate(fc.ROLES):
        with _rank(rig, rank):
            with torch.device("meta"):
                model = _initialize_model(rig["mc"], rig["lc"], rig["qc"])
            for i, layer in enumerate(model.model.layers):
                ex = layer.mlp.experts
                want = int(boot.slots_of(role, i))
                assert isinstance(ex.quant_method, GGUFMoEMethod), (role, i)
                assert ex._formhp_tier_module and ex.moe_tp_size == 1 and not getattr(ex, "_gguf_expert_shard", False)
                assert ex.num_local_experts == want and ex.w13_qweight.tensor_shape == (want, 1280, 2560)
                assert ex.w2_qweight.tensor_shape == (want, 640, 2560)  # (E, I, H) as vLLM GGUFMoEMethod declares it
            land = []
            orig = FusedMoE._load_gguf_weight

            def spy(this, param, w, shard_id, expert_id, tp_rank, _o=orig):
                if getattr(w, "_fh", None) is not None:
                    land.append((this.layer_id, expert_id, shard_id, w._fh))
                return _o(this, param, w, shard_id, expert_id, tp_rank)

            FusedMoE._load_gguf_weight = spy
            try:
                model.load_weights(_expert_stream(ck))
            finally:
                FusedMoE._load_gguf_weight = orig
            flt = gguf_expert_filter(model)
            assert flt is not None
            kept = {(layer, e, p) for (layer, p), r in ck.refs.items() for e in range(r.experts)
                    if flt(f"model.layers.{layer}.mlp.experts.{e}.{PROJ[p]}.qweight")}
        tier = fc.TIER_OF_ROLE[role]
        assert all(int(t.tier_of[ly][fh[1]]) == tier and int(t.slot_of[ly][fh[1]]) == slot and fh[0] == ly
                   for ly, slot, _s, fh in land), role
        seen = collections.Counter((ly, slot, s) for ly, slot, s, _fh in land)
        assert set(seen.values()) == {1}, role  # w1 / w3 / w2 once per slot
        per_slot = collections.Counter((ly, slot) for ly, slot, _s, _fh in land)
        assert set(per_slot.values()) == {3} and len(per_slot) == sum(int(boot.slots_of(role, i)) for i in range(48))
        # the stream veto keeps exactly what lands: nothing foreign is copied, nothing of the tier is lost
        assert kept == {fh for *_x, fh in land}, role
        assert len(kept) < total
        ex0 = model.model.layers[0].mlp.experts
        assert (ex0.w13_qweight_type.weight_type, ex0.w2_qweight_type.weight_type) == (
            ck.refs[(0, "gate")].ggml_type, ck.refs[(0, "down")].ggml_type)


# ============================================================================== 3. the FORMHP-EXPREC / -PRECISION label of a GGUF arena
def test_exprec_line_names_the_gguf_arena_arithmetic_not_marlin(monkeypatch):
    """A GGUF arena never runs Marlin or the exprec chains (formhp_marlin_grouped dispatches it to the format's own masked_moe first);
    ``attach_card`` must not log -- and put in force for FORMHP-PRECISION -- ``arith=w4a16 kernel=marlin`` for it."""
    from flliper.srt import formhp_expert_format as ef
    from flliper.srt.layers.moe import formhp_exprec as xp

    lines = []
    monkeypatch.setattr(xp, "card_of", lambda dev: xp.CARD_5090)
    monkeypatch.setattr(xp, "_dev_index", lambda dev: 7)
    monkeypatch.setenv("FLLIPER_FORMHP_GGUF_ARITH", "llama")
    ef.set_current(ef.FORMATS["gguf"])
    try:
        res = xp.attach_card(object(), torch.device("cpu"), "host", emit=lines.append)
    finally:
        ef.set_current(None)
    got = xp._IN_FORCE.pop(7)
    assert all(a == "q8_1(llama.cpp)" for a in res.values())
    assert {p: v for p, v in got.items()} == {p: ("q8_1(llama.cpp)", "llama-cuda-gguf-moe") for p in xp.PHASES}
    ex = [ln for ln in lines if "format=gguf" in ln]
    assert ex and "marlin" not in ex[0] and "kernel=llama-cuda-gguf-moe" in ex[0]
    monkeypatch.setenv("FLLIPER_FORMHP_GGUF_ARITH", "a16")
    ef.set_current(ef.FORMATS["gguf"])
    try:
        xp.attach_card(object(), torch.device("cpu"), "host", emit=lines.append)
    finally:
        ef.set_current(None)
    assert xp._IN_FORCE.pop(7)[xp.DECODE][0] == "a16(measurement)"
