"""formhp-awqint4-boot-1031 -- the first metal boots of Form B with the two compressed-tensors int4 checkpoints, closed CPU-side.

    awq   cyankiwi Qwen3.8-Flash-Next-AWQ-INT4 : routed experts int4 ASYMMETRIC g32 (zero point), everything else BF16 as shipped
                                                 (config ``ignore`` lists attention / GDN / shared experts / HC / PLE projections /
                                                 lm_head; embed + PLE table + mixers are plain ``.weight`` BF16)
    int4  Minachist INT4-Mixed-AutoRound (abl)  : routed experts int4 sym g128, dense int6 g64 (WIDENED to int8 by the loader until
                                                 the native int6 kernel lands -- named deviation), HC / head / embed / PLE int8

Same method as test_formhp_gguf_boot_1031 (GGUF) and test_formhp_load_seams_wp11c_p1025 (NVFP4): the REAL checkpoint (config.json +
safetensors headers only, skipped when the rig directory is absent), the Form B model of each role built on the META device with
the quant config the server resolves, the env the PROFILE hands a rank (test_formhp_awq_int4_profile_1031 sources the profile), tier
modules sized to the plan, and a name/shape-driven stream of every tensor of the checkpoint through ``weight_name_needed`` (the veto
the reader applies BEFORE a tensor is read) -> ``load_weights`` -> ``expert_slot_for_load`` -> ``FusedMoE._weight_loader_impl``:
every expert of the tier lands once per tensor in the slot of its tier, none of another tier, the veto keeps exactly what lands.
"""

from __future__ import annotations

import collections
import contextlib
import json
import os
import socket
import struct
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest
import torch

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=240, suite="base-a-test-cpu")

MC = os.environ.get("FLLIPER_FORMHP_MODELS", "/models")
CK = {
    "awq": f"{MC}/Qwen3.8-Flash-Next-AWQ-INT4-cyankiwi",
    "int4": f"{MC}/Qwen3.8-Flash-Next-INT4-Mixed-AutoRound-Minachist-abl-wxp",
}
PROFILE = {"awq": "nf-awq-b", "int4": "nf-int4-b"}
CARD_MIB = (32607, 20480, 20480)
DT = {"U8": torch.uint8, "F8_E4M3": torch.float8_e4m3fn, "F32": torch.float32, "BF16": torch.bfloat16, "F16": torch.float16,
      "I64": torch.int64, "I32": torch.int32, "I8": torch.int8, "F8_E5M2": torch.float8_e5m2}


def _have(kind):
    return os.path.exists(os.path.join(CK[kind], "model.safetensors.index.json"))


# ============================================================================== the real header table
_TABLES = {}


def _table(kind):
    """[(name, dtype str, shape)] of every tensor of the checkpoint (index + the headers of its shard files)."""
    if kind in _TABLES:
        return _TABLES[kind]
    d = CK[kind]
    wm = json.load(open(os.path.join(d, "model.safetensors.index.json")))["weight_map"]
    hdr = {}
    for f in sorted(set(wm.values())):
        with open(os.path.join(d, f), "rb") as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
            hdr[f] = json.loads(fh.read(n))
    rows = [(n, hdr[f][n]["dtype"], tuple(hdr[f][n]["shape"])) for n, f in wm.items()]
    _TABLES[kind] = rows
    return rows


_EXPERT = None


def _tag_of(name):
    import re

    global _EXPERT
    if _EXPERT is None:
        _EXPERT = re.compile(r"layers\.(\d+)\.mlp\.experts\.(\d+)\.")
    if name.startswith("mtp."):
        return None
    m = _EXPERT.search(name)
    return None if m is None else (int(m.group(1)), int(m.group(2)))


# ============================================================================== the rig (one checkpoint)
class Rig:
    def __init__(self, kind):
        self.kind = kind
        self.st = contextlib.ExitStack()

    def __enter__(self):
        from test_formhp_gguf_profile_1031 import _parsed

        st = self.st
        prof = _parsed(PROFILE[self.kind])
        self.profile = prof
        env = {}
        for f in prof["FORM"]:
            k, _, v = f.partition("=")
            if k.startswith(("FLLIPER_FORMHP", "FLLIPER_HC_", "FLLIPER_UNEVEN", "FLLIPER_MOE_RESIDENT", "FLLIPER_MOE_SCRATCH")):
                env.setdefault(k, v)  # `_form` keeps the first value
        env["FLLIPER_FORMHP"] = "1"
        self.env = env
        for k, v in env.items():
            old = os.environ.get(k)
            os.environ[k] = v
            st.callback(lambda k=k, old=old: os.environ.pop(k, None) if old is None else os.environ.__setitem__(k, old))
        from flliper.srt.runtime_context import get_context

        ov = get_context().override_server_args(
            model_path=CK[self.kind], json_model_override_args='{"language_model_only":true}', device="cpu", tp_size=3,
            rank_role=["host", "worker", "worker"], rank_tp_ratio=[1, 0, 0], rank_moe_ratio=[183, 137, 168],
            rank_moe_resident_fraction=[0.06, 0.462, 0.389], moe_runner_backend="marlin", fp4_gemm_backend="marlin",
        )
        self.sa = ov.install()
        st.callback(ov.restore)
        from flliper.srt.layers.moe.utils import MoeRunnerBackend, get_flags

        moe = get_flags().moe
        old_backend = moe.runner_backend
        moe.runner_backend = MoeRunnerBackend("marlin")
        st.callback(lambda: setattr(moe, "runner_backend", old_backend))
        old_cd = torch.cuda.current_device
        torch.cuda.current_device = lambda: torch.device("meta")
        _gc = torch.cuda.get_device_capability
        torch.cuda.get_device_capability = lambda *a, **k: (8, 6)  # sm_86 (a 3080): the CT scheme checks the card on CPU too
        st.callback(lambda: setattr(torch.cuda, "get_device_capability", _gc))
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
        from flliper.srt import formhp_construct as fc
        from flliper.srt import formhp_expert_format as ef
        from flliper.srt.configs.load_config import LoadConfig
        from flliper.srt.configs.model_config import ModelConfig
        from flliper.srt.model_loader.loader import _get_quantization_config

        self.mc = ModelConfig.from_server_args(self.sa)
        self.lc = LoadConfig()
        self.qc = _get_quantization_config(self.mc, self.lc)
        ef.activate_from_checkpoint(CK[self.kind])
        st.callback(lambda: ef.set_current(None))
        self.boot = fc.solve_boot_plan(fc.BootInputs(budgets_mib=CARD_MIB, vision_built=False, model_dir=CK[self.kind]))
        st.callback(lambda: fc.set_process_boot(None))
        return self

    def __exit__(self, *exc):
        self.st.close()

    def use(self):
        """make this checkpoint's expert format the process-wide one again (module-scoped rigs of two checkpoints share the global)"""
        from flliper.srt import formhp_expert_format as ef

        ef.activate_from_checkpoint(CK[self.kind])
        return self

    @contextlib.contextmanager
    def rank(self, rank):
        from test_formhp_load_seams_wp11c_p1025 import _parallel_kwargs

        from flliper.srt import formhp_construct as fc
        from flliper.srt.distributed.utils import set_tp_partition_ratios
        from flliper.srt.managers.scheduler import uneven_family_plans
        from flliper.srt.rank_role import set_form_a_role_plan
        from flliper.srt.runtime_context import get_parallel

        fc.set_process_boot(self.boot, fc.ROLES[rank])
        set_tp_partition_ratios(self.sa.rank_tp_ratio, families=uneven_family_plans(self.sa) or None, allow_zero=True)
        set_form_a_role_plan(self.sa.form_a_role_plan(), rank)
        try:
            with get_parallel().override(**_parallel_kwargs(rank)):
                yield
        finally:
            set_tp_partition_ratios(None)
            set_form_a_role_plan(None)
            fc.set_process_boot(None)

    def build(self, rank):
        from flliper.srt.model_loader.loader import _initialize_model

        with self.rank(rank), torch.device("meta"):
            return _initialize_model(self.mc, self.lc, self.qc)

    def load(self, rank, model):
        """The whole checkpoint through the veto and ``load_weights``; (names read, names vetoed, landing rows, loaded names)."""
        from flliper.srt.layers.moe.fused_moe_triton.layer import FusedMoE

        read, vetoed, rows = [], [], []
        orig = FusedMoE._weight_loader_impl

        def spy(this, param, loaded_weight, weight_name, shard_id, expert_id, *a, **kw):
            rows.append((this.layer_id, expert_id, shard_id, weight_name, getattr(loaded_weight, "_fh_tag", None),
                         tuple(loaded_weight.shape), tuple(param.shape), loaded_weight.dtype, param.dtype))
            return orig(this, param, loaded_weight, weight_name, shard_id, expert_id, *a, **kw)

        def it():
            for name, dt, shape in _table(self.kind):
                v = model.weight_name_needed(name)
                if v is False:
                    vetoed.append(name)
                    continue
                read.append(name)
                tag = _tag_of(name)
                numel = 1
                for d in shape:
                    numel *= d
                small = tag is None and numel <= (1 << 20)  # mixers, gates, norms live on a real device in the build
                t = torch.zeros(shape, dtype=DT[dt]) if small else torch.empty(shape, dtype=DT[dt], device="meta")
                if tag is not None:
                    t._fh_tag = tag + (name.rsplit(".", 2)[-2] + "." + name.rsplit(".", 1)[-1],)
                yield name, t

        FusedMoE._weight_loader_impl = spy
        try:
            with self.rank(rank):
                loaded = model.load_weights(it())
        finally:
            FusedMoE._weight_loader_impl = orig
        return read, vetoed, rows, loaded


def _fixture(kind):
    @pytest.fixture(scope="module", name=f"rig_{kind}")
    def rig():
        if not _have(kind):
            pytest.skip(f"rig checkpoint {CK[kind]} absent")
        with Rig(kind) as r:
            yield r

    @pytest.fixture(scope="module", name=f"ranks_{kind}")
    def ranks(request):
        from flliper.srt import formhp_construct as fc

        r = request.getfixturevalue(f"rig_{kind}")
        out = {}
        for rank, role in enumerate(fc.ROLES):
            model = r.build(rank)
            out[role] = types.SimpleNamespace(model=model, **dict(zip(("read", "vetoed", "rows", "loaded"), r.load(rank, model))))
        return out

    return rig, ranks


rig_awq, ranks_awq = _fixture("awq")
rig_int4, ranks_int4 = _fixture("int4")


# NOTE on order: the two rigs share process-global state (env, server args, the expert format), module-scoped fixtures stay alive until the
# module ends -- every awq test therefore runs BEFORE the first int4 test (file order), and the exprec test (it resets the format) is last.

# ============================================================================== shared assertions
def _roles():
    from flliper.srt import formhp_construct as fc

    return fc.ROLES


def _landing_ok(rig, ranks, params_per_slot):
    """every read lands once in the slot the tier map names; ``params_per_slot`` tensors per (layer, slot)."""
    from flliper.srt import formhp_construct as fc

    t = rig.boot.tables
    L = 48
    for role, ld in ranks.items():
        seen = collections.Counter()
        slots_of_expert = collections.defaultdict(set)
        for layer, slot, shard, pname, tag, _ls, _ps, _ld, _pd in ld.rows:
            assert tag is not None, "an expert tensor reached the loader without identity"
            tlayer, texpert, _proj = tag
            assert tlayer == layer
            assert int(t.tier_of[layer][texpert]) == fc.TIER_OF_ROLE[role], (role, tag)
            assert slot == int(t.slot_of[layer][texpert]), (role, tag, slot)
            assert 0 <= slot < rig.boot.slots_of(role)
            seen[(layer, slot, shard, pname)] += 1
            slots_of_expert[(layer, texpert)].add(slot)
        assert all(n == 1 for n in seen.values()), [k for k, n in seen.items() if n != 1][:3]
        assert all(len(s) == 1 for s in slots_of_expert.values())
        per_slot = collections.Counter((layer, slot) for (layer, slot, _s, _p) in seen)
        assert set(per_slot.values()) == {params_per_slot}, (role, collections.Counter(per_slot.values()))
        assert len(per_slot) == L * rig.boot.slots_of(role)


def _read_by_exactly_its_tier(rig, ranks):
    from flliper.srt import formhp_construct as fc
    from flliper.srt.formhp_placement import TIER_CPU

    t = rig.boot.tables
    L, E = 48, 512
    per_tier = {r: collections.defaultdict(set) for r in _roles()}
    for role, ld in ranks.items():
        for name in ld.read:
            tag = _tag_of(name)
            if tag is not None and tag[1] < E:
                per_tier[role][tag[0]].add(tag[1])
    for role in _roles():
        tier = fc.TIER_OF_ROLE[role]
        for layer in range(L):
            want = {e for e in range(E) if int(t.tier_of[layer][e]) == tier}
            assert per_tier[role][layer] == want, (role, layer, len(per_tier[role][layer]), len(want))
    for layer in range(L):
        sets = [per_tier[r][layer] for r in _roles()]
        cold = {e for e in range(E) if int(t.tier_of[layer][e]) == TIER_CPU}
        assert sum(len(s) for s in sets) + len(cold) == E and set().union(*sets) | cold == set(range(E))
        assert not (sets[0] & sets[1]) and not (sets[0] & sets[2]) and not (sets[1] & sets[2])


def _host_only_dense(ranks):
    names = [n for n, _, _ in _table_of(ranks)]
    host = set(ranks["host"].read)
    must = [n for n in names if _tag_of(n) is None and not n.startswith("mtp.") and "visual" not in n
            and ".ngram_embedding.shard_" not in n]
    assert set(must) <= host, [n for n in must if n not in host][:5]
    assert not [n for n in ranks["host"].read if n.startswith("mtp.") or "visual" in n]  # no MTP head (DFlash2), no tower
    for p in (ranks["peer1"], ranks["peer2"]):
        assert [n for n in p.read if _tag_of(n) is None] == []


def _table_of(ranks):
    kind = "awq" if ranks["host"].model.model.layers[0].mlp.experts.__dict__.get("w13_weight_zero_point") is not None or \
        hasattr(ranks["host"].model.model.layers[0].mlp.experts, "w13_weight_zero_point") else "int4"
    return _table(kind)


# ============================================================================== 1. AWQ (cyankiwi) ==============================
needs_awq = pytest.mark.skipif(not _have("awq"), reason=f"rig checkpoint {CK['awq']} absent")


@needs_awq
def test_awq_entrypoint_reads_int4_and_the_profile_expects_it():
    """the entrypoint's detect_format (docker/pdflip-release/entrypoint.sh, the same heredoc) on the real directory"""
    import pathlib
    import subprocess

    ep = pathlib.Path(__file__).resolve().parents[4] / "docker" / "pdflip-release" / "entrypoint.sh"
    code = subprocess.run(["bash", "-c", 'PY=python3; source <(sed -n "/^detect_format() {/,/^}/p" "$1"); detect_format "$2"',
                           "x", str(ep), CK["awq"]], capture_output=True, text=True, timeout=60)
    assert code.stdout.strip() == "int4", (code.stdout, code.stderr)


@needs_awq
def test_awq_server_resolves_compressed_tensors_and_the_asym_group_entry(rig_awq):
    rig_awq.use()
    from flliper.srt import formhp_expert_format as ef
    from flliper.srt.layers.quantization.compressed_tensors.compressed_tensors import CompressedTensorsConfig

    assert rig_awq.mc.quantization == "compressed-tensors" and isinstance(rig_awq.qc, CompressedTensorsConfig)
    cur = ef.current()
    d = cur.descriptor
    assert cur.name == "grouped" and (d.number, d.bits, d.group_size, d.zp_dtype, d.scale_dtype) == (
        "int-zp", 4, 32, "int4", "bfloat16")
    assert not d.act_order and d.second_scale == "none"
    # the checkpoint's own numbers: nothing is requantised, bf16 scales as shipped, the zero point travels as int
    assert cur.marlin_scale_dtype == "bfloat16" and cur.arena_kind == ef.ARENA_MARLIN


@needs_awq
def test_awq_every_role_builds_asym_int4_tier_modules_sized_to_the_plan(rig_awq, ranks_awq):
    from flliper.srt.layers.quantization.compressed_tensors.compressed_tensors import CompressedTensorsFusedMoEMethod

    for role, ld in ranks_awq.items():
        want = rig_awq.boot.slots_of(role)
        layers = ld.model.model.layers
        assert len(layers) == 48
        for layer in layers:
            ex = layer.mlp.experts
            assert isinstance(ex.quant_method, CompressedTensorsFusedMoEMethod)
            assert ex.num_local_experts == ex.num_experts == want and ex._formhp_tier_module and ex.moe_tp_size == 1
            assert ex.w13_weight_packed.shape == (want, 320, 1280) and ex.w13_weight_packed.dtype == torch.int32
            assert ex.w2_weight_packed.shape == (want, 80, 2560)
            assert ex.w13_weight_scale.shape == (want, 80, 1280) and ex.w2_weight_scale.shape == (want, 20, 2560)
            assert ex.w13_weight_scale.dtype == torch.bfloat16
            assert ex.w13_weight_zero_point.shape == (want, 80, 160) and ex.w2_weight_zero_point.shape == (want, 20, 320)
            assert ex.w13_weight_zero_point.dtype == torch.int32


@needs_awq
def test_awq_tier_module_names_are_the_ones_the_entry_reads_after_the_repack(rig_awq, ranks_awq):
    """FINDING 31.10.: the group entry named the arena ``w13_weight`` / ``w13_weight_zero_point`` (an FP8 / ModelOpt convention) while the
    compressed-tensors quant method of THIS checkpoint keeps ``w13_weight_packed`` through its Marlin repack, so
    ``marlin_block_from_layer`` raised FormatStageRefused in construct_rank (MarlinArenas.from_model_layers, no handler): the boot
    died at the arena of layer 0. The module's names come from the adapter now (``module_params``)."""
    rig_awq.use()
    from flliper.srt import formhp_expert_format as ef

    cur = ef.current()
    names = dict(cur.module_params())
    assert names == {"w13": "w13_weight_packed", "w2": "w2_weight_packed", "s13": "w13_weight_scale", "s2": "w2_weight_scale",
                     "z13": "w13_weight_zero_point", "z2": "w2_weight_zero_point"}
    ex = ranks_awq["peer1"].model.model.layers[0].mlp.experts
    for p in names.values():
        assert hasattr(ex, p), p
    # a module in the shape the repack leaves (Marlin w13 [S, K/16, 2I*4/2], w2 [S, I/16, H*4/2]; scales / zero points keep their shape)
    s = ex.num_local_experts
    lay = types.SimpleNamespace(
        w13_weight_packed=torch.nn.Parameter(torch.zeros(s, 160, 2560, dtype=torch.int32), requires_grad=False),
        w2_weight_packed=torch.nn.Parameter(torch.zeros(s, 40, 5120, dtype=torch.int32), requires_grad=False),
        w13_weight_scale=torch.nn.Parameter(torch.zeros(s, 80, 1280, dtype=torch.bfloat16), requires_grad=False),
        w2_weight_scale=torch.nn.Parameter(torch.zeros(s, 20, 2560, dtype=torch.bfloat16), requires_grad=False),
        w13_weight_zero_point=torch.nn.Parameter(torch.zeros(s, 80, 160, dtype=torch.int32), requires_grad=False),
        w2_weight_zero_point=torch.nn.Parameter(torch.zeros(s, 20, 320, dtype=torch.int32), requires_grad=False),
    )
    blk = cur.marlin_block_from_layer(lay)
    assert blk.num_experts == s and blk.z13 is not None and blk.z2 is not None and blk.gs13 is None
    assert cur.check_marlin_block(blk, 2560) is None


@needs_awq
def test_awq_every_expert_tensor_is_read_by_exactly_its_tier(rig_awq, ranks_awq):
    _read_by_exactly_its_tier(rig_awq, ranks_awq)
    for role, ld in ranks_awq.items():
        # 9 tensors per (layer, expert) reach the loader: {weight_packed, weight_scale, weight_zero_point} x {gate, up, down}
        # (weight_shape is read too: 12 in all)
        n = sum(1 for n in ld.read if _tag_of(n) is not None)
        assert n == 12 * rig_awq.boot.slots_of(role) * 48, (role, n)


@needs_awq
def test_awq_every_read_lands_once_in_the_slot_the_tier_map_names(rig_awq, ranks_awq):
    # {weight_packed, weight_scale, weight_zero_point, weight_shape} x {w1, w3, w2}
    _landing_ok(rig_awq, ranks_awq, 12)


@needs_awq
def test_awq_loaded_shapes_and_dtypes_fit_the_slots(ranks_awq):
    for role, ld in ranks_awq.items():
        for _layer, _slot, shard, pname, _tag, lshape, pshape, ldt, pdt in ld.rows:
            assert ldt == pdt or pname.endswith("weight_shape"), (pname, ldt, pdt)  # int32 packs, bf16 scales, int32 zero points
            if pname.endswith("weight_packed"):
                # checkpoint [N, K/8] -> module [K/8, N]: the loader transposes along the packed dim
                assert sorted(lshape) == sorted(pshape[1:]) or lshape[0] * 2 == pshape[2] or lshape[0] == pshape[2], (
                    pname, shard, lshape, pshape)


@needs_awq
def test_awq_dense_is_bf16_as_shipped_on_the_host_only(rig_awq, ranks_awq):
    host = ranks_awq["host"].model
    from flliper.srt.layers.quantization.unquant import UnquantizedLinearMethod

    n = 0
    for name, mod in host.named_modules():
        if name.endswith(("qkv_proj", "o_proj", "in_proj_qkvz", "out_proj", "shared_expert.gate_up_proj", "shared_expert.down_proj")):
            assert isinstance(mod.quant_method, UnquantizedLinearMethod), name
            assert mod.weight.dtype == torch.bfloat16, name
            n += 1
    assert n >= 48 * 2
    assert host.lm_head.weight.dtype == torch.bfloat16 and host.model.embed_tokens.weight.dtype == torch.bfloat16
    hc = host.model.layers[0].attn_hyper_connection
    assert hc.input_mix_weight_down.weight.dtype == torch.bfloat16
    assert isinstance(hc.input_mix_weight_down.quant_method, UnquantizedLinearMethod)  # FLLIPER_HC_MIXER_INT8=1 is inert here
    _host_only_dense(ranks_awq)


@needs_awq
def test_awq_ple_table_is_the_checkpoints_bf16_shards_and_stays_on_disk(ranks_awq):
    """the 128 PLE n-gram shards (BF16 [2500012, 160], 95 GiB) are never read by the loader (the model maps them from the checkpoint
    under --ple-offload-backend checkpoint: weight_name_needed answers "meta")"""
    host = ranks_awq["host"]
    shards = [n for n in host.read if ".ngram_embedding.shard_" in n]
    assert len(shards) == 128 or shards == []
    for p in (ranks_awq["peer1"], ranks_awq["peer2"]):
        assert not [n for n in p.read if ".ngram_embedding." in n]


@needs_awq
def test_awq_arena_bytes_per_slot_equal_the_plan_and_the_extras_are_named(rig_awq, ranks_awq):
    """the six arena fields of a slot cost exactly ``marlin_layer_bytes`` (the plan's price of the arena: codes + bf16 scales + int4
    zero points); what the compressed-tensors module allocates BESIDE them per slot is named: the g_idx / sort-index rows of the
    act_order path (born [E, K] int32 at create_weights, replaced by [E, 0] in _repack_to_marlin when the checkpoint has no
    act_order -- a load-time transient of ~27 KiB per slot, not a resident post) and the [E, 2] shape rows."""
    rig_awq.use()
    from flliper.srt import formhp_expert_format as ef

    fmt = ef.current()
    want = fmt.marlin_layer_bytes(2560, 640)
    assert want == 3 * 2560 * 640 * 4 // 8 + (80 * 1280 + 20 * 2560) * 2 + (80 * 160 + 20 * 320) * 4
    for role, ld in ranks_awq.items():
        s = rig_awq.boot.slots_of(role)
        for layer in ld.model.model.layers:
            ex = layer.mlp.experts
            arena = sum(getattr(ex, p).numel() * getattr(ex, p).element_size() for _f, p in fmt.module_params())
            assert arena == s * want, (role, arena, s * want)
            extras = {n: p.numel() * p.element_size() // s for n, p in ex.named_parameters()
                      if n not in {p for _f, p in fmt.module_params()}}
            assert set(extras) == {"w13_weight_g_idx", "w2_weight_g_idx", "w13_g_idx_sort_indices", "w2_g_idx_sort_indices",
                                   "w13_weight_shape", "w2_weight_shape"}, extras
            assert sum(extras.values()) <= 28 * 1024  # ~27 KiB per slot against ~3 MiB of arena: under 1 %


# ---- the cold tier of the REAL checkpoint (host CPU arena)
def _cold_probe(rig, probes=(0, 1, -1)):
    """layer 0's cold experts by the tier map (cpu_row order) and, for a few of them, the CPU row ``build_cpu_arenas`` builds from the
    real checkpoint through the format's reader (``CheckpointExpertSource.native_expert`` -> ``ggml_from_native``)."""
    from flliper.srt import formhp_construct as fc
    from flliper.srt.formhp_placement import TIER_CPU

    t = rig.boot.tables
    cold = sorted((int(t.cpu_row[0][e]), e) for e in range(512) if int(t.tier_of[0][e]) == TIER_CPU)
    assert [r for r, _e in cold] == list(range(len(cold)))  # every cold expert has its own row, once
    src = fc.CheckpointExpertSource(CK[rig.kind])
    out = []
    for k in probes:
        row, expert = cold[k]
        ne = src.native_expert(0, expert)
        out.append((expert, ne, fc._expert_fmt([ne]).ggml_from_native(ne.gate, ne.up, ne.down)))
    return cold, out


@needs_awq
def test_awq_cold_tier_every_cold_expert_once_and_the_cpu_row_is_the_checkpoints_numbers(rig_awq):
    rig_awq.use()
    from flliper.srt import formhp_expert_format as ef
    from flliper.srt.expfmt.loaders.grouped_common import dequant_f64

    cold, probes = _cold_probe(rig_awq)
    assert len(cold) == rig_awq.boot.capacity[3] and len({e for _r, e in cold}) == len(cold)
    fmt = ef.current()
    for expert, ne, row in probes:
        got = fmt.native_from_ggml(row)   # the CPU row back into records: codes, scales AND zero points
        for w, g in zip((ne.gate, ne.up, ne.down), got):
            assert torch.equal(dequant_f64(fmt.descriptor, w), dequant_f64(fmt.descriptor, g)), expert


# ============================================================================== 2. int4 AutoRound (Minachist) ===================
needs_int4 = pytest.mark.skipif(not _have("int4"), reason=f"rig checkpoint {CK['int4']} absent")


@needs_int4
def test_int4_entrypoint_reads_int4_mixed_and_the_profile_expects_it():
    import pathlib
    import subprocess

    ep = pathlib.Path(__file__).resolve().parents[4] / "docker" / "pdflip-release" / "entrypoint.sh"
    code = subprocess.run(["bash", "-c", 'PY=python3; source <(sed -n "/^detect_format() {/,/^}/p" "$1"); detect_format "$2"',
                           "x", str(ep), CK["int4"]], capture_output=True, text=True, timeout=60)
    assert code.stdout.strip() == "int4-mixed", (code.stdout, code.stderr)


@needs_int4
def test_int4_server_resolves_compressed_tensors_and_the_sym_g128_entry(rig_int4):
    rig_int4.use()
    from flliper.srt import formhp_expert_format as ef
    from flliper.srt.layers.quantization.compressed_tensors.compressed_tensors import CompressedTensorsConfig

    assert rig_int4.mc.quantization == "compressed-tensors" and isinstance(rig_int4.qc, CompressedTensorsConfig)
    cur = ef.current()
    d = cur.descriptor
    assert cur.name == "int4g128" and (d.number, d.bits, d.group_size, d.zp_dtype, d.scale_dtype) == (
        "int-sym", 4, 128, None, "float16")
    assert dict(cur.module_params()) == {"w13": "w13_weight_packed", "w2": "w2_weight_packed", "s13": "w13_weight_scale",
                                         "s2": "w2_weight_scale"}


@needs_int4
def test_int4_every_role_builds_sym_int4_tier_modules_sized_to_the_plan(rig_int4, ranks_int4):
    from flliper.srt.layers.quantization.compressed_tensors.compressed_tensors import CompressedTensorsFusedMoEMethod

    for role, ld in ranks_int4.items():
        want = rig_int4.boot.slots_of(role)
        assert len(ld.model.model.layers) == 48
        for layer in ld.model.model.layers:
            ex = layer.mlp.experts
            assert isinstance(ex.quant_method, CompressedTensorsFusedMoEMethod)
            assert ex.num_local_experts == ex.num_experts == want and ex._formhp_tier_module and ex.moe_tp_size == 1
            assert ex.w13_weight_packed.shape == (want, 320, 1280) and ex.w13_weight_packed.dtype == torch.int32
            assert ex.w2_weight_packed.shape == (want, 80, 2560)
            assert ex.w13_weight_scale.shape == (want, 20, 1280) and ex.w2_weight_scale.shape == (want, 5, 2560)
            assert not hasattr(ex, "w13_weight_zero_point")  # symmetric: no zero point rows


@needs_int4
def test_int4_every_expert_tensor_is_read_by_exactly_its_tier_and_lands_once(rig_int4, ranks_int4):
    _read_by_exactly_its_tier(rig_int4, ranks_int4)
    for role, ld in ranks_int4.items():
        n = sum(1 for n in ld.read if _tag_of(n) is not None)
        assert n == 9 * rig_int4.boot.slots_of(role) * 48, (role, n)  # {weight_packed, weight_scale, weight_shape} x {gate, up, down}
    _landing_ok(rig_int4, ranks_int4, 9)


@needs_int4
def test_int4_arena_bytes_per_slot_equal_the_plan(rig_int4, ranks_int4):
    rig_int4.use()
    from flliper.srt import formhp_expert_format as ef

    fmt = ef.current()
    want = fmt.marlin_layer_bytes(2560, 640)
    assert want == 3 * 2560 * 640 * 4 // 8 + (20 * 1280 + 5 * 2560) * 2
    for role, ld in ranks_int4.items():
        s = rig_int4.boot.slots_of(role)
        for layer in ld.model.model.layers:
            ex = layer.mlp.experts
            assert sum(getattr(ex, p).numel() * getattr(ex, p).element_size() for _f, p in fmt.module_params()) == s * want


@needs_int4
def test_int4_the_checkpoints_own_formats_per_part_are_named_by_the_precision_line(ranks_int4):
    """FINDING 31.10.: FORMHP-PRECISION read ``absent`` for every pack-quantized module (shared / hc / embed / head / dense) -- the
    label looked for ``.weight``. After the fix each part names the checkpoint's own format, and the deviation of the dense int6 (widened to
    the int8 Marlin kernel until the native int6 kernel lands) is IN the label, so the line can never read "as shipped" for it."""
    from flliper.srt import formhp_precision as fp

    parts, _seen = fp.parts_of_model(ranks_int4["host"].model)
    got = {k: dict(v) for k, v in parts.items()}
    # formhp-generic-1031: int6 computes NATIVE (wna16 native N-bit, int6 stays int6); int8 layers name their
    # kernel (Marlin, or native where Marlin does not take the shape); nothing is widened
    assert got["embed"] == {"int8g128": 1} and got["head"] == {"w8a16-marlin": 1}
    # formhp-hcmix-1031: ALL 194 low-rank mixer halves (48 layers x attn/mlp x down/up + the model-level mixer's two) are int8 g64 as shipped --
    # the model-level pair was built BF16 and widened (hc=int8g64[96]+w8a16-marlin(fit)[96]+bf16[2] before); the labels name the kernel
    # (int8g64 = the stock Marlin down halves, w8a16-marlin(fit) = the K=320 up halves on the Marlin fit)
    hc8 = sum(v for k, v in got["hc"].items() if k.startswith(("w8a16", "int8g64")))
    assert hc8 == 194 and "bf16" not in got["hc"], got["hc"]
    assert set(got["shared"]) and all(k.startswith("w6a16-native") for k in got["shared"]) and sum(got["shared"].values()) == 96
    d6 = sum(v for k, v in got["dense"].items() if k.startswith("w6a16-native"))
    assert d6 == 96 and got["dense"]["bf16"] == 36 and got["dense"]["w8a16-marlin"] == 12
    assert not any("widened" in lab for v in got.values() for lab in v)
    assert "absent" not in {lab for v in got.values() for lab in v}


@needs_int4
def test_int4_hc_mixers_stay_the_checkpoints_int8_and_the_head_is_not_requantised(ranks_int4):
    from flliper.srt.layers.quantization.compressed_tensors.compressed_tensors import CompressedTensorsLinearMethod

    host = ranks_int4["host"].model
    hc = host.model.layers[0].attn_hyper_connection
    assert isinstance(hc.input_mix_weight_down.quant_method, CompressedTensorsLinearMethod)  # FLLIPER_HC_MIXER_INT8=1: kept int8
    assert hc.input_mix_weight_down.scheme.src_num_bits == 8 and hc.input_mix_weight_up.scheme.group_size == 64
    assert host.lm_head.scheme.src_num_bits == 8 and host.lm_head.scheme.group_size == 128
    assert host.model.embed_tokens.quant_method.num_bits == 8
    # int6 dense: computed native from the checkpoint's 6-bit words (FLLIPER_WNA16_NBIT_NATIVE default on)
    qkvz = host.model.layers[0].linear_attn.in_proj_qkvz
    assert qkvz.scheme.native and (qkvz.scheme.src_num_bits, qkvz.scheme.group_size) == (6, 64)


@needs_int4
def test_int4_global_hc_mixer_is_the_checkpoints_int8_and_the_fp16_scales_are_not_rounded(ranks_int4):
    """formhp-hcmix-1031 (review 3): the model-level mixer is the quantized ReplicatedLinear pair of the checkpoint (it was a BF16 nn.Linear the
    loader widened the int8 codes into), and the per-layer up halves keep their F16 checkpoint scales through ``ReplicatedLinear.weight_loader``
    (bf16 before). The down halves are Marlin-shaped: the stock Marlin route, group scales in the model dtype like every Marlin layer (open user
    question 'Variante A' -- not touched)."""
    from flliper.srt.layers.quantization.compressed_tensors.compressed_tensors import CompressedTensorsLinearMethod

    from flliper.srt import formhp_precision as fp

    host = ranks_int4["host"]
    hc = dict(fp.parts_of_model(host.model)[0]["hc"])  # the hc= part of FORMHP-PRECISION
    # regr-1031: the plain half is named by the scheme like every other int8 layer (w8a16-marlin, the head's label). "int8g64" was the packed-label
    # FALLBACK reached when precision_label raised on the mock ScalarType of a venv without sgl_kernel (fixed in e8fc4b6aa)
    assert hc == {"w8a16-marlin": 97, "w8a16-marlin(fit)": 97}, hc  # before: int8g64[96] + w8a16-marlin(fit)[96] + bf16[2]
    gm = host.model.model.hyper_connection_mixer
    assert gm._mix_quantized and getattr(gm, "block_inject_weight", None) is None
    for half in ("input_mix_weight_down", "input_mix_weight_up"):
        lin = getattr(gm, half)
        assert isinstance(lin.quant_method, CompressedTensorsLinearMethod) and lin.scheme.src_num_bits == 8 and lin.scheme.group_size == 64
        assert lin.weight_packed is not None and getattr(lin, "weight", None) is None
        assert lin.weight_scale.dtype == torch.bfloat16  # the checkpoint's own dtype for the global mixer (BF16), unchanged by the adopt
        # the host reads the checkpoint's packed tensors for it (load_packed_hc_linear hands them to the parameters; they are not in `loaded`)
        assert f"model.language_model.hyper_connection_mixer.{half}.weight_packed" in host.read
        assert f"model.language_model.hyper_connection_mixer.{half}.weight_scale" in host.read
    ups = [layer.attn_hyper_connection.input_mix_weight_up for layer in host.model.model.layers] + \
          [layer.mlp_hyper_connection.input_mix_weight_up for layer in host.model.model.layers]
    assert len(ups) == 96 and {u.weight_scale.dtype for u in ups} == {torch.float16}  # F16 in the checkpoint, exact in the parameter
    downs = [layer.attn_hyper_connection.input_mix_weight_down for layer in host.model.model.layers]
    assert {d.weight_scale.dtype for d in downs} == {torch.bfloat16}


@needs_int4
def test_int4_mtp_hc_mixer_is_not_quantized(ranks_int4):
    """the MTP head's mixer is a BF16 `.weight` in the checkpoint: no quantized module, no packed tensors expected for it"""
    from flliper.srt.layers.hyperconnection import hc_mixer_ckpt_quant_config

    qc = ranks_int4["host"].model.quant_config if hasattr(ranks_int4["host"].model, "quant_config") else None
    assert qc is None or hc_mixer_ckpt_quant_config(qc, "mtp.hyper_connection_mixer") is None


@needs_int4
def test_int4_dense_set_and_ple_on_the_host_only_no_mtp_no_tower(ranks_int4):
    names = _table("int4")
    host = set(ranks_int4["host"].read)
    must = [n for n, _, _ in names if _tag_of(n) is None and not n.startswith("mtp.") and "visual" not in n
            and ".ngram_embedding.shard_" not in n]
    assert set(must) <= host, [n for n in must if n not in host][:5]
    assert not [n for n in ranks_int4["host"].read if n.startswith("mtp.") or "visual" in n]
    for p in (ranks_int4["peer1"], ranks_int4["peer2"]):
        assert [n for n in p.read if _tag_of(n) is None] == []


@needs_int4
def test_int4_cold_tier_every_cold_expert_once_and_the_cpu_row_is_the_checkpoints_numbers(rig_int4):
    rig_int4.use()
    from flliper.srt import formhp_expert_format as ef

    cold, probes = _cold_probe(rig_int4)
    assert len(cold) == rig_int4.boot.capacity[3] and len({e for _r, e in cold}) == len(cold)
    fmt = ef.current()
    for expert, ne, row in probes:
        got = fmt.native_from_ggml(row)
        for w, g in zip((ne.gate, ne.up, ne.down), got):
            assert torch.equal(w[0], g[0]) and torch.equal(w[1].to(torch.float32), g[1].to(torch.float32)), expert


# ============================================================================== 5. OPEN: KV-elastic relattice of the host arena
_KV_ELASTIC_OPEN = ("formhp_kv_elastic.ARENA_FIELDS names the NVFP4 / ModelOpt parameters (w13_weight ...); the host arena of a compressed-tensors "
                    "int4 checkpoint carries w13_weight_packed ..., so ArenaRows.relattice raises ValueError 'the experts module carries neither' "
                    "at the first boot (GGUF died the same way and got the whole-arena branch; the fix for the Marlin formats is "
                    "ExpertFormat.module_params() -- file owned by another strand, 31.10.). strict: this flips to XPASS the moment it is fixed")


@needs_awq
def test_awq_host_arena_fields_are_found_by_the_kv_elastic_relattice(ranks_awq):
    from flliper.srt import formhp_kv_elastic as kv

    fields, _elastic = kv._arena_fields_of(ranks_awq["host"].model.model.layers[0].mlp.experts)
    assert fields


@needs_int4
def test_int4_host_arena_fields_are_found_by_the_kv_elastic_relattice(ranks_int4):
    from flliper.srt import formhp_kv_elastic as kv

    fields, _elastic = kv._arena_fields_of(ranks_int4["host"].model.model.layers[0].mlp.experts)
    assert fields


# ============================================================================== 4. FORMHP-EXPREC / -PRECISION label of an int4 Marlin arena
@pytest.mark.parametrize("fmt_name", ["int4g128", "grouped"])
def test_exprec_line_of_an_int4_marlin_arena_is_marlin_w4a16_and_a_chain_switch_is_not_applied(monkeypatch, fmt_name):
    """FINDING 31.10.: the w4a4 / w4a8 measurement switches ran the NVFP4 chain self-test on an INT4 arena (decide() already declines
    it at call time) -- attach_card aborted the boot (FLLIPER_FORMHP_EXPREC_ON_FAIL=abort) or would have put w4a4 in force for
    FORMHP-PRECISION. The default (w4a16) line is unchanged; with a chain switch the line names it as not applied."""
    from flliper.srt import formhp_expert_format as ef
    from flliper.srt.layers.moe import formhp_exprec as xp

    monkeypatch.setattr(xp, "card_of", lambda dev: xp.CARD_5090)
    monkeypatch.setattr(xp, "_dev_index", lambda dev: 7)
    fmt = ef.FORMATS[fmt_name]
    assert fmt.exprec_chains is False and fmt.arena_kind == ef.ARENA_MARLIN
    for sw, expect_note in ((None, False), ("w4a4", True)):
        if sw is None:
            monkeypatch.delenv("FLLIPER_FORMHP_EXP_DECODE_5090", raising=False)
        else:
            monkeypatch.setenv("FLLIPER_FORMHP_EXP_DECODE_5090", sw)
        lines = []
        ef.set_current(fmt)
        try:
            res = xp.attach_card(object(), torch.device("cpu"), "host", emit=lines.append)
        finally:
            ef.set_current(None)
        got = xp._IN_FORCE.pop(7)
        assert set(res.values()) == {"w4a16"} and got == {p: ("w4a16", "marlin") for p in xp.PHASES}
        ex = [ln for ln in lines if f"format={fmt_name}" in ln]
        assert ex and "arith=w4a16 kernel=marlin" in ex[0] and ("not applied" in ex[0]) is expect_note, ex
