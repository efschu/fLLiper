"""WP11c -- the Form B model seams through the REAL model classes and the REAL ``load_weights`` path, no GPU.

WP11b added model seams (``qwen2_moe`` sizes a rank's expert module to its tier, ``qwen4_exp.weight_name_needed``
vetoes the read of another tier's experts, ``_load_weights_with_pool`` remaps expert ids to slots) and tested them
only through the seam functions and text pins. This file builds the real ``Qwen4ExpForConditionalGeneration`` of
Qwen3.8-Flash-Next (target) and the real DFlash2 draft per rank role (host, peer1, peer2) on the META device
(shapes only, no memory), with the REAL config of the dealignai NVFP4 export, the server args / env / role plan the
Form B launcher hands a rank (``--rank-role host,worker,worker --rank-tp-ratio 1,0,0 --rank-moe-ratio ...``,
``FLLIPER_UNEVEN_MOE_EXPERT_SHARD=1``, the Form A residency fractions it still carries), and feeds
``load_weights`` a name/shape-driven iterator built from the REAL safetensors headers of that checkpoint (all 296 475
tensors; fixture ``formhp_dealignai_headers.json.gz``, built by ``tools/formhp_build_header_fixture.py``; the
expert tensors are identity-tagged so the landing of every one is checked).

Asserted: every module is sized to its tier; every expert tensor is READ by exactly the rank of its tier (or by the
host's CPU arena for the cold tier) and by no other; every read lands in the module slot ``slot_of`` names, once;
shapes fit; the dense set lands on the host only; the DFlash2 draft builds no MoE and is not sized to a tier.

CPU shims (the only ones): ``torch.cuda.current_device`` (a layer builds a CUDA-device tensor spec at construction),
a world-size-1 gloo group (``get_pp_group`` must exist); the three-rank topology is ``get_parallel().override``.
"""

from __future__ import annotations

import collections
import contextlib
import gzip
import json
import os
import pathlib
import shutil
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest
import torch

from formhp_plan_vectors import follows

from flliper.srt import formhp_construct as fc
from flliper.srt.formhp_placement import TIER_CPU
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=110, suite="base-a-test-cpu")

FIX = pathlib.Path(__file__).parent / "fixtures"
DRAFT_DIR = pathlib.Path(
    os.environ.get(
        "FLLIPER_FORMHP_DFLASH2_DIR", "/models/Qwen3.8-Flash-Next-DFlash2-incoai"
    )
)
ROLES = fc.ROLES
DT = {"U8": torch.uint8, "F8_E4M3": torch.float8_e4m3fn, "F32": torch.float32, "BF16": torch.bfloat16,
      "F16": torch.float16, "I64": torch.int64, "I32": torch.int32, "F8_E5M2": torch.float8_e5m2}

#: what the Form B launcher hands a rank (dry run dry5_l_499a8c940.log, group D argv + group env)
LAUNCHER_ENV = {
    "FLLIPER_FORMHP": "1",
    "FLLIPER_UNEVEN_MOE_EXPERT_SHARD": "1",
    "FLLIPER_MOE_RESIDENT_EXPERT_FRACTION": "0.06,0.462,0.389",
    "FLLIPER_MOE_SCRATCH_SLOTS": "66,48,48",
}
CARD_MIB = (32607, 20480, 20480)  # NVML totals of the rig (5090 + 2 x 3080)


def _parallel_kwargs(rank: int) -> dict:
    return dict(
        tp_size=3, tp_rank=rank, moe_tp_size=3, moe_tp_rank=rank, attn_tp_size=3, attn_tp_rank=rank,
        attn_dp_size=1, attn_dp_rank=0, attn_cp_size=1, attn_cp_rank=0, moe_ep_size=1, moe_ep_rank=0,
        moe_dp_size=1, moe_dp_rank=0, pp_size=1, pp_rank=0, dcp_enabled=False, dcp_size=1, dcp_rank=0,
        attn_dcp_size=1, attn_dcp_rank=0,
    )


def _load_table():
    """(name, dtype, shape) of every tensor of the real checkpoint, expert tensors expanded from their template."""
    d = json.load(gzip.open(FIX / "formhp_dealignai_headers.json.gz", "rt"))
    L, E = d["num_layers"], d["num_experts"]
    rows = [(n, v[0], tuple(v[1])) for n, v in d["other"].items()]
    for layer in range(L):
        for e in range(E):
            for suffix, v in d["expert_template"].items():
                rows.append((suffix.replace("{L}", str(layer)).replace("{E}", str(e)), v[0], tuple(v[1])))
    return rows, L, E


class Rig:
    """Process state of a rank (env, server args, group, shims), restored on exit."""

    def __init__(self, tmp: pathlib.Path):
        self.tmp = tmp
        self._stack = contextlib.ExitStack()

    def __enter__(self):
        import socket

        import torch.distributed as dist

        st = self._stack
        for k, v in LAUNCHER_ENV.items():
            old = os.environ.get(k)
            os.environ[k] = v
            st.callback(lambda k=k, old=old: os.environ.pop(k, None) if old is None else os.environ.__setitem__(k, old))
        model_dir = self.tmp / "model"
        model_dir.mkdir()
        shutil.copy(FIX / "formhp_dealignai_config.json", model_dir / "config.json")
        self.model_dir = str(model_dir)
        from flliper.srt.runtime_context import get_context

        ov = get_context().override_server_args(
            model_path=self.model_dir, json_model_override_args='{"language_model_only":true}', device="cpu",
            tp_size=3, rank_role=["host", "worker", "worker"], rank_tp_ratio=[1, 0, 0], rank_moe_ratio=[183, 137, 168],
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
        st.callback(lambda: setattr(torch.cuda, "current_device", old_cd))
        old_dtype = torch.get_default_dtype()
        torch.set_default_dtype(torch.bfloat16)
        st.callback(lambda: torch.set_default_dtype(old_dtype))
        from flliper.srt.distributed import init_distributed_environment, initialize_model_parallel
        from flliper.srt.distributed import parallel_state as ps

        s = socket.socket()
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
        s.close()
        if not dist.is_initialized():
            init_distributed_environment(backend="gloo", world_size=1, rank=0, local_rank=0,
                                         distributed_init_method=f"tcp://127.0.0.1:{port}")
            initialize_model_parallel(tensor_model_parallel_size=1)

            def _down():
                ps.destroy_model_parallel()
                ps.destroy_distributed_environment()

            st.callback(_down)
        from flliper.srt.configs.load_config import LoadConfig
        from flliper.srt.configs.model_config import ModelConfig
        from flliper.srt.model_loader.loader import _get_quantization_config

        self.model_config = ModelConfig.from_server_args(self.sa)
        self.load_config = LoadConfig()
        self.quant_config = _get_quantization_config(self.model_config, self.load_config)
        st.callback(lambda: fc.set_process_boot(None))
        self.env = dict(os.environ)
        return self

    def __exit__(self, *exc):
        self._stack.close()

    # ---------------------------------------------------------------- one rank
    @contextlib.contextmanager
    def rank_scope(self, rank: int, **topology):
        """The process state of TP rank ``rank`` (partition plan, Form A role plan, topology)."""
        from flliper.srt.distributed.utils import set_tp_partition_ratios
        from flliper.srt.managers.scheduler import uneven_family_plans
        from flliper.srt.rank_role import set_form_a_role_plan
        from flliper.srt.runtime_context import get_parallel

        sa = self.sa
        set_tp_partition_ratios(sa.rank_tp_ratio, families=uneven_family_plans(sa) or None, allow_zero=True)
        set_form_a_role_plan(sa.form_a_role_plan(), rank)
        try:
            with get_parallel().override(**{**_parallel_kwargs(rank), **topology}):
                yield
        finally:
            set_tp_partition_ratios(None)
            set_form_a_role_plan(None)

    def build(self, rank: int, model_config=None, quant_config="target", **topology):
        from flliper.srt.model_loader.loader import _initialize_model

        qc = self.quant_config if quant_config == "target" else quant_config
        with self.rank_scope(rank, **topology), torch.device("meta"):
            return _initialize_model(model_config or self.model_config, self.load_config, qc)


class Landing:
    """Records where every expert tensor lands (FusedMoE._weight_loader_impl, the last step before the copy)."""

    def __init__(self):
        self.rows = []  # (layer, slot, shard, param_name, tag, loaded_shape, param_shape)

    @contextlib.contextmanager
    def watch(self):
        from flliper.srt.layers.moe.fused_moe_triton.layer import FusedMoE

        orig = FusedMoE._weight_loader_impl
        rows = self.rows

        def spy(this, param, loaded_weight, weight_name, shard_id, expert_id, *a, **kw):
            tag = getattr(loaded_weight, "_fh_tag", None)
            rows.append((this.layer_id, expert_id, shard_id, weight_name, tag, tuple(loaded_weight.shape),
                         tuple(param.shape)))
            return orig(this, param, loaded_weight, weight_name, shard_id, expert_id, *a, **kw)

        FusedMoE._weight_loader_impl = spy
        try:
            yield self
        finally:
            FusedMoE._weight_loader_impl = orig


_EXPERT_NAME = None


def _tag_of(name: str):
    import re

    global _EXPERT_NAME
    if _EXPERT_NAME is None:
        _EXPERT_NAME = re.compile(r"layers\.(\d+)\.mlp\.experts\.(\d+)\.")
    if name.startswith("mtp."):
        return None
    m = _EXPERT_NAME.search(name)
    return None if m is None else (int(m.group(1)), int(m.group(2)))


class Loaded:
    def __init__(self, rank, model, read, vetoed, loaded, landing, seconds):
        self.rank, self.model, self.read, self.vetoed, self.loaded = rank, model, read, vetoed, loaded
        self.landing, self.seconds = landing, seconds


def load_rank(rig: Rig, rank: int, model, table) -> Loaded:
    read, vetoed = [], []
    landing = Landing()

    def it():
        for name, dt, shape in table:
            v = model.weight_name_needed(name)  # the veto the file reader applies BEFORE a tensor is read
            if v is False:
                vetoed.append(name)
                continue
            read.append(name)
            tag = _tag_of(name)
            numel = 1
            for d in shape:
                numel *= d
            # the few small parameters that live on a real device (mixers, gates) cannot copy out of a meta tensor
            small = tag is None and numel <= (1 << 20)
            t = torch.zeros(shape, dtype=DT[dt]) if small else torch.empty(shape, dtype=DT[dt], device="meta")
            if tag is not None:
                t._fh_tag = tag + (name.rsplit(".", 2)[-2] + "." + name.rsplit(".", 1)[-1],)
            yield name, t

    t0 = time.time()
    with rig.rank_scope(rank), landing.watch():
        loaded = model.load_weights(it())
    return Loaded(rank, model, read, vetoed, loaded, landing, time.time() - t0)


# =============================================================================================== fixtures
@pytest.fixture(scope="module")
def rig(tmp_path_factory):
    with Rig(tmp_path_factory.mktemp("formhp_wp11c")) as r:
        yield r


@pytest.fixture
def as_the_rig(rig, monkeypatch):
    """The environment the module's plan and models were made in (conftest's settings for every test come later): for a test that solves a plan of its own and holds it against them."""
    for k in set(os.environ) - set(rig.env):
        monkeypatch.delenv(k)
    for k, v in rig.env.items():
        if os.environ.get(k) != v:
            monkeypatch.setenv(k, v)


@pytest.fixture(scope="module")
def table():
    return _load_table()


@pytest.fixture(scope="module")
def boot(rig):
    """The plan of the rig: real NVML totals, spec posts (no checkpoint directory to measure the MTP from). The rig's
    server args carry language_model_only (no tower is built), so the plan books no vision post -- the same answer
    formhp_prepare_process derives from those server args (formhp-vision-1026: vision_built_from_server_args reads the
    override too)."""
    return fc.solve_boot_plan(fc.BootInputs(budgets_mib=CARD_MIB, vision_built=False))


@pytest.fixture(scope="module")
def ranks(rig, boot, table):
    rows, _L, _E = table
    out = {}
    for rank, role in enumerate(ROLES):
        fc.set_process_boot(boot, role)
        model = rig.build(rank)
        out[role] = load_rank(rig, rank, model, rows)
    fc.set_process_boot(None)
    return out


# =================================================================================================== tests
def test_fixture_is_the_real_checkpoint_shape(table):
    rows, L, E = table
    assert (L, E) == (48, 512) and len(rows) == 296_475
    names = {n for n, _, _ in rows}
    assert "model.language_model.layers.47.mlp.experts.511.down_proj.weight_scale_2" in names
    # the BF16 fused MTP experts (dealignai shape) are there and are the only fused expert tensors
    assert {n for n in names if n.startswith("mtp.") and "experts" in n and "gate_up" in n}


def test_plan_is_the_real_solver_plan(boot):
    # regr-1031: 128/140/140/104 was the FP8-dense plan of 26.10.; the default plan is BF16 dense since 5e93e5dac (formhp-densebf16-1030)
    # + ab18a4c58 sharedhc-1030 + c2e7fd792 / 6d7e1673d / 0d34c92a1 / pdconc books -- spec posts, no tower
    # .. (89/138/136/149). This plan is solved as a server solves it, without the settings conftest gives every test, so all of the later books are in it: the three posts of
    # formhp_plan_vectors (-2, and -3 on each 3080); a prompt is read before the rounds go on (be1839d8d2, 05.11.), so the 5090 needs no second lane's workspaces, 473 MiB = +3.7 there; no card keeps an
    # automatic reserve (26a485862e, 14.11.: a plan is what is booked), 640 MiB = +5.1 on the 5090, 320 on the first 3080 and 576 on the second = +2.5 and +4.6
    assert boot.capacity == {0: 96, 1: 138, 2: 138, 3: 140} and follows(boot)


def test_modules_are_sized_to_their_tier_not_cut_again_by_form_a(ranks, boot):
    """The defect: the launcher's Form A inputs (--rank-moe-ratio + FLLIPER_UNEVEN_MOE_EXPERT_SHARD=1) re-sharded the
    tier-sized module (host: 134 slots -> 51)."""
    for role, ld in ranks.items():
        want = boot.slots_of(role)
        layers = ld.model.model.layers
        assert len(layers) == 48
        for layer in layers:
            ex = layer.mlp.experts
            assert ex.num_local_experts == ex.num_experts == want, (role, layer.layer_id, ex.num_local_experts)
            assert not getattr(ex, "_gguf_expert_shard", False)
            assert ex._formhp_tier_module and ex._expert_offload_fraction == 1.0 and not ex._moe_offload_enabled
            assert ex.moe_tp_size == 1 and ex.moe_ep_size == 1
            assert ex.w13_weight.shape == (want, 1280, 1280) and ex.w2_weight.shape == (want, 2560, 320)
            assert ex.w13_weight_scale.shape == (want, 1280, 160) and ex.w2_weight_scale.shape == (want, 2560, 40)
            assert ex.w13_weight_scale_2.shape == (want, 2) and ex.w2_weight_scale_2.shape == (want,)
            assert ex.w13_input_scale.shape[0] == want and ex.w2_input_scale.shape[0] == want


def test_every_expert_tensor_is_read_by_exactly_its_tier(ranks, boot, table):
    rows, L, E = table
    t = boot.tables
    per_tier = {r: collections.defaultdict(set) for r in ROLES}
    for role, ld in ranks.items():
        for name in ld.read:
            tag = _tag_of(name)
            if tag is not None and tag[1] < E:
                per_tier[role][tag[0]].add(tag[1])
    for role in ROLES:
        tier = fc.TIER_OF_ROLE[role]
        for layer in range(L):
            want = {e for e in range(E) if int(t.tier_of[layer][e]) == tier}
            assert per_tier[role][layer] == want, (role, layer, len(per_tier[role][layer]), len(want))
    # the three GPU tiers plus the host's CPU arena partition every (layer, expert), no overlap
    for layer in range(L):
        sets = [per_tier[r][layer] for r in ROLES]
        cold = {e for e in range(E) if int(t.tier_of[layer][e]) == TIER_CPU}
        assert sum(len(s) for s in sets) + len(cold) == E
        assert set().union(*sets) | cold == set(range(E))
        assert not (sets[0] & sets[1]) and not (sets[0] & sets[2]) and not (sets[1] & sets[2])
    # every one of the 12 tensors of a (layer, expert) is read, not just some of them
    for role, ld in ranks.items():
        n_expert_tensors = sum(1 for n in ld.read if _tag_of(n) is not None)
        assert n_expert_tensors == 12 * boot.slots_of(role) * L


def test_every_read_lands_once_in_the_slot_the_tier_map_names(ranks, boot):
    t = boot.tables
    for role, ld in ranks.items():
        seen = collections.Counter()
        slots_of_expert = collections.defaultdict(set)
        for layer, slot, shard, pname, tag, _ls, _ps in ld.landing.rows:
            assert tag is not None, "an expert tensor reached the loader without identity (the tag was lost)"
            tlayer, texpert, _proj = tag
            assert tlayer == layer
            assert int(t.tier_of[layer][texpert]) == fc.TIER_OF_ROLE[role], (role, tag)
            assert slot == int(t.slot_of[layer][texpert]), (role, tag, slot, int(t.slot_of[layer][texpert]))
            assert 0 <= slot < boot.slots_of(role)
            seen[(layer, slot, shard, pname)] += 1
            slots_of_expert[(layer, texpert)].add(slot)
        assert all(n == 1 for n in seen.values()), [k for k, n in seen.items() if n != 1][:3]
        assert all(len(s) == 1 for s in slots_of_expert.values())
        # 12 tensors per (layer, slot): {weight, weight_scale, weight_scale_2, input_scale} x {gate, up, down}
        per_slot = collections.Counter((layer, slot) for (layer, slot, _s, _p) in seen)
        assert set(per_slot.values()) == {12}, collections.Counter(per_slot.values())
        assert len(per_slot) == 48 * boot.slots_of(role)


def test_loaded_shapes_fit_the_slots(ranks):
    for role, ld in ranks.items():
        for _layer, _slot, shard, pname, _tag, lshape, pshape in ld.landing.rows:
            if pname.endswith("weight"):
                if shard in ("w1", "w3"):
                    assert lshape[0] * 2 == pshape[1] and lshape[1] == pshape[2], (pname, lshape, pshape)
                else:
                    assert lshape == pshape[1:], (pname, lshape, pshape)


def test_dense_set_lands_on_the_host_only_and_peers_keep_experts_alone(ranks, table):
    """Peers hold routed experts and NOTHING else: not even the router (only the host routes; the Form A worker's
    router would be 0.117 GiB per peer outside every plan post)."""
    rows, L, E = table
    names = [n for n, _, _ in rows]
    host, p1, p2 = ranks["host"], ranks["peer1"], ranks["peer2"]
    non_expert = [n for n in names if _tag_of(n) is None]
    host_read = set(host.read)
    # the host reads every dense tensor of the language model, routers included (mtp / visual are dropped by name)
    must = [n for n in non_expert if not n.startswith("mtp.") and "visual" not in n]
    assert set(must) <= host_read, [n for n in must if n not in host_read][:5]
    assert not [n for n in host.read if n.startswith("mtp.") or "visual" in n]
    assert len({n for n in host.read if ".mlp.gate." in n}) == L
    for p in (p1, p2):
        assert [n for n in p.read if _tag_of(n) is None] == []
        for layer in p.model.model.layers:
            assert layer.mlp.gate is None and layer.mlp.experts is not None  # no router module is even built
    assert ranks["host"].model.model.layers[0].mlp.gate is not None


#: parameters a Form B peer constructs but the checkpoint veto never feeds (Form A worker behaviour, unchanged): the
#: shared-expert gate. The peer forward is router + experts only (formhp_worker_forward), so it stays uninitialised
#: and unread. (The q/k norms of the attention layers were here too: a peer builds none any more, see below.)
PEER_UNUSED = {
    "model.layers.{}.mlp.shared_expert_gate.weight": 48,
}


def test_no_parameter_of_a_module_stays_unloaded(ranks):
    import re

    for role, ld in ranks.items():
        params = {n for n, p in ld.model.named_parameters() if p.numel() > 0}
        missing = sorted(params - set(ld.loaded or ()))
        if role == "host":
            assert not missing, (role, len(missing), missing[:8])
        else:
            kinds = collections.Counter(re.sub(r"\.(\d+)\.", ".{}.", n, count=1) for n in missing)
            assert dict(kinds) == PEER_UNUSED, (role, dict(kinds))
            assert not [n for n, p in ld.model.named_parameters() if p.numel() > 0 and any(w in n for w in ("q_norm", "k_norm", "_proj.weight", "_proj.qweight")) and ".experts." not in n], role
        # the experts (and, on the host, the router) of every layer are never among the unloaded ones
        assert not [n for n in missing if ".experts." in n or ".mlp.gate." in n]


def test_real_model_blocks_feed_construct_rank(ranks, boot):
    """What ``construct_for_model_runner`` / ``construct_rank`` read off the REAL module tree: 48 MoE blocks with
    layer ids 0..47, every arena block holding exactly the tier's slots."""
    from flliper.srt.form_a_worker_forward import form_a_moe_blocks

    for role, ld in ranks.items():
        blocks = form_a_moe_blocks(ld.model.model)
        assert [lid for lid, _ in blocks] == list(range(boot.num_layers))
        arenas = fc.MarlinArenas.from_model_layers(blocks)
        assert {b.num_experts for b in arenas.blocks.values()} == {boot.slots_of(role)}


def test_prepare_process_publishes_the_plan_the_modules_are_sized_by(rig, boot, monkeypatch):
    """``ModelRunner`` -> ``formhp_prepare_process`` (before ``load_model``) with a fake runner and a fake TP group
    (``all_gather_object`` = the three NVML totals): it publishes the same plan as ``solve_boot_plan``, and the
    construction seam then sizes the module by it. Wrong role / tp size are refused by name."""
    from types import SimpleNamespace

    class Group:
        def all_gather_object(self, obj):
            # formhp-slots-1026: each rank gathers (card total, its user reserve)
            # regr-1031: formhp-statecache-1029 (4541d6c3f) adds the host's VMM answer to the tuple (total, reserve, ok, reason, granule)
            assert isinstance(obj, tuple) and len(obj) >= 2
            return [(m, 0) for m in CARD_MIB]

    monkeypatch.setattr(fc, "_card_total_mib", lambda mr: CARD_MIB[int(mr.tp_rank)])
    # formhp-mamba-1026: the ``boot`` fixture is priced without a GDN geometry input; the GDN post itself is pinned in
    # test_formhp_gdn_state_1026.py -- here only the publication of the plan is under test
    monkeypatch.setattr(fc, "_plan_gdn_post", lambda sa, model_dir, **kw: None)  # kw: statecache / granule (4541d6c3f)
    import flliper.srt.distributed as dist_mod

    monkeypatch.setattr(dist_mod, "get_tp_group", lambda: Group())
    # The plan it publishes is the solver's answer to what it derived from the launch: the cards' totals, no tower (language_model_only) and the context of the server's arguments. The ``boot`` fixture's
    # inputs name no context, the solver's own 262,144 tokens stand there: another plan since the launch's context is priced.
    solved, real = [], fc.solve_boot_plan
    monkeypatch.setattr(fc, "solve_boot_plan", lambda inputs: solved.append((inputs, real(inputs))) or solved[-1][1])
    first = None
    for rank, role in enumerate(ROLES):
        fc.set_process_boot(None)
        got = fc.formhp_prepare_process(SimpleNamespace(tp_size=3, tp_rank=rank, gpu_id=rank, is_draft_worker=False))
        assert got is not None and fc.get_process_boot()[1] == role
        inputs, plan = solved[-1]
        assert got is plan and follows(got) and tuple(inputs.budgets_mib) == CARD_MIB and not inputs.vision_built and inputs.context_tokens == fc._plan_context_tokens(rig.sa)
        first = first or got
        assert got.capacity == first.capacity                                        # every rank the same plan
        assert (got.tables.tier_of == first.tables.tier_of).all() and (got.tables.slot_of == first.tables.slot_of).all()
        assert fc.local_expert_count(512) == got.slots_of(role) and fc.local_expert_count(512, is_nextn=True) == 512
    # the solo draft runner (is_draft_worker) plans nothing and leaves the target's plan alone
    assert fc.formhp_prepare_process(SimpleNamespace(tp_size=1, tp_rank=0, gpu_id=0, is_draft_worker=True)) is None
    with pytest.raises(fc.FormhpConstructError, match="tp-size 3"):
        fc.formhp_prepare_process(SimpleNamespace(tp_size=2, tp_rank=0, gpu_id=0, is_draft_worker=False))
    fc.set_process_boot(None)


def test_checkpoint_index_is_parsed_once_for_the_cold_tier_reads(tmp_path, monkeypatch):
    """The cold tier reads 110 x 48 x 3 projections through ``load_expert_projection``; the 296k-entry index
    (34 MB, 0.22 s) must be parsed once, not once per projection (~58 min of json at boot)."""
    import json as _json

    from flliper.srt.layers.moe import formhp_cpu_nvfp4 as cn

    (tmp_path / "model.safetensors.index.json").write_text(_json.dumps({"weight_map": {"a": "s.safetensors"}}))
    calls = []
    real = _json.load
    monkeypatch.setattr(cn.json, "load", lambda fh: calls.append(1) or real(fh))
    for _ in range(50):
        assert cn.checkpoint_weight_map(str(tmp_path)) == {"a": "s.safetensors"}
    assert len(calls) == 1
    (tmp_path / "model.safetensors.index.json").write_text(_json.dumps({"weight_map": {"b": "t2.safetensors", "c": "u.safetensors"}}))
    assert cn.checkpoint_weight_map(str(tmp_path)) == {"b": "t2.safetensors", "c": "u.safetensors"}  # a changed index is re-read


def test_formhp_off_leaves_the_classic_module(rig, boot):
    """Default path unchanged: without FLLIPER_FORMHP the tier scope is off, the seams are identities, and the
    module is the classic one (512 experts, no tier flag)."""
    from flliper.srt.runtime_context import get_context, get_parallel

    saved = {k: os.environ.pop(k, None) for k in LAUNCHER_ENV}
    fc.set_process_boot(boot, "host")
    try:
        assert fc.local_expert_count(512) == 512
        assert fc.routed_expert_needed("model.language_model.layers.3.mlp.experts.300.up_proj.weight", 512)
        with get_context().override_server_args(
            model_path=rig.model_dir, json_model_override_args='{"language_model_only":true}', device="cpu",
            moe_runner_backend="marlin", fp4_gemm_backend="marlin",
        ):
            from flliper.srt.model_loader.loader import _initialize_model

            with get_parallel().override(**{**_parallel_kwargs(0), "tp_size": 1, "moe_tp_size": 1, "attn_tp_size": 1}), \
                    torch.device("meta"):
                model = _initialize_model(rig.model_config, rig.load_config, rig.quant_config)
        ex = model.model.layers[0].mlp.experts
        assert not ex._formhp_tier_module and not fc.in_tier_module_scope()
        assert ex.num_experts == ex.num_local_experts == 512
    finally:
        for k, v in saved.items():
            if v is not None:
                os.environ[k] = v
        fc.set_process_boot(None)


def test_dflash2_draft_has_no_moe_and_is_not_sized_to_the_tier(rig, boot):
    """The solo DFlash2 draft builds in the SAME process as the target (a boot plan is installed on the host): it
    contains no routed-expert module, its parameter shapes are identical with and without Form B and for every
    role, and the REAL ``load_weights`` over the real draft checkpoint header (names + shapes) loads every
    parameter (the model raises on an unloaded one) with every checkpoint tensor consumed."""
    pytest.importorskip("safetensors")
    if not (DRAFT_DIR / "config.json").exists():
        pytest.skip(f"DFlash2 draft directory not present: {DRAFT_DIR}")
    from safetensors import safe_open

    from flliper.srt.configs.model_config import ModelConfig
    from flliper.srt.layers.moe.fused_moe_triton.layer import FusedMoE
    from flliper.srt.models.qwen2_moe import Qwen2MoeSparseMoeBlock

    solo = dict(tp_size=1, tp_rank=0, moe_tp_size=1, moe_tp_rank=0, attn_tp_size=1, attn_tp_rank=0)
    with safe_open(str(DRAFT_DIR / "model.safetensors"), framework="pt") as f:
        ck = {k: (f.get_slice(k).get_dtype(), tuple(f.get_slice(k).get_shape())) for k in f.keys()}
    names = {}
    shapes = {}
    for formhp in (True, False):
        for role in ROLES:
            fc.set_process_boot(boot if formhp else None, role)
            if formhp:
                os.environ["FLLIPER_FORMHP"] = "1"
            else:
                os.environ.pop("FLLIPER_FORMHP", None)
            try:
                dmc = ModelConfig.from_server_args(rig.sa, model_path=str(DRAFT_DIR), is_draft_model=True)
                draft = rig.build(0, model_config=dmc, quant_config=None, **solo)
                assert type(draft).__name__ == "DFlash2DraftModel"
                assert not [n for n, m in draft.named_modules() if isinstance(m, (FusedMoE, Qwen2MoeSparseMoeBlock))]
                shapes[(formhp, role)] = {n: tuple(p.shape) for n, p in draft.named_parameters()}
                if formhp and role == "host":
                    # CPU tensors from torch.empty: no pages are touched, the meta parameters take no copy
                    wanted = ((k, torch.empty(sh, dtype={"BF16": torch.bfloat16, "F32": torch.float32}[dt]))
                              for k, (dt, sh) in ck.items())
                    loaded = draft.load_weights(wanted)  # raises by name if a parameter stays unloaded
                    names["loaded"] = loaded
            finally:
                os.environ["FLLIPER_FORMHP"] = "1"
    base = shapes[(False, "host")]
    assert base and all(s == base for s in shapes.values())




def test_mtp_draft_is_the_only_exempt_module_and_loads_with_form_b_on(rig, boot):
    """``--formhp-drafter mtp`` (NEXTN on the checkpoint's own MTP): the draft is built solo on the host in the same
    process as the target, ``is_nextn`` exempts it from the tier sizing and from the tier scope -- 512 BF16 fused
    experts (the 4.86 GiB the plan reads from the headers), loaded by its own loader from the 31 ``mtp.*`` tensors
    of the real checkpoint (lm_head and embeddings come from the target)."""
    from flliper.srt.configs.model_config import ModelConfig
    from flliper.srt.layers.moe.fused_moe_triton.layer import FusedMoE

    rows, _L, _E = _load_table()
    fc.set_process_boot(boot, "host")
    solo = dict(tp_size=1, tp_rank=0, moe_tp_size=1, moe_tp_rank=0, attn_tp_size=1, attn_tp_rank=0)
    try:
        mc = ModelConfig.from_server_args(rig.sa, is_draft_model=True)
        draft = rig.build(0, model_config=mc, quant_config=rig.quant_config, **solo)
        assert type(draft).__name__ == "Qwen4ExpForCausalLMMTP"
        ex = draft.model.layers[0].mlp.experts
        assert isinstance(ex, FusedMoE) and not ex._formhp_tier_module
        assert ex.num_experts == ex.num_local_experts == 512
        assert ex.w13_weight.shape == (512, 1280, 2560) and ex.w13_weight.dtype == torch.bfloat16
        read = []

        def it():
            for name, dt, shape in rows:
                if draft.weight_name_needed(name) is False:
                    continue
                read.append(name)
                numel = 1
                for d in shape:
                    numel *= d
                yield name, (torch.zeros(shape, dtype=DT[dt]) if numel <= (1 << 20) else torch.empty(shape, dtype=DT[dt]))

        with rig.rank_scope(0, **solo):
            loaded = draft.load_weights(it())
        assert len(read) == 31 and all(n.startswith("mtp.") for n in read)
        unloaded = sorted({n for n, p in draft.named_parameters() if p.numel() > 0} - set(loaded or ()))
        assert unloaded == ["lm_head.weight", "model.embed_tokens.weight"], unloaded
    finally:
        fc.set_process_boot(None)


def _header_only_checkpoint(dest: pathlib.Path, rows) -> str:
    """The real dealignai tensor table as a directory of header-only safetensors shards + the index (49 files, no
    payload): what the planner's reader (``read_tensor_table``) and ``solve_boot_plan`` read, byte for byte."""
    import re
    import struct

    by, wm = {}, {}
    for name, dt, shape in rows:
        m = re.search(r"layers\.(\d+)\.mlp\.experts\.", name)
        shard = f"layer-{int(m.group(1)):05d}.safetensors" if (m and not name.startswith("mtp.")) else "other.safetensors"
        by.setdefault(shard, {})[name] = {"dtype": dt, "shape": list(shape), "data_offsets": [0, 0]}
        wm[name] = shard
    for shard, h in by.items():
        blob = json.dumps(h, separators=(",", ":")).encode()
        (dest / shard).write_bytes(struct.pack("<Q", len(blob)) + blob)
    (dest / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": wm}))
    return str(dest)


def test_loader_plan_bytes_equal_the_bytes_the_modules_hold(ranks, boot, table, tmp_path, as_the_rig):
    """The planner (MTP measured from the headers, loader plan per destination) and the REAL modules the seams build
    agree to the byte: a peer's module == ``gpu:rankN`` (experts only, no router); the cold tier is 103 slots; the BF16 MTP the
    drafter-mtp path loads is 4.856 GiB."""
    rows, L, E = table
    d = _header_only_checkpoint(tmp_path, rows)
    b2 = fc.solve_boot_plan(fc.BootInputs(budgets_mib=CARD_MIB, model_dir=d, with_loader_plan=True, vision_built=False))
    # spec posts book half the dense post as the FP8 saving (134 host slots); the checkpoint's measured FP8 set frees
    # 3.313 GiB, not 3.425 (routers / norms / tiny tables stay BF16, one fp32 scale per row) -> 133 / 111
    # regr-1031: 128/140/140/104 was the FP8-dense plan of 26.10.; the default plan is BF16 dense since 5e93e5dac (formhp-densebf16-1030)
    # + ab18a4c58 sharedhc-1030 + c2e7fd792 / 6d7e1673d / 0d34c92a1 / pdconc books -- spec posts, no tower; what came since: test_plan_is_the_real_solver_plan
    # A BF16 dense set takes no FP8 saving, so the measured one moves nothing. What a checkpoint does move: its embedding, 1.184 of the vocabulary's 2.37 GiB, stands in pinned host RAM (FORMHP-EMBED-HOST),
    # 9.6 experts behind the 96.5 the 5090 has without
    assert b2.capacity == {0: 106, 1: 138, 2: 138, 3: 130} and follows(b2), (b2.capacity, b2.notes)
    assert b2.plan.posts.embed_head_gib == pytest.approx(1.184, abs=1e-3) and "FORMHP-EMBED-HOST" in {k[0]: k[2] for k in b2.plan.posts.sources}["embed_head_gib"]
    # formhp-resident-1026: besides the "vision tower NOT BUILT" note (the rig's language_model_only) only the MTP one
    # regr-1031: + the VRAM ledger lines (formhp-vramledger-1029: 1 summary + 3 cards) and the chunk room note (formhp-hostslots-1026, room ON:
    # the HC-mix / PLE-conv transients are no fixed post under it, so their two booking notes are gone)
    # (the plan names more of what it booked with every post: what is asked here is that these are there and that none says the FP8 quantiser is missing)
    for word in ("MTP head 4.856 GiB", "vision tower NOT BUILT", "VRAM ledger (formhp-vramledger-1029)", "chunk room ON"):
        assert sum(n.startswith(word) for n in b2.notes) == 1, (word, b2.notes)
    assert sum(n.startswith("FORMHP-VRAMLEDGER PLAN") for n in b2.notes) == 3 and not [n for n in b2.notes if "FP8 quantiser" in n]
    assert "MTP measured" in b2.posts_source and "dense FP8 set measured" in b2.posts_source
    lp = b2.loader_plan
    assert lp is not None and lp.total_tensors == 296_475
    gib = 2.0**30
    assert abs(lp.bytes_per_dest["cpu:draft"] / gib - 4.856) < 0.001
    assert abs(lp.bytes_per_dest["cpu:cold"] / gib - b2.capacity[3] * b2.plan.geometry.slot_gib) < 0.01  # (26.10.: 105 slots)
    for role, dest in (("peer1", "gpu:rank1"), ("peer2", "gpu:rank2")):
        model = ranks[role].model
        held = sum(p.numel() * p.element_size() for n, p in model.named_parameters() if ".experts." in n)
        # formhp-vision-1026: no tower on any peer (built -> on the host; here not built -> "skip:not-built")
        assert held == lp.bytes_per_dest[dest], (role, held, lp.bytes_per_dest[dest])
        assert not [n for n, _ in model.named_parameters() if ".mlp.gate." in n]
    # the host module holds the same experts + router bytes on top of its dense set
    host = ranks["host"].model
    held = sum(p.numel() * p.element_size() for n, p in host.named_parameters() if ".experts." in n or ".mlp.gate." in n)
    assert 0 < held < lp.bytes_per_dest["gpu:rank0"]
