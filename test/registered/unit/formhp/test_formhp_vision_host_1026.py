"""formhp-vision-1026 -- Form B builds the vision tower on the HOST, unsharded, and books it there.

Image requests via OpenWebUI must WORK on nf-formb (the boot so far passed --no-enable-multimodal and the
plan said "vision tower NOT BUILT"); rule 14.10.: new features ON. After the peer detach the host is a world of one and
the peers never run model code, so the tower runs on the host with weight-TP = 1 and no collective in its forward.

What is pinned here (CPU only, no distributed init, no model load):
  * the role predicate: host builds (rank-local), peers skip, everything that is not Form B is untouched;
  * a tiny Qwen3-VL tower built with the host's construction has tp_size 1 everywhere and runs its forward with every
    tensor-parallel collective replaced by a bomb;
  * get_image_feature / get_video_feature call the tower directly on the host (never the DP-sharded all_gather path);
  * the plan books the measured tower on rank 0 (dealignai: 0.836 GiB -> 134 -> 127 host slots), peers carry none;
  * the launcher: an unset --pdflip-vision under --formhp becomes resident (named line), off stays off, transient and a
    language_model_only EXTRA-D are refused by name, the mrope extent-only default rides group D's env;
  * the scheduler materializes mm inputs rank-locally on a detached host; the load ledger books the tower apart.
"""

import dataclasses
import inspect
import logging
import os
import shlex
from types import SimpleNamespace

import pytest
import torch

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from formhp_plan_vectors import follows

from flliper.srt import formhp_construct as fc  # noqa: E402
from flliper.srt import formhp_vision as fv  # noqa: E402
from flliper.srt.environ import envs  # noqa: E402
from flliper.srt.formhp_plan import FormHPPosts  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

CARDS = (32607, 20480, 20480)
DEALIGNAI = "/tmp/formb_dry/models/Qwen3.8-Flash-Next-ABLITERATED-NVFP4-dealignai"


# --------------------------------------------------------------------------- the role predicate
def test_role_is_none_off_form_b():
    with envs.FLLIPER_FORMHP.override(False):
        assert fv.formhp_vision_role() is None


@pytest.mark.parametrize("role,want", [("host", fv.VISION_HOST), ("peer1", fv.VISION_PEER_SKIP),
                                       ("peer2", fv.VISION_PEER_SKIP)])
def test_role_follows_the_published_form_b_role(role, want):
    boot = fc.solve_boot_plan(fc.BootInputs(budgets_mib=CARDS))
    try:
        fc.set_process_boot(boot, role)
        with envs.FLLIPER_FORMHP.override(True):
            assert fv.formhp_vision_role() == want
    finally:
        fc.set_process_boot(None)


def test_role_without_a_plan_follows_the_form_a_role_plan(monkeypatch):
    from flliper.srt import rank_role

    fc.set_process_boot(None)
    with envs.FLLIPER_FORMHP.override(True):
        monkeypatch.setattr(rank_role, "this_rank_is_form_a_worker", lambda: True)
        assert fv.formhp_vision_role() == fv.VISION_PEER_SKIP
        monkeypatch.setattr(rank_role, "this_rank_is_form_a_worker", lambda: False)
        assert fv.formhp_vision_role() == fv.VISION_HOST


def test_the_lines_name_what_each_rank_did():
    host = fv.vision_build_line(fv.VISION_HOST, built=True, params=10, nbytes=897862112, dtype="bfloat16")
    assert host.startswith("FORMHP-VISION host: vision tower BUILT on the host, unsharded (TP=1") and "0.836 GiB" in host
    assert fv.vision_build_line(fv.VISION_PEER_SKIP, built=False).startswith("FORMHP-VISION peer: no vision tower")


# --------------------------------------------------------------------------- the model seam
def _desk_server_args():
    from flliper.srt import runtime_context as rc
    from flliper.srt.server_args import ServerArgs

    sa = ServerArgs.__new__(ServerArgs)
    for f in dataclasses.fields(ServerArgs):
        if f.default is not dataclasses.MISSING:
            object.__setattr__(sa, f.name, f.default)
        elif f.default_factory is not dataclasses.MISSING:  # type: ignore[misc]
            object.__setattr__(sa, f.name, f.default_factory())  # type: ignore[misc]
        else:
            object.__setattr__(sa, f.name, None)
    rc.get_context().set_server_args(sa)
    return sa


def test_the_host_tower_is_unsharded_and_its_forward_issues_no_collective(monkeypatch):
    _desk_server_args()
    from flliper.srt.configs.qwen3_vl import Qwen3VLVisionConfig
    from flliper.srt.distributed import communication_op as co
    from flliper.srt.layers import linear as L
    from flliper.srt.layers import vocab_parallel_embedding as VPE
    from flliper.srt.layers.attention import vision as V
    from flliper.srt.models import qwen3_vl

    monkeypatch.setattr(qwen3_vl, "get_pp_group", lambda: SimpleNamespace(is_first_rank=True, is_last_rank=True))
    cfg = Qwen3VLVisionConfig(depth=2, hidden_size=64, intermediate_size=128, num_heads=4, out_hidden_size=32,
                              patch_size=16, spatial_merge_size=2, temporal_patch_size=2, num_position_embeddings=64,
                              deepstack_visual_indexes=[], in_channels=3, hidden_act="gelu_pytorch_tanh")
    tower = qwen3_vl.Qwen3VLMoeVisionModel(cfg, prefix="model.visual", use_data_parallel=True)
    sizes = {(type(m).__name__, m.tp_size) for m in tower.modules() if hasattr(m, "tp_size")}
    assert sizes and all(tp == 1 for _n, tp in sizes), sizes

    # the symmetric-memory context reads the group handle (not a collective); every collective is a bomb
    group = SimpleNamespace(world_size=1)
    for mod in (VPE, L):
        monkeypatch.setattr(mod, "get_tp_group", lambda: group, raising=False)

    def bomb(*a, **k):
        raise AssertionError("a tensor-parallel collective was reached in the host tower's forward")

    for mod in (co, L, V, VPE):
        for name in ("tensor_model_parallel_all_reduce", "tensor_model_parallel_all_gather", "attn_tp_all_reduce"):
            if hasattr(mod, name):
                monkeypatch.setattr(mod, name, bomb)
    with torch.no_grad():
        for p in tower.parameters():
            p.normal_(0.0, 0.02)
        out = tower(torch.randn(16, 3 * 2 * 16 * 16).to(tower.dtype), grid_thw=torch.tensor([[1, 4, 4]]))
    assert tuple(out.shape) == (4, 32)  # 16 patches merged 2x2 -> 4 rows of out_hidden_size


class _Tower(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(torch.zeros(1, dtype=torch.bfloat16))
        self.calls = 0

    @property
    def dtype(self):
        return self.w.dtype

    def forward(self, x, grid_thw=None):
        self.calls += 1
        return torch.zeros(int(x.shape[0]) // 4, 8)


@pytest.mark.parametrize("what", ["image", "video"])
def test_the_host_calls_its_tower_rank_locally(monkeypatch, what):
    from flliper.srt.models import qwen3_vl

    M = qwen3_vl.Qwen3VLForConditionalGeneration

    def sharded(*a, **k):
        raise AssertionError("run_dp_sharded_mrope_vision_model (attn_tp all_gather) reached on the Form B host")

    monkeypatch.setattr(qwen3_vl, "run_dp_sharded_mrope_vision_model", sharded)
    grid = torch.tensor([[1, 4, 4]])
    item = SimpleNamespace(feature=torch.randn(16, 12), image_grid_thw=grid, video_grid_thw=grid)
    fn = M.get_image_feature if what == "image" else M.get_video_feature
    tower = _Tower()
    host = SimpleNamespace(visual=tower, use_data_parallel=True, vision_rank_local=True,
                           _require_visual=lambda w: None)
    assert tuple(fn(host, [item]).shape) == (4, 8) and tower.calls == 1
    # control: a DP-encoder boot that is NOT Form B still takes the sharded path
    other = SimpleNamespace(visual=tower, use_data_parallel=True, vision_rank_local=False,
                            _require_visual=lambda w: None)
    with pytest.raises(AssertionError, match="run_dp_sharded"):
        fn(other, [item])


def test_the_model_build_branches_on_the_form_b_role():
    from flliper.srt.models import qwen3_vl

    src = inspect.getsource(qwen3_vl.Qwen3VLForConditionalGeneration.__init__)
    assert "self.formhp_vision = formhp_vision_role()" in src
    assert "if self.formhp_vision == VISION_PEER_SKIP:" in src and "self.visual = None" in src
    assert "use_data_parallel=self.use_data_parallel or self.vision_rank_local" in src
    # the peer branch comes BEFORE the tower is built, the forced-off branch is kept
    assert src.index("VISION_PEER_SKIP:") < src.index("elif vision_tower_forced_off(config):") < src.index(
        "Qwen3VLMoeVisionModel(")


# --------------------------------------------------------------------------- the plan
def test_the_plan_books_the_tower_on_the_host():
    on = fc.solve_boot_plan(fc.BootInputs(budgets_mib=CARDS))
    off = fc.solve_boot_plan(fc.BootInputs(budgets_mib=CARDS, vision_built=False))
    assert [c.carries_vision for c in on.plan.cards] == [True, False, False]
    assert not any(c.carries_vision for c in off.plan.cards)
    # formhp-slots-1026: measured posts; a built tower also books its encode transient (largest image) on the host
    # The default is the checkpoint's precision since 30.10. (BF16 dense set and head, 5e93e5dac): 67 and 89 on 31.10. for the 5090, 138 and 136 for the 3080s; three posts since then (formhp_plan_vectors).
    # The tower and its transient, 2.77 GiB, are 22.4 experts: 22 of the 87
    assert on.capacity == {0: 65, 1: 135, 2: 133, 3: 179} and follows(on), on.capacity
    assert off.capacity == {0: 87, 1: 135, 2: 133, 3: 157} and follows(off), off.capacity
    assert on.plan.fixed_gib[0] == pytest.approx(
        off.plan.fixed_gib[0] + on.plan.posts.vision_gib + on.plan.posts.vision_transient_gib)
    assert on.plan.fixed_gib[1:] == off.plan.fixed_gib[1:]
    lines = "\n".join(fc.plan_lines(on))
    assert "[host +vision]" in lines and "+vision]" not in lines.split("[host +vision]")[1]
    assert "vision tower BUILT on the HOST" in lines and f"{on.capacity[0]} slots instead of {off.capacity[0]}" in lines
    # the spec layout (peer2) stays reproducible; anything else is refused by name
    spec = fc.solve_boot_plan(fc.BootInputs(budgets_mib=CARDS, vision_on="peer2"))
    assert [c.carries_vision for c in spec.plan.cards] == [False, False, True]
    assert spec.capacity == {0: 87, 1: 135, 2: 111, 3: 179} and follows(spec), spec.capacity      # the 5090 as without a tower, the second 3080 the same 22 fewer
    with pytest.raises(fc.FormhpConstructError, match="vision_on"):
        fc.solve_boot_plan(fc.BootInputs(budgets_mib=CARDS, vision_on="peer1"))


def test_the_vision_post_is_read_from_the_checkpoint():
    if not os.path.exists(os.path.join(DEALIGNAI, "model.safetensors.index.json")):
        pytest.skip(f"{DEALIGNAI} not on this box")
    b = fc.solve_boot_plan(fc.BootInputs(budgets_mib=CARDS, model_dir=DEALIGNAI, with_loader_plan=True))
    assert b.plan.posts.vision_gib == pytest.approx(897862112 / 2**30)  # 333 visual.* tensors, BF16
    assert "vision tower measured" in b.posts_source
    assert b.capacity == {0: 106, 1: 140, 2: 140, 3: 126}  # formhp-planer-1026: + measured allocator cache (107 before); formhp-peercold-1026 (e2c194ae9): peer cold ring 142 -> 140
    lp = b.loader_plan
    assert lp is not None and "vision" not in lp.deviations_gib  # plan == checkpoint for the tower
    assert lp.bytes_per_group["visual"] == 897862112


def test_vision_built_reads_both_switches_the_model_build_reads():
    assert fc.vision_built_from_server_args(SimpleNamespace(enable_multimodal=False)) is False
    assert fc.vision_built_from_server_args(SimpleNamespace(enable_multimodal=None,
                                                            json_model_override_args='{"language_model_only": true}')) is False
    assert fc.vision_built_from_server_args(SimpleNamespace(json_model_override_args={"language_model_only": True})) is False
    assert fc.vision_built_from_server_args(SimpleNamespace(json_model_override_args='{"rope_theta": 1}')) is True
    assert fc.vision_built_from_server_args(SimpleNamespace(json_model_override_args="")) is True
    assert fc.vision_built_from_server_args(SimpleNamespace()) is True


def test_the_load_ledger_books_the_tower_apart(caplog):
    boot = fc.solve_boot_plan(fc.BootInputs(budgets_mib=CARDS))
    model = torch.nn.Module()
    model.visual = torch.nn.Linear(4, 4)
    model.lin = torch.nn.Linear(4, 4)
    runner = SimpleNamespace(tp_rank=0, gpu_id=0, model=model)
    with caplog.at_level(logging.INFO, logger=fc.logger.name):
        out = fc.log_load_ledger(runner, boot, "host", torch.nn.Module())
    assert out["plan_vision_gib"] == pytest.approx(boot.plan.posts.vision_gib)
    peer = fc.log_load_ledger(runner, boot, "peer2", torch.nn.Module())
    assert peer["plan_vision_gib"] == 0.0
    assert fc._is_visual_param("visual.blocks.0.attn.qkv_proj.weight")
    assert fc._is_visual_param("model.visual.merger.linear_fc1.weight")
    assert not fc._is_visual_param("model.language_model.layers.0.mlp.gate.weight")


# --------------------------------------------------------------------------- the launcher
def _ns(argv):
    from flliper.srt.pdflip import launcher

    return launcher.build_parser().parse_args(["--tree", "/t", "--tag", "x"] + list(argv))


def _argv(extra_d_more="", vision=None):
    from flliper.srt.pdflip import formhp_launch as F

    words = shlex.join(F.drafter_words(F.FormHpOptions(model_path="/m/ckpt"))) + (" " + extra_d_more if extra_d_more else "")
    out = ["--formhp", "--model", "/m/ckpt", "--extra-d", words]
    if vision is not None:
        out += ["--pdflip-vision", vision]
    return out


def test_launcher_stated_resident_keeps_the_host_tower():
    # formhp-vision-lease-1026: the Form B default is now the LEASE (test_formhp_vision_lease_1026); resident is a
    # stated option and keeps the formhp-vision-1026 form
    from flliper.srt.pdflip import formhp_launch as F

    argv = _argv(vision="resident")
    ns = _ns(argv)
    line = F.apply_formhp(ns, argv, {})
    assert ns.pdflip_vision == "resident"
    assert "FORMHP-VISION-DEFAULT" not in line
    assert ("vision=resident (tower on the host, unsharded TP=1, rank-local; image_max_pixels=4194304; "
            "mrope_image_extent_only=1)") in line
    env = F.parse_env_spec(ns.env_d)
    assert env["FLLIPER_PDFLIP_ENABLE_MROPE_IMAGE_EXTENT_ONLY"] == "1"
    # the registry default (nextflash: transient) no longer applies: the flag now has a non-off value
    from flliper.srt.pdflip import launcher

    assert launcher.apply_profile_vision_default(ns, argv) is None and ns.pdflip_vision == "resident"


def test_launcher_keeps_a_stated_off_and_its_text_only_form():
    from flliper.srt.pdflip import formhp_launch as F

    argv = _argv(vision="off")
    ns = _ns(argv)
    line = F.apply_formhp(ns, argv, {})
    assert ns.pdflip_vision == "off" and "FORMHP-VISION-DEFAULT" not in line
    assert "vision=off (text-only, images refused with HTTP 400)" in line
    assert "FLLIPER_PDFLIP_ENABLE_MROPE_IMAGE_EXTENT_ONLY" not in F.parse_env_spec(ns.env_d)
    # either spelling of the flag family counts as stated
    from flliper.srt.compat_shims import FLAG_TOKENS

    old = [w.replace("--pdflip-vision", f"--{FLAG_TOKENS[0]}-vision") for w in argv]
    ns2 = _ns(argv)
    assert F.apply_formhp_vision_default(ns2, old) is None


def test_launcher_refuses_the_forms_form_b_cannot_serve():
    from flliper.srt.pdflip import formhp_launch as F

    # formhp-vision-lease-1026: transient is the lease under --formhp now (accepted); resident + LMO stays refused
    argv = _argv(vision="transient")
    F.apply_formhp(_ns(argv), argv, {})
    lmo = "--json-model-override-args " + shlex.quote('{"language_model_only":true}')
    argv = _argv(extra_d_more=lmo, vision="resident")
    with pytest.raises(F.FormHpRefused, match="language_model_only"):
        F.apply_formhp(_ns(argv), argv, {})
    # off + the same EXTRA override is the old text-only form: accepted
    argv = _argv(extra_d_more=lmo, vision="off")
    F.apply_formhp(_ns(argv), argv, {})


def test_an_explicit_env_d_wins_over_the_vision_env_default():
    from flliper.srt.pdflip import formhp_launch as F

    argv = _argv() + ["--env-d", "FLLIPER_PDFLIP_ENABLE_MROPE_IMAGE_EXTENT_ONLY=0"]
    ns = _ns(argv)
    line = F.apply_formhp(ns, argv, {})
    assert F.parse_env_spec(ns.env_d)["FLLIPER_PDFLIP_ENABLE_MROPE_IMAGE_EXTENT_ONLY"] == "0"
    assert "mrope_image_extent_only=0" in line


# --------------------------------------------------------------------------- the scheduler's mm path
def test_a_detached_host_materializes_mm_inputs_rank_locally(monkeypatch):
    from flliper.srt import formhp_detach
    from flliper.srt.managers import scheduler as S

    made = []
    monkeypatch.setattr(S.MultimodalInputs, "from_processor_output", staticmethod(lambda d: made.append(d) or "local"))
    stub = SimpleNamespace(server_args=SimpleNamespace(enable_broadcast_mm_inputs_process=True))

    def broadcast(raw):
        raise AssertionError("broadcast over the (old) TP group on a detached host")

    stub._process_and_broadcast_mm_inputs = broadcast
    monkeypatch.setattr(formhp_detach, "_HOST_DETACHED", True)
    assert S.Scheduler._get_multimodal_inputs(stub, {"x": 1}) == "local" and made == [{"x": 1}]
    # control: not detached -> the configured broadcast path is taken as before
    monkeypatch.setattr(formhp_detach, "_HOST_DETACHED", False)
    with pytest.raises(AssertionError, match="broadcast"):
        S.Scheduler._get_multimodal_inputs(stub, {"x": 1})
