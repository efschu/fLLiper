"""formhp-vision-lease-1026 -- Form B loads the vision tower ONLY for an image request: the host LEASES rows of its own
resident expert arena for the tower weights (VictimLease), encodes, writes them back and checksums them.

The resident host tower (formhp-vision-1026) cost ~22 host expert slots per layer for good; the lease is
the Form B default now, ``resident`` an explicit option.

What is pinned here (CPU only, CUDA_VISIBLE_DEVICES="", no distributed init, no model load):
  * the lease ORDER on a real ``run_rank_stage`` (place=weights) over fake host Marlin blocks: join -> inventory -> views
    -> verify -> stash (host image) ... restore -> release; the tower views carry the checkpoint, the encode is the
    reference, the expert bytes are bitwise back and the host image is freed;
  * a checksum mismatch after the return is W110c, FATAL: the scheduler pass raises, the FORMHP-VISION-LEASE line says
    checksum=MISMATCH;
  * layers of the swap cascade's in-flight job are never lent; no host arenas -> W111b before anything moved;
  * the plan books NO tower / ViT post in lease mode: host slots = the text-only count, its own note;
  * the processor pixel ceiling (4 MP): the HF image processor's longest_edge is lowered, a larger image is downscaled
    aspect-preserving (not refused), a named start line;
  * the launcher: an unset --pdflip-vision under --formhp becomes transient (= the lease), FLLIPER_FORMHP_VISION=lease and
    the 4 MP ceiling ride group D's env (a stated value wins), resident stays an option;
  * the D-guard / D-MM-ITEM-CACHE do not arm on a Form B lease group; the stage arms only on the host, unsharded tower.
"""

import logging
import os
import re
import shlex
import types

import pytest
import torch
import torch.nn.functional as F

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from flliper.srt import formhp_construct as fc  # noqa: E402
from flliper.srt import formhp_vision as fv  # noqa: E402
from flliper.srt.pdflip import vision_rank_runner as vrr  # noqa: E402
from flliper.srt.pdflip import vision_rank_stage as vrs  # noqa: E402
from flliper.srt.pdflip import vision_victim as vv  # noqa: E402
from flliper.srt.pdflip import vision_victim_formhp as vf  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402
from test_pdflip_vision_rank_runner import _Alloc, _build, _Item, _kv, _req, _write_model  # noqa: E402

register_cpu_ci(est_time=30, suite="stage-a-test-cpu")

CARDS = (32607, 20480, 20480)
DEALIGNAI = "/tmp/formb_dry/models/Qwen3.8-Flash-Next-ABLITERATED-NVFP4-dealignai"
LEASE_ENV = {"FLLIPER_FORMHP": "1", "FLLIPER_FORMHP_VISION": "lease"}


# --------------------------------------------------------------------------- fakes
def _blocks(layers=3, experts=4, seed=3):
    """Host Marlin blocks shaped like MarlinExpertBlock (int32 w13 / w2, fp8-like uint8 scales)."""
    g = torch.Generator().manual_seed(seed)
    out = {}
    for l in range(layers):
        out[l] = types.SimpleNamespace(
            w13=torch.randint(-2**31, 2**31 - 1, (experts, 4, 16), generator=g, dtype=torch.int32),
            w2=torch.randint(-2**31, 2**31 - 1, (experts, 2, 16), generator=g, dtype=torch.int32),
            s13=torch.randint(0, 255, (experts, 4, 8), generator=g, dtype=torch.uint8),
            s2=torch.randint(0, 255, (experts, 2, 8), generator=g, dtype=torch.uint8),
        )
    return out


def _snap(blocks):
    return {(l, f): getattr(b, f).clone() for l, b in blocks.items() for f in ("w13", "w2", "s13", "s2")}


def _intact(blocks, snap):
    return all(torch.equal(getattr(blocks[l], f), t) for (l, f), t in snap.items())


class _Recording(vf.FormhpHostExpertVictims):
    """The Form B source, every leg recorded; ``mutant``: 'flip' = the restore writes one wrong byte back."""

    def __init__(self, blocks, busy=lambda: set(), mutant=""):
        super().__init__(blocks=lambda: blocks, busy_layers=busy)
        self.calls = []
        self.mutant = mutant

    def join(self):
        self.calls.append("join")
        return super().join()

    def inventory(self):
        self.calls.append("inventory")
        return super().inventory()

    def views(self, segments):
        self.calls.append("views")
        return super().views(segments)

    def verify_before_move(self, views):
        self.calls.append("verify_before_move")
        return super().verify_before_move(views)

    def stash(self, views):
        self.calls.append("stash")
        return super().stash(views)

    def restore(self, views):
        self.calls.append("restore")
        super().restore(views)
        if self.mutant == "flip":
            views[0][0] ^= 0xFF  # one byte did not come back

    def release(self):
        self.calls.append("release")
        return super().release()


def _sched():
    return types.SimpleNamespace(token_to_kv_pool_allocator=_Alloc(_kv()))


def _run(s, reqs, tmp_path, **kw):
    kw.setdefault("build", _build())
    kw.setdefault("place", vrs.PLACE_WEIGHTS)
    return vrr.run_rank_stage(s, reqs, model_dir=str(tmp_path), hf_config=None, device=torch.device("cpu"), **kw)


def _ref_rows(ck, px):
    w1, b1 = ck["model.visual.blocks.0.attn.qkv.weight"], ck["model.visual.blocks.0.attn.qkv.bias"]
    w2, b2 = ck["model.visual.merger.linear_fc1.weight"], ck["model.visual.merger.linear_fc1.bias"]
    return F.linear(F.linear(px.to(torch.bfloat16), w1, b1), w2, b2)


# --------------------------------------------------------------------------- the lease order and the return
def test_lease_order_tower_on_host_expert_rows_and_bitwise_return(tmp_path):
    ck = _write_model(tmp_path)
    blocks = _blocks()
    snap = _snap(blocks)
    src = _Recording(blocks)
    seen = {}

    def encode(module, items):
        # mid-stage: the tower's weight IS a view on a host expert tensor, the host image holds the lent bytes
        w = module.blocks[0].attn.qkv_proj.weight
        seen["in_arena"] = any(
            getattr(b, f).data_ptr() <= w.data_ptr() < getattr(b, f).data_ptr() + getattr(b, f).numel() * 4
            for b in blocks.values() for f in ("w13", "w2"))
        seen["host"] = src.host_bytes
        seen["calls"] = list(src.calls)
        return vrr.encode_items(module, items)

    it = _Item()
    px = it.feature.clone()
    out = _run(_sched(), [_req("r", [it])], tmp_path, victims=src, encode=encode)
    assert out.ok, out.detail
    assert torch.equal(it.precomputed_embeddings, _ref_rows(ck, px))
    assert seen["in_arena"] and seen["host"] > 0
    # the order: everything before the encode, the return after it
    assert seen["calls"] == ["join", "inventory", "views", "verify_before_move", "stash"]
    assert src.calls == ["join", "inventory", "views", "verify_before_move", "stash", "restore", "release"]
    assert _intact(blocks, snap) and src.host_bytes == 0
    assert out.checksum == "ok" and not out.fatal
    assert out.victim_bytes > 0 and out.victim_segments >= 1
    assert f"victim={vf.KIND_FORMHP_HOST}" in out.victim_fields
    assert {"stash", "load", "encode", "restore", "verify"} <= set(out.legs_ms)


def test_a_checksum_mismatch_is_W110c_fatal_and_the_pass_raises(tmp_path, monkeypatch, caplog):
    _write_model(tmp_path)
    blocks = _blocks()
    src = _Recording(blocks, mutant="flip")
    out = _run(_sched(), [_req("r", [_Item()])], tmp_path, victims=src)
    assert not out.ok and out.code == vv.W_VICTIM_NOT_RESTORED and "checksum MISMATCH" in out.fatal
    assert out.checksum == "MISMATCH" and src.host_bytes == 0

    monkeypatch.setattr(vrr, "run_rank_stage", lambda s, reqs, **kw: out)
    monkeypatch.setattr(vrr, "_rank_device", lambda: torch.device("cpu"))
    s = types.SimpleNamespace(
        waiting_queue=[_req("r", [_Item()])], pdflip_dormant=False, _pdflip_vision_refused=set(),
        _pdflip_vision_arm_refusal="", _pdflip_vision_origin_aborts=[], _pdflip_vision_runs=0,
        _pdflip_vision_place=vrs.PLACE_WEIGHTS, _pdflip_vision_victims=src, _formhp_vision_lease=True,
        _formhp_vision_lease_inventory_said=True,
        server_args=types.SimpleNamespace(model_path=str(tmp_path)),
        model_config=types.SimpleNamespace(hf_config=types.SimpleNamespace(vision_config=types.SimpleNamespace(
            patch_size=16))))
    with caplog.at_level(logging.INFO, logger=vrr.logger.name):
        with pytest.raises(vv.VisionVictimNotRestored, match="W110c"):
            vrr.vision_rank_pass(s)
    lease = [r.getMessage() for r in caplog.records if r.getMessage().startswith(vf.W_LEASE)]
    assert lease and "rid=r" in lease[0] and "checksum=MISMATCH" in lease[0] and "ok=False" in lease[0]


def test_in_flight_cascade_layers_are_never_lent():
    blocks = _blocks(layers=4)
    job = types.SimpleNamespace(programs=[types.SimpleNamespace(layer=0)], down=[(0, 0, 1, 7, 0, 3)],
                                up=[(1, 0, 2, 9, 1, 4, 0, 3)])
    driver = types.SimpleNamespace(IDLE="idle", state="staging_down", job=job)
    assert vf.busy_layers_of(driver) == {0, 1, 2}
    src = vf.FormhpHostExpertVictims(blocks=lambda: blocks, busy_layers=lambda: vf.busy_layers_of(driver))
    names = {c.name for c in src.inventory()}
    assert names == {"003.w13", "003.w2"} and src.excluded_layers == (0, 1, 2)
    driver.state = "idle"
    assert vf.busy_layers_of(driver) == set() and vf.busy_layers_of(None) == set()
    assert len(src.inventory()) == 8


def test_without_the_host_tier_nothing_moves(tmp_path):
    _write_model(tmp_path)
    src = vf.FormhpHostExpertVictims(blocks=lambda: None)
    with pytest.raises(vv.VisionVictimPlanRefused, match="not constructed"):
        src.inventory()
    out = _run(_sched(), [_req("r", [_Item()])], tmp_path, victims=src)
    assert not out.ok and out.code == vv.W_VICTIM_PLAN_REFUSED and not out.fatal


def test_the_live_accessors_read_the_published_host_parts():
    blocks = _blocks(layers=2)
    driver = types.SimpleNamespace(IDLE="idle", state="prepared",
                                   job=types.SimpleNamespace(programs=[types.SimpleNamespace(layer=1)]))
    parts = types.SimpleNamespace(experts=types.SimpleNamespace(arenas=types.SimpleNamespace(blocks=blocks)),
                                  host=types.SimpleNamespace(driver=driver))
    try:
        assert vf.host_blocks() is None
        fc.set_host_parts(parts)
        assert vf.host_blocks() is blocks and vf.cascade_busy_layers() == {1}
        assert {c.name for c in vf.build_source().inventory()} == {"000.w13", "000.w2"}
    finally:
        fc.set_host_parts(None)


def test_the_lease_line_per_image_request():
    out = vrr.StageOutcome(ok=True, checksum="ok", victim_bytes=860 * vrs.MIB, victim_segments=5,
                           legs_ms={"stash": 120.4, "load": 300.0, "encode": 210.2, "restore": 95.5, "verify": 12.0})
    reqs = [_req("a", [_Item()]), _req("b", [_Item(), _Item()])]
    lines = vf.lease_lines(out, reqs, 3, patch_size=16, grid_of=vrr._item_grid)
    assert len(lines) == 2
    assert lines[0].startswith("FORMHP-VISION-LEASE rid=a run=3 ok=True code=")
    assert lines[0].endswith("items=1 patches=4 pixels=1024 borrowed_mib=860.0 segments=5 stash_ms=120.4 load_ms=300.0 "
                             "encode_ms=210.2 restore_ms=95.5 verify_ms=12.0 checksum=ok shared_by=2")
    assert "rid=b" in lines[1] and "items=2 patches=8 pixels=2048" in lines[1]


# --------------------------------------------------------------------------- the plan
def test_the_plan_books_no_tower_and_no_vit_post_in_lease_mode():
    text = fc.solve_boot_plan(fc.BootInputs(budgets_mib=CARDS, vision_built=False))
    lease = fc.solve_boot_plan(fc.BootInputs(budgets_mib=CARDS, vision_built=False, vision_lease=True))
    resident = fc.solve_boot_plan(fc.BootInputs(budgets_mib=CARDS))
    assert lease.capacity == text.capacity
    assert lease.plan.slots[0] > resident.plan.slots[0]
    assert not any(c.carries_vision for c in lease.plan.cards)
    assert any("vision tower LEASED on the HOST per image request" in n for n in lease.notes)
    assert not any("NOT BUILT" in n for n in lease.notes)
    assert any("NOT BUILT" in n for n in text.notes)


def test_the_rank_plan_reads_the_lease_switch(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP", "1")
    monkeypatch.setenv("FLLIPER_FORMHP_VISION", "lease")
    assert fc._vision_lease_from_env() is True
    monkeypatch.setenv("FLLIPER_FORMHP_VISION", "resident")
    assert fc._vision_lease_from_env() is False


@pytest.mark.skipif(not os.path.exists(os.path.join(DEALIGNAI, "model.safetensors.index.json")),
                    reason="dealignai header-only checkpoint not on this box")
def test_the_real_tower_fits_a_few_layers_of_the_real_host_arena():
    """The plan the stage WILL make on the reference host: dealignai's 333 tower tensors (from the headers) on the
    host tier's w13 / w2 (134 slots, H 2560, I 640: w13 = 134 x 1.5625 MiB, w2 = 134 x 0.78 MiB per layer)."""
    from flliper.srt.planner.vision_stage_load import find_tower_shard, is_vision_weight

    ck = vrs.checkpoint_tensors(find_tower_shard(DEALIGNAI), is_vision_weight)
    tower = [(vrr._tower_name(c.name), c.nbytes) for c in ck]
    assert len(tower) == 333 and abs(sum(n for _, n in tower) / 2**30 - 0.836) < 0.001
    h, i, slots = 2560, 640, 134
    cands = []
    for l in range(48):
        for f, n in (("w13", slots * h * i), ("w2", slots * h * i // 2)):
            cands.append(vv.VictimCandidate(name=f"{l:03d}.{f}", key=(l * 2 + (f == "w2")) << 32, offset=0, nbytes=n,
                                            storage_nbytes=n))
    plan = vv.plan_victims(cands, tower)
    assert plan.victim_bytes < sum(n for _, n in tower) * 1.01
    assert len(plan.segments) <= 5 and all(s.name.endswith(".w13") for s in plan.segments)


# --------------------------------------------------------------------------- the pixel ceiling
def _hf_image_processor():
    try:
        from transformers.models.qwen2_vl.image_processing_qwen2_vl import Qwen2VLImageProcessor
    except Exception as exc:  # pragma: no cover
        pytest.skip(f"transformers Qwen2-VL image processor unavailable: {exc}")
    # the Qwen3-VL preprocessor_config numbers (patch 16, merge 2, 16.7 MP ceiling)
    return Qwen2VLImageProcessor(size={"shortest_edge": 65536, "longest_edge": 16777216}, patch_size=16, merge_size=2)


def test_the_pixel_ceiling_downscales_aspect_preserving_and_never_refuses():
    from PIL import Image

    from flliper.srt.multimodal.processors import qwen_vl as Q

    ip = _hf_image_processor()
    proc = types.SimpleNamespace(image_processor=ip)
    line = Q.apply_image_max_pixels_cap(proc, 4194304)
    assert line.startswith("MM-IMAGE-MAX-PIXELS: image processor ceiling 16777216 -> 4194304 px")
    assert ip.size["longest_edge"] == 4194304 and ip.to_dict()["size"]["longest_edge"] == 4194304
    im = Image.new("RGB", (4000, 3000))  # 12 MP, 4:3
    grid = ip(images=[im], return_tensors="pt")["image_grid_thw"][0].tolist()
    t, gh, gw = grid
    assert t == 1 and gh * gw * 16 * 16 <= 4194304
    assert abs((gw / gh) - 4000 / 3000) < 0.02  # aspect kept
    small = Image.new("RGB", (800, 600))
    assert ip(images=[small], return_tensors="pt")["image_grid_thw"][0].tolist() == [1, 38, 50]  # untouched below the cap
    assert Q.apply_image_max_pixels_cap(proc, 0) is None
    assert "unchanged" in Q.apply_image_max_pixels_cap(proc, 8388608)
    assert "NOT applied" in Q.apply_image_max_pixels_cap(types.SimpleNamespace(), 4194304)


def test_the_processor_applies_the_env_ceiling_at_start():
    import inspect

    from flliper.srt.multimodal.processors import qwen_vl as Q

    src = inspect.getsource(Q.QwenVLImageProcessor.__init__)
    assert "apply_image_max_pixels_cap(_processor, envs.FLLIPER_MM_IMAGE_MAX_PIXELS.get())" in src
    assert src.index("super().__init__(") < src.index("apply_image_max_pixels_cap")


# --------------------------------------------------------------------------- the launcher
def _ns(argv):
    from flliper.srt.pdflip import launcher

    return launcher.build_parser().parse_args(["--tree", "/t", "--tag", "x"] + list(argv))


def _argv(vision=None, env_d=None):
    from flliper.srt.pdflip import formhp_launch as L

    words = shlex.join(L.drafter_words(L.FormHpOptions(model_path="/m/ckpt")))
    out = ["--formhp", "--model", "/m/ckpt", "--extra-d", words]
    if vision is not None:
        out += ["--pdflip-vision", vision]
    if env_d is not None:
        out += ["--env-d", env_d]
    return out


def test_launcher_default_is_the_lease_with_the_4mp_ceiling():
    from flliper.srt.pdflip import formhp_launch as L

    argv = _argv()
    ns = _ns(argv)
    line = L.apply_formhp(ns, argv, {})
    assert ns.pdflip_vision == "transient"
    assert line.splitlines()[0].startswith("FORMHP-VISION-DEFAULT: --pdflip-vision transient (Form B default: the vision "
                                           "tower is LEASED on the HOST per image request")
    assert "vision=transient (tower LEASED on the host per image request" in line
    assert "image_max_pixels=4194304" in line
    env = L.parse_env_spec(ns.env_d)
    assert env["FLLIPER_FORMHP_VISION"] == "lease"
    assert env["FLLIPER_MM_IMAGE_MAX_PIXELS"] == "4194304"
    assert env["FLLIPER_PDFLIP_ENABLE_MROPE_IMAGE_EXTENT_ONLY"] == "1"


def test_launcher_a_stated_ceiling_wins_and_text_only_has_none():
    from flliper.srt.pdflip import formhp_launch as L

    argv = _argv(env_d="FLLIPER_MM_IMAGE_MAX_PIXELS=1048576")
    ns = _ns(argv)
    L.apply_formhp(ns, argv, {})
    assert L.parse_env_spec(ns.env_d)["FLLIPER_MM_IMAGE_MAX_PIXELS"] == "1048576"
    argv = _argv()
    ns = _ns(argv)
    line = L.apply_formhp(ns, argv, {"FLLIPER_MM_IMAGE_MAX_PIXELS": "2097152"})  # the profile's _form line
    assert "FLLIPER_MM_IMAGE_MAX_PIXELS" not in L.parse_env_spec(ns.env_d) and "image_max_pixels=2097152" in line
    argv = _argv(vision="off")
    ns = _ns(argv)
    L.apply_formhp(ns, argv, {})
    env = L.parse_env_spec(ns.env_d)
    assert "FLLIPER_MM_IMAGE_MAX_PIXELS" not in env and env["FLLIPER_FORMHP_VISION"] == "off"


def test_launcher_resident_stays_an_option_and_a_lease_env_cannot_be_contradicted():
    from flliper.srt.pdflip import formhp_launch as L

    argv = _argv(vision="resident")
    ns = _ns(argv)
    line = L.apply_formhp(ns, argv, {})
    assert "vision=resident (tower on the host" in line
    assert L.parse_env_spec(ns.env_d)["FLLIPER_FORMHP_VISION"] == "resident"
    argv = _argv(vision="resident", env_d="FLLIPER_FORMHP_VISION=lease")
    with pytest.raises(L.FormHpRefused, match="FLLIPER_FORMHP_VISION"):
        L.apply_formhp(_ns(argv), argv, {})


def _planned(lines):
    """Of a plan's lines: {card: (GiB for experts, expert slots a layer)}, and the experts a layer keeps in host RAM."""
    text = "\n".join(lines)
    cards = {int(r): (float(gib), int(n)) for r, gib, n in re.findall(r"rank([0-9]) \[[a-z +]*\] budget [0-9.]+ GiB = fixed [0-9.]+ \+ expert space ([0-9.]+) -> ([0-9]+) slots", text)}
    cold = re.search(r"RESIDENT [0-9]+ of ([0-9]+) .*COLD ([0-9]+) slots", text)
    return cards, int(cold[1]), int(cold[2])


def test_launcher_dry_plan_of_the_lease_is_the_text_only_host():
    """Held against the plans of the two other ways, not against a number: what a start books moves with every measurement. That the lease books no tower does not."""
    from flliper.srt.pdflip import formhp_launch as L

    class _Card:
        def __init__(self, mib):
            self.total_mib = mib

    def plan(**vision):
        lines = L.boot_plan_lines([_Card(c) for c in CARDS], L.FormHpOptions(**vision))
        cards, experts, cold = _planned(lines)
        assert sorted(cards) == [0, 1, 2] and cold == experts - sum(n for _gib, n in cards.values()), lines
        return lines, cards, cold

    (lines, lease, cold), (_l, text, text_cold), (built, resident, built_cold) = plan(), plan(vision="off"), plan(vision="resident")
    assert (lease, cold) == (text, text_cold)
    assert any("vision tower LEASED on the HOST" in l for l in lines)
    # a tower that stays costs the host card its weights and the largest image's encode, and the partner cards nothing
    tower = sum(float(re.search(rf"post {name} = ([0-9.]+) GiB", "\n".join(built))[1]) for name in ("vision_gib", "vision_transient_gib"))
    assert tower > 1 and abs(lease[0][0] - resident[0][0] - tower) < 0.05
    assert resident[0][1] < lease[0][1] and [resident[r] for r in (1, 2)] == [lease[r] for r in (1, 2)] and built_cold > cold


# --------------------------------------------------------------------------- the group-D seams
def test_the_d_guard_and_the_pixelless_item_cache_do_not_arm_on_a_lease_group():
    from flliper.srt.pdflip import vision_d_guard as G

    mc = types.SimpleNamespace(is_multimodal=True, hf_config=types.SimpleNamespace(language_model_only=True))
    assert G.d_guard_armed(mc, {"FLLIPER_PDFLIP_GROUP": "D"}) is True           # Form A D: the guard
    assert G.d_guard_armed(mc, {"FLLIPER_PDFLIP_GROUP": "D", **LEASE_ENV}) is False
    assert G.d_guard_armed(mc, {"FLLIPER_PDFLIP_GROUP": "D", "FLLIPER_FORMHP": "1",
                                "FLLIPER_FORMHP_VISION": "resident"}) is True


def test_the_lease_switch_needs_form_b():
    assert fv.formhp_vision_lease_active(LEASE_ENV)
    assert not fv.formhp_vision_lease_active({"FLLIPER_FORMHP_VISION": "lease"})
    assert not fv.formhp_vision_lease_active({"FLLIPER_FORMHP": "1", "FLLIPER_FORMHP_VISION": "off"})
    assert not fv.formhp_vision_lease_active({"FLLIPER_FORMHP": "1"})
    line = fv.vision_build_line(fv.VISION_HOST, built=False, lease=True)
    assert line.startswith("FORMHP-VISION host: vision tower NOT resident -- LEASED per image request")


def _arm_sched(tmp_path):
    return types.SimpleNamespace(
        ps=types.SimpleNamespace(pp_rank=0, pp_size=1, tp_size=3),
        model_config=types.SimpleNamespace(hf_config=types.SimpleNamespace(vision_config=object())),
        server_args=types.SimpleNamespace(model_path=str(tmp_path)))


def test_the_stage_arms_on_the_host_only_with_place_weights(tmp_path, monkeypatch, caplog):
    _write_model(tmp_path)
    monkeypatch.setattr(fv, "formhp_vision_role", lambda: fv.VISION_HOST)
    s = _arm_sched(tmp_path)
    with caplog.at_level(logging.INFO, logger=vrr.logger.name):
        assert vrr.arm_rank_stage(s, dict(LEASE_ENV)) is True
    assert s._formhp_vision_lease is True and s._pdflip_vision_arm_refusal == ""
    assert s._pdflip_vision_place == vrs.PLACE_WEIGHTS
    assert isinstance(s._pdflip_vision_victims, vf.FormhpHostExpertVictims)
    msgs = [r.getMessage() for r in caplog.records]
    assert any(m.startswith("FORMHP-VISION-LEASE ARMED host") and "4 tensors" in m for m in msgs), msgs
    # no host tier yet: the VICTIM-ARMED line is deferred, then written once the parts exist
    assert any("inventory deferred" in m for m in msgs) and not s._formhp_vision_lease_inventory_said
    blocks = _blocks()
    try:
        fc.set_host_parts(types.SimpleNamespace(experts=types.SimpleNamespace(arenas=types.SimpleNamespace(
            blocks=blocks)), host=None))
        with caplog.at_level(logging.INFO, logger=vrr.logger.name):
            assert vrr.formhp_lease_inventory_line(s) is True
        assert any(r.getMessage().startswith(vv.W_VICTIM_ARMED) and f"victim={vf.KIND_FORMHP_HOST}" in r.getMessage()
                   and "planned_victim_mib" in r.getMessage() for r in caplog.records)
        assert vrr.formhp_lease_inventory_line(s) is False  # once
    finally:
        fc.set_host_parts(None)
    # a peer never arms; an explicit async form is refused by name (the PASS still arms to abort images)
    monkeypatch.setattr(fv, "formhp_vision_role", lambda: fv.VISION_PEER_SKIP)
    assert vrr.arm_rank_stage(_arm_sched(tmp_path), dict(LEASE_ENV)) is False
    monkeypatch.setattr(fv, "formhp_vision_role", lambda: fv.VISION_HOST)
    s2 = _arm_sched(tmp_path)
    assert vrr.arm_rank_stage(s2, {**LEASE_ENV, "FLLIPER_PDFLIP_VISION_ASYNC": "1"}) is True
    assert "VISION-SYNC LAW" in s2._pdflip_vision_arm_refusal and s2._pdflip_vision_victims is None


def test_the_leased_tower_is_built_unsharded_on_the_host(monkeypatch):
    from flliper.srt import runtime_context as rc
    from flliper.srt.models import qwen3_vl
    from flliper.srt.pdflip import vision_stage_boot as vsb

    seen = []

    class _Tower(torch.nn.Module):
        def __init__(self, vc, norm_eps, quant_config, prefix, use_data_parallel):
            super().__init__()
            seen.append(use_data_parallel)

    monkeypatch.setattr(qwen3_vl, "Qwen3VLMoeVisionModel", _Tower)
    monkeypatch.setattr(vsb, "smem_optin_for_torch_index", lambda idx: 101376)
    monkeypatch.setattr(vsb, "choose_vision_attention_backend", lambda **kw: (None, "desk"))
    args = types.SimpleNamespace(mm_attention_backend=None, override=lambda source, **fields: args.__dict__.update(fields))
    monkeypatch.setattr(rc, "get_server_args", lambda: args)
    cfg = types.SimpleNamespace(vision_config=object(), rms_norm_eps=1e-6)
    monkeypatch.setattr(fv, "formhp_vision_role", lambda: fv.VISION_HOST)
    vrr.build_tower_meta(cfg, torch.device("cpu", 0))
    monkeypatch.setattr(fv, "formhp_vision_role", lambda: None)
    vrr.build_tower_meta(cfg, torch.device("cpu", 0))
    assert seen == [True, False]  # Form B host: tp 1; every other boot: exactly as before


def test_the_scheduler_arms_the_lease_and_names_the_inventory_after_the_detach():
    import inspect

    from flliper.srt.managers import scheduler as S

    src = inspect.getsource(S)
    assert "if _fhp_lease():" in src and "arm_rank_stage(self)" in src
    assert "formhp_lease_inventory_line(scheduler)" in src


def test_the_join_waits_for_every_forward_stream_of_the_scheduler():
    calls = []

    class _St:
        def __init__(self, name):
            self.name = name

        def synchronize(self):
            calls.append(self.name)

    fwd = _St("forward")
    s = types.SimpleNamespace(forward_stream=fwd, spill_stream=_St("spill"))
    src = vf.build_source(s)
    src.join()
    assert calls == ["forward", "spill"]
    calls.clear()
    s.spill_stream = fwd  # the scheduler swaps forward_stream <-> spill_stream while it spills: one wait per stream
    src.join()
    assert calls == ["forward"]
    assert vf.build_source()._joins == ()
