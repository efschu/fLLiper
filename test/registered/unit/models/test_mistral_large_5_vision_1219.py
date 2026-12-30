"""Images on Mistral Large 5 (NemoChonk) under Form B: the checkpoint's Pixtral tower as a LEASED tower (nemochonk-1219, f2).

The Qwen operation serves images with a tower that is never resident: per image request the Form B host lends the tower rows
of its own expert arena, reads the checkpoint into them, encodes, gives the rows back and checksums them
(``pdflip/vision_rank_runner``, ``FORMHP-VISION-LEASE``). The standing Mistral server said ``the Pixtral tower is not built by
this model (vision is not served yet)``. This file pins what connects Mistral to that mechanism -- nothing of the lease itself
is new:

  * the tower (``models.mistral_large_5.MistralLarge5Vision``, the tree's own Pixtral modules under the checkpoint's names)
    against an INDEPENDENT implementation: transformers' ``PixtralVisionModel`` + ``Mistral3MultiModalProjector`` with the same
    weights (encoder rows, 2 x 2 merge order, RMSNorm, tanh-GELU adapter); ONE image runs without an attention mask;
  * the tower FAMILY of the in-rank stage: which checkpoint tensors, their names, the index file, the module, the work
    memory -- and a real ``run_rank_stage`` (place=weights) over fake host expert blocks on a Mistral-format checkpoint: the
    rows are the reference's, the expert bytes are bitwise back; the Qwen family is what a config without a family gets;
  * the prompt: stand-in image blocks from the tokenizer + the processor's expansion = what mistral_common itself encodes
    for the request with the real images (ids AND pixels), for every ordering mistral_common has a rule for;
  * the model: image rows at the [IMG] positions through the runtime's own routine, the MTP head on pad ids, no tower
    resident; the plan reads the tower and books nothing; images are served only where the lease runs.

CPU, no weights of the real model. The prompt tests (TestPromptWithImages) need mistral_common >= 2 (tekken v15) AND opencv
(mistral_common resizes with it) and are SKIPPED BY NAME otherwise -- a skipped run is not a green one. Run in the work
container (it has opencv; the side machine's test image has neither opencv nor the sockets asyncio wants):
    flock /tmp/pytest.lock env CUDA_VISIBLE_DEVICES= PYTHONPATH=pydeps:python \
      timeout 900 python3 -m pytest -q -p no:warnings -rs test/registered/unit/models/test_mistral_large_5_vision_1219.py
(the private copy of mistral_common 2.0.0rc1: see test/registered/unit/constrained/test_mistral_structured_1219.py).
"""
import base64
import io
import json
import os
import tempfile
import types
import unittest

import torch

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from flliper.srt.configs import mistral_large_5 as C  # noqa: E402
from flliper.srt.models import mistral_large_5 as M  # noqa: E402
from flliper.srt.pdflip import vision_rank_runner as vrr  # noqa: E402
from flliper.srt.pdflip import vision_rank_stage as vrs  # noqa: E402
from flliper.srt.pdflip import vision_victim_formhp as vf  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402
from flliper.test.test_utils import CustomTestCase  # noqa: E402

register_cpu_ci(est_time=40, suite="base-a-test-cpu")

try:
    import mistral_common

    _MC_OK = int(str(mistral_common.__version__).split(".")[0]) >= 2
except Exception:  # noqa: BLE001
    _MC_OK = False

try:
    import cv2  # noqa: F401 -- mistral_common's image transform (resize, normalise) is opencv's

    _CV_OK = True
except Exception:  # noqa: BLE001
    _CV_OK = False

TEXT = 48          # the text width of the small model
SHARD = "consolidated-00001-of-00001.safetensors"


def small_vision(**over) -> C.MistralLarge5VisionConfig:
    kw = dict(hidden_size=32, num_channels=3, image_size=140, patch_size=14, intermediate_size=64, num_hidden_layers=2,
              num_attention_heads=4, rope_theta=10000.0, image_token_id=10, image_break_token_id=12, image_end_token_id=13,
              adapter_bias=False, spatial_merge_size=2, add_pre_mm_projector_layer_norm=True, mm_projector_id="patch_merge",
              projector_gelu_tanh_approximate=True, out_hidden_size=TEXT)
    kw.update(over)
    return C.MistralLarge5VisionConfig(**kw)


def tower(vc=None, dtype=torch.float32, seed=0) -> M.MistralLarge5Vision:
    torch.manual_seed(seed)
    m = M.MistralLarge5Vision(vc or small_vision(), TEXT).to(dtype).eval()
    with torch.no_grad():
        for p in m.parameters():                      # norms away from 1 so a missing norm is seen
            if p.dim() == 1:
                p.copy_(0.5 + torch.rand_like(p.float()).to(p.dtype))
    return m


def hf_reference(m: M.MistralLarge5Vision, vc):
    """transformers' Pixtral encoder and Mistral3 projector carrying ``m``'s weights."""
    from transformers import Mistral3Config, MistralConfig, PixtralVisionConfig
    from transformers.models.mistral3.modeling_mistral3 import Mistral3MultiModalProjector
    from transformers.models.pixtral.modeling_pixtral import PixtralVisionModel

    pvc = PixtralVisionConfig(hidden_size=vc.hidden_size, intermediate_size=vc.intermediate_size,
                              num_hidden_layers=vc.num_hidden_layers, num_attention_heads=vc.num_attention_heads,
                              num_channels=vc.num_channels, image_size=vc.image_size, patch_size=vc.patch_size, hidden_act="silu",
                              rope_parameters={"rope_theta": vc.rope_theta})
    enc = PixtralVisionModel(pvc).eval()
    names = {"attention.wq": "attention.q_proj", "attention.wk": "attention.k_proj", "attention.wv": "attention.v_proj",
             "attention.wo": "attention.o_proj", "feed_forward.w1": "feed_forward.gate_proj",
             "feed_forward.w3": "feed_forward.up_proj", "feed_forward.w2": "feed_forward.down_proj"}
    # The two implementations pair the rotary dimensions differently: Mistral's rotates (2j, 2j + 1) as one complex number
    # (models/pixtral.apply_rotary_emb_vit), transformers' rotates (j, j + d / 2) ("a different permutation in order to
    # obtain the same calculation", PixtralRotaryEmbedding). The same weights therefore go in with the rows of every head's
    # q and k projection reordered [even dims, odd dims] -- everything else (frequencies, positions, norms, FFN) is as is.
    hd = vc.hidden_size // vc.num_attention_heads
    perm = torch.cat([torch.arange(0, hd, 2), torch.arange(1, hd, 2)])
    rows = (torch.arange(vc.num_attention_heads)[:, None] * hd + perm[None, :]).reshape(-1)
    sd = {}
    for k, v in m.vision_encoder.state_dict().items():
        if k.endswith(("attention.wq.weight", "attention.wk.weight")):
            v = v[rows]
        for a, b in names.items():
            k = k.replace(a, b)
        sd[k] = v.float()
    missing, unexpected = enc.load_state_dict(sd, strict=False)
    assert not unexpected and not [x for x in missing if "position" not in x], (missing, unexpected)
    cfg = Mistral3Config(vision_config=pvc, text_config=MistralConfig(hidden_size=TEXT, rms_norm_eps=1e-5),
                         projector_hidden_act="gelu_pytorch_tanh" if vc.projector_gelu_tanh_approximate else "gelu",
                         multimodal_projector_bias=False, spatial_merge_size=vc.spatial_merge_size, vision_feature_layer=-1)
    proj = Mistral3MultiModalProjector(cfg).eval()
    proj.load_state_dict({"norm.weight": m.pre_mm_projector_norm.weight.float(),
                          "patch_merger.merging_layer.weight": m.patch_merger.merging_layer.weight.float(),
                          "linear_1.weight": m.vision_language_adapter.w_in.weight.float(),
                          "linear_2.weight": m.vision_language_adapter.w_out.weight.float()})
    return enc, proj


class TestTowerAgainstTransformers(CustomTestCase):
    def test_rows_equal_the_independent_implementation(self):
        vc = small_vision()
        m = tower(vc)
        enc, proj = hf_reference(m, vc)
        for h, w in ((56, 84), (28, 28), (140, 56)):
            with self.subTest(h=h, w=w):
                px = torch.randn(1, 3, h, w)
                with torch.no_grad():
                    got = m(px, grid_thw=torch.tensor([[1, h // 14, w // 14]]))
                    feats = enc(pixel_values=px, image_sizes=[(h, w)]).last_hidden_state[0]
                    want = proj(feats, [(h, w)])
                self.assertEqual(tuple(got.shape), ((h // 28) * (w // 28), TEXT))
                # fp32 against fp32: rounding only (measured 1e-6); the exact GELU in the place of the tanh form is 1e-4
                self.assertLess(float((got - want).abs().max()), 1e-5 * max(1.0, float(want.abs().max())))
        with torch.no_grad():                            # [3, H, W] is the same image
            px = torch.randn(3, 56, 56)
            self.assertTrue(torch.equal(m(px), m(px[None])))
        with self.assertRaises(ValueError):              # the item's grid must be the pixels'
            m(torch.randn(1, 3, 56, 84), grid_thw=torch.tensor([[1, 6, 4]]))

    def test_one_image_runs_without_a_mask(self):
        from flliper.srt.models import pixtral as P

        m = tower()
        seen = []
        orig = P.Transformer.forward

        def spy(self, x, mask, freqs_cis):
            seen.append(mask)
            return orig(self, x, mask=mask, freqs_cis=freqs_cis)

        P.Transformer.forward = spy
        try:
            with torch.no_grad():
                m(torch.randn(1, 3, 56, 56))
                m.vision_encoder([torch.randn(1, 3, 28, 28), torch.randn(1, 3, 56, 28)])    # two images: the block mask
        finally:
            P.Transformer.forward = orig
        self.assertIsNone(seen[0])
        self.assertEqual(tuple(seen[1].shape[-2:]), (4 + 8, 4 + 8))

    def test_names_are_the_checkpoints(self):
        m = tower()
        names = [n for n, _ in m.named_parameters()]
        self.assertTrue(all(n.startswith(C.VISION_TOWER_PREFIXES) for n in names))
        self.assertIn("vision_encoder.transformer.layers.1.feed_forward.w3.weight", names)
        self.assertIn("patch_merger.merging_layer.weight", names)
        self.assertIn("pre_mm_projector_norm.weight", names)
        self.assertIn("vision_language_adapter.w_out.weight", names)
        self.assertEqual(m.out_hidden_size, TEXT)
        with self.assertRaises(NotImplementedError):
            M.MistralLarge5Vision(small_vision(mm_projector_id="mlp"), TEXT)


# --------------------------------------------------------------------------------------------------------- the stage
def write_checkpoint(folder: str, m: M.MistralLarge5Vision):
    """A Mistral-format checkpoint holding the tower in bf16 beside a text tensor and a fake-quantizer leftover."""
    from safetensors.torch import save_file

    t = {k: v.to(torch.bfloat16) for k, v in m.state_dict().items()}
    t["tok_embeddings.weight"] = torch.randn(10, 4)
    t["layers.0.attention.wq.weight"] = torch.randn(4, 4)
    save_file(t, os.path.join(folder, SHARD))
    with open(os.path.join(folder, "consolidated.safetensors.index.json"), "w") as f:
        json.dump({"metadata": {}, "weight_map": {k: SHARD for k in t}}, f)
    return t


def host_blocks(layers=4, experts=6, seed=3):
    g = torch.Generator().manual_seed(seed)
    return {l: types.SimpleNamespace(
        w13=torch.randint(-2**31, 2**31 - 1, (experts, 64, 96), generator=g, dtype=torch.int32),
        w2=torch.randint(-2**31, 2**31 - 1, (experts, 32, 96), generator=g, dtype=torch.int32)) for l in range(layers)}


class _Item:
    def __init__(self, h, w, seed):
        self.feature = torch.randn(1, 3, h, w, generator=torch.Generator().manual_seed(seed))
        self.precomputed_embeddings = None
        self.image_grid_thw = torch.tensor([[1, h // 14, w // 14]])
        self.model_specific_data = {"image_grid_thw": self.image_grid_thw}
        rows = (h // 28) * (w // 28)
        self.offsets = [(0, rows - 1)]
        self.hash = seed
        self.modality = "image"

    def is_image(self):
        return True


class TestStageWithThePixtralFamily(CustomTestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.vc = small_vision()
        self.ref = tower(self.vc, dtype=torch.bfloat16, seed=7)
        self.ck = write_checkpoint(self.tmp.name, self.ref)
        self.hf = types.SimpleNamespace(vision_config=self.vc, hidden_size=TEXT)
        # No ledger of another test decides here: the stage books its encode work at the process's armed ledger
        # (formhp_vram_ledger._CARD), and a neighbour that leaves one armed makes the scope read a card this process
        # has not got -- side machine 19.12., in a run behind the Form B load tests: "scope 'vision lease:
        # encode work' (0 MiB) refused -- the card's free value is unreadable at the event". The booking itself has
        # its own test below (test_the_encodes_work_memory_is_booked_at_the_distributor).
        from flliper.srt import formhp_vram_ledger as led

        self._ledger = led._CARD["ledger"]
        led._CARD["ledger"] = None

    def tearDown(self):
        from flliper.srt import formhp_vram_ledger as led

        led._CARD["ledger"] = self._ledger
        self.tmp.cleanup()

    def test_an_armed_ledger_that_cannot_read_the_card_refuses_the_request_by_name(self):
        """What the neighbour's ledger showed, kept as a case of its own: with a ledger armed and no readable free value
        the encode is REFUSED by name before it allocates -- the stage reports it, the expert rows are back."""
        from flliper.srt import formhp_vram_ledger as led

        class _Unreadable:
            def scope(self, name, mib, lent=False):
                raise led.ScopeUnreadableError(f"scope {name!r} ({mib:.0f} MiB) refused -- the card's free value is unreadable")

        blocks = host_blocks()
        snap = {(l, f): getattr(b, f).clone() for l, b in blocks.items() for f in ("w13", "w2")}
        sched = types.SimpleNamespace(token_to_kv_pool_allocator=types.SimpleNamespace(
            num_pages=8, page_size=1, size=8, need_sort=True, free_pages=torch.arange(1, 9), release_pages=torch.empty(0),
            get_kvcache=lambda: types.SimpleNamespace(k_buffer=[], v_buffer=[])))
        req = types.SimpleNamespace(rid="img-u", multimodal_inputs=types.SimpleNamespace(mm_items=[_Item(56, 56, 3)]))
        led._CARD["ledger"] = _Unreadable()
        try:
            out = vrr.run_rank_stage(sched, [req], model_dir=self.tmp.name, hf_config=self.hf, device=torch.device("cpu"),
                                     place=vrs.PLACE_WEIGHTS, air=lambda d: (64 << 20, 0),
                                     victims=vf.FormhpHostExpertVictims(blocks=lambda: blocks))
        finally:
            led._CARD["ledger"] = None
        self.assertFalse(out.ok)
        self.assertIn("ScopeUnreadableError", out.detail)
        for (l, f), want in snap.items():
            self.assertTrue(torch.equal(getattr(blocks[l], f), want), (l, f))

    def test_the_family_is_the_configs(self):
        fam = vrr.tower_family(self.hf)
        self.assertIs(fam, vrr.PIXTRAL_TOWER)
        self.assertIs(vrr.tower_family(None), vrr.QWEN_TOWER)                       # every config before this one
        self.assertIs(vrr.tower_family(types.SimpleNamespace(vision_config=types.SimpleNamespace())), vrr.QWEN_TOWER)
        with self.assertRaises(vrs.VisionRankStageRefused):
            vrr.tower_family(types.SimpleNamespace(vision_config=types.SimpleNamespace(tower_family="other")))
        self.assertTrue(fam.is_weight("vision_encoder.ln_pre.weight"))
        self.assertTrue(fam.is_weight("patch_merger.merging_layer.weight"))
        self.assertFalse(fam.is_weight("vision_encoder.transformer.layers.0.attention.k_fake_quantizer.qscale_act"))
        self.assertTrue(fam.book_work)
        self.assertFalse(vrr.QWEN_TOWER.book_work)
        self.assertFalse(fam.is_weight("layers.0.attention.wq.weight"))
        self.assertFalse(fam.is_weight("tok_embeddings.weight"))
        self.assertEqual(fam.param_name("vision_language_adapter.w_in.weight"), "vision_language_adapter.w_in.weight")
        shard = fam.find_shard(self.tmp.name)
        self.assertTrue(shard.endswith(SHARD))
        ck = vrs.checkpoint_tensors(shard, fam.is_weight)
        self.assertEqual(sorted(c.name for c in ck), sorted(n for n, _ in self.ref.named_parameters()))
        # the Qwen rules do not see this checkpoint (its index file has another name): refused by name, never guessed
        from flliper.srt.planner.vision_stage_load import VisionStageLoadRefused

        with self.assertRaises(VisionStageLoadRefused):
            vrr.QWEN_TOWER.find_shard(self.tmp.name)

    def test_the_meta_tower_and_its_work(self):
        module, backend = vrr.build_tower_meta(self.hf, torch.device("cpu"))
        self.assertIsInstance(module, M.MistralLarge5Vision)
        self.assertIsNone(backend)                       # torch's own attention: no global backend to hold for the encode
        self.assertTrue(all(p.device.type == "meta" and p.dtype == torch.bfloat16 for p in module.parameters()))
        # the work memory at the real tower's ceiling: 110 x 110 patches of 2048 -- the attention phase, no pair term
        real = C.MistralLarge5VisionConfig(out_hidden_size=3072)
        it = types.SimpleNamespace(image_grid_thw=torch.tensor([[1, 110, 110]]))
        work = vrr.PIXTRAL_TOWER.work(real, [it], "sdpa")
        h = 110 * 110 * 2048 * 2
        self.assertGreater(work, 17 * h)                 # the attention phase as MEASURED on the device (f2j), not 15
        self.assertLess(work, 17 * h + (64 << 20))
        self.assertLess(work, 1 << 30)                   # under 1 GiB: a [heads, n, n] attention matrix alone would be 4.7
        small = types.SimpleNamespace(image_grid_thw=torch.tensor([[1, 20, 30]]))
        self.assertLess(vrr.PIXTRAL_TOWER.work(real, [small], "sdpa"), work // 10)
        self.assertEqual(vrr.PIXTRAL_TOWER.work(real, [small, it], "sdpa"), work)

    def test_the_booked_work_is_never_below_what_the_device_measured(self):
        """Device 20.12., the first boot of the lease (boot_front_f2_034755.D.log, W102 ``encode_peak_mib`` /
        ``planned_work_mib``): the eight leases' allocator peaks against the booking. f2 booked 15 hidden-wide blocks --
        below EVERY peak (12-13 %, the first lease of the boot 23 %). The booking now covers each one, the first included,
        and stays within 17 MiB of a warm peak (no blanket margin on top of a measured term)."""
        kw = dict(hidden=2048, intermediate=6144, heads=16, in_dim=3 * 14 * 14, out_hidden=3072, merge=2, max_side=110)
        measured = [(1064, 86.4, 70.0, True), (1656, 118.6, 105.6, False), (1024, 75.6, 67.6, False), (9240, 634.5, 562.2, False),
                    (784, 59.2, 53.1, False), (1064, 78.3, 70.0, False), (1064, 78.3, 70.0, False), (5676, 392.1, 347.6, False)]
        for patches, peak, booked_f2, first in measured:
            with self.subTest(patches=patches, first_of_the_boot=first):
                work = vrr.pixtral_work_bytes(patches, **kw) / vrs.MIB
                self.assertGreaterEqual(work, peak)
                self.assertLess(work - peak, 17.0)
                # the booking of f2, recomputed: 15 blocks, no first-encode term -- what the device's line printed
                h = patches * 2048 * 2
                f2 = (patches * 588 * 2 + (110 * 110 + patches) * 64 * 8 + 15 * h) / vrs.MIB
                self.assertAlmostEqual(f2, booked_f2, delta=0.06)
                self.assertLess(f2, peak)
        # a tower of another geometry: the attention term follows patches x hidden, nothing is a number of this tower
        # (hidden 1024, 16 heads -> rope pairs of 32; intermediate 2 x hidden keeps the attention the widest phase)
        other = dict(kw, hidden=1024, intermediate=2048)
        self.assertEqual(vrr.pixtral_work_bytes(100, **other) - vrr.pixtral_work_bytes(50, **other),
                         50 * 588 * 2 + 50 * 32 * 8 + vrr.PIXTRAL_ATTN_BLOCKS * 50 * 1024 * 2)
        # ... and with a wide feed-forward (6 x hidden) that phase is the peak -- read off the code, never measured
        wide = dict(kw, hidden=1024, intermediate=6144)
        self.assertEqual(vrr.pixtral_work_bytes(100, **wide) - vrr.pixtral_work_bytes(50, **wide),
                         50 * 588 * 2 + 50 * 32 * 8 + 50 * (2 * 1024 + 4 * 6144) * 2)

    def test_a_lease_on_host_expert_rows_gives_the_reference_rows_and_the_bytes_back(self):
        blocks = host_blocks()
        snap = {(l, f): getattr(b, f).clone() for l, b in blocks.items() for f in ("w13", "w2")}
        src = vf.FormhpHostExpertVictims(blocks=lambda: blocks, busy_layers=lambda: {1})
        items = [_Item(56, 84, 1), _Item(28, 56, 2)]
        req = types.SimpleNamespace(rid="img-1", multimodal_inputs=types.SimpleNamespace(mm_items=items))
        want = []
        with torch.no_grad():
            for it in items:
                want.append(self.ref(it.feature.to(torch.bfloat16), grid_thw=it.image_grid_thw).float())
        seen = {}

        def encode(module, its):
            w = module.vision_encoder.transformer.layers[0].feed_forward.w1.weight
            seen["in_arena"] = any(
                getattr(b, f).data_ptr() <= w.data_ptr() < getattr(b, f).data_ptr() + getattr(b, f).numel() * 4
                for l, b in blocks.items() if l != 1 for f in ("w13", "w2"))
            seen["loaded"] = torch.equal(w, self.ck["vision_encoder.transformer.layers.0.feed_forward.w1.weight"])
            return vrr.encode_items(module, its)

        sched = types.SimpleNamespace(token_to_kv_pool_allocator=types.SimpleNamespace(
            num_pages=8, page_size=1, size=8, need_sort=True, free_pages=torch.arange(1, 9), release_pages=torch.empty(0),
            get_kvcache=lambda: types.SimpleNamespace(k_buffer=[], v_buffer=[])))
        airs = []

        def air(device):                                  # the card's air as the lease reads it (free, idle cache)
            airs.append(device)
            return 64 << 20, 0

        out = vrr.run_rank_stage(sched, [req], model_dir=self.tmp.name, hf_config=self.hf, device=torch.device("cpu"),
                                 place=vrs.PLACE_WEIGHTS, victims=src, encode=encode, air=air)
        self.assertTrue(out.ok, out.detail)
        self.assertEqual(len(airs), 2)                    # before and after the idle cache went back
        # the work check ran with THIS family's formula on the largest item (56 x 84 px = 4 x 6 patches)
        self.assertEqual(out.planned_work_bytes, vrr.PIXTRAL_TOWER.work(self.vc, items, None))
        self.assertEqual(out.planned_work_bytes, vrr.pixtral_work_bytes(
            24, hidden=32, intermediate=64, heads=4, in_dim=3 * 14 * 14, out_hidden=TEXT, merge=2, max_side=10))
        self.assertEqual(out.checksum, "ok")
        self.assertTrue(seen["in_arena"] and seen["loaded"])
        self.assertEqual(out.tower_bytes, sum(p.numel() * 2 for p in self.ref.parameters()))
        for it, w in zip(items, want):
            self.assertIsNone(it.feature)
            self.assertEqual(tuple(it.precomputed_embeddings.shape), tuple(w.shape))
            self.assertLess(float((it.precomputed_embeddings.float() - w).abs().max()), 1e-6 + 0.0)
        self.assertTrue(all(torch.equal(getattr(blocks[l], f), t) for (l, f), t in snap.items()))

    def test_the_encodes_work_memory_is_booked_at_the_distributor(self):
        """The activations of the forward are a real allocation: opened as a scope of the Hauptverteiler before the encode,
        closed after it; a scope the distributor refuses is this request's named refusal, the expert rows are back."""
        import contextlib

        from flliper.srt import formhp_vram_ledger as led

        blocks = host_blocks()
        snap = {(l, f): getattr(b, f).clone() for l, b in blocks.items() for f in ("w13", "w2")}
        sched = types.SimpleNamespace(token_to_kv_pool_allocator=types.SimpleNamespace(
            num_pages=8, page_size=1, size=8, need_sort=True, free_pages=torch.arange(1, 9), release_pages=torch.empty(0),
            get_kvcache=lambda: types.SimpleNamespace(k_buffer=[], v_buffer=[])))
        events = []

        def run(scope):
            item = _Item(56, 56, 9)
            req = types.SimpleNamespace(rid="img-3", multimodal_inputs=types.SimpleNamespace(mm_items=[item]))
            keep, keep_close = led.scope, led.close_window
            led.scope = scope
            led.close_window = lambda why: events.append(("window", why))
            try:
                def encode(module, its):
                    events.append("encode")
                    return vrr.encode_items(module, its)

                out = vrr.run_rank_stage(sched, [req], model_dir=self.tmp.name, hf_config=self.hf, device=torch.device("cpu"),
                                         place=vrs.PLACE_WEIGHTS, encode=encode, air=lambda d: (64 << 20, 0),
                                         victims=vf.FormhpHostExpertVictims(blocks=lambda: blocks))
            finally:
                led.scope, led.close_window = keep, keep_close
            return out, item

        @contextlib.contextmanager
        def booked(name, mib, lent=False):
            events.append(("open", name, mib) if lent else ("open UNLENT", name, mib))
            yield
            events.append(("close", name))

        out, item = run(booked)
        self.assertTrue(out.ok, out.detail)
        # ... and the ledger reads the stretch's peak while the scope is still open: the reading travels with its booking
        # (the tower's forward is no forward of the model runner -- no watch of the ledger falls into it)
        self.assertEqual(events, [("open", vrr.WORK_SCOPE_NAME, out.planned_work_bytes / vrs.MIB), "encode",
                                  ("window", vrr.WORK_WINDOW_WHY), ("close", vrr.WORK_SCOPE_NAME)])
        self.assertIsNotNone(item.precomputed_embeddings)

        @contextlib.contextmanager
        def refused(name, mib, lent=False):
            raise led.ScopeOverFreeError(f"scope {name!r} asks {mib:.0f} MiB over the card's available 0 MiB")
            yield  # pragma: no cover

        del events[:]
        out, item = run(refused)
        self.assertFalse(out.ok)
        self.assertIn("ScopeOverFreeError", out.detail)
        self.assertEqual(events, [])                      # the forward never ran
        self.assertIsNone(item.precomputed_embeddings)
        self.assertEqual(out.checksum, "ok")              # the lent rows went back and were checked
        self.assertTrue(all(torch.equal(getattr(blocks[l], f), t) for (l, f), t in snap.items()))
        # nothing to encode: no scope is opened, no window is closed
        self.assertIsInstance(vrr.work_scope(vrr.PIXTRAL_TOWER, 0), contextlib.nullcontext)
        self.assertIsInstance(vrr.work_scope(vrr.QWEN_TOWER, None), contextlib.nullcontext)
        del events[:]
        keep_close, led.close_window = led.close_window, lambda why: events.append(("window", why))
        try:
            vrr.work_window_close(vrr.QWEN_TOWER, None)
            vrr.work_window_close(vrr.PIXTRAL_TOWER, 0)
            self.assertEqual(events, [])
            vrr.work_window_close(vrr.PIXTRAL_TOWER, 1 << 20)
            vrr.work_window_close(vrr.QWEN_TOWER, 1 << 20)
            self.assertEqual(events, [("window", vrr.WORK_WINDOW_WHY)] * 2)
        finally:
            led.close_window = keep_close

    def test_a_family_that_decides_by_the_cards_air_books_its_work_too(self):
        """The Qwen towers: ``encode_air_refusal`` has measured the card for the work, no second question may refuse the image -- and while it is encoded its work stands in the books, paid by an open room or by
        what the plan keeps for the allocator's cache."""
        from flliper.srt import formhp_vram_ledger as led

        item = types.SimpleNamespace(image_grid_thw=torch.tensor([[1, 94, 94]]))                 # 8 836 patches, the most the front lets through
        vc = types.SimpleNamespace(hidden_size=1152, intermediate_size=4304, num_heads=16, out_hidden_size=2560, spatial_merge_size=2, patch_size=16, deepstack_visual_indexes=[])
        work = vrr.QWEN_TOWER.work(vc, [item], "sdpa")
        self.assertFalse(vrr.QWEN_TOWER.book_work)
        self.assertTrue(200 * vrs.MIB < work < 300 * vrs.MIB, work / vrs.MIB)
        card = self.real_ledger({"experts": 20000, "dense and the rest": 11161, "allocator cache": 1044}, avail=0.0)
        led._CARD["ledger"] = card
        try:
            with vrr.work_scope(vrr.QWEN_TOWER, work):
                self.assertEqual((card.scopes, card.lent), ({vrr.WORK_SCOPE_NAME: work / vrs.MIB}, {vrr.WORK_SCOPE_NAME}))
                self.assertAlmostEqual(card.booked_mib("serve"), 32205 + work / vrs.MIB, places=6)
                card.mem.peak = 1300
                vrr.work_window_close(vrr.QWEN_TOWER, work)
            self.assertEqual((card.scopes, card.lent), ({}, set()))
            self.assertEqual((card._carry[3], set(card._carry[4])), (vrr.WORK_WINDOW_WHY, {vrr.WORK_SCOPE_NAME}))
            with self.assertRaises(RuntimeError):
                with vrr.work_scope(vrr.QWEN_TOWER, work):
                    raise RuntimeError("the encode fails")
            self.assertEqual((card.scopes, card.lent), ({}, set()))
        finally:
            led._CARD["ledger"] = None

    def real_ledger(self, entries, avail=2600.0):
        """A CardLedger with plan entries and a card that reads as given -- the booking methods are the real ones."""
        import threading

        from flliper.srt import formhp_vram_ledger as led

        class Mem:
            def __init__(self):
                self.free, self.reserved, self.peak = 3000, 1000, 1000

            def free_total(self):
                return self.free * led.MIB, 32607 * led.MIB

            def stats(self):
                return self.reserved * led.MIB, self.reserved * led.MIB, self.peak * led.MIB

        card = led.CardLedger.__new__(led.CardLedger)
        card.mem, card.nvml_total_mib, card.tol = Mem(), 32607, 64
        card.card, card.rank, card.role = 0, 0, "host"
        card._pk_lock, card._lock = threading.Lock(), threading.RLock()
        card._last_pk, card._last_out, card.unhooked_out_mib = None, None, 0.0
        card.clock, card.scopes, card.lent, card._scope_inst = (lambda: 0.0), {}, set(), {}
        card.opportunistic, card.reserved_holds = set(), set()
        card._carry, card.window_closes = None, 0
        card.entries = {name: led.Entry(name, float(mib)) for name, mib in entries.items()}
        card.alias_held_mib = lambda: 0.0
        card._scope_avail_mib = lambda name: avail
        return card

    def test_the_ledger_carries_the_encodes_reading_with_its_scope(self):
        """The real ledger on a card like the host's (full book, a fixed pass post): the encode's work is paid by the
        pass post -- booked ONCE, never above the card's total -- and a peak read inside the open scope is carried with
        that scope and that booking (``carry:`` + the scopes as booked then)."""
        from flliper.srt import formhp_vram_ledger as led

        book = {"experts": 11781, "dense and the rest": 18956, led.PASS_POST_NAME: 1468}      # 32205 of 32607, as on the device
        card = self.real_ledger(book)
        self.assertEqual(card.booked_mib("serve"), 32205.0)
        led._CARD["ledger"] = card
        try:
            with vrr.work_scope(vrr.PIXTRAL_TOWER, 717 * vrs.MIB):                             # one image at 1540 px
                self.assertEqual(card.scopes, {vrr.WORK_SCOPE_NAME: 717.0})
                self.assertEqual(card.booked_mib("serve"), 32205.0)                            # paid by the pass post
                card.mem.peak = 1480                                                           # the encode's allocator peak
                vrr.work_window_close(vrr.PIXTRAL_TOWER, 717 * vrs.MIB)
            self.assertEqual((card.scopes, card.lent), ({}, set()))                            # closed with the encode
            # the same scope UNLENT (f2 .. f2h): on top of the full book -- more booked than the card has
            with card.scope(vrr.WORK_SCOPE_NAME, 717.0):
                self.assertEqual(card.booked_mib("serve"), 32922.0)
            # alone, the line of the lease says so (f2j-3)
            with vrr.work_scope(vrr.PIXTRAL_TOWER, 717 * vrs.MIB):
                with self.assertLogs("flliper.srt.pdflip.vision_rank_runner", level="INFO") as seen:
                    line = vrr.work_book_line(vrr.PIXTRAL_TOWER, 717 * vrs.MIB)
            self.assertEqual(seen.records[0].levelname, "INFO")
            self.assertIn("FORMHP-VISION-LEASE BOOK work_mib=717 lent uses now={vision lease: encode work 717} = 717 MiB against "
                          "the pass post 1468 MiB (room open 0) -> inside the pass post | booked 32205 of 32607 (entries 32205)", line)
            # a pass pool kept beside the encode: both are uses of the pass post, what they take beyond it is on top
            card.scopes["kept pass pool (FORMHP-PFPOOL)"] = 1144.0
            card.lent.add("kept pass pool (FORMHP-PFPOOL)")
            with vrr.work_scope(vrr.PIXTRAL_TOWER, 717 * vrs.MIB):
                self.assertEqual(card.booked_mib("serve"), 32205.0 + (1144 + 717 - 1468))
                with self.assertLogs("flliper.srt.pdflip.vision_rank_runner", level="INFO") as seen:
                    line = vrr.work_book_line(vrr.PIXTRAL_TOWER, 717 * vrs.MIB)
            self.assertEqual(seen.records[0].levelname, "WARNING")                             # named, every time
            self.assertIn("lent uses now={kept pass pool (FORMHP-PFPOOL) 1144, vision lease: encode work 717} = 1861 MiB against "
                          "the pass post 1468 MiB (room open 0) -> 393 MiB ON TOP of the entries | booked 32598 of 32607", line)
            self.assertNotIn("OVER THE CARD", line)
            card.scopes["kept pass pool (FORMHP-PFPOOL)"] = 1208.0                            # the widest kept pool + the f2j work
            with vrr.work_scope(vrr.PIXTRAL_TOWER, 845 * vrs.MIB):
                line = vrr.work_book_line(vrr.PIXTRAL_TOWER, 845 * vrs.MIB)
            self.assertIn("-> 585 MiB ON TOP of the entries | booked 32790 of 32607 (entries 32205) OVER THE CARD", line)
            card.scopes["kept pass pool (FORMHP-PFPOOL)"] = 1144.0
            # no ledger / a family that does not book: no line, nothing raised
            self.assertIsNone(vrr.work_book_line(vrr.QWEN_TOWER, 717 * vrs.MIB))
            self.assertIsNone(vrr.work_book_line(vrr.PIXTRAL_TOWER, 0))
            # a card without a pass post and without a room: the work is on top, as any transient
            bare = self.real_ledger({"experts": 20000})
            led._CARD["ledger"] = bare
            with vrr.work_scope(vrr.PIXTRAL_TOWER, 717 * vrs.MIB):
                self.assertEqual(bare.booked_mib("serve"), 20717.0)
            # the distributor still decides on the MEASURED value: more work than the card has free is refused by name
            tight = self.real_ledger(book, avail=500.0)
            led._CARD["ledger"] = tight
            with self.assertRaises(led.ScopeOverFreeError):
                with vrr.work_scope(vrr.PIXTRAL_TOWER, 717 * vrs.MIB):
                    self.fail("the scope opened")
            self.assertEqual(tight.scopes, {})
        finally:
            led._CARD["ledger"] = None
        sample, used, booked, why, scopes, _held = card._carry
        self.assertEqual(why, vrr.WORK_WINDOW_WHY)
        self.assertEqual(scopes, {vrr.WORK_SCOPE_NAME: 717.0})
        self.assertEqual(booked, 32205.0)                        # the booking the reading had: the book, not above the card
        self.assertEqual(int(sample.peak_reserved) // led.MIB, 1480)

    def free_place_stage(self, card, encode=None, allocate=None):
        """One image with the tower in the card's free memory, on the books of ``card``. -> (the outcome, the item, the books at every tower-sized allocation)."""
        from unittest import mock

        from flliper.srt import formhp_vram_ledger as led

        item, seen, empty = _Item(56, 56, 9), [], torch.empty
        need = vrs.slab_bytes([p.numel() * p.element_size() for p in self.ref.parameters()])

        def watched(*size, **kw):
            if size == (need,) and kw.get("dtype") is torch.uint8:
                seen.append(dict(card.scopes))
                if allocate is not None:
                    allocate()
            return empty(*size, **kw)

        sched = types.SimpleNamespace(token_to_kv_pool_allocator=types.SimpleNamespace(
            num_pages=8, page_size=1, size=8, need_sort=True, free_pages=torch.arange(1, 9), release_pages=torch.empty(0),
            get_kvcache=lambda: types.SimpleNamespace(k_buffer=[], v_buffer=[])))
        req = types.SimpleNamespace(rid="img-f", multimodal_inputs=types.SimpleNamespace(mm_items=[item]))
        led._CARD["ledger"] = card
        try:
            with mock.patch.object(torch, "empty", watched):
                out = vrr.run_rank_stage(sched, [req], model_dir=self.tmp.name, hf_config=self.hf, device=torch.device("cpu"), place=vrs.PLACE_FREE,
                                         encode=encode or vrr.encode_items, air=lambda d: (8 << 30, 0))
        finally:
            led._CARD["ledger"] = None
        return out, item, seen, need

    def test_a_tower_in_the_cards_free_memory_is_booked_with_its_work(self):
        """The room the lent expert rows left holds tower and work, both real allocations: they stand in the distributor's books from before the first byte until the last one is gone, whatever becomes of the image."""
        from flliper.srt import formhp_vram_ledger as led

        book = {"experts": 11781, "dense and the rest": 18956, led.PASS_POST_NAME: 1468}
        card, during = self.real_ledger(book), {}

        def encode(module, its):
            during.update(scopes=dict(card.scopes), lent=set(card.lent), reserved=set(card.reserved_holds), booked=card.booked_mib("serve"))
            return vrr.encode_items(module, its)

        out, item, seen, need = self.free_place_stage(card, encode)
        self.assertTrue(out.ok, out.detail)
        self.assertEqual(out.place, vrs.PLACE_FREE)
        self.assertIsNotNone(item.precomputed_embeddings)
        self.assertEqual(seen, [{vrr.TOWER_HOLD_NAME: need / vrs.MIB}])                          # in the books BEFORE it is allocated
        self.assertEqual(out.planned_work_bytes, vrr.PIXTRAL_TOWER.work(self.vc, [item], None))
        self.assertEqual(during["scopes"], {vrr.TOWER_HOLD_NAME: need / vrs.MIB, vrr.WORK_SCOPE_NAME: out.planned_work_bytes / vrs.MIB})
        self.assertEqual((during["lent"], during["reserved"]), (set(during["scopes"]), {vrr.TOWER_HOLD_NAME}))
        self.assertEqual(during["booked"], 32205.0)                                              # paid by the pass post
        self.assertEqual((card.scopes, card.lent, card.reserved_holds), ({}, set(), set()))      # gone with the tower
        self.assertEqual(card._carry[3], vrr.WORK_WINDOW_WHY)                                    # the encode's peak was read while both were booked
        self.assertEqual(set(card._carry[4]), {vrr.TOWER_HOLD_NAME, vrr.WORK_SCOPE_NAME})

        def fails(*_a):
            raise RuntimeError("out of memory")

        for name, kw in (("the encode fails", {"encode": fails}), ("the tower's allocation fails", {"allocate": fails})):
            with self.subTest(name):
                out, item, _seen, _need = self.free_place_stage(card, **kw)
                self.assertFalse(out.ok)
                self.assertIsNone(item.precomputed_embeddings)
                self.assertEqual((card.scopes, card.lent, card.reserved_holds), ({}, set(), set()))

    def test_a_tower_that_stands_is_not_taken_off_the_free_value_twice(self):
        """Another use asks the distributor while the tower stands: the tower's bytes are out of the measured free value already."""
        from flliper.srt import formhp_vram_ledger as led

        card = self.real_ledger({"experts": 11781, "dense and the rest": 18956, led.PASS_POST_NAME: 3700}, avail=1200.0)
        led._CARD["ledger"] = card
        try:
            vrr.tower_hold(3185 * vrs.MIB)                                                       # on its way: whoever asks now competes with it
            with self.assertRaises(led.ScopeOverFreeError):
                with card.scope("somebody else's", 700.0):
                    self.fail("the scope opened")
            vrr.tower_hold(3185 * vrs.MIB, stands=True)
            with card.scope("somebody else's", 700.0):
                self.assertEqual(card.scopes[vrr.TOWER_HOLD_NAME], 3185.0)
            vrr.tower_hold(0)
            self.assertEqual(card.scopes, {})
        finally:
            led._CARD["ledger"] = None

    KEPT = "kept pass pool (FORMHP-PFPOOL)"

    @staticmethod
    def lease_req(rid, side):
        it = types.SimpleNamespace(feature=torch.zeros(1), precomputed_embeddings=None,
                                   image_grid_thw=torch.tensor([[1, side, side]]))
        return types.SimpleNamespace(rid=rid, multimodal_inputs=types.SimpleNamespace(mm_items=[it]))

    @staticmethod
    def lease_sched(series):
        real = C.MistralLarge5VisionConfig(out_hidden_size=3072)
        return types.SimpleNamespace(_formhp_vision_family=vrr.PIXTRAL_TOWER, chunked_req=object() if series else None,
                                     anchor_tails=None,
                                     model_config=types.SimpleNamespace(hf_config=types.SimpleNamespace(vision_config=real)))

    def test_the_scheduler_pass_holds_a_waiting_image_out_and_starts_no_stage(self):
        """f2j-5, the wiring: ``vision_rank_pass`` itself. An image that waits for the series is held out of the pass (parked,
        like an image whose stage is in flight) and NO stage starts; the text request beside it stays in the queue. The
        same queue without a series in flight reaches the stage."""
        from flliper.srt import formhp_pfpool as pp
        from flliper.srt import formhp_vram_ledger as led

        card = self.real_ledger({"experts": 11781, "dense and the rest": 18956, led.PASS_POST_NAME: 1468})
        card.scopes[self.KEPT] = 1208.0
        card.lent.add(self.KEPT)
        big = self.lease_req("img-big", 110)
        text = types.SimpleNamespace(rid="text", multimodal_inputs=None)
        started = []

        def stage(*a, **k):
            started.append(1)
            raise RuntimeError("the stand-in stage of this test")

        def scheduler(series):
            s = self.lease_sched(series)
            s.__dict__.update(waiting_queue=[text, big], _pdflip_vision_inflight=None, pdflip_dormant=False,
                              _pdflip_vision_refused=set(), _formhp_vision_lease=True, _pdflip_vision_arm_refusal=None,
                              _pdflip_vision_gate=False, _pdflip_vision_runs=0, _formhp_vision_lease_inventory_said=True,
                              server_args=types.SimpleNamespace(model_path="/nowhere"))
            return s

        keep = (vrr.skip_cached, vrr.run_rank_stage, vrr._refuse, vrr._log_lease, vrr._rank_device, pp.release)
        led._CARD["ledger"] = card
        try:
            vrr.skip_cached = lambda sc, pending: (list(pending), [])
            vrr.run_rank_stage = stage
            vrr._refuse = lambda *a, **k: None
            vrr._log_lease = lambda *a, **k: None
            vrr._rank_device = lambda: torch.device("cpu")
            pp.release = lambda why="give-back": int(card.scopes.pop(self.KEPT, 0.0) * vrs.MIB)
            s = scheduler(series=True)
            with self.assertLogs("flliper.srt.pdflip.vision_rank_runner", level="INFO") as seen:
                parked = vrr.vision_rank_pass(s)
            self.assertEqual(parked, [(1, big)])
            self.assertEqual(s.waiting_queue, [text])
            self.assertEqual((started, s._pdflip_vision_runs), ([], 0))
            self.assertTrue(any("FORMHP-VISION-LEASE WAIT rids=['img-big']" in line for line in seen.output))
            # no series in flight: the same queue reaches the stage (the stand-in's raise is the stage's own refusal path)
            s = scheduler(series=False)
            with self.assertLogs("flliper.srt.pdflip.vision_rank_runner", level="INFO"):
                vrr.vision_rank_pass(s)
            self.assertEqual((started, s._pdflip_vision_runs), ([1], 1))
            self.assertNotIn(self.KEPT, card.scopes)
        finally:
            vrr.skip_cached, vrr.run_rank_stage, vrr._refuse, vrr._log_lease, vrr._rank_device, pp.release = keep
            led._CARD["ledger"] = None

    def test_the_room_question_is_the_ledgers_own_arithmetic(self):
        """``lease_book_room`` says 'fits' exactly when the ledger, with the work scope OPEN, books nothing on top of its
        entries -- for a kept pool, a chunk's need beside it, the two counted once (the ledger's pass net), an open lent
        room. The wait decides on this answer; a second arithmetic beside the ledger's would drift."""
        from flliper.srt import formhp_vram_ledger as led

        chunk, room = led.PREFILL_CHUNK_SCOPE_PREFIX + " (FORMHP-CHUNK-FIT need)", led.ROOM_SCOPE_PREFIX + " (held)"
        cases = [({self.KEPT: 394.0}, None, 845.0), ({self.KEPT: 1208.0}, None, 845.0), ({self.KEPT: 1208.0}, None, 260.0),
                 ({self.KEPT: 1208.0}, None, 261.0), ({}, None, 1468.0), ({}, None, 1469.0),
                 ({self.KEPT: 900.0, chunk: 500.0}, None, 100.0),                 # 1400 of 1468 in use: 68 left
                 ({self.KEPT: 900.0, chunk: 500.0}, (400.0, self.KEPT), 400.0),   # 400 of them counted once: 468 left
                 ({self.KEPT: 900.0, chunk: 500.0}, (400.0, self.KEPT), 469.0),
                 ({self.KEPT: 1208.0, room: 600.0}, None, 845.0),                 # an open lent room pays what exceeds the post
                 ({self.KEPT: 1208.0, room: 500.0}, None, 845.0)]
        seen = set()
        try:
            for scopes, net, work in cases:
                card = self.real_ledger({"experts": 11781, "dense and the rest": 18956, led.PASS_POST_NAME: 1468})
                card.scopes.update(scopes)
                card.lent.update(scopes)
                if net:
                    card.pass_net(*net)
                led._CARD["ledger"] = card
                asked = vrr.lease_book_room(work)
                entries = card.booked_mib("serve", with_scopes=False)
                with vrr.work_scope(vrr.PIXTRAL_TOWER, int(work * vrs.MIB)):
                    on_top = card.booked_mib("serve") - entries
                with self.subTest(scopes=scopes, net=net, work=work):
                    self.assertEqual(asked["fits"], on_top <= 0.0, (asked, on_top))
                seen.add(asked["fits"])
            self.assertEqual(seen, {True, False})
        finally:
            led._CARD["ledger"] = None

    def test_the_lease_waits_for_a_prefill_series_instead_of_standing_on_top(self):
        """f2j-5: beside a pass pool that a prefill SERIES keeps between its passes, an encode that would exceed the pass post
        WAITS for the series' end (held out of the pass, named, counted); once no series is in flight the kept pool is stock
        and goes by its own give-back -- the encode never stands on top of the book."""
        from flliper.srt import formhp_pfpool as pp
        from flliper.srt import formhp_vram_ledger as led

        KEPT, req, sched = self.KEPT, self.lease_req, self.lease_sched

        card = self.real_ledger({"experts": 11781, "dense and the rest": 18956, led.PASS_POST_NAME: 1468})
        card.scopes[KEPT] = 1208.0
        card.lent.add(KEPT)
        clock = iter(range(0, 1000, 2)).__next__
        big, small = req("img-big", 110), req("img-small", 30)             # 845 MiB of work / 80 MiB
        released, keep_release = [], pp.release

        def release(why="give-back"):
            released.append(why)
            n = card.scopes.pop(KEPT, 0.0)
            card.lent.discard(KEPT)
            return int(n * vrs.MIB)

        led._CARD["ledger"] = card
        try:
            pp.release = release
            self.assertEqual(vrr.lease_book_room(845.0), {"fits": False, "uses": {KEPT: 1208.0}, "used_mib": 1208.0,
                                                           "post_mib": 1468.0, "room_mib": 0.0, "work_mib": 845.0})
            self.assertTrue(vrr.lease_book_room(80.0)["fits"])
            # (1) a series in flight: the big image waits, pass after pass; one line names it
            s = sched(series=True)
            with self.assertLogs("flliper.srt.pdflip.vision_rank_runner", level="INFO") as seen:
                self.assertTrue(vrr.lease_waits_for_room(s, [big], clock=clock))
            self.assertIn("FORMHP-VISION-LEASE WAIT rids=['img-big'] work_mib=845 beside lent uses {kept pass pool (FORMHP-PFPOOL) "
                          "1208} = 1208 MiB of the pass post 1468 MiB (room open 0): the encode would stand 585 MiB on top", seen.output[0])
            with self.assertNoLogs("flliper.srt.pdflip.vision_rank_runner", level="INFO"):
                self.assertTrue(vrr.lease_waits_for_room(s, [big], clock=clock))
                self.assertTrue(vrr.lease_waits_for_room(s, [big], clock=clock))
            self.assertEqual((released, card.scopes[KEPT]), ([], 1208.0))        # nothing is taken from a series in flight
            # ... a small image fits beside the same pool: it does not wait (and no wait was started for it)
            s_small = sched(series=True)
            with self.assertNoLogs("flliper.srt.pdflip.vision_rank_runner", level="INFO"):
                self.assertFalse(vrr.lease_waits_for_room(s_small, [small], clock=clock))
            # (2) the series is over: what is kept is stock -- it goes, the wait ends, counted
            s.chunked_req = None
            with self.assertLogs("flliper.srt.pdflip.vision_rank_runner", level="INFO") as seen:
                self.assertFalse(vrr.lease_waits_for_room(s, [big], clock=clock))
            said = "\n".join(seen.output)
            self.assertEqual(released, [vrr.ROOM_RELEASE_WHY])
            self.assertIn("FORMHP-VISION-LEASE ROOM kept pass pool released 1208 MiB (no prefill series in flight; was {kept pass "
                          "pool (FORMHP-PFPOOL) 1208}) -> work 845 MiB inside the pass post", said)
            self.assertIn("FORMHP-VISION-LEASE WAIT over after", said)
            self.assertIn("(3 passes) rids=['img-big']; the kept pass pool went by its give-back", said)
            self.assertIsNone(s._formhp_vision_room_wait)
            # ... and the encode then stands inside the post: booked is the book
            with vrr.work_scope(vrr.PIXTRAL_TOWER, 845 * vrs.MIB):
                self.assertEqual(card.booked_mib("serve"), 32205.0)
            # (3) the series' pool shrank by itself while the image waited: the wait ends without a give-back
            card.scopes[KEPT] = 1208.0
            card.lent.add(KEPT)
            del released[:]
            s = sched(series=True)
            with self.assertLogs("flliper.srt.pdflip.vision_rank_runner", level="INFO"):
                self.assertTrue(vrr.lease_waits_for_room(s, [big], clock=clock))
            card.scopes[KEPT] = 394.0
            with self.assertLogs("flliper.srt.pdflip.vision_rank_runner", level="INFO") as seen:
                self.assertFalse(vrr.lease_waits_for_room(s, [big], clock=clock))
            self.assertEqual(released, [])
            self.assertIn("WAIT over after", seen.output[-1])
            self.assertNotIn("give-back", seen.output[-1])
            # (4) not this function's cases: a family that does not book, a book without a pass room, no ledger
            card.scopes[KEPT] = 1208.0
            q = sched(series=True)
            q._formhp_vision_family = vrr.QWEN_TOWER
            self.assertFalse(vrr.lease_waits_for_room(q, [big], clock=clock))
            led._CARD["ledger"] = self.real_ledger({"experts": 20000})
            self.assertIsNone(vrr.lease_book_room(845.0))
            self.assertFalse(vrr.lease_waits_for_room(sched(series=True), [big], clock=clock))
            led._CARD["ledger"] = None
            self.assertFalse(vrr.lease_waits_for_room(sched(series=True), [big], clock=clock))
            # (5) a book whose post is smaller than the work even alone (the K/V ladder's: 560): staged, named by the BOOK line
            ladder = self.real_ledger({"experts": 20000, led.PASS_POST_NAME: 560})
            led._CARD["ledger"] = ladder
            with self.assertNoLogs("flliper.srt.pdflip.vision_rank_runner", level="INFO"):
                self.assertFalse(vrr.lease_waits_for_room(sched(series=True), [big], clock=clock))
        finally:
            pp.release = keep_release
            led._CARD["ledger"] = None

    def test_an_image_the_card_has_no_air_for_is_refused_before_a_byte_moves(self):
        blocks = host_blocks()
        snap = {(l, f): getattr(b, f).clone() for l, b in blocks.items() for f in ("w13", "w2")}
        src = vf.FormhpHostExpertVictims(blocks=lambda: blocks)
        item = _Item(140, 140, 3)
        req = types.SimpleNamespace(rid="img-2", multimodal_inputs=types.SimpleNamespace(mm_items=[item]))
        sched = types.SimpleNamespace(token_to_kv_pool_allocator=types.SimpleNamespace(
            num_pages=8, page_size=1, size=8, need_sort=True, free_pages=torch.arange(1, 9), release_pages=torch.empty(0),
            get_kvcache=lambda: types.SimpleNamespace(k_buffer=[], v_buffer=[])))
        need = vrr.PIXTRAL_TOWER.work(self.vc, [item], "sdpa")
        out = vrr.run_rank_stage(sched, [req], model_dir=self.tmp.name, hf_config=self.hf, device=torch.device("cpu"),
                                 place=vrs.PLACE_WEIGHTS, victims=src, air=lambda d: (need - 1, 1 << 30))
        self.assertFalse(out.ok)
        self.assertIn("W105b", out.code)                 # named with the numbers; the idle cache is not counted as air
        self.assertIsNone(item.precomputed_embeddings)
        self.assertIsNotNone(item.feature)
        self.assertTrue(all(torch.equal(getattr(blocks[l], f), t) for (l, f), t in snap.items()))


# -------------------------------------------------------------------------------------------------------- the prompt
SPECIALS = ["<unk>", "<s>", "</s>", "[INST]", "[/INST]", "[AVAILABLE_TOOLS]", "[/AVAILABLE_TOOLS]", "[TOOL_RESULTS]",
            "[/TOOL_RESULTS]", "[TOOL_CALLS]", "[IMG]", "<pad>", "[IMG_BREAK]", "[IMG_END]", "[PREFIX]", "[MIDDLE]", "[SUFFIX]",
            "[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]", "[TOOL_CONTENT]"] + [f"<SPECIAL_{i}>" for i in range(20, 24)] + \
           ["[AUDIO]", "[BEGIN_AUDIO]"] + [f"<SPECIAL_{i}>" for i in range(26, 32)] + \
           ["[ARGS]", "[CALL_ID]", "[THINK]", "[/THINK]", "[MODEL_SETTINGS]", "[/MODEL_SETTINGS]"]


def write_small_tekken(folder: str) -> str:
    vocab = [bytes([b]) for b in range(256)]
    data = {
        "config": {"pattern": r"[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
                   "num_vocab_tokens": 356, "default_vocab_size": 356, "default_num_special_tokens": 100, "version": "v15"},
        "vocab": [{"rank": i, "token_bytes": base64.b64encode(t).decode(), "token_str": t.decode("utf-8", "replace")}
                  for i, t in enumerate(vocab)],
        "special_tokens": [{"rank": i, "token_str": s, "is_control": s not in ("[THINK]", "[/THINK]")}
                           for i, s in enumerate(SPECIALS)],
        "image": {"image_patch_size": 14, "max_image_size": 140, "spatial_merge_size": 2},
        "model_settings_builder": {"reasoning_effort": {"type": "enum", "accepts_none": True, "default": "high",
                                                        "values": ["low", "high", "max"]}},
    }
    with open(os.path.join(folder, "tekken.json"), "w") as f:
        json.dump(data, f)
    return folder


def picture(w, h, seed):
    from PIL import Image

    g = torch.Generator().manual_seed(seed)
    arr = torch.randint(0, 255, (h, w, 3), generator=g, dtype=torch.uint8).numpy()
    return Image.fromarray(arr, "RGB")


def data_url(img) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


class TestTheReaderSkipsWhatIsNotTheTower(CustomTestCase):
    """The stage's reader (``pdflip/vision_rank_stage.read_into``) on a tower that lies in MORE than one run of its
    shard (f2j): Mistral Large 5's does -- 32 MiB, then 1536 MiB of other tensors, then 3152.5 MiB -- and the reader
    walked the whole extent on every lease (device 20.12.: ``tower_mib=3184.5 ... read_mib=4720.5``)."""

    def test_the_runs_a_read_walks(self):
        a = vrs.DIRECT_ALIGN
        # one run (Qwen's tower): exactly the old walk -- the first offset aligned down, the last end
        self.assertEqual(vrs.read_runs([(5000, 9000), (9000, 20000), (20000, 30000)], a, 1 << 20), [(4096, 30000)])
        # a gap below the bound is read through, one at or above it is not; the order of the ranges does not matter
        # (the gap is counted from the run's end to the next range's ALIGNED start)
        self.assertEqual(vrs.read_runs([(90000, 100000), (0, 10000), (10100, 20000)], a, 50000), [(0, 20000), (86016, 100000)])
        self.assertEqual(vrs.read_runs([(0, 10000), (59999, 80000)], a, 50000), [(0, 80000)])
        self.assertEqual(vrs.read_runs([(0, 20000), (73728, 80000)], a, 53728), [(0, 20000), (73728, 80000)])    # exactly the bound
        self.assertEqual(vrs.read_runs([(0, 20000), (73728, 80000)], a, 53729), [(0, 80000)])                    # one byte under
        # two ranges whose ALIGNED reads would overlap are one run, whatever the bound
        self.assertEqual(vrs.read_runs([(0, 5000), (8000, 9000)], a, 1), [(0, 9000)])
        for ranges in ([(0, 5000), (8000, 9000)], [(100, 4000), (4097, 4200), (9000, 20000)], [(0, 4096), (4096, 8192)]):
            runs = vrs.read_runs(ranges, a, 1)
            self.assertTrue(all(runs[k][1] <= runs[k + 1][0] for k in range(len(runs) - 1)), runs)   # never a byte twice
        self.assertEqual(vrs.read_runs([], a, 1), [])
        self.assertEqual(vrs.read_runs([(7, 7)], a, 1), [])

    def test_the_bytes_between_two_runs_are_never_read(self):
        mib = vrs.MIB
        layout = [("t.a", 3 * mib), (None, 5 * mib), ("t.b", 2 * mib), (None, 100 << 10), ("t.c", mib + 12345)]
        gen = torch.Generator().manual_seed(11)
        blob, cks, want, pos = bytearray(4096), [], {}, 4096               # a header's worth in front: the first offset is aligned
        for name, n in layout:
            data = torch.randint(0, 256, (n,), dtype=torch.uint8, generator=gen)
            blob += data.numpy().tobytes()
            if name:
                cks.append(vrs.CkptTensor(name, torch.uint8, (n,), pos, n))
                want[name] = data
            pos += n
        blob += bytes(8192)
        tmp = tempfile.TemporaryDirectory()
        path = os.path.join(tmp.name, "shard.bin")
        with open(path, "wb") as fh:
            fh.write(blob)
        gap_lo, gap_hi = cks[0].file_offset + cks[0].nbytes, cks[1].file_offset
        reads, keep = [], os.preadv

        def preadv(fd, bufs, offset, *flags):
            got = keep(fd, bufs, offset, *flags)
            reads.append((offset, got))
            return got

        try:
            vrs.os.preadv = preadv
            for direct in (False, True):
                with self.subTest(direct=direct):
                    del reads[:]
                    dst = {c.name: torch.zeros(c.nbytes, dtype=torch.uint8) for c in cks}
                    rep = vrs.read_into(path, [(c, dst[c.name]) for c in reversed(cks)], bounce_bytes=mib, bounce_count=2,
                                        direct=direct)
                    for name, data in want.items():
                        self.assertTrue(torch.equal(dst[name], data), name)
                    # nothing of the 5 MiB between the two runs was read (the last chunk of a run may round up to the
                    # alignment), the 100 KiB between b and c were read through
                    inside = [(o, g) for o, g in reads if o < gap_hi - vrs.DIRECT_ALIGN and o + g > gap_lo + vrs.DIRECT_ALIGN]
                    self.assertEqual(inside, [])
                    tower = sum(c.nbytes for c in cks)
                    self.assertGreaterEqual(rep.bytes_read, tower + (100 << 10))
                    self.assertLess(rep.bytes_read, tower + (100 << 10) + 4 * vrs.DIRECT_ALIGN + mib // 4)
                    self.assertLess(rep.bytes_read, (cks[-1].file_offset + cks[-1].nbytes - cks[0].file_offset) - 4 * mib)
        finally:
            vrs.os.preadv = keep
            tmp.cleanup()

    def test_the_real_tower_lies_in_two_runs(self):
        hdr = next((d for d in (os.environ.get("NEMOCHONK_HDR_MODEL", ""), "/srv/flliper/work/nemochonk-1219/karte/front/hdr-model",
                                "/t/plan/hdr-model") if d and os.path.isfile(os.path.join(d, "params.json"))), None)
        if hdr is None:
            self.skipTest("NOT RUN: needs the header-only checkpoint (karte/front/hdr-model)")
        fam = vrr.PIXTRAL_TOWER
        cks = vrs.checkpoint_tensors(fam.find_shard(hdr), fam.is_weight)
        runs = vrs.read_runs([(c.file_offset, c.file_offset + c.nbytes) for c in cks], vrs.DIRECT_ALIGN, vrs.BOUNCE_BYTES)
        tower = sum(c.nbytes for c in cks)
        extent = max(c.file_offset + c.nbytes for c in cks) - min(c.file_offset for c in cks)
        self.assertEqual((len(cks), round(tower / vrs.MIB, 1), round(extent / vrs.MIB, 1)), (276, 3184.5, 4720.5))
        self.assertEqual(len(runs), 2)
        walked = sum(b - a for a, b in runs)
        self.assertLess(walked - tower, 2 * vrs.DIRECT_ALIGN)            # what the reader walks now: the tower, not the extent


@unittest.skipUnless(_MC_OK and _CV_OK, "NOT RUN: needs mistral_common >= 2 (tekken v15) and opencv -- see this file's head; a "
                                         "skipped run proves nothing")
class TestPromptWithImages(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        from flliper.srt.multimodal.processors.mistral_large_5 import MistralLarge5Processor
        from flliper.srt.utils.hf_transformers.tokenizer import get_tokenizer

        cls._tmp = tempfile.TemporaryDirectory()
        cls.tok = get_tokenizer(write_small_tekken(cls._tmp.name))
        hf = types.SimpleNamespace(vision_config=small_vision())
        sa = types.SimpleNamespace(allowed_media_domains=None, media_url_max_file_size_mb=64, keep_mm_feature_on_device=False,
                                   disable_fast_image_processor=False, skip_tokenizer_init=False, mm_process_config={},
                                   tokenizer_worker_num=1, base_gpu_id=0)
        cls.proc = MistralLarge5Processor(hf, sa, cls.tok, "default", skip_mm_pool=True)

    @classmethod
    def tearDownClass(cls):
        cls.proc.io_executor.shutdown(wait=False)
        cls.proc.cpu_executor.shutdown(wait=False)
        cls._tmp.cleanup()

    def ids(self, messages, **kw):
        out = self.tok.apply_chat_template(messages, tokenize=True, return_dict=False, **kw)
        return [int(t) for t in (out[0] if out and isinstance(out[0], (list, tuple)) else out)]

    def run_case(self, parts):
        """``parts``: text strings and PIL images of ONE user turn. -> (the processor's output, mistral_common's own)."""
        import asyncio

        from flliper.srt.parser.jinja_template_utils import process_content_for_template_format

        content = [{"type": "text", "text": p} if isinstance(p, str) else {"type": "image_url", "image_url": {"url": data_url(p)}}
                   for p in parts]
        image_data = []
        msg = process_content_for_template_format({"role": "user", "content": content}, "openai", image_data, [], [], [])
        self.assertTrue(all(p.get("type") != "image_url" for p in msg["content"]))        # the front took the data out
        standin = self.ids([msg])
        got = asyncio.run(self.proc.process_mm_data_async(image_data=[d.url for d in image_data], audio_data=None,
                                                          input_text=standin, request_obj=None))
        own = self.tok._orig_apply_chat_template([{"role": "user", "content": content}], tokenize=True, return_dict=True,
                                                 reasoning_effort="low")         # the front's default for a request that names none (ae1416a283)
        own_ids = [int(t) for t in (own["input_ids"][0] if isinstance(own["input_ids"][0], (list, tuple)) else own["input_ids"])]
        return standin, got, own_ids, [torch.as_tensor(p) for p in own["pixel_values"]]

    def test_the_expanded_prompt_is_mistral_commons_own(self):
        a, b = picture(60, 30, 1), picture(30, 90, 2)
        clear = picture(40, 40, 4).convert("RGBA")
        clear.putalpha(clear.getchannel("R").point(lambda v: 0 if v < 128 else 255))    # half of it transparent
        cases = {"text, image": ["Was ist das?", a], "image, text": [a, "Was ist das?"], "image alone": [b],
                 "transparent": [clear, "was liegt darunter?"],
                 "text, image, text, image": ["erst", a, "dann", b], "two images, text": [a, b, "vergleiche"],
                 "over the ceiling": [picture(400, 200, 3), "gross"]}
        for name, parts in cases.items():
            with self.subTest(case=name):
                standin, got, own_ids, own_px = self.run_case(parts)
                n_img = sum(1 for p in parts if not isinstance(p, str))
                self.assertEqual(standin.count(10), n_img)                         # one [IMG][IMG_END] a stand-in
                self.assertEqual(got.input_ids, own_ids)
                self.assertEqual(got.im_token_id, 10)
                self.assertEqual(len(got.mm_items), n_img)
                at = 0
                for item, px in zip(got.mm_items, own_px):
                    self.assertTrue(torch.equal(item.feature, px[None].to(item.feature.dtype)))
                    grid = item.model_specific_data["image_grid_thw"].tolist()[0]
                    self.assertEqual(grid, [1, px.shape[-2] // 14, px.shape[-1] // 14])
                    rows, cols = grid[1] // 2, grid[2] // 2
                    self.assertEqual(len(item.offsets), rows)
                    for s, e in item.offsets:
                        self.assertGreaterEqual(s, at)
                        self.assertEqual(e - s + 1, cols)
                        self.assertTrue(all(t == 10 for t in got.input_ids[s:e + 1]))
                        self.assertIn(got.input_ids[e + 1], (12, 13))
                        at = e + 1
                self.assertEqual(sum(1 for t in got.input_ids if t == 10),
                                 sum(e - s + 1 for it in got.mm_items for s, e in it.offsets))

    def test_refusals_are_named(self):
        import asyncio

        a = picture(40, 40, 5)
        with self.assertRaisesRegex(ValueError, "must arrive as the tokenizer's ids"):
            asyncio.run(self.proc.process_mm_data_async(image_data=[data_url(a)], audio_data=None, input_text="[IMG]",
                                                        request_obj=None))
        with self.assertRaisesRegex(ValueError, "1 image block.*2 image"):
            asyncio.run(self.proc.process_mm_data_async(image_data=[data_url(a), data_url(a)], audio_data=None,
                                                        input_text=[1, 3, 10, 13, 4], request_obj=None))
        # a tokenizer without an image encoder: the processor is BUILT (a start never dies on it), every image is refused
        from flliper.srt.multimodal.processors.mistral_large_5 import MistralLarge5Processor

        bare = types.SimpleNamespace(tokenizer=types.SimpleNamespace(instruct_tokenizer=types.SimpleNamespace(image_encoder=None)),
                                     encode=lambda s: [])
        p2 = MistralLarge5Processor(self.proc.hf_config, self.proc.server_args, bare, "default", skip_mm_pool=True)
        try:
            self.assertFalse(getattr(bare, "_ml_image_standins", False))
            with self.assertRaisesRegex(ValueError, "no mistral_common image encoder"):
                asyncio.run(p2.process_mm_data_async(image_data=[data_url(a)], audio_data=None, input_text=[1, 10, 13],
                                                     request_obj=None))
        finally:
            p2.io_executor.shutdown(wait=False)
            p2.cpu_executor.shutdown(wait=False)

    def test_every_request_goes_on_as_ids(self):
        """With images served, the chat endpoint is in its multimodal branch for EVERY request of the model. The text path
        of that branch (decode the ids, re-tokenize) would turn every control token into text -- a mistral_common tokenizer
        hands its ids on, with and without images; another model's multimodal branch is as it was."""
        from flliper.srt.entrypoints.openai.serving_chat import MessageProcessingResult, OpenAIServingChat

        def serving(tok, auto_adds):
            return types.SimpleNamespace(
                tokenizer_manager=types.SimpleNamespace(tokenizer=tok, model_config=types.SimpleNamespace(
                    hf_config=types.SimpleNamespace(architectures=["MistralLarge5ForCausalLM"]))),
                _reuse_text_only_prompt_ids=True, chat_encoding_spec=None, _tokenizer_auto_adds_specials=auto_adds,
                template_manager=types.SimpleNamespace(chat_template_name=None))

        def kwargs(s, ids, image_data=None, multimodal=True, prompt="decoded text"):
            s._can_reuse_text_only_prompt_ids = lambda *a: OpenAIServingChat._can_reuse_text_only_prompt_ids(s, *a)
            s._ids_go_on = lambda *a: OpenAIServingChat._ids_go_on(s, *a)                          # nemochonk-1222: the question has a method of its own
            res = MessageProcessingResult(prompt=prompt, prompt_ids=ids, image_data=image_data, video_data=None,
                                          audio_data=None, modalities=[], stop=None)
            req = types.SimpleNamespace(input_ids=None, continue_final_message=False)
            return OpenAIServingChat._prompt_kwargs(s, req, res, multimodal)

        self.assertTrue(len(self.tok.encode("")) > 0)                     # this tokenizer adds a BOS to a bare encode ...
        mine = serving(self.tok, auto_adds=True)                          # ... so the reuse rule for text-only ids is off
        ids = self.ids([{"role": "user", "content": "Hallo"}])
        self.assertEqual(kwargs(mine, ids), {"input_ids": ids})                                   # text only
        self.assertEqual(kwargs(mine, ids, image_data=["data:..."]), {"input_ids": ids})          # with an image
        self.assertEqual(kwargs(mine, ids, multimodal=False), {"input_ids": ids})                 # a text-only boot
        other = serving(types.SimpleNamespace(), auto_adds=True)          # a model whose processor re-tokenizes the text
        self.assertEqual(kwargs(other, ids, image_data=["data:..."]), {"text": "decoded text"})
        self.assertEqual(kwargs(other, ids), {"text": "decoded text"})

    def test_text_requests_are_untouched(self):
        msgs = [{"role": "user", "content": "Hallo [IMG] da"}]
        ids = self.ids(msgs)
        self.assertNotIn(10, ids)                         # a marker in user text is text
        self.assertEqual(ids, self.ids([{"role": "user", "content": [{"type": "text", "text": "Hallo [IMG] da"}]}]))
        # the ids of a text session are the SAME with and without images served (the prefix cache is keyed by them): a
        # two-turn conversation with a tool, encoded by the tokenizer as the image processor leaves it and as a text boot does
        convo = [{"role": "system", "content": "Du bist knapp."}, {"role": "user", "content": "Zaehle bis drei."},
                 {"role": "assistant", "content": "1 2 3"}, {"role": "user", "content": [{"type": "text", "text": "Und weiter?"}]}]
        tools = [{"type": "function", "function": {"name": "uhr", "description": "Zeit", "parameters": {"type": "object", "properties": {}}}}]
        self.assertTrue(self.tok._ml_image_standins)
        with_images = (self.ids(convo), self.ids(convo, tools=tools), self.ids(convo[:2]))
        self.tok._ml_image_standins = False
        try:
            text_boot = (self.ids(convo), self.ids(convo, tools=tools), self.ids(convo[:2]))
        finally:
            self.tok._ml_image_standins = True
        self.assertEqual(with_images, text_boot)
        self.assertEqual(with_images[0][: len(with_images[2]) - 1], with_images[2][:-1])     # turn 2 extends turn 1's prompt


# --------------------------------------------------------------------------------------------- the model and the plan
class TestModelSeams(CustomTestCase):
    def test_image_rows_land_at_the_img_positions(self):
        """``_image_embeds`` over the runtime's own routine: token rows from the table, an image's precomputed rows at its
        pad positions; a pass without images hands the body nothing (it looks its tokens up itself: the body a prefill graph
        captured); the body starts its three residual streams from the rows it is given."""
        from flliper.srt.managers import mm_utils
        from flliper.srt.managers.schedule_batch import MM_PAD_SHIFT_VALUE, Modality, MultimodalDataItem, MultimodalInputs
        from flliper.srt.model_executor.forward_batch_info import ForwardMode

        torch.manual_seed(0)
        table = torch.randn(40, 8)
        rows = torch.randn(5, 8)
        pad = MM_PAD_SHIFT_VALUE + 77
        item = MultimodalDataItem(modality=Modality.IMAGE, hash=77, pad_value=pad, offsets=[(2, 4), (6, 7)])
        item.precomputed_embeddings = rows
        ids = torch.tensor([1, 3, pad, pad, pad, 12, pad, pad, 13, 4, 30])
        fb = types.SimpleNamespace(forward_mode=ForwardMode.EXTEND, mm_inputs=[MultimodalInputs(mm_items=[item])],
                                   extend_prefix_lens_cpu=[0], extend_seq_lens_cpu=[int(ids.numel())], input_embeds=None,
                                   mm_input_embeds=None, contains_mm_inputs=lambda: True)
        me = types.SimpleNamespace(model=types.SimpleNamespace(embed_tokens=table), _embed_only=None)
        me.get_image_feature = lambda items: M.MistralLarge5ForCausalLM.get_image_feature(me, items)
        saved = mm_utils.get_server_args
        mm_utils.get_server_args = lambda: types.SimpleNamespace(enable_adaptive_dispatch_to_encoder=False, language_only=False)
        try:
            passed = ids.clone()
            got = M.MistralLarge5ForCausalLM._image_embeds(me, passed, fb)
        finally:
            mm_utils.get_server_args = saved
        self.assertEqual(tuple(got.shape), (11, 8))
        self.assertLess(int(passed.max()), 40)           # the ids the logits processor reads next: inside the vocabulary
        want = table[ids.clamp(max=39)].clone()
        want[[2, 3, 4, 6, 7]] = rows
        self.assertTrue(torch.equal(got, want))
        plain = types.SimpleNamespace(contains_mm_inputs=lambda: False)
        self.assertIsNone(M.MistralLarge5ForCausalLM._image_embeds(me, torch.tensor([1, 5, 9]), plain))
        text_model = types.SimpleNamespace(config=types.SimpleNamespace(num_residual_streams=3))
        streams = M.MistralLarge5TextModel.embed_rows(text_model, got)
        self.assertEqual(tuple(streams.shape), (11, 3, 8))
        for s in range(3):
            self.assertTrue(torch.equal(streams[:, s], want))
        # the serving entry: a text pass is the plain call of the body (None), a pass with images hands it a callable that
        # composes the rows when the body asks -- inside the body's own scope, with the pass's other memory
        calls = []

        def body(input_ids, positions, forward_batch, input_embeds=None):
            calls.append(input_embeds)
            return torch.zeros(int(input_ids.shape[0]), 8)

        entry = types.SimpleNamespace(pool_state=True, _pool_backend_ok=True, model=types.SimpleNamespace(forward=body),
                                      logits_processor=lambda ids, hidden, head, fb: hidden, lm_head=None,
                                      _image_embeds=lambda ids, fb: "rows")
        import flliper.srt.model_executor.forward_context as FC

        keep_backend = FC.get_attn_backend
        FC.get_attn_backend = lambda: None
        try:
            M.MistralLarge5ForCausalLM.forward.__wrapped__(entry, torch.tensor([1, 5]), None, plain)
            M.MistralLarge5ForCausalLM.forward.__wrapped__(entry, ids.clone(), None, fb)
        finally:
            FC.get_attn_backend = keep_backend
        self.assertIsNone(calls[0])
        self.assertTrue(callable(calls[1]))
        self.assertEqual(calls[1](), "rows")
        with self.assertRaisesRegex(RuntimeError, "without its rows"):
            M.MistralLarge5ForCausalLM.get_image_feature(me, [item])

    def test_pad_ids_mark_each_image(self):
        from flliper.srt.managers.schedule_batch import Modality, MultimodalDataItem, MultimodalInputs

        a = MultimodalDataItem(modality=Modality.IMAGE, hash=1, pad_value=1_000_001, offsets=[(2, 3), (5, 6)])
        b = MultimodalDataItem(modality=Modality.IMAGE, hash=2, pad_value=1_000_002, offsets=[(9, 9)])
        ids = [1, 3, 10, 10, 12, 10, 10, 13, 40, 10, 13, 4]
        out = M.MistralLarge5ForCausalLM.pad_input_ids(None, ids, MultimodalInputs(mm_items=[a, b], im_token_id=10))
        self.assertEqual(out, [1, 3, 1_000_001, 1_000_001, 12, 1_000_001, 1_000_001, 13, 40, 1_000_002, 13, 4])

    def test_the_draft_head_reads_the_img_embedding_at_pad_ids(self):
        ids = torch.tensor([1, 3, 1_000_077, 12, 1_000_077, 13, 261_000])
        self.assertEqual(M.draft_embed_ids(ids, 262_144, 10).tolist(), [1, 3, 10, 12, 10, 13, 261_000])
        self.assertTrue(M.draft_embed_ids(ids, 262_144, None) is ids)                 # a checkpoint without a tower

    def test_the_config_carries_the_tower(self):
        params = None
        for d in (os.environ.get("NEMOCHONK_TEKKEN_DIR", ""), "/srv/flliper/work/nemochonk-1219/karte/front/tok"):
            if d and os.path.isfile(os.path.join(d, "params.json")):
                with open(os.path.join(d, "params.json")) as f:
                    params = json.load(f)
        if params is None:
            self.skipTest("no params.json of the real checkpoint here")
        cfg = C.mistral_large_5_config_from_params(params)
        vc = cfg.vision_config
        self.assertEqual((vc.hidden_size, vc.num_hidden_layers, vc.num_attention_heads, vc.intermediate_size), (2048, 30, 16, 6144))
        self.assertEqual((vc.patch_size, vc.spatial_merge_size, vc.image_size, vc.out_hidden_size), (14, 2, 1540, 3072))
        self.assertEqual((cfg.image_token_id, vc.image_break_token_id, vc.image_end_token_id), (10, 12, 13))
        self.assertTrue(vc.projector_gelu_tanh_approximate)
        self.assertEqual(vc.tower_family, "mistral-pixtral")
        again = C.MistralLarge5Config(**json.loads(cfg.to_json_string()))             # the ranks rebuild it from its JSON
        self.assertEqual(again.vision_config.tower_family, "mistral-pixtral")
        self.assertEqual(again.vision_config.out_hidden_size, 3072)
        params.pop("vision_encoder")
        self.assertIsNone(C.mistral_large_5_config_from_params(params).vision_config)

    def test_images_are_served_where_the_lease_runs(self):
        self.assertTrue(C.vision_served({"FLLIPER_FORMHP": "1", "FLLIPER_FORMHP_VISION": "lease"}))
        self.assertFalse(C.vision_served({"FLLIPER_FORMHP": "1"}))
        self.assertFalse(C.vision_served({"FLLIPER_FORMHP_VISION": "lease"}))
        self.assertFalse(C.vision_served({"FLLIPER_FORMHP": "1", "FLLIPER_FORMHP_VISION": "resident"}))
        # the whole decision ModelConfig takes, with its reason: tower in the checkpoint, the lease, an image transform
        lease = {"FLLIPER_FORMHP": "1", "FLLIPER_FORMHP_VISION": "lease"}
        hf_v = types.SimpleNamespace(vision_config=small_vision())
        self.assertEqual(C.images_served(types.SimpleNamespace(vision_config=None), lease)[0], False)
        ok, why = C.images_served(hf_v, {"FLLIPER_FORMHP": "1"})
        self.assertFalse(ok)
        self.assertIn("vision lease", why)
        import mistral_common.imports as MI

        keep_cv = MI.is_opencv_installed
        try:
            MI.is_opencv_installed = lambda: False        # the server image of 19.12.: mistral_common without opencv
            ok, why = C.images_served(hf_v, lease)
            self.assertFalse(ok)
            self.assertIn("opencv", why)
            MI.is_opencv_installed = lambda: True
            self.assertEqual(C.images_served(hf_v, lease), (True, ""))
        finally:
            MI.is_opencv_installed = keep_cv
        # WHO decides first publishes the launch's default first (f2j): the first ModelConfig of a boot is built before the
        # launch's overrides -- in f2 it said "Multimodal is DISABLED ... Image requests are refused by name" in a boot that
        # served images (device 20.12.)
        keep = {k: os.environ.get(k) for k in ("FLLIPER_FORMHP", "FLLIPER_FORMHP_VISION")}
        keep_cv = MI.is_opencv_installed
        try:
            MI.is_opencv_installed = lambda: True
            for formhp, named, want_env, served in (("1", None, "lease", True), ("1", "resident", "resident", False),
                                                    ("", None, None, False)):
                os.environ["FLLIPER_FORMHP"] = formhp
                os.environ.pop("FLLIPER_FORMHP_VISION", None)
                if named:
                    os.environ["FLLIPER_FORMHP_VISION"] = named
                ok, why = C.decide_images(hf_v)
                self.assertEqual((ok, os.environ.get("FLLIPER_FORMHP_VISION")), (served, want_env), (formhp, named, why))
            os.environ["FLLIPER_FORMHP"] = "1"
            os.environ.pop("FLLIPER_FORMHP_VISION", None)
            self.assertTrue(C.publish_vision_lease_default(hf_v))
            self.assertFalse(C.publish_vision_lease_default(hf_v))                             # once: the word stands
        finally:
            MI.is_opencv_installed = keep_cv
            for k, v in keep.items():
                os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)
        # the launch publishes the lease for a Form B start that names nothing (the Qwen chain's launcher does it there)
        from flliper.srt.arg_groups import overrides as O

        hf = types.SimpleNamespace(vision_config=small_vision())
        keep = {k: os.environ.get(k) for k in ("FLLIPER_FORMHP", "FLLIPER_FORMHP_VISION")}
        try:
            for formhp, named, want in (("1", None, "lease"), ("1", "resident", "resident"), ("", None, None), ("0", None, None)):
                os.environ["FLLIPER_FORMHP"] = formhp
                os.environ.pop("FLLIPER_FORMHP_VISION", None)
                if named:
                    os.environ["FLLIPER_FORMHP_VISION"] = named
                O._mistral_large_5_vision_default(hf)
                self.assertEqual(os.environ.get("FLLIPER_FORMHP_VISION"), want, (formhp, named))
            os.environ["FLLIPER_FORMHP"] = "1"
            os.environ.pop("FLLIPER_FORMHP_VISION", None)
            O._mistral_large_5_vision_default(types.SimpleNamespace(vision_config=None))      # a checkpoint without a tower
            self.assertIsNone(os.environ.get("FLLIPER_FORMHP_VISION"))
        finally:
            for k, v in keep.items():
                os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)

    def test_the_first_model_config_of_a_form_b_boot_serves_images_and_says_nothing_else(self):
        """The real ModelConfig on the checkpoint's headers, as the start process builds it BEFORE any override ran: a
        Form B start that names no vision mode -> multimodal, the lease published, no 'DISABLED' line; a start that is not
        Form B -> text only, said once by name."""
        hdr = next((d for d in (os.environ.get("NEMOCHONK_HDR_MODEL", ""), "/srv/flliper/work/nemochonk-1219/karte/front/hdr-model",
                                "/t/plan/hdr-model") if d and os.path.isfile(os.path.join(d, "params.json"))), None)
        if hdr is None:
            self.skipTest("NOT RUN: needs the header-only checkpoint (karte/front/hdr-model: params.json + safetensors heads)")
        import logging

        import mistral_common.imports as MI

        from flliper.srt.configs.model_config import ModelConfig

        keep = {k: os.environ.get(k) for k in ("FLLIPER_FORMHP", "FLLIPER_FORMHP_VISION")}
        keep_cv = MI.is_opencv_installed
        try:
            MI.is_opencv_installed = lambda: True
            os.environ["FLLIPER_FORMHP"] = "1"
            os.environ.pop("FLLIPER_FORMHP_VISION", None)
            with self.assertLogs("flliper.srt.configs", level="INFO") as seen:
                mc = ModelConfig(hdr)
            said = "\n".join(seen.output)
            self.assertTrue(mc.is_multimodal)
            self.assertEqual(os.environ.get("FLLIPER_FORMHP_VISION"), "lease")
            self.assertNotIn("Multimodal is DISABLED", said)
            self.assertIn("Lease the vision tower per image request", said)
            os.environ.pop("FLLIPER_FORMHP", None)
            os.environ.pop("FLLIPER_FORMHP_VISION", None)
            with self.assertLogs("flliper.srt.configs.model_config", level=logging.WARNING) as seen:
                mc = ModelConfig(hdr)
            self.assertFalse(mc.is_multimodal)
            self.assertIn("Multimodal is DISABLED for Mistral Large 5 in this boot", "\n".join(seen.output))
            self.assertIsNone(os.environ.get("FLLIPER_FORMHP_VISION"))
        finally:
            MI.is_opencv_installed = keep_cv
            for k, v in keep.items():
                os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)

    def test_the_plan_never_books_a_resident_tower(self):
        from flliper.srt import formhp_construct as fc

        with tempfile.TemporaryDirectory() as d:
            self.assertFalse(fc.resident_tower_never(d))
            with open(os.path.join(d, "params.json"), "w") as f:
                json.dump({"dim": 8}, f)
            self.assertFalse(fc.resident_tower_never(d))
            with open(os.path.join(d, "params.json"), "w") as f:
                json.dump({"gdp": {"x": 1}, "hybrid_layer_pattern": "M-"}, f)
            self.assertTrue(fc.resident_tower_never(d))
        self.assertFalse(fc.resident_tower_never(None))


if __name__ == "__main__":
    unittest.main()
