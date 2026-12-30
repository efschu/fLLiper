# SPDX-License-Identifier: Apache-2.0
"""Images on DeepSeek-V4.1 before the text model sees them: the picture's patches, its tokens in the prompt, its encoder, and Form B's vision lease that brings the encoder to the card for one request.

What is held against the checkpoint's own reference (inference/, MIT): the size plan (numbers taken from it), the order of the patches and the grey border, the tokens of an image, the encoder's arithmetic (restated here in its
plainest form: every score written out, every fold by hand). The reference itself ran beside this code on the real weights and on thousands of sizes, outside of the tests. How the text model reads the tokens:
``formhp/test_deepseek_v41_images_1228``."""
import asyncio
import json
import logging
import math
import os
import sys
import tempfile
import threading
import time
import types
import unittest
from array import array
from unittest import mock

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
import test_mistral_large_5_vision_1219 as MV  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

from flliper.srt.configs import deepseek_v41 as C  # noqa: E402
from flliper.srt.models import deepseek_v41_vision as V  # noqa: E402
from flliper.srt.multimodal import deepseek_v41_image as I  # noqa: E402
from flliper.srt.pdflip import vision_rank_runner as vrr  # noqa: E402
from flliper.srt.pdflip import vision_rank_stage as vrs  # noqa: E402
from flliper.srt.pdflip import vision_victim_formhp as vf  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402
from flliper.test.test_utils import CustomTestCase  # noqa: E402

register_cpu_ci(est_time=40, suite="base-a-test-cpu")

TEXT = 48
CPU = torch.device("cpu")


def small(**kw) -> C.DeepseekV41VisionConfig:
    return C.DeepseekV41VisionConfig(**{**dict(num_hidden_layers=2, hidden_size=64, num_attention_heads=4, intermediate_size=96, out_hidden_size=TEXT, image_token_id=7), **kw})


def encoder(vc=None, dtype=torch.float32, seed=1) -> V.Encoder:
    vc = vc or small()
    m, g = V.Encoder(vc, int(vc.out_hidden_size)), torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for n, p in m.named_parameters():
            r = torch.randn(p.shape, generator=g)
            p.copy_(1 + 0.1 * r if "norm" in n else r if n.startswith("image_") else r / p.shape[-1] ** 0.5)
    return m.to(dtype).eval()


def write_checkpoint(folder: str, m: V.Encoder):
    """The encoder in bf16 in the middle of a shard, text in front of it and behind it, and the index."""
    from safetensors.torch import save_file

    t = {k: v.detach().to(torch.bfloat16).clone() for k, v in m.state_dict().items()}
    t.update({"embed.weight": torch.randn(10, 4), "layers.0.ffn.gate.weight": torch.randn(4, 4), "mtp.0.norm.weight": torch.randn(4)})
    save_file(t, os.path.join(folder, "model-00001-of-00001.safetensors"))
    json.dump({"metadata": {}, "weight_map": {k: "model-00001-of-00001.safetensors" for k in t}}, open(os.path.join(folder, "model.safetensors.index.json"), "w"))
    return t


def item_of(rows, columns, seed=0):
    grid = torch.tensor([[1, rows, columns]])
    return types.SimpleNamespace(feature=torch.randint(0, 256, (rows * columns, 588), dtype=torch.uint8, generator=torch.Generator().manual_seed(seed)), precomputed_embeddings=None, image_grid_thw=grid,
                                 model_specific_data={"image_grid_thw": grid}, offsets=[(0, V.tokens_of(rows, columns, 3)[2] - 1)], hash=seed, modality="image", is_image=lambda: True)


class ThePicture(CustomTestCase):
    def test_the_sizes_are_the_references(self):
        """(rows, columns) of tokens and the canvas in pixels, as ``plan_image_grid`` of the checkpoint gives them."""
        vc = C.DeepseekV41VisionConfig()
        for size, want in {(640, 480): (12, 16, 490, 644), (300, 200): (11, 16, 448, 672), (1, 1): (13, 13, 546, 546), (700, 1000): (24, 17, 1008, 700), (1700, 1300): (27, 35, 1134, 1470), (8000, 8000): (31, 31, 1302, 1302),
                           (4000, 30): (2, 150, 56, 6286), (3, 2000): (335, 1, 14056, 28), (9000, 1): (1, 1021, 42, 42882), (1344, 1344): (31, 31, 1302, 1302), (1920, 1080): (23, 41, 966, 1708)}.items():
            p = I.plan(*size, vc)
            self.assertEqual((p.rows, p.columns, p.height, p.width), want, size)
            self.assertLessEqual(p.rows * (p.columns + 1) + 2, 1024)
            self.assertEqual(V.tokens_of(p.height // 14, p.width // 14, 3), (p.rows, p.columns, p.rows * (p.columns + 1) + 2))
        with self.assertRaises(ValueError):
            I.plan(0, 5, vc)

    def test_the_patches_lie_in_reading_order_with_a_grey_border(self):
        vc = small(min_pixels=1, max_image_tokens=1024)
        # 84 x 42 pixels fit 6 x 3 patches as they are: nothing is scaled
        pic = np.arange(42 * 84 * 3, dtype=np.uint32).reshape(42, 84, 3) * 7 % 251
        q, grid = I.patches(Image.fromarray(pic.astype(np.uint8)), vc)
        self.assertEqual((grid, tuple(q.shape), q.dtype), ((1, 3, 6), (18, 588), torch.uint8))
        for r in range(3):
            for c in range(6):
                self.assertTrue(np.array_equal(q[r * 6 + c].view(3, 14, 14).numpy(), pic[14 * r: 14 * r + 14, 14 * c: 14 * c + 14].transpose(2, 0, 1)))
        # 80 x 42: the canvas is 84 wide, the picture keeps its proportions and stands in the middle of it, grey above, below or beside
        q, grid = I.patches(Image.new("RGB", (70, 40), (255, 255, 255)), vc)
        at = I.plan(70, 40, vc)
        self.assertEqual((at.height, at.width, grid), (42, 70, (1, 3, 5)))
        canvas = q.view(3, 5, 3, 14, 14).permute(2, 0, 3, 1, 4).reshape(3, 42, 70)
        self.assertEqual(sorted(set(canvas.flatten().tolist())), [127, 255])
        self.assertEqual((canvas[:, at.top: at.top + at.picture_h, at.left: at.left + at.picture_w].min().item(), int((canvas == 127).sum())), (255, 3 * (42 * 70 - at.picture_h * at.picture_w)))

    def test_transparency_and_grey_are_seen_as_the_reference_sees_them(self):
        """``convert("RGB")``: the alpha channel is dropped, not blended."""
        vc = small(min_pixels=1)
        im = Image.new("RGBA", (42, 42), (10, 20, 30, 0))
        self.assertEqual(I.patches(im, vc)[0].view(9, 3, 196).float().mean((0, 2)).tolist(), [10.0, 20.0, 30.0])
        self.assertEqual(I.patches(Image.new("L", (42, 42), 77), vc)[0].unique().tolist(), [77])


class TheEncoder(CustomTestCase):
    def plain(self, m, vc, q, rows, columns):
        """inference/vision.py and merge_image_embeddings, written out."""
        w = dict(m.named_parameters())
        rms = lambda x, n: w[n] * (x / torch.sqrt((x * x).mean(-1, keepdim=True) + 1e-6))     # noqa: E731
        lin = lambda x, n: x @ w[n + ".weight"].T + (w[n + ".bias"] if n + ".bias" in w else 0)  # noqa: E731
        x = lin((q.float() / 255 - 0.5) / 0.5, "vision.patch_embed.proj")
        heads, d = vc.num_attention_heads, vc.hidden_size // vc.num_attention_heads
        freq = [1.0 / 10000.0 ** (i / (d // 2)) for i in range(0, d // 2, 2)]
        angle = torch.tensor([[r * f for f in freq] + [c * f for f in freq] for r in range(rows) for c in range(columns)])
        spin = torch.polar(torch.ones_like(angle), angle)
        turned = lambda t: torch.view_as_real(torch.complex(t[..., : d // 2], t[..., d // 2:]) * spin[:, None]).transpose(-1, -2).flatten(-2)   # noqa: E731
        for i in range(vc.num_hidden_layers):
            b = f"vision.blocks.{i}."
            k = lin(rms(x, b + "norm1.weight"), b + "attn.wqkv").chunk(3, -1)
            k, h, v = (t.view(-1, heads, d) for t in k)
            k, h = turned(k), turned(h)
            score = torch.einsum("ahd,bhd->hab", k, h) / math.sqrt(d)
            x = x + lin(torch.einsum("hab,bhd->ahd", score.softmax(-1), v).flatten(1), b + "attn.wo")
            g, u = lin(rms(x, b + "norm2.weight"), b + "mlp.w1").chunk(2, -1)
            x = x + lin(torch.nn.functional.silu(g) * u, b + "mlp.w2")
        x = rms(x, "vision.norm.weight").view(rows, columns, -1)
        out = [w["image_start"]]
        for r in range(0, rows, 3):
            for c in range(0, columns, 3):
                cell = torch.zeros(3, 3, vc.hidden_size)
                part = x[r: r + 3, c: c + 3]
                cell[: part.shape[0], : part.shape[1]] = part
                out.append(lin(torch.nn.functional.gelu(lin(cell.permute(2, 0, 1).flatten(), "aligner.w1")), "aligner.w2"))
            out.append(w["image_newline"])
        return torch.stack(out + [w["image_end"]])

    def test_it_is_the_references_arithmetic(self):
        vc, m = small(), encoder()
        with torch.no_grad():
            for rows, columns in ((3, 3), (6, 9), (7, 5), (1, 1), (4, 11)):
                it = item_of(rows, columns, rows)
                got, want = m(it.feature, grid_thw=it.image_grid_thw), self.plain(m, vc, it.feature, rows, columns)
                self.assertEqual(tuple(got.shape), (V.tokens_of(rows, columns, 3)[2], TEXT))
                # (the shades are rounded to bf16 as the reference rounds the picture: up to a 256th of a value)
                self.assertLess(float((got - want).norm() / want.norm()), 6e-3)
                exact = V.shades("cpu", torch.float32)
                with mock.patch.object(V, "shades", lambda device, dtype: (torch.arange(256) / 255 - 0.5) / 0.5):
                    self.assertLess(float((m(it.feature, grid_thw=it.image_grid_thw) - want).abs().max()), 2e-4)
                self.assertLess(float((exact - (torch.arange(256) / 255 - 0.5) / 0.5).abs().max()), 1 / 256)
        with self.assertRaises(ValueError):
            m(item_of(3, 3).feature, grid_thw=torch.tensor([[1, 3, 4]]))
        with self.assertRaises(ValueError):
            m(item_of(3, 6).feature, grid_thw=torch.tensor([[2, 3, 3]]))

    def test_its_parameters_are_the_checkpoints(self):
        """266 tensors, 925.6 MiB in bf16, all of them on meta: no byte is allocated for a module that will stand in somebody else's rows."""
        hf = C.DeepseekV41Config(architectures=["DeepseekV41ForCausalLM"], text_config=None, vision_config={"num_hidden_layers": 32}, hidden_size=5120)
        module, backend = vrr.build_tower_meta(hf, CPU)
        p = dict(module.named_parameters())
        self.assertIsNone(backend)
        self.assertEqual((len(p), sum(t.numel() * 2 for t in p.values())), (266, 970536960))
        self.assertTrue(all(t.device.type == "meta" and t.dtype == torch.bfloat16 for t in p.values()) and not list(module.buffers()))
        self.assertEqual({n: tuple(p[n].shape) for n in ("vision.blocks.31.attn.wqkv.weight", "vision.blocks.0.mlp.w1.weight", "vision.patch_embed.proj.bias", "aligner.w1.weight", "image_newline")},
                         {"vision.blocks.31.attn.wqkv.weight": (3072, 1024), "vision.blocks.0.mlp.w1.weight": (5632, 1024), "vision.patch_embed.proj.bias": (1024,), "aligner.w1.weight": (5120, 9216), "image_newline": (5120,)})
        self.assertTrue(all(V.is_weight(n) for n in p) and not V.is_weight("layers.0.ffn.gate.bias_vl") and not V.is_weight("embed.weight"))

    def test_the_work_grows_with_the_picture_and_the_largest_is_what_is_booked(self):
        vc = C.DeepseekV41VisionConfig()
        most = max(((h // 14) * (w // 14) for h, w in ((p.height, p.width) for p in (I.plan(a, b, vc) for a in range(200, 4000, 150) for b in range(200, 4000, 150)))))
        self.assertLessEqual(most, 9 * 1022)
        work = [V.work_bytes(n, vc, 5120) / vrs.MIB for n in (961, 4000, most, 9198)]
        self.assertEqual(sorted(work), work)
        self.assertTrue(200 < work[-1] < 320, work)                                             # (written-out scores alone would be 2.5 GiB)
        items = [item_of(31, 31), item_of(60, 60)]
        self.assertEqual(vrr.DS41_TOWER.work(vc, items, None), V.work_bytes(3600, vc, 5120))
        self.assertEqual(vrr.DS41_TOWER.work(vc, [], None), 0)


class Tokenizer:
    """Of the checkpoint's what the processor asks for."""

    def __init__(self, placeholder=7):
        self.placeholder = placeholder

    def convert_tokens_to_ids(self, text):
        return self.placeholder

    def encode(self, text):
        return [7 if c == "#" else ord(c) for c in text]


class ThePrompt(CustomTestCase):
    def processor(self, tok=None):
        from flliper.srt.multimodal.processors.deepseek_v41 import DeepseekV41Processor

        hf = types.SimpleNamespace(vision_config=small(min_pixels=295936), architectures=["DeepseekV41ForCausalLM"])
        sa = types.SimpleNamespace(allowed_media_domains=None, media_url_max_file_size_mb=64, tokenizer_worker_num=1, base_gpu_id=0, keep_mm_feature_on_device=False, disable_fast_image_processor=False, skip_tokenizer_init=False, mm_process_config={},
                                   limit_mm_data_per_request=None, model_path="")
        return DeepseekV41Processor(hf, sa, tok or Tokenizer(), "default", skip_mm_pool=True)

    def expand(self, p, pictures, ids, known=None):
        return asyncio.run(p.expand([MV.data_url(i) if isinstance(i, Image.Image) else i for i in pictures], ids, known))

    def test_every_placeholder_becomes_its_images_tokens(self):
        p = self.processor()
        a, b = MV.picture(640, 480, 1), MV.picture(300, 200, 2)
        ids = [1, 7, 2, 3, 7, 7, 4]
        for given in (ids, array("q", ids), "\x01#\x02\x03##\x04"):
            out = self.expand(p, [a, b, a], given)
            self.assertEqual(type(out.input_ids), array if isinstance(given, array) else list)
            self.assertEqual(list(out.input_ids), [1] + [7] * 206 + [2, 3] + [7] * 189 + [7] * 206 + [4])
            self.assertEqual([i.offsets for i in out.mm_items], [[(1, 206)], [(209, 397)], [(398, 603)]])
            self.assertEqual([i.model_specific_data["image_grid_thw"].tolist() for i in out.mm_items], [[[1, 35, 46]], [[1, 32, 48]], [[1, 35, 46]]])
            self.assertTrue(all(i.feature.dtype == torch.uint8 and i.feature.device.type == "cpu" for i in out.mm_items))
            self.assertEqual(out.mm_items[0].hash, out.mm_items[2].hash)
            self.assertNotEqual(out.mm_items[0].hash, out.mm_items[1].hash)
        for bad in ([1, 2], [7, 7]):
            with self.assertRaises(ValueError):
                self.expand(p, [a], bad)

    def test_two_images_are_two_keys_whatever_they_share(self):
        """The prefix tree compares tokens: an image's are a number made of its content. Two pictures of as many tokens, two blank ones of other proportions (the same patches!), one other pixel."""
        from flliper.srt.managers.schedule_batch import MultimodalInputs
        from flliper.srt.models.deepseek_v41_server import DeepseekV41ForCausalLM as M

        p, dot = self.processor(), Image.new("RGB", (640, 480), "white")
        dot.putpixel((320, 240), (0, 0, 0))
        wide, tall = Image.new("RGB", (640, 480), "white"), Image.new("RGB", (480, 640), "white")
        keys = []
        for pic in (wide, tall, dot, wide):
            out = self.expand(p, [pic], [1, 7, 2])
            inputs = MultimodalInputs.from_processor_output(out)                                # (as the scheduler makes them)
            padded = list(M.pad_input_ids(None, array("q", out.input_ids), inputs))
            self.assertEqual(padded, M.pad_input_ids(None, list(out.input_ids), inputs))
            run = set(padded[1:-1])
            self.assertEqual((len(run), padded[0], padded[-1]), (1, 1, 2))
            self.assertGreaterEqual(min(run), 1_000_000)                                       # (behind every vocabulary: the model knows an image's token by it)
            keys.append((len(padded), run.pop()))
        self.assertEqual(keys[0], keys[3])
        self.assertEqual(len(set(k for _n, k in keys)), 3)
        self.assertEqual(keys[0][0], keys[2][0])

    def test_a_known_image_goes_on_without_its_pixels(self):
        """``mistral_image_memo``: what an earlier turn found out about a picture is enough; the bytes are not even decoded."""
        p, pic = self.processor(), MV.picture(640, 480, 3)
        first = self.expand(p, [pic], [1, 7, 2])
        was = types.SimpleNamespace(grid=(1, 35, 46), hash=first.mm_items[0].hash)
        again = self.expand(p, ["data:image/png;base64,nothing", MV.picture(300, 200, 2)], [1, 7, 7, 2], [was, None])
        self.assertEqual(list(again.input_ids)[:207], list(first.input_ids)[:207])
        self.assertEqual((again.mm_items[0].hash, again.mm_items[0].feature, again.mm_items[0].offsets), (first.mm_items[0].hash, None, first.mm_items[0].offsets))
        self.assertIsNotNone(again.mm_items[1].feature)
        self.assertEqual(list(p.image_block(first.input_ids, first.mm_items[0])), [7] * 206)

    def test_a_picture_that_cannot_be_read_is_the_clients_error(self):
        """A ValueError, which the endpoints answer with HTTP 400: bytes that are no picture, one that breaks off, a damaged one, one that would unfold to more pixels than anybody sends. The next request is served."""
        import base64
        import io

        def raw(kind, **kw):
            b = io.BytesIO()
            MV.picture(300, 200, 1).save(b, kind, **kw)
            return b.getvalue()

        p, png, jpeg = self.processor(), raw("PNG"), raw("JPEG", quality=95)
        url = lambda b: "data:image/png;base64," + base64.b64encode(bytes(b)).decode()   # noqa: E731
        for name, bad in (("no picture", url(b"this is no picture")), ("nothing", url(b"")), ("half a PNG", url(png[: len(png) // 2])), ("half a JPEG", url(jpeg[: len(jpeg) // 2])),
                          ("no base64", "data:image/png;base64,???"), ("a GIF's head", url(b"GIF89a"))):
            with self.subTest(name), self.assertRaises(ValueError):
                self.expand(p, [bad], [1, 7, 2])
            with self.subTest(name + " beside a good one"), self.assertRaises(ValueError):
                self.expand(p, [MV.picture(300, 200, 2), bad], [1, 7, 7, 2])
        for at in range(60, len(png), len(png) // 7):                                          # (a byte that has flipped: the decoder notices or it does not; the server's error it never is)
            flipped = bytearray(png)
            flipped[at] ^= 0xFF
            try:
                self.assertEqual(len(self.expand(p, [url(flipped)], [1, 7, 2]).input_ids), 191)
            except ValueError:
                pass
        with mock.patch.object(Image, "MAX_IMAGE_PIXELS", 1000), self.assertRaises(ValueError):
            self.expand(p, [url(png)], [1, 7, 2])
        self.assertEqual(len(self.expand(p, [MV.picture(300, 200, 2)], [1, 7, 2]).input_ids), 191)

    def test_a_tokenizer_without_the_placeholder_refuses_images_by_name(self):
        with self.assertLogs("flliper.srt.multimodal.processors.deepseek_v41", level="ERROR"):
            p = self.processor(Tokenizer(None))
        with self.assertRaisesRegex(ValueError, "the tokenizer has"):
            self.expand(p, [MV.picture(64, 64, 1)], [7])

    def test_the_pictures_of_tool_results_stand_in_the_templates_order(self):
        from flliper.srt.parser.jinja_template_utils import tool_results_in_call_order as order

        calls = {"role": "assistant", "content": "", "tool_calls": [{"id": "a", "function": {"name": "f"}}, {"id": "b", "function": {"name": "f"}}]}
        said = lambda i, media=True: {"role": "tool", "tool_call_id": i, "content": [{"type": "image_url" if media else "text", "of": i}]}   # noqa: E731
        ask = {"role": "user", "content": "q"}
        self.assertEqual(order([ask, calls, said("b"), said("a"), ask]), [ask, calls, said("a"), said("b"), ask])
        self.assertEqual(order([ask, calls, said("b"), ask, said("a")]), [ask, calls, said("a"), ask, said("b")])                  # (the results change places among themselves, the question stays)
        untouched = [ask, calls, said("b", False), said("a", False)]
        self.assertIs(order(untouched), untouched)
        twice = [calls, said("b"), said("a"), {"role": "assistant", "content": "x", "tool_calls": [{"id": "c"}, {"id": "a"}]}, said("a"), said("c")]
        self.assertEqual([m.get("tool_call_id") for m in order(twice)], [None, "a", "b", None, "c", "a"])


class TheLease(CustomTestCase):
    ledger = MV.TestStageWithThePixtralFamily.real_ledger

    def setUp(self):
        from flliper.srt import formhp_vram_ledger as led

        self.tmp = tempfile.TemporaryDirectory()
        self.vc = small()
        self.ref = encoder(self.vc, torch.bfloat16, seed=7)
        self.ck = write_checkpoint(self.tmp.name, self.ref)
        self.hf = types.SimpleNamespace(vision_config=self.vc, hidden_size=TEXT)
        self.led, self._was = led, led._CARD["ledger"]
        led._CARD["ledger"] = None
        self.sched = types.SimpleNamespace(token_to_kv_pool_allocator=types.SimpleNamespace(
            num_pages=8, page_size=1, size=8, need_sort=True, free_pages=torch.arange(1, 9), release_pages=torch.empty(0), get_kvcache=lambda: types.SimpleNamespace(k_buffer=[], v_buffer=[])))

    def tearDown(self):
        self.led._CARD["ledger"] = self._was
        self.tmp.cleanup()

    def source(self):
        shard = vrr.DS41_TOWER.find_shard(self.tmp.name)
        return vrs.tower_in_memory(shard, vrs.checkpoint_tensors(shard, V.is_weight))

    def rows(self, items):
        with torch.no_grad():
            return [self.ref(i.feature, grid_thw=i.image_grid_thw).float() for i in items]

    def run_stage(self, items, **kw):
        req = types.SimpleNamespace(rid="img", multimodal_inputs=types.SimpleNamespace(mm_items=items))
        return vrr.run_rank_stage(self.sched, [req], model_dir=self.tmp.name, hf_config=self.hf, device=CPU, **kw)

    def test_the_family_is_the_configs(self):
        fam = vrr.tower_family(self.hf)
        self.assertIs(fam, vrr.DS41_TOWER)
        self.assertTrue(fam.book_work and fam.free_room and fam.waits_for_seat and fam.source == vrs.SOURCE_RAM)
        for other in (vrr.QWEN_TOWER, vrr.PIXTRAL_TOWER):                                      # (their operation is as it was)
            self.assertTrue(not other.free_room and not other.waits_for_seat and other.source == vrs.SOURCE_DISK)
        ck = vrs.checkpoint_tensors(fam.find_shard(self.tmp.name), fam.is_weight)
        self.assertEqual(sorted(c.name for c in ck), sorted(n for n, _p in self.ref.named_parameters()))

    def test_the_copy_in_memory_is_nobodys_and_goes_with_the_process(self):
        """No name in the file system, no mapping (so no card has it registered and no lock over the address space reaches it), and what is read out of it by several threads is the checkpoint's bytes."""
        before = set(os.listdir("/dev/shm")) if os.path.isdir("/dev/shm") else set()
        src = self.source()
        self.assertEqual((src.kind, src.direct, src.lanes), (vrs.SOURCE_RAM, False, vrs.MEMORY_LANES))
        self.assertTrue(src.path.startswith("/proc/self/fd/") and "memfd:" in os.readlink(src.path))
        self.assertNotIn("memfd:flliper-vision-tower", open("/proc/self/maps").read())
        self.assertEqual(set(os.listdir("/dev/shm")) if before else set(), before)
        shard = vrr.DS41_TOWER.find_shard(self.tmp.name)
        with open(shard, "rb") as f:
            f.seek(src.shift)
            want = f.read(src.host_bytes)
        self.assertEqual(open(src.path, "rb").read(), want)
        vrs.remove_ram_image(src)                                                               # (the end of a start that kept its copy in a named file)
        self.assertEqual(os.path.getsize(src.path), src.host_bytes)
        os.close(int(src.path.rsplit("/", 1)[1]))
        self.assertFalse(os.path.exists(src.path))

    def test_lanes_read_what_one_thread_reads(self):
        data = np.random.default_rng(1).integers(0, 256, 3 * vrs.DIRECT_ALIGN * 7 + 123, np.uint8).tobytes()
        fd = os.memfd_create("t")
        os.write(fd, data)
        for at, n in ((0, len(data)), (4096, 5 * 4096), (4096 * 3, len(data)), (len(data) - 10, 4096)):
            for lanes in (1, 2, 5, 16):
                buf = bytearray(n)
                got = vrs._read_lanes(fd, memoryview(buf), at, lanes)
                self.assertEqual((got, bytes(buf[:got])), (min(n, len(data) - at), data[at: at + n]))
        os.close(fd)

    def test_the_encoder_stands_in_the_cards_free_room_and_in_the_books(self):
        """Out of memory, copied, computed, gone: the image's rows are the encoder's, tower and work stood in the distributor's books meanwhile, and the line says how long each step took."""
        led, src = self.led, self.source()
        card, items, during = self.ledger({"experts": 11781, "dense and the rest": 18956, led.PASS_POST_NAME: 1468}), [item_of(6, 9, 1), item_of(3, 3, 2)], {}
        want = self.rows(items)

        def encode(module, its):
            during.update(scopes=dict(card.scopes), lent=set(card.lent), booked=card.booked_mib("serve"))
            return vrr.encode_items(module, its)

        led._CARD["ledger"] = card
        out = self.run_stage(items, place=vrs.PLACE_FREE, source=src, encode=encode, air=lambda d: (8 << 30, 0))
        self.assertTrue(out.ok, out.detail)
        self.assertEqual((out.place, out.planned_work_bytes), (vrs.PLACE_FREE, V.work_bytes(54, self.vc, TEXT)))
        self.assertEqual(set(during["scopes"]), {vrr.TOWER_HOLD_NAME, vrr.WORK_SCOPE_NAME})
        self.assertGreaterEqual(during["scopes"][vrr.TOWER_HOLD_NAME] * vrs.MIB, sum(p.numel() * 2 for p in self.ref.parameters()))
        self.assertEqual((during["lent"], during["booked"]), (set(during["scopes"]), 32205.0))
        self.assertEqual((card.scopes, card.lent, card.reserved_holds), ({}, set(), set()))
        self.assertEqual(set(out.load_ms), {"fetch", "copy", "waited"})
        for it, w in zip(items, want):
            self.assertIsNone(it.feature)
            self.assertTrue(torch.equal(it.precomputed_embeddings.float(), w))
        with self.assertLogs("flliper.srt.pdflip.vision_rank_runner", level="INFO") as said:
            vrr.log_outcome(out, ["img"], 1)
        line = "\n".join(said.output)
        for part in ("load_split_ms=(fetch", "copy", "waited", "encode_peak_mib=", "planned_work_mib="):
            self.assertIn(part, line)

    def test_without_that_room_it_borrows_expert_rows_and_gives_them_back(self):
        blocks = {l: types.SimpleNamespace(**{f: torch.randint(-2 ** 15, 2 ** 15 - 1, (6, 2, 64, 96), generator=torch.Generator().manual_seed(l), dtype=torch.int16) for f in ("w13", "w2")}) for l in range(6)}
        snap = {(l, f): getattr(b, f).clone() for l, b in blocks.items() for f in ("w13", "w2")}
        items = [item_of(7, 5, 3)]
        want = self.rows(items)
        out = self.run_stage(items, place=vrs.PLACE_WEIGHTS, source=self.source(), victims=vf.FormhpHostExpertVictims(blocks=lambda: blocks), air=lambda d: (64 << 20, 0))
        self.assertTrue(out.ok, out.detail)
        self.assertEqual((out.checksum, out.place), ("ok", vrs.PLACE_WEIGHTS))
        self.assertTrue(torch.equal(items[0].precomputed_embeddings.float(), want[0]))
        self.assertTrue(all(torch.equal(getattr(blocks[l], f), t) for (l, f), t in snap.items()))

    def scheduler(self, seats=1, running=0, chunked=False, source=None):                      # (:class:`TheReturn` takes it, too)
        run = [types.SimpleNamespace(rid=f"r{i}") for i in range(running)]
        return types.SimpleNamespace(_formhp_vision_family=vrr.DS41_TOWER, max_running_requests=seats, running_batch=types.SimpleNamespace(reqs=run), chunked_req=types.SimpleNamespace(rid="c") if chunked else None,
                                     _pdflip_vision_source=source, anchor_tails=None, model_config=types.SimpleNamespace(hf_config=self.hf), waiting_queue=[], _pdflip_vision_inflight=None, pdflip_dormant=False,
                                     _pdflip_vision_refused=set(), _formhp_vision_lease=True, _pdflip_vision_arm_refusal=None, _pdflip_vision_gate=False, _pdflip_vision_runs=0,
                                     _formhp_vision_lease_inventory_said=True, server_args=types.SimpleNamespace(model_path="/nowhere"))

    def test_an_image_waits_while_somebody_decodes(self):
        """With one request slot an image whose turn has not come is not encoded: the decode of the request that runs would stand for nothing. Its encoder's bytes are looked through meanwhile, by a thread of their own."""
        src, held = self.source(), []
        look = vrs.warm_host_cache
        req = types.SimpleNamespace(rid="img", multimodal_inputs=types.SimpleNamespace(mm_items=[item_of(3, 3)]))
        for kw, waits in ((dict(running=1), True), (dict(chunked=True), True), (dict(), False), (dict(seats=2, running=1), False), (dict(seats=2, running=1, chunked=True), True)):
            with mock.patch.object(vrs, "warm_host_cache", lambda *a, **k: (held.append(threading.current_thread().name), look(*a, **k))[1]):
                s = self.scheduler(source=src, **kw)
                self.assertEqual(vrr.lease_waits_for_seat(s, [req]), waits, kw)
                self.assertEqual(vrr.lease_waits_for_seat(s, [req]), waits, kw)
                until = time.monotonic() + 10
                while waits and not held and time.monotonic() < until:
                    time.sleep(1e-3)
            self.assertEqual(held, ["vision-fetch-ahead"] if waits else [], kw)                 # (once a wait)
            del held[:]
        self.assertFalse(vrr.lease_waits_for_seat(types.SimpleNamespace(**{**vars(self.scheduler(running=1)), "_formhp_vision_family": vrr.PIXTRAL_TOWER}), [req]))

    def test_the_schedulers_pass_starts_no_stage_for_it(self):
        image = types.SimpleNamespace(rid="img", multimodal_inputs=types.SimpleNamespace(mm_items=[item_of(3, 3)]))
        text, started = types.SimpleNamespace(rid="text", multimodal_inputs=None), []

        def stage(*a, **k):
            started.append(1)
            raise RuntimeError("the stand-in stage of this test")

        with mock.patch.multiple(vrr, skip_cached=lambda s, pending: (list(pending), []), run_rank_stage=stage, _refuse=lambda *a, **k: None, _log_lease=lambda *a, **k: None, _rank_device=lambda: CPU):
            s = self.scheduler(running=1)
            s.waiting_queue = [text, image]
            self.assertEqual((vrr.vision_rank_pass(s), s.waiting_queue, started), ([(1, image)], [text], []))
            s = self.scheduler()
            s.waiting_queue = [text, image]
            vrr.vision_rank_pass(s)
            self.assertEqual((started, s._pdflip_vision_runs), ([1], 1))


class TheReturn(CustomTestCase):
    """Back to a conversation with an image after others have taken its place: the front knows the picture and sends it without its pixels, the rank has neither the state nor the image's rows any more. The front's own code and
    the rank's own pass, the messages between them carried by hand, the small encoder for the real one."""

    def setUp(self):
        from flliper.srt.multimodal.processors import mistral_image_memo as MM

        self.tmp, self.vc = tempfile.TemporaryDirectory(), small(min_pixels=295936)
        self.ref = encoder(self.vc, torch.bfloat16, seed=9)
        write_checkpoint(self.tmp.name, self.ref)
        self.hf = types.SimpleNamespace(vision_config=self.vc, hidden_size=TEXT, architectures=["DeepseekV41ForCausalLM"])
        self.proc = ThePrompt.processor(self)
        self.memo = MM.build(server_args=self.proc.server_args, mm_processor=self.proc, env={"FLLIPER_FORMHP": "1", "FLLIPER_FORMHP_VISION": "lease"})
        self.assertIsNotNone(self.memo)
        self.sent, self.kept, vrr._EMB_CACHE = [], vrr._EMB_CACHE, None
        self.addCleanup(setattr, vrr, "_EMB_CACHE", self.kept)
        self.addCleanup(self.tmp.cleanup)
        self.sched = TheLease.scheduler(self)
        self.sched.server_args = types.SimpleNamespace(model_path=self.tmp.name)
        self.sched.__dict__.update(_pdflip_vision_origin_aborts=[], ipc_channels=types.SimpleNamespace(send_to_tokenizer=types.SimpleNamespace(send_output=lambda m, r=None: self.sent.append(m))),
                                   token_to_kv_pool_allocator=types.SimpleNamespace(num_pages=8, page_size=1, size=8, need_sort=True, free_pages=torch.arange(1, 9), release_pages=torch.empty(0),
                                                                                    get_kvcache=lambda: types.SimpleNamespace(k_buffer=[], v_buffer=[])))
        self.lent = {l: types.SimpleNamespace(**{f: torch.zeros((6, 2, 64, 96), dtype=torch.int16) for f in ("w13", "w2")}) for l in range(6)}
        self.sched._pdflip_vision_victims = vf.FormhpHostExpertVictims(blocks=lambda: self.lent)
        self.sched._pdflip_vision_place = vrs.PLACE_WEIGHTS

    def ask(self, rid, *pictures):
        """A request with these pictures as the scheduler gets it from the front."""
        from flliper.srt.managers.io_struct import GenerateReqInput
        from flliper.srt.managers.schedule_batch import MultimodalInputs

        obj = GenerateReqInput(input_ids=[t for k, _p in enumerate(pictures) for t in (1, k + 2, 7)] + [3, 4], image_data=[MV.data_url(p) for p in pictures], rid=rid)
        out = asyncio.run(self.memo.process(obj=obj, prompt=obj.input_ids))
        self.expanded = list(out.input_ids)
        req = types.SimpleNamespace(rid=rid, multimodal_inputs=MultimodalInputs.from_processor_output(out), prefix_indices=None, host_hit_length=0)
        self.sched.waiting_queue = [req]
        return obj, req

    def a_pass(self):
        """The scheduler's pass up to the admission: -> who may be admitted."""
        with mock.patch.multiple(vrr, _rank_device=lambda: CPU, lease_waits_for_room=lambda *a, **k: False), mock.patch.object(vrr.run_rank_stage, "__kwdefaults__", {**vrr.run_rank_stage.__kwdefaults__, "air": lambda d: (8 << 30, 0)}):
            parked = vrr.vision_rank_pass(self.sched)
        may = [r for r in self.sched.waiting_queue if vrr.rows_missing(self.sched, r) is None]
        vrr.vision_unpark(self.sched, parked)
        return may

    def answer(self, obj):
        """What the front sends back for the question the rank has asked last."""
        from flliper.srt.pdflip import p_known_image as PK

        self.assertEqual([m.rid for m in self.sent], [obj.rid])
        self.sent.clear()
        tm = types.SimpleNamespace(rid_to_state={obj.rid: types.SimpleNamespace(obj=obj)}, mm_processor=self.proc, max_req_input_len=None)
        return PK.apply_features(self.sched, asyncio.run(PK.fetch_features(tm, obj.rid)))

    def rows(self, req):
        return [None if i.precomputed_embeddings is None else i.precomputed_embeddings.float() for i in req.multimodal_inputs.mm_items]

    def test_rows_that_are_gone_are_computed_from_the_pixels_again(self):
        a, b = MV.picture(640, 480, 1), MV.picture(480, 640, 2)
        _obj, first = self.ask("one", a, b)
        self.assertEqual(self.a_pass(), [first])
        want = self.rows(first)
        with torch.no_grad():
            for pic, w in zip((a, b), want):
                q, grid = I.patches(pic, self.vc)
                self.assertTrue(torch.equal(self.ref(q, grid_thw=torch.tensor([list(grid)])).float(), w))
        # the next question: known pictures, rows still here -- no pixels, no encoder
        runs = self.sched._pdflip_vision_runs
        _obj, req = self.ask("two", a, b)
        self.assertTrue(all(i.feature is None for i in req.multimodal_inputs.mm_items))
        self.assertEqual((self.a_pass(), self.sched._pdflip_vision_runs, self.sent), ([req], runs, []))
        self.assertTrue(all(torch.equal(x, y) for x, y in zip(self.rows(req), want)))
        for name, prompt in (("the request as it came", None), ("a request whose tokens are written out already", True)):
            with self.subTest(name):
                vrr._EMB_CACHE = None                                                          # others have taken their place
                obj, req = self.ask(f"back {prompt}", a, b)
                if prompt:
                    obj.input_ids = list(self.expanded)
                self.assertTrue(all(i.feature is None for i in req.multimodal_inputs.mm_items))
                self.assertEqual(self.a_pass(), [])                                            # held, the front is asked
                self.assertEqual(self.a_pass(), [])                                            # ... once
                self.assertEqual(self.answer(obj), "attached")
                self.assertEqual(self.a_pass(), [req])
                self.assertTrue(all(torch.equal(x, y) for x, y in zip(self.rows(req), want)))

    def test_a_picture_nobody_has_any_more_ends_its_request_alone(self):
        """Neither rows nor pixels: this request is refused by name, never admitted, and the one beside it is served."""
        a = MV.picture(640, 480, 1)
        self.ask("one", a)
        self.a_pass()
        vrr._EMB_CACHE = None
        obj, req = self.ask("lost", a)
        self.assertEqual(self.a_pass(), [])
        obj.image_data = None
        self.assertEqual(self.answer(obj), "refused")
        text = types.SimpleNamespace(rid="text", multimodal_inputs=None, prefix_indices=None, host_hit_length=0)
        self.sched.waiting_queue.append(text)
        self.assertEqual(self.a_pass(), [text])
        self.assertEqual([r for r, _why in self.sched._pdflip_vision_origin_aborts], ["lost"])
        aborts = vrr.take_origin_aborts(self.sched)
        self.assertEqual([(m.rid, int(m.finished_reason["status_code"])) for m in aborts], [("lost", 503)])
        self.sched.waiting_queue.remove(req)
        _obj, again = self.ask("again", a)                                                     # (and the picture sent once more is served)
        self.assertEqual(self.a_pass(), [])
        self.assertEqual(self.answer(_obj), "attached")
        self.assertEqual(self.a_pass(), [again])

    def test_the_admission_lets_nobody_through_whose_rows_the_model_does_not_find(self):
        """The forward reads an image's rows off its item and ends the server where there are none. So the admission counts nothing else as rows: not an entry in a cache, not rows of another width or number."""
        from flliper.srt.managers import mm_utils
        from flliper.srt.models.deepseek_v41_server import DeepseekV41ForCausalLM as M
        from flliper.srt.pdflip import vision_row_store as store

        _obj, req = self.ask("one", MV.picture(640, 480, 1))
        self.assertEqual(self.a_pass(), [req])
        item, model = req.multimodal_inputs.mm_items[0], types.SimpleNamespace(cfg=types.SimpleNamespace(vocab=100), trunk=types.SimpleNamespace(embed=torch.zeros((100, TEXT))), get_image_feature=lambda i: M.get_image_feature(None, i))
        ids = torch.tensor([1, 2] + [item.pad_value] * 206 + [3, 4])
        good = item.precomputed_embeddings
        self.assertTrue(torch.equal(M._token_rows(model, ids, ids, 0, req)[2:208], good.float()))
        everywhere = types.SimpleNamespace(get_single=lambda h: types.SimpleNamespace(embedding=good))
        for name, rows in (("none", None), ("one short", good[:-1]), ("too narrow", good[:, :-1])):
            with self.subTest(name), mock.patch.object(mm_utils, "embedding_cache", everywhere):
                item.precomputed_embeddings = rows
                store.attach([item], [good])
                self.assertIn("ROWS-MISSING", vrr.rows_missing(self.sched, req) or "")
                with self.assertRaises(RuntimeError):
                    M._token_rows(model, ids, ids, 0, req)
                req.prefix_indices = list(range(208))                                          # (an image that lies in the prefix needs none, there and here)
                self.assertIsNone(vrr.rows_missing(self.sched, req))
                self.assertEqual(tuple(M._token_rows(model, ids[208:], ids[208:], 208, req).shape), (2, TEXT))
                req.prefix_indices = None
        # the families whose forward does look there keep their rule
        self.sched._formhp_vision_family, item.precomputed_embeddings = vrr.PIXTRAL_TOWER, None
        self.assertIsNone(vrr.rows_missing(self.sched, req))


class TheStart(CustomTestCase):
    """On unless somebody switches it off, and then an image is refused by name."""

    def setUp(self):
        self.keep = {k: os.environ.pop(k, None) for k in ("FLLIPER_FORMHP", "FLLIPER_FORMHP_VISION")}

    def tearDown(self):
        for k, v in self.keep.items():
            os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)

    def test_images_are_served_unless_somebody_says_otherwise(self):
        hf = types.SimpleNamespace(vision_config=small())
        for formhp, named, served, stands in (("1", None, True, "lease"), ("1", "lease", True, "lease"), ("1", "off", False, "off"), (None, None, False, None)):
            for k, v in (("FLLIPER_FORMHP", formhp), ("FLLIPER_FORMHP_VISION", named)):
                os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)
            self.assertEqual((C.decide_images(hf)[0], os.environ.get("FLLIPER_FORMHP_VISION")), (served, stands), (formhp, named))
        self.assertEqual(C.decide_images(types.SimpleNamespace(vision_config=None))[0], False)

    def test_the_checkpoints_config(self):
        c = C.DeepseekV41Config(architectures=["DeepseekV41ForCausalLM"], image_token_id=129264, hidden_size=5120, vision_config={"model_type": "x", "num_hidden_layers": 32, "hidden_size": 1024, "max_image_tokens": 1024})
        vc = c.vision_config
        self.assertEqual((type(vc), vc.tower_family, vc.out_hidden_size, vc.image_token_id, vc.min_pixels, vc.max_wh_ratio), (C.DeepseekV41VisionConfig, "deepseek-v41", 5120, 129264, 295936, None))
        self.assertIsNone(getattr(C.DeepseekV41Config(hidden_size=8), "vision_config", None))
        again = C.DeepseekV41Config(**{k: v for k, v in c.to_dict().items() if k != "model_type"})
        self.assertEqual((again.vision_config.out_hidden_size, again.vision_config.max_image_tokens), (5120, 1024))

    def test_the_plan_never_books_a_resident_encoder(self):
        from flliper.srt import formhp_construct as fc

        with tempfile.TemporaryDirectory() as d:
            json.dump({"architectures": ["DeepseekV41ForCausalLM"], "model_type": "deepseek_v41"}, open(os.path.join(d, "config.json"), "w"))
            self.assertTrue(fc.resident_tower_never(d))

    def test_a_request_with_an_image_is_refused_where_they_are_off(self):
        """The whole decision of a start: the front's own words for a request it does not serve."""
        from flliper.srt.configs import model_config as MC

        self.assertIn("DeepseekV41ForCausalLM", MC.multimodal_model_archs)


logging.getLogger("PIL").setLevel(logging.WARNING)

if __name__ == "__main__":
    unittest.main()
