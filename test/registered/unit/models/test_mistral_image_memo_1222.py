"""An image of an earlier turn costs no pixel work any more (nemochonk-1222, line v100).

22.12., the agent with five screenshots in its history: 425 ms from the HTTP request to the scheduler, 126 ms without images, every turn -- each image was
decoded, resized, normalised, sent to the rank and hashed again, and the rank then took the rows it had kept anyway. Pinned here:

  * the front (``multimodal/processors/mistral_image_memo``): a later turn is the full path's output token for token, with the same content hashes, WITHOUT pixels
    and without loading the image; the key is a sha256 of the complete source bytes and of everything else that decides the result; only immutable values are kept;
    bounded, oldest out first; a source that is only a name, the caller's own hashes, sessions: the full path;
  * the rank (``pdflip/vision_rank_runner``, ``p_known_image``) on the Form B lease host: every image takes the rows it has, only a new one is encoded; rows that are
    gone bring the pixels back from the front, checked by their hash; shared rows nobody may write into -- a write is caught and named;
  * the forward joins only the image rows its chunk reaches.

Each with the mutants that would break it. CPU; needs mistral_common >= 2 and opencv (the head of test_mistral_large_5_vision_1219.py says how to run it)."""
import asyncio
import os
import random
import sys
import tempfile
import types
import unittest
from unittest import mock

import torch

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import test_mistral_large_5_vision_1219 as V19  # noqa: E402

from flliper.srt.managers import mm_utils  # noqa: E402
from flliper.srt.managers.io_struct import GenerateReqInput, PdFlipMmFeatureFetchReq  # noqa: E402
from flliper.srt.managers.schedule_batch import MultimodalInputs  # noqa: E402
from flliper.srt.multimodal.processors import mistral_image_memo as MM  # noqa: E402
from flliper.srt.pdflip import d_mm_item_cache as DC  # noqa: E402
from flliper.srt.pdflip import p_known_image as PK  # noqa: E402
from flliper.srt.pdflip import vision_rank_runner as vrr  # noqa: E402
from flliper.srt.utils import ImageData  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402
from flliper.test.test_utils import CustomTestCase  # noqa: E402

register_cpu_ci(est_time=40, suite="base-a-test-cpu")

LEASE = {"FLLIPER_FORMHP": "1", "FLLIPER_FORMHP_VISION": "lease"}
WIDTH = 16


@unittest.skipUnless(V19._MC_OK and V19._CV_OK, "NOT RUN: needs mistral_common >= 2 (tekken v15) and opencv; a skipped run proves nothing")
class Base(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        from flliper.srt.multimodal.processors.mistral_large_5 import MistralLarge5Processor
        from flliper.srt.utils.hf_transformers.tokenizer import get_tokenizer

        cls._tmp = tempfile.TemporaryDirectory()
        cls.tok = get_tokenizer(V19.write_small_tekken(cls._tmp.name))
        cls.hf = types.SimpleNamespace(vision_config=V19.small_vision(out_hidden_size=WIDTH))
        cls.sa = types.SimpleNamespace(allowed_media_domains=None, media_url_max_file_size_mb=64, keep_mm_feature_on_device=False,
                                       disable_fast_image_processor=False, skip_tokenizer_init=False, mm_process_config={},
                                       tokenizer_worker_num=1, base_gpu_id=0, model_path=cls._tmp.name, tokenizer_path=cls._tmp.name, revision=None)
        cls.proc = MistralLarge5Processor(cls.hf, cls.sa, cls.tok, "default", skip_mm_pool=True)
        cls.pics = [V19.picture(60, 30, 1), V19.picture(30, 90, 2), V19.picture(400, 200, 3), V19.picture(60, 30, 4)]

    @classmethod
    def tearDownClass(cls):
        cls.proc.io_executor.shutdown(wait=False)
        cls.proc.cpu_executor.shutdown(wait=False)
        cls._tmp.cleanup()

    def memo(self, **env):
        m = MM.build(server_args=self.sa, mm_processor=self.proc, env={**LEASE, **env})
        self.assertIsNotNone(m)
        return m

    def turn(self, pics, rid="r", urls=None, **kw):
        """The request the chat endpoint sends for a conversation with these images: stand-in blocks and the data taken out."""
        from flliper.srt.parser.jinja_template_utils import process_content_for_template_format

        messages, data = [], []
        for i, p in enumerate(pics):
            url = urls[i] if urls else V19.data_url(p)
            messages.append(process_content_for_template_format({"role": "user", "content": [
                {"type": "text", "text": f"Bild {i}, bitte ansehen"}, {"type": "image_url", "image_url": {"url": url}}]}, "openai", data, [], [], []))
            messages.append({"role": "assistant", "content": f"gesehen {i}"})
        messages.append({"role": "user", "content": "und weiter?"})
        out = self.tok.apply_chat_template(messages, tokenize=True, return_dict=False)
        ids = [int(t) for t in (out[0] if out and isinstance(out[0], (list, tuple)) else out)]
        self.assertTrue(all(isinstance(d, ImageData) for d in data))
        return GenerateReqInput(input_ids=ids, image_data=list(data), rid=rid, **kw)

    def full(self, obj):
        return asyncio.run(self.proc.process_mm_data_async(image_data=obj.image_data, audio_data=None, input_text=obj.input_ids, request_obj=obj))

    def via(self, memo, obj):
        return asyncio.run(memo.process(obj=obj, prompt=obj.input_ids))

    def same_prompt(self, got, want):
        """Token for token the full path, the same items, the same content hashes and pad values."""
        self.assertEqual(got.input_ids, want.input_ids)
        self.assertEqual(got.im_token_id, want.im_token_id)
        self.assertEqual(len(got.mm_items), len(want.mm_items))
        a, b = MultimodalInputs.from_processor_output(got), MultimodalInputs.from_processor_output(want)
        for x, y in zip(a.mm_items, b.mm_items):
            self.assertEqual(x.offsets, y.offsets)
            self.assertEqual(x.model_specific_data["image_grid_thw"].tolist(), y.model_specific_data["image_grid_thw"].tolist())
            self.assertEqual((int(x.hash), x.pad_value), (int(mm_utils.hash_feature(y.feature)), y.pad_value))
        pad = mm_utils.MultiModalityDataPaddingPatternMultimodalTokens().pad_input_tokens
        self.assertEqual(list(pad(got.input_ids, a)), list(pad(want.input_ids, b)))        # what the prefix tree is keyed by


class TestFront(Base):
    def test_a_later_turn_is_the_full_path_without_its_pixels(self):
        memo = self.memo()
        loads = []
        real = self.proc.fast_load_mm_data

        async def load(**kw):
            loads.append(len(kw["image_data"]))
            return await real(**kw)

        with mock.patch.object(self.proc, "fast_load_mm_data", load):
            for n, fresh in ((1, 1), (1, 0), (3, 2), (3, 0), (4, 1), (4, 0)):
                with self.subTest(images=n, new=fresh):
                    obj = self.turn(self.pics[:n])
                    loads.clear()
                    got = self.via(memo, obj)
                    self.assertEqual(loads, [fresh] if fresh else [])
                    for i, it in enumerate(got.mm_items):
                        self.assertEqual(it.feature is not None, i >= n - fresh)
                    want = self.full(obj)
                    for g, w in zip(got.mm_items, want.mm_items):
                        self.assertTrue(g.feature is None or torch.equal(g.feature, w.feature))
                    self.same_prompt(got, want)
        self.assertEqual((memo.misses, memo.hits), (4, 1 + 1 + 3 + 3 + 4))
        # another order, an image twice, one dropped from the history (a compacted conversation)
        for pics in ([2, 0], [1, 1, 3], [3]):
            obj = self.turn([self.pics[i] for i in pics])
            got = self.via(memo, obj)
            self.assertTrue(all(it.feature is None for it in got.mm_items))
            self.same_prompt(got, self.full(obj))

    def key_check(self):
        """What may never be taken for a known image."""
        memo = self.memo()
        url = V19.data_url(self.pics[0])
        self.via(memo, self.turn([self.pics[0]]))
        # same length, same head, another picture
        i = len(url) // 2
        near = url[:i] + ("A" if url[i] != "A" else "B") + url[i + 1:]
        self.assertEqual((len(near), near[:64]), (len(url), url[:64]))
        self.assertIsNotNone(memo.get(memo.key(ImageData(url=url))))
        self.assertIsNone(memo.get(memo.key(ImageData(url=near))))
        # a name is not the bytes
        for name in ("https://example.org/a.png", "http://example.org/a.png", "file:///tmp/a.png", "/tmp/a.png"):
            self.assertIsNone(memo.key(ImageData(url=name)))
        # anything else that decides the result
        for field, value in (("max_image_size", 70), ("image_patch_size", 7), ("spatial_merge_size", 1)):
            cfg = self.proc._encoder.image_config
            with mock.patch.object(cfg, field, value):
                other = self.memo()
            self.assertNotEqual(other.key(ImageData(url=url)), memo.key(ImageData(url=url)), field)
        from mistral_common.tokens.tokenizers import image as mc_image

        with mock.patch.object(mc_image, "DATASET_MEAN", (0.5, 0.5, 0.5)):
            self.assertNotEqual(self.memo().key(ImageData(url=url)), memo.key(ImageData(url=url)))
        with mock.patch.object(self.sa, "revision", "b"):
            self.assertNotEqual(self.memo().key(ImageData(url=url)), memo.key(ImageData(url=url)))

    def test_the_key_is_the_complete_source_and_what_decides_the_result(self):
        self.key_check()

    def test_mutant_keys_are_caught(self):
        for name, key in (("length", lambda *, fingerprint, source: f"{len(source)}"), ("head", lambda *, fingerprint, source: repr(source[:64])),
                          ("source only", lambda *, fingerprint, source: repr(source))):
            with self.subTest(mutant=name), mock.patch.object(DC, "image_key", key), self.assertRaises(AssertionError):
                self.key_check()
        with mock.patch.object(DC, "image_source_bytes", lambda im: im.url.encode()), self.assertRaises(AssertionError):
            self.key_check()                                                                    # a URL taken for its content

    def test_requests_that_take_the_full_path(self):
        memo = self.memo()
        obj = self.turn(self.pics[:1])
        self.via(memo, obj)
        for name, kw in (("caller hashes", {"mm_hashes": ["ab"]}), ("session", {"session_params": {"id": "s"}})):
            with self.subTest(name):
                got = self.via(memo, self.turn(self.pics[:1], **kw))
                self.assertIsNotNone(got.mm_items[0].feature)
        # one image by name beside a known one: the named one is loaded, the known one is not
        seen = []

        async def load(**kw):
            seen.extend(kw["image_data"])
            return types.SimpleNamespace(images=[self.pics[1]] * len(kw["image_data"]))

        with mock.patch.object(self.proc, "fast_load_mm_data", load):
            mixed = self.turn(self.pics[:2], urls=[V19.data_url(self.pics[0]), "https://example.org/b.png"])
            for _ in range(2):
                seen.clear()
                got = self.via(memo, mixed)
                self.assertEqual([d.url for d in seen], ["https://example.org/b.png"])
                self.assertEqual([it.feature is None for it in got.mm_items], [True, False])
        # the named refusals are the processor's own
        with self.assertRaisesRegex(ValueError, "1 image block.*2 image"):
            asyncio.run(memo.process(obj=self.turn(self.pics[:2]), prompt=[1, 3, 10, 13, 4]))

    def keeps_its_own(self, memo):
        obj = self.turn(self.pics[:2])
        self.via(memo, obj)
        want = self.full(obj)
        got = self.via(memo, obj)
        for it in got.mm_items:                                   # a request changes everything it was given
            it.model_specific_data["image_grid_thw"].mul_(3)
            it.offsets.clear()
            it.hash = 1
        for i in range(len(got.input_ids)):
            got.input_ids[i] = 0
        self.same_prompt(self.via(memo, obj), want)

    def test_nothing_a_request_does_reaches_the_memo(self):
        self.keeps_its_own(self.memo())
        known = MM.KnownImage(hash=1, grid=(1, 2, 2), tokens=b"\0\0\0\0")
        for field in ("hash", "grid", "tokens"):
            with self.assertRaises(AttributeError):
                setattr(known, field, None)

    def test_mutant_a_memo_that_hands_out_its_own_objects_is_caught(self):
        class Shares(MM.MistralImageMemo):
            async def process(self, *, obj, prompt, **kw):
                if not hasattr(self, "_out"):
                    self._out = await super().process(obj=obj, prompt=prompt, **kw)
                return self._out

        with self.assertRaises(AssertionError):
            self.keeps_its_own(Shares(self.proc, b"f", 1 << 20))

    def test_bounded_oldest_out_first(self):
        memo = self.memo()
        for p in self.pics:
            self.via(memo, self.turn([p]))
        self.assertEqual(memo.bytes, sum(len(k.tokens) + MM.ENTRY_BYTES for k in memo._known.values()))
        keys = [memo.key(ImageData(url=V19.data_url(p))) for p in self.pics]
        memo.limit = memo.bytes
        self.via(memo, self.turn([self.pics[0]]))                    # used again: not the oldest any more
        self.via(memo, self.turn([V19.picture(60, 30, 9)]))
        self.assertLessEqual(memo.bytes, memo.limit)
        self.assertIsNone(memo.get(keys[1]))
        self.assertIsNotNone(memo.get(keys[0]))
        self.assertGreaterEqual(memo.dropped, 1)
        # the size the docstring and the boot line name: a 1920 x 1080 screenshot at the checkpoint's own sizes (patch 14, merge 2, 1540)
        self.assertLess(4 * (55 + 1) * 31 + MM.ENTRY_BYTES, 7600)

    def test_where_it_runs(self):
        def why(sa=None, **env):
            with self.assertLogs(MM.logger, "INFO") as log:
                m = MM.build(server_args=sa or self.sa, mm_processor=self.proc, env={**LEASE, **env})
            return m, log.output[-1]

        m, line = why()
        self.assertIsNotNone(m)
        self.assertIn("at most 8 MiB of host RAM", line)
        for kw, text in (({"FLLIPER_ML5_IMAGE_MEMO_MIB": "0"}, "=0"), ({"FLLIPER_FORMHP_VISION": "resident"}, "no Form B vision lease"),
                         ({"FLLIPER_FORMHP": "0"}, "no Form B vision lease")):
            m, line = why(**kw)
            self.assertIsNone(m)
            self.assertIn(text, line)
        many = types.SimpleNamespace(**{**vars(self.sa), "tokenizer_worker_num": 2})
        self.assertIn("tokenizer_worker_num", why(many)[1])
        on_device = types.SimpleNamespace(**{**vars(self.sa), "keep_mm_feature_on_device": True})
        self.assertIn("keep_mm_feature_on_device", why(on_device)[1])
        self.assertIsNone(MM.build(server_args=self.sa, mm_processor=object(), env=LEASE))      # another model: nothing, silently

    def test_it_sits_in_the_tokenizer_managers_item_cache_place(self):
        import inspect

        from flliper.srt.managers.tokenizer_manager import TokenizerManager

        tm = types.SimpleNamespace(server_args=self.sa, model_config=types.SimpleNamespace(), mm_processor=self.proc, d_mm_item_cache=None, p_known_image_cache=None)
        with mock.patch.dict(os.environ, LEASE):
            TokenizerManager.maybe_init_d_mm_item_cache(tm)
        self.assertIsInstance(tm.p_known_image_cache, MM.MistralImageMemo)
        src = inspect.getsource(TokenizerManager._tokenize_one_request)
        self.assertIn("_item_cache = self.d_mm_item_cache or self.p_known_image_cache", src)


class _Wire:
    def __init__(self):
        self.sent = []

    def send_output(self, obj, recv=None):
        self.sent.append(obj)


class TestRank(Base):
    def setUp(self):
        self._cache = vrr._EMB_CACHE
        vrr._EMB_CACHE = None
        self.addCleanup(setattr, vrr, "_EMB_CACHE", self._cache)
        self.sched = types.SimpleNamespace(
            _formhp_vision_lease=True, model_config=types.SimpleNamespace(hf_config=self.hf), waiting_queue=[], _pdflip_vision_origin_aborts=[],
            _pdflip_vision_refused=set(), ipc_channels=types.SimpleNamespace(send_to_tokenizer=_Wire()))
        self.m = self.memo()

    def req(self, obj, out=None):
        """What the scheduler holds for ``obj``: the front's output through its own conversion."""
        mm = MultimodalInputs.from_processor_output(out if out is not None else self.via(self.m, obj))
        r = types.SimpleNamespace(rid=obj.rid, multimodal_inputs=mm, prefix_indices=None, host_hit_length=0)
        self.sched.waiting_queue = [r]
        return r

    def encode(self, items):
        """The tower's stand-in: rows that depend on the pixels, attached and kept the way ``run_rank_stage`` does."""
        for it in items:
            n = vrr._item_rows(it)
            g = torch.Generator().manual_seed(int(it.feature.abs().sum().item() * 1000) % (1 << 31))
            vrr.attach_precomputed_embeddings([it], [torch.randn(n, WIDTH, generator=g)], expected_width=WIDTH)
        vrr.emb_cache_store(items)

    def rows(self, r):
        return [it.precomputed_embeddings for it in r.multimodal_inputs.mm_items]

    def first_turn(self, n, rid="t1"):
        r = self.req(self.turn(self.pics[:n], rid))
        stage, wait = vrr.skip_cached(self.sched, [r])
        self.assertEqual((stage, wait), ([r], []))
        self.encode(vrr.unstaged_items(r))
        self.assertEqual(vrr.pending_items(r), [])
        return r

    def test_known_images_take_their_rows_and_only_the_new_one_is_encoded(self):
        first = self.first_turn(3)
        want = [t.clone() for t in self.rows(first)]
        again = self.req(self.turn(self.pics[:3], "t2"))
        self.assertTrue(all(it.feature is None for it in again.multimodal_inputs.mm_items))
        self.assertEqual(vrr.skip_cached(self.sched, [again]), ([], []))                        # nothing to encode, nothing to wait for
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(self.rows(again), want)))
        self.assertIsNone(vrr.rows_missing(self.sched, again))
        kept = {er.embedding.data_ptr() for er in vrr.emb_cache().mm_cache.values()}
        self.assertTrue(all(t.data_ptr() in kept for t in self.rows(again)))                    # no copy a turn
        with_new = self.req(self.turn(self.pics[:4], "t3"))
        with self.assertLogs(vrr.logger, "INFO") as log:
            stage, wait = vrr.skip_cached(self.sched, [with_new])
        self.assertIn("EMB-CACHE PART rid=t3 items=3", " ".join(log.output))
        self.assertEqual((stage, wait), ([with_new], []))
        self.assertEqual(vrr.unstaged_items(with_new), with_new.multimodal_inputs.mm_items[3:])  # the tower gets ONE image
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(self.rows(with_new)[:3], want)))
        self.assertEqual(self.sched.ipc_channels.send_to_tokenizer.sent, [])

    def test_a_group_with_its_own_tower_rules_keeps_all_or_none_and_copies(self):
        self.first_turn(3)
        self.sched._formhp_vision_lease = False
        r = self.req(self.turn(self.pics[:4], "p1"), self.full(self.turn(self.pics[:4], "p1")))
        self.assertFalse(vrr.emb_cache_attach(self.sched, r))
        self.assertTrue(all(t is None for t in self.rows(r)))
        r = self.req(self.turn(self.pics[:3], "p2"))
        self.assertTrue(vrr.emb_cache_attach(self.sched, r))
        kept = {er.embedding.data_ptr() for er in vrr.emb_cache().mm_cache.values()}
        self.assertFalse(any(t.data_ptr() in kept for t in self.rows(r)))

    def fetch(self, obj):
        sent = self.sched.ipc_channels.send_to_tokenizer.sent
        self.assertEqual([type(x) for x in sent], [PdFlipMmFeatureFetchReq])
        self.assertEqual(sent[0].rid, obj.rid)
        tm = types.SimpleNamespace(rid_to_state={obj.rid: types.SimpleNamespace(obj=obj)}, mm_processor=self.proc, max_req_input_len=None)
        return asyncio.run(PK.fetch_features(tm, obj.rid))

    def test_rows_that_are_gone_bring_the_pixels_back(self):
        """The rank lost image 1's rows (its cache is bounded): the request waits, the front processes the images of the request it still holds, the
        waiting image gets ITS pixels -- also beside images that have rows and a new one that brought its own."""
        for n in (3, 4):
            with self.subTest(images=n):
                vrr._EMB_CACHE = None
                self.m = self.memo()
                self.sched._pdflip_known_fetch = None
                self.sched.ipc_channels.send_to_tokenizer.sent.clear()
                self.first_turn(3)
                obj = self.turn(self.pics[:n], f"lost{n}")
                r = self.req(obj)
                items = r.multimodal_inputs.mm_items
                cache = vrr.emb_cache()
                self.assertTrue(cache.free(vrr._emb_key(items[1].hash, vrr._item_grid(items[1])), None))
                self.assertEqual(vrr.skip_cached(self.sched, [r]), ([], [r]))                   # held, nothing encoded yet
                self.assertEqual(PK.featureless_items(r), [items[1]])
                msg = self.fetch(obj)
                self.assertTrue(msg.ok, msg.detail)
                self.assertEqual(PK.apply_features(self.sched, msg), "attached")
                want = self.full(obj).mm_items
                self.assertTrue(torch.equal(items[1].feature, want[1].feature))                 # its own, not its neighbour's
                self.assertIsNone(items[0].feature)
                stage, wait = vrr.skip_cached(self.sched, [r])
                self.assertEqual((stage, wait), ([r], []))
                self.assertEqual(vrr.unstaged_items(r), items[1:2] + items[3:n])
                self.assertEqual(self.sched._pdflip_vision_refused, set())

    def test_mutant_pixels_given_out_in_order_of_waiting_are_caught(self):
        """The answer names every image of the request; giving the first ones to whoever waits puts image 0 where image 1 belongs."""
        self.first_turn(3)
        obj = self.turn(self.pics[:3], "mut")
        r = self.req(obj)
        items = r.multimodal_inputs.mm_items
        vrr.emb_cache().free(vrr._emb_key(items[1].hash, vrr._item_grid(items[1])), None)
        vrr.skip_cached(self.sched, [r])
        msg = self.fetch(obj)
        import pickle

        body = pickle.loads(msg.payload)
        msg.payload = pickle.dumps({k: v[:1] for k, v in body.items()})
        self.assertEqual(PK.apply_features(self.sched, msg), "refused")                         # the content hash is another image's

    def written(self):
        first = self.first_turn(2)
        want = [t.clone() for t in self.rows(first)]
        second = self.req(self.turn(self.pics[:2], "t2"))
        self.assertEqual(vrr.skip_cached(self.sched, [second]), ([], []))
        with torch.inference_mode():
            self.rows(second)[0][1:3].mul_(2)                                                    # a pass writes into its rows
        third = self.req(self.turn(self.pics[:2], "t3"))
        stage, wait = vrr.skip_cached(self.sched, [third])
        for t, w in zip(self.rows(third), want):
            self.assertTrue(t is None or torch.equal(t, w), "a later request got rows somebody wrote into")
        self.assertEqual((stage, wait), ([], [third]))                                           # that image comes again: its pixels are fetched

    def test_a_write_into_shared_rows_is_caught_and_named(self):
        with self.assertLogs(vrr.logger, "ERROR") as log:
            self.written()
        self.assertIn("WRITTEN-INTO", " ".join(log.output))

    def test_mutant_without_the_write_check_is_caught(self):
        real = vrr.emb_cache_store

        def store(items):
            n = real(items)
            for er in vrr.emb_cache().mm_cache.values():
                er.pdflip_version = None
            return n

        with mock.patch.object(vrr, "emb_cache_store", store), self.assertRaises(AssertionError):
            self.written()

    def forward(self, r, ids, start, stop):
        """The runtime's own embedding routine for the chunk [start, stop) of the request."""
        emb = torch.nn.Embedding(400, WIDTH)
        torch.nn.init.normal_(emb.weight, generator=torch.Generator().manual_seed(5))
        with torch.inference_mode():
            out, _ = mm_utils.embed_mm_inputs([r.multimodal_inputs], [start], [stop - start], torch.tensor(ids[start:stop]), emb,
                                              multimodal_model=types.SimpleNamespace(get_image_feature=lambda items: self.fail("the tower was asked")))
        want = emb.weight[torch.tensor(ids[start:stop]).clamp(max=399)].detach().clone()
        for it, rows in zip(r.multimodal_inputs.mm_items, self.rows(r)):
            at = 0
            for a, b in it.offsets:
                for p in range(a, b + 1):
                    if start <= p < stop:
                        want[p - start] = rows[at + p - a]
                at += b - a + 1
        self.assertTrue(torch.equal(out, want))

    def test_the_forward_reads_the_shared_rows_and_never_writes(self):
        self.first_turn(3)
        obj = self.turn(self.pics[:3], "f")
        out = self.via(self.m, obj)
        r = self.req(obj, out)
        self.assertEqual(vrr.skip_cached(self.sched, [r]), ([], []))
        before = [(t.clone(), t._version) for t in self.rows(r)]
        ids = list(mm_utils.MultiModalityDataPaddingPatternMultimodalTokens().pad_input_tokens(out.input_ids, r.multimodal_inputs))
        n = len(ids)
        for start, stop in ((0, n), (0, 9), (9, n // 2), (n // 2, n), (n - 3, n), (r.multimodal_inputs.mm_items[1].offsets[0][0] + 1, n - 1)):
            with self.subTest(chunk=(start, stop)):
                self.forward(r, ids, start, stop)
        for t, (was, version) in zip(self.rows(r), before):
            self.assertTrue(torch.equal(t, was))
            self.assertEqual(t._version, version)


class TestJoinedRows(CustomTestCase):
    def test_equals_joining_everything_and_cutting(self):
        rng = random.Random(3)
        for _ in range(300):
            items, at = [], 0
            for _ in range(rng.randint(1, 4)):
                offs = []
                for _ in range(rng.randint(1, 4)):
                    at += rng.randint(0, 5)
                    n = rng.randint(1, 6)
                    offs.append((at, at + n - 1))
                    at += n
                items.append(types.SimpleNamespace(offsets=offs, precomputed_embeddings=torch.randn(sum(b - a + 1 for a, b in offs), 3)))
            start = rng.randint(0, at + 3)
            length = rng.randint(0, at + 3)
            flat = [o for it in items for o in it.offsets]
            want, _, _ = mm_utils.get_embedding_chunk(torch.concat([it.precomputed_embeddings for it in items]), start, length, flat)
            got = mm_utils._get_precomputed_embedding(items, [0, len(items)], [start], [length], [flat])
            self.assertTrue(torch.equal(got, want))

    def test_rows_outside_the_chunk_are_not_touched(self):
        """Parts out of reach live on the meta device here: joining one would raise."""
        meta = torch.empty(1000, 3, device="meta")
        mid = torch.randn(10, 3)
        self.assertTrue(torch.equal(mm_utils._joined_rows([meta, mid, meta], 1002, 1007), mid[2:7]))
        with self.assertRaises(Exception):
            torch.concat([meta, mid, meta])[1002:1007].sum().item()
        self.assertEqual(tuple(mm_utils._joined_rows([mid, meta], 10, 10).shape), (0, 3))
        self.assertEqual(tuple(mm_utils._joined_rows([mid[None]], 0, 4).shape), (4, 3))


if __name__ == "__main__":
    unittest.main()
