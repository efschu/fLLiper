# SPDX-License-Identifier: Apache-2.0
"""v100-1224 (FORMHP-DRAFT-VOCAB): the draft looks among the listed tokens, a session that writes in others gets the whole head (srt/speculative/formhp_draft_vocab.py, its list and the list's builder).

With the real classes: DFlash2DraftModel.compute_candidates, ParallelLMHead, the worker's _maybe_build_draft_sampler, SchedulerBatchResultProcessor and Req. The kernel is a stand-in here (its own source runs
in test_v100_bf16_picked_1224.py), so are the card's clock and the hold."""
from __future__ import annotations

import contextlib
import json
import os
import types
from unittest import mock

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import pytest
import torch

from flliper.jit_kernel import bf16_rows_picked as K
from flliper.srt.environ import envs
from flliper.srt.layers import formhp_card_timer as timer
from flliper.srt.layers import vocab_parallel_embedding as vpe
from flliper.srt.models import dflash as md
from flliper.srt.speculative import dflash_worker_v2 as W
from flliper.srt.speculative import formhp_draft_vocab as dv
from flliper.srt.speculative import formhp_mtp_draft_vocab as mv
from flliper.srt.speculative import formhp_mtp_draft_vocab_build as build
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

VOCAB, HIDDEN, GAMMA, TOP = 512, 2560, 7, 4                                                         # (a kernel shape wants the real width: 20 spans of 128)
LIST = np.arange(0, 256, 2)                                                                           # 128 of 512 tokens: the even ones of the first half


def head(seed=3):
    par = types.SimpleNamespace(tp_rank=0, tp_size=1, attn_tp_rank=0, attn_tp_size=1)
    with mock.patch.object(vpe, "get_parallel", lambda: par), mock.patch.object(vpe, "tp_plan_active", lambda n: False):
        m = vpe.ParallelLMHead(VOCAB, HIDDEN, org_num_embeddings=VOCAB, params_dtype=torch.bfloat16, enable_tp=False)
    m.weight_loader(m.weight, torch.randn(VOCAB, HIDDEN, generator=torch.Generator().manual_seed(seed)).to(torch.bfloat16))
    return m


def mm(x, w, order, whole, listed, cfg):
    y = (x.float() @ w[order.long()].float().T).to(torch.bfloat16)
    y[:, listed:][whole[: x.shape[0]] == 0] = float("-inf")
    return y


@contextlib.contextmanager
def boot(tmp_path, times=None, product=mm, ids=LIST, way="1"):
    """Everything :func:`dv.arm` touches outside its own reasoning: kernel, clock, the list's file. ``times(ours, i)``: the microseconds of the i-th way timed, ours or today's."""
    f = tmp_path / "list.bin"
    np.asarray(ids, dtype="<i4").tofile(f)
    seen, products = [], []

    def counted(*a):
        products.append(1)
        return product(*a)

    def us(fn, card, reps, warmup):
        n = len(products)
        fn()
        seen.append(len(products) > n)
        return times(seen[-1], len(seen)) if times else (200.0 if seen[-1] else 500.0)

    old = dv.ACTIVE
    with mock.patch.object(K, "mm", counted), mock.patch.object(K, "_jit_module", lambda: None), mock.patch.object(K, "unfit_device", lambda d: None), \
            mock.patch.object(timer, "launch_us", us), mock.patch.object(timer, "TorchCard", lambda d: None), mock.patch.object(md, "_flashinfer_top_k", None), \
            mock.patch.dict(os.environ, {dv.ENV: way, dv.ENV_FILE: str(f)}):
        try:
            yield seen
        finally:
            dv.ACTIVE = old


def draft(lm_head):
    return types.SimpleNamespace(lm_head=lm_head, candidate_selector=types.SimpleNamespace(top_k=TOP), draft_config=types.SimpleNamespace(output_multiplier=1.0, final_logit_softcapping=None),
                                 _transform_unary_logits=lambda x: x.float(), draft_vocab=None)


def candidates(model, x):
    with mock.patch.object(md, "get_parallel", lambda: types.SimpleNamespace(tp_size=1)):
        return md.DFlash2DraftModel.compute_candidates(model, x)


def armed(tmp_path, sessions=(1, 2, 4, 8), **kw):
    m = draft(head())
    got = dv.arm(m, m.lm_head, sessions=sessions, block_size=GAMMA + 1, model_dir="")
    return m, got


def rows(n, seed=5):
    return torch.randn(n, HIDDEN, generator=torch.Generator().manual_seed(seed)).to(torch.bfloat16)


def todays(m, x):
    return torch.matmul(x, m.lm_head.weight[:VOCAB].T).float()


# ------------------------------------------------------------------------------------------------------------------------------------------------- the draft
def test_candidates_come_from_the_list_and_from_everywhere_for_who_asks(tmp_path, caplog):
    with boot(tmp_path), caplog.at_level("INFO"):
        m, d = armed(tmp_path)
        assert m.draft_vocab is d is dv.ACTIVE and sorted(d.found) == [7, 14, 28, 56]
        line = next(r.getMessage() for r in caplog.records if "ON, self-test PASSED" in r.getMessage())
        assert "56 rows" in line and "every row asking" in line and "128 of 512 tokens" in line
        x = rows(14)
        ref = todays(m, x)
        ids, vals = candidates(m, x)
        inside = torch.from_numpy(d.inside)
        assert ids.dtype == torch.int64 and bool(inside[ids].all())
        want = ref.clone()
        want[:, ~inside] = float("-inf")
        torch.testing.assert_close(vals, torch.topk(want, TOP, dim=-1).values, rtol=2 ** -7, atol=0)
        torch.testing.assert_close(torch.gather(ref, 1, ids), vals, rtol=2 ** -7, atol=0)
        d.want[1] = True                                                                              # the second session asks
        assert d.settle(2) and not d.settle(2)
        ids2, vals2 = candidates(m, x)
        assert torch.equal(ids2[:7], ids[:7]) and not bool(inside[ids2[7:]].all())
        torch.testing.assert_close(vals2[7:], torch.topk(ref[7:], TOP, dim=-1).values, rtol=2 ** -7, atol=0)


def test_without_a_list_or_a_faster_shape_it_is_todays_way(tmp_path, caplog):
    x = rows(7)
    with boot(tmp_path, way="0"), caplog.at_level("INFO"):
        m, d = armed(tmp_path)
        assert d is None and m.draft_vocab is None and "OFF: FLLIPER_FORMHP_DRAFT_VOCAB=0" in caplog.text
        torch.testing.assert_close(candidates(m, x)[1], torch.topk(todays(m, x), TOP, dim=-1).values, rtol=0, atol=0)
    with boot(tmp_path, times=lambda ours, i: 100.0 + ours), caplog.at_level("INFO"):                      # the list is slower at every number of rows
        m, d = armed(tmp_path)
        assert d is None and dv.ACTIVE is None and "no gain at any number of rows" in caplog.text and not [r for r in caplog.records if r.levelname == "ERROR"]
        torch.testing.assert_close(candidates(m, x)[1], torch.topk(todays(m, x), TOP, dim=-1).values, rtol=0, atol=0)
    with boot(tmp_path):
        m, d = armed(tmp_path, sessions=(1, 2))
        d.found[14] = dv.Found(14, 100.0, {(2, 1, 20, 16): 130.0})                                    # two sessions: no shape is faster
        assert d.serve(rows(14)) is None and d.serve(rows(7)) is not None
        torch.testing.assert_close(candidates(m, rows(14))[1], torch.topk(todays(m, rows(14)), TOP, dim=-1).values, rtol=0, atol=0)
        assert dv.Found(7, None, {(1, 1, 20, 16): 1.0}).best is None and dv.Found(7, 2.0, {(1, 1, 20, 16): None}).best is None
        assert d.serve(rows(21)) is None and d.unraced == {21}                                        # a number of rows the boot never saw: named once, today's way


@pytest.mark.parametrize("fault", ["order", "whole", "fill", "value", "a little in an unsure row"])
def test_a_wrong_kernel_never_serves(tmp_path, caplog, fault):
    def bad(x, w, order, whole, listed, cfg):
        if fault == "order":
            order = torch.cat((order[1:], order[:1]))
        if fault == "whole":
            whole = torch.zeros_like(whole)
        y = mm(x, w, order, whole, listed, cfg)
        if fault == "fill":
            y[torch.isinf(y)] = 0.0
        if fault == "value":
            y[0, 5] += 0.25 * y[:, :listed].abs().max()
        if fault == "a little in an unsure row":                                                      # (its values are a fiftieth of the sure rows' beside it)
            y[1, 5] += 0.04 * y[1, :listed].abs().max()
        return y

    with boot(tmp_path, product=bad), caplog.at_level("INFO"):
        m, d = armed(tmp_path)
        assert d is None and m.draft_vocab is None and dv.ACTIVE is None
        assert any(r.levelname == "ERROR" and "self-test FAILED" in r.getMessage() for r in caplog.records)


def test_one_wrong_shape_is_out_and_the_others_serve(tmp_path, caplog):
    out = K.candidates(7, HIDDEN)[0]

    def one(x, w, order, whole, listed, cfg):
        y = mm(x, w, order, whole, listed, cfg)
        return y + (y[:, :listed].abs().max() if cfg == out else 0)

    with boot(tmp_path, product=one), caplog.at_level("INFO"):
        _m, d = armed(tmp_path)
        assert d is not None and all(out not in f.us for f in d.found.values()) and d.found[7].best is not None and "not right and out" in caplog.text


def test_a_head_that_does_not_fit_is_named_not_an_error(tmp_path, caplog):
    m = draft(head())
    for bad in (types.SimpleNamespace(weight=m.lm_head.weight.float(), org_vocab_size=VOCAB), types.SimpleNamespace(weight=None, org_vocab_size=VOCAB)):
        with boot(tmp_path), caplog.at_level("INFO"):
            assert dv.arm(m, bad, sessions=[1], block_size=8, model_dir="") is None
    assert "no BF16 head" in caplog.text and not [r for r in caplog.records if r.levelname == "ERROR"]
    with boot(tmp_path, ids=[1, 2, 3]), caplog.at_level("INFO"):
        assert dv.arm(m, m.lm_head, sessions=[1], block_size=8, model_dir="") is None                 # a list that fills no tile


def test_the_memory_plan_books_it_before_it_is_made(tmp_path, monkeypatch):
    """On the 5090, in the host runtime post, by its name, in the phase it is made in -- and only where a DFlash draft may have it."""
    from flliper.srt import formhp_plan as fp, formhp_vram_ledger as vl

    def lump():
        p = fp.FormHPPosts.measured_formb(mtp_gib=0.0)
        return p.host_runtime_gib * 1024.0, {k: v * 1024.0 for k, v in fp.host_runtime_items_gib(p).items()}

    monkeypatch.setenv(dv.ENV, "0")
    before, items = lump()
    assert fp.DRAFT_VOCAB_ITEM not in items and fp.draft_vocab_mib() == 0
    monkeypatch.setenv(dv.ENV, "1")
    after, named = lump()
    assert after - before == pytest.approx(dv.BOOK_MIB, abs=1e-3) and named[fp.DRAFT_VOCAB_ITEM] == pytest.approx(dv.BOOK_MIB) and vl._RUNTIME_ITEM_PHASE[fp.DRAFT_VOCAB_ITEM] == "capture"
    assert {k: v for k, v in named.items() if k != fp.DRAFT_VOCAB_ITEM} == items
    monkeypatch.setitem(fp._MODEL_PROFILE, "host_runtime_items", {})                                   # a model that drafts with MTP heads
    assert fp.draft_vocab_mib() == 0
    d = dv.DraftVocab(np.arange(105600), torch.zeros(248320, 0, dtype=torch.bfloat16), 248320, 64, 7)
    assert (d.order.numel() * 4 + 511) // 512 * 512 + 512 <= dv.BOOK_MIB << 20                         # what the real list takes


# --------------------------------------------------------------------------------------------------------------------------------------- who asks for more
def req(prompt, rid="r"):
    from flliper.srt.managers.schedule_batch import Req
    from flliper.srt.sampling.sampling_params import SamplingParams

    sp = SamplingParams(max_new_tokens=4096, temperature=0)
    sp.normalize(None)
    r = Req(rid=rid, origin_input_text="", origin_input_ids=list(prompt), sampling_params=sp)
    r.kv_committed_len = 0
    return r


def test_three_of_the_last_64_outside_and_none_to_come_back(tmp_path):
    with boot(tmp_path):
        _m, d = armed(tmp_path)
        r = req([0] * 100)
        d.note(0, r, [2, 4, 301])
        d.note(0, r, [303, 6])
        assert d.want[0] is False and not d.settle(1)
        d.note(0, r, [305])
        assert d.want[0] is True and d.settle(1) and d.whole[:7].tolist() == [1] * 7 and not int(d.whole[7:].sum())
        d.note(0, r, [2] * 63)                                                                        # the last one is still among the 64
        assert d.want[0] is True and not d.settle(1)
        d.note(0, r, [2])
        assert d.want[0] is False and d.settle(1) and not int(d.whole.sum())
        assert d.line(r).startswith("FORMHP-DRAFT-VOCAB rid=r tokens=70 outside=3 (4.29 %) whole_head_rounds=2 of 0")


def test_the_prompt_speaks_before_the_first_token(tmp_path):
    with boot(tmp_path):
        _m, d = armed(tmp_path)
        a, b = req([400] * 50), req([400] * 50 + [2] * 64)
        d.note(0, a, [2, 4])
        d.note(1, b, [2, 4])
        assert d.want[:2] == [True, False] and d.settle(2) and d.whole[:14].tolist() == [1] * 7 + [0] * 7
        d.note(0, b, [2])                                                                             # the first session left: the second has its place now
        assert d.settle(1) and not int(d.whole.sum())
        assert d.line(req([1])) is None


def test_the_switch_file_gives_every_session_the_whole_head_and_the_list_back(tmp_path, caplog):
    with boot(tmp_path), caplog.at_level("INFO"):
        m, d = armed(tmp_path)
        r = req([0])
        os.environ[dv.ENV] = "0"
        dv.note_round([r], [[2]])
        assert int(d.whole[: 56].sum()) == 56 and "every session gets the whole head" in caplog.text
        x = rows(7)
        torch.testing.assert_close(candidates(m, x)[1], torch.topk(todays(m, x), TOP, dim=-1).values, rtol=2 ** -7, atol=0)
        os.environ[dv.ENV] = "1"
        dv.note_round([r], [[2]])
        assert not int(d.whole.sum()) and "the list again" in caplog.text
    from flliper.srt import formhp_pf2b_switches as sw

    assert dv.ENV in sw.NAMES and envs.FLLIPER_FORMHP_DRAFT_VOCAB.name == dv.ENV


def test_the_result_processor_tells_every_round_and_the_finished_answer(tmp_path, caplog):
    import importlib.util

    p = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "spec", "test_spec_accept_profile_h36.py")
    spec = importlib.util.spec_from_file_location("h36", p)
    h36 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(h36)
    with boot(tmp_path), caplog.at_level("INFO"):
        _m, d = armed(tmp_path)
        proc, r = h36._make_processor(), h36._make_req()                                              # its rounds accept 500 .. 503: outside; its prompt 0 .. 99: half
        proc._resolve_spec_v2_tokens(h36._round_result(3), h36._FakeBatch([r]))
        assert getattr(r, dv.REQ_ATTR)[1:3] == [4, 4] and d.said[0] is True and d.whole[:7].tolist() == [1] * 7
        dv.log_finished(r)
        assert "tokens=4 outside=4 (100.00 %) whole_head_rounds=1 of 1" in caplog.text
        with mock.patch.object(dv.DraftVocab, "settle", side_effect=RuntimeError("x")):
            proc._resolve_spec_v2_tokens(h36._round_result(3), h36._FakeBatch([r]))                   # a count that fails never ends a round
        assert dv.ACTIVE is None and any(r_.levelname == "ERROR" for r_ in caplog.records)
        proc._resolve_spec_v2_tokens(h36._round_result(3), h36._FakeBatch([r]))
    import inspect

    from flliper.srt.managers.scheduler_components import batch_result_processor as brp

    src = inspect.getsource(brp)
    assert src.index("accept_profile.log_finished(req)") < src.index("formhp_draft_vocab.log_finished(req)") < src.index("# delete feature to save memory")


@pytest.mark.parametrize("solo, world, arms", [(True, 3, True), (False, 1, True), (False, 3, False)])
def test_the_worker_arms_it_before_the_recording_where_one_rank_holds_the_vocabulary(solo, world, arms):
    lm = head()
    asked = []
    w = types.SimpleNamespace(tp_rank=0, _spec_solo_active=solo, _solo_selector_fold_ok=lambda: True, block_size=8, selector=object(), draft_model=draft(None), device="cpu",
                              _target_worker=types.SimpleNamespace(model_runner=types.SimpleNamespace(model=types.SimpleNamespace(lm_head=lm))),
                              server_args=types.SimpleNamespace(cuda_graph_config=types.SimpleNamespace(decode=types.SimpleNamespace(bs=[1, 2, 8])), model_path="/m"))
    with mock.patch.object(dv, "arm", lambda model, h, **k: asked.append((model, h, k))), mock.patch.object(W, "_SelectorDraftSampler", lambda **k: "sampler"), \
            mock.patch.object(W, "get_tp_group", lambda: types.SimpleNamespace(world_size=world)):
        assert W.DFlashWorkerV2._maybe_build_draft_sampler(w) == "sampler"
    assert bool(asked) is arms
    if arms:
        assert asked[0][0] is w.draft_model and asked[0][1] is lm and asked[0][2] == {"sessions": [1, 2, 8], "block_size": 8, "model_dir": "/m"}


# ------------------------------------------------------------------------------------------------------------------------------------- the list and its builder
def mini(tmp_path):
    """A byte-level BPE file in the Qwen's layout: every byte, a few merges, two control tokens."""
    from tokenizers import AddedToken, Tokenizer, decoders, models, pre_tokenizers

    shown = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    ch = {b: chr(b) for b in shown}
    ch.update({b: chr(256 + i) for i, b in enumerate(b for b in range(256) if b not in ch)})
    spell = lambda t: "".join(ch[b] for b in t.encode())  # noqa: E731
    vocab, merges = {ch[b]: i for i, b in enumerate(range(256))}, []
    for word in ("def", "über", "中文", "мир", "=>"):
        left = spell(word)[0]
        for c in spell(word)[1:]:
            if left + c not in vocab:
                merges.append((left, c))
                vocab[left + c] = len(vocab)
            left += c
    t = Tokenizer(models.BPE(vocab=vocab, merges=merges))
    t.pre_tokenizer, t.decoder = pre_tokenizers.ByteLevel(add_prefix_space=False), decoders.ByteLevel()
    t.add_special_tokens([AddedToken("<|a|>", special=True), AddedToken("<|b|>", special=True)])
    p = str(tmp_path / "tokenizer.json")
    t.save(p)
    return p, {w: vocab[spell(w)] for w in ("def", "über", "中文", "мир", "=>")}


def test_the_builder_reads_named_texts_and_leaves_other_scripts_out(tmp_path, capsys):
    pytest.importorskip("tokenizers")
    p, w = mini(tmp_path)
    tok = build.HfBpe(p, 512)
    assert tok.encode("def") == [w["def"]] and set(range(256)) <= set(tok.always_ids().tolist()) and tok.enc.token_to_id("<|a|>") in tok.always_ids()
    assert [bool(tok.foreign()[w[k]]) for k in ("def", "über", "中文", "мир", "=>")] == [False, False, True, True, False]
    (tmp_path / "a.jsonl").write_text("\n".join(json.dumps({"q": "def", "a": ["über", {"b": f"中文 {i}"}]}, ensure_ascii=False) for i in range(60)), encoding="utf-8")
    (tmp_path / "tree").mkdir()
    (tmp_path / "tree" / "x.py").write_text("def => def", encoding="utf-8")
    (tmp_path / "tree" / "x.bin").write_text("def " * 500, encoding="utf-8")                          # no source
    files = [{"name": "lines", "url": "u", "licence": "MIT", "files": [str(tmp_path / "a.jsonl")]}, {"name": "tree", "url": "", "licence": "Apache-2.0", "files": [str(tmp_path / "tree")]}]
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq

        pq.write_table(pa.table({"text": ["=>"] * 20 + ["def"] * 20, "lang": ["de"] * 20 + ["en"] * 20}), str(tmp_path / "b.parquet"))
        files.append({"name": "table", "url": "v", "licence": "CC", "files": [str(tmp_path / "b.parquet")], "where": {"lang": "de"}})
    except ImportError:
        pass
    src, counts, out = str(tmp_path / "s.json"), str(tmp_path / "c.npz"), str(tmp_path / "l.bin")
    with open(src, "w", encoding="utf-8") as f:
        json.dump(files, f)
    assert build.main(["--hf", p, "--vocab", "512", "--count", counts, "--sources", src]) == 0
    z = np.load(counts)
    total = z["train_out"] + z["held_out"]
    assert int(total[w["def"]]) == 62 and int(total[w["über"]]) == 60 and int(total[w["中文"]]) == 60 and int(z["held_out"].sum()) > 0
    assert build.main(["--hf", p, "--vocab", "512", "--counts", counts, "--sources", counts + ".json", "--min-count", "10", "--pad", "64", "--out", out]) == 0
    ids, meta = np.fromfile(out, dtype="<i4"), json.load(open(out + ".json", encoding="utf-8"))
    assert ids.size % 64 == 0 and w["def"] in ids and w["über"] in ids and w["中文"] not in ids and w["мир"] not in ids and (np.diff(ids) > 0).all()
    assert [s["licence"] for s in meta["sources"]][:2] == ["MIT", "Apache-2.0"] and all("files" not in s and s["documents"] and s["tokens"] for s in meta["sources"])
    assert list(meta["sources"][0]["sha256"]) == ["a.jsonl"] and meta["tokenizer_sha256"] == build.sha256_of(p) and "another script" in meta["rule"]
    assert "中文" not in json.dumps(meta, ensure_ascii=False)                                         # what was read is named, never kept


def test_the_shipped_list_says_where_it_comes_from(tmp_path):
    path, meta = next((p, m) for p, m in mv.shipped_lists() if m["vocab"] == 248320)
    ids = mv.load_ids(path, 248320, sha256=meta["list_sha256"])
    assert ids.size == meta["n_ids"] == 105600 and ids.size % K.TILE == 0 and meta["coverage_held_out"] > 0.999
    assert len(meta["sources"]) == 8 and all(s["licence"] and s["documents"] and (s["url"].startswith("https://") and s["sha256"] and s["revision"] or "this repository" in s["name"]) for s in meta["sources"])
    (tmp_path / "tokenizer.json").write_text("{}")
    with pytest.raises(FileNotFoundError, match="is not the list's tokenizer"):
        mv.shipped_for(248320, str(tmp_path))                                                         # another model of that size gets no list
    from flliper.srt import formhp_mtp_basalt as mb

    with mock.patch.object(mb, "sha256_of", lambda p: meta["tokenizer_sha256"] if p.endswith("tokenizer.json") else build.sha256_of(p)), mock.patch.dict(os.environ, {}, clear=False):
        os.environ.pop(dv.ENV_FILE, None)
        got, said = dv.ids_for(248320, str(tmp_path))
    assert np.array_equal(got, ids) and "105600 of 248320" in said and "0.046 %" in said


def test_a_fill_and_what_is_left_out():
    c = np.array([5, 0, 9, 1, 7, 3, 0, 0])
    leave = np.array([0, 0, 0, 0, 1, 0, 0, 0], bool)
    assert build.build_ids(c, [1], 9, leave, 4).tolist() == [0, 1, 2, 5]                              # 1 always, 2 counted, then the most counted: 0 and 5; 4 is left out
    assert build.build_ids(c, 2, 5).tolist() == [0, 1, 2, 4]
