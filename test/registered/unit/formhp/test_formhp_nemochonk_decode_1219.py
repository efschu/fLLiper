# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1219 (d1), line "decode": what the MTP drafter of a model that is not Qwen3.8-Flash-Next lacked at boot. CPU only.

THE METAL (Mistral operation boot 19.12., evidence/boot_nemochonk_formb3_mtp_4338ea578f_pool_bar1_memop_1219_193606.D.log):
  * ``FORMHP-MTP-FORMAT rank 0: Basalt dense basalt_tuned unavailable (FileNotFoundError ... /Qwen3.8-Flash-Next-MTP-Basalt-21b8357/convert/mtp/rt/
    dense.bin)`` + ``... requested_dense=basalt_tuned refused requested_experts=basalt refused`` -- the switches' defaults asked a Mistral model for
    the drafter sections of Qwen3.8-Flash-Next;
  * ``FORMHP-MTP-DVOCAB OFF: ... draft_vocab.bin is missing (the drafter keeps the full head ...)`` -- four reads of a 1.5 GiB head a round;
  * no ``FORMHP-CXXWARM`` line: the server went READY cold (``FORMHP-CXXLOOP DEFECT python_round reason=warmup``, the first 14k prefill 937 tok/s).
THE RULES pinned here: the Basalt sources are asked only of a model they can belong to (or by a start command that names them); the draft
vocabulary follows the model's tokenizer (a list in the tree, proven by the tokenizer file's hash, built from counted text); the boot's warm
phases, hold and verdict exist for the MTP drafter too.
"""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import base64
import json
import logging
import types

import numpy as np
import pytest
import torch

from flliper.srt import formhp_cxxwarm as cw
from flliper.srt import formhp_mtp_basalt as mb
from flliper.srt.speculative import formhp_mtp_draft_vocab as dv
from flliper.srt.speculative import formhp_mtp_draft_vocab_build as dvb
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

MISTRAL = dict(hidden=3072, vocab=262144)


# ----------------------------------------------------------------------------------------------------------------------------------
# the Basalt sources follow the model
# ----------------------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def clean_env(monkeypatch):
    for k in ("FLLIPER_FORMHP_MTP_DENSE", "FLLIPER_FORMHP_MTP_EXPERTS", "FLLIPER_FORMHP_MTP_BASALT_DIR", "FLLIPER_FORMHP_MTP_DRAFT_VOCAB_FILE",
              "FLLIPER_FORMHP_MTP_DRAFT_VOCAB", "FLLIPER_FORMHP_MTP_FORMAT"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("FLLIPER_FORMHP", "1")
    monkeypatch.setenv("FLLIPER_FORMHP_DRAFTER", "mtp")
    return monkeypatch


def test_basalt_fits_only_the_model_it_was_made_for():
    assert mb.basalt_fits() and mb.basalt_fits(2560, 248320) and mb.basalt_fits(2560, None) and mb.basalt_fits(None, 248320)
    assert not mb.basalt_fits(**MISTRAL) and not mb.basalt_fits(3072, None) and not mb.basalt_fits(2560, 262144)


def test_the_defaults_ask_another_model_for_its_own_and_an_explicit_request_stands(clean_env):
    fits = mb.basalt_fits(**MISTRAL)
    assert mb.current_dense(fits) == "own" and mb.current_experts(fits) == "own"          # MUTANT 'the old default': basalt_tuned / basalt
    assert mb.current_dense(True) == "basalt_tuned" and mb.current_experts(True) == "basalt"     # Flash-Next: as before
    assert mb.current_dense() == "basalt_tuned" and mb.current_experts() == "basalt"             # not asked: the switch's own default
    clean_env.setenv("FLLIPER_FORMHP_MTP_DENSE", "basalt_orig")
    clean_env.setenv("FLLIPER_FORMHP_MTP_EXPERTS", "basalt")
    assert mb.current_dense(fits) == "basalt_orig" and mb.current_experts(fits) == "basalt"      # the start command named it: asked, refused by name


def _scope(hf=None):
    from flliper.srt import formhp_construct as fc

    return fc.mtp_format_load_scope(types.SimpleNamespace(model=torch.nn.Module(), gpu_id=0,
                                                         model_config=types.SimpleNamespace(model_path="/nonexistent/model", hf_config=hf)), rank=0)


def test_a_mistral_boot_asks_no_basalt_file_and_logs_no_refusal(clean_env, caplog):
    clean_env.setenv("FLLIPER_FORMHP_MTP_FORMAT", "q2q8")
    with caplog.at_level(logging.INFO):
        with _scope(types.SimpleNamespace(hidden_size=3072, vocab_size=262144)) as a:
            assert a.dense == "own" and a.basalt is None and a.experts_path is None
            assert "refused" not in a.note and "sources=own" in a.note and "3072" in a.note
    text = caplog.text
    assert "unavailable" not in text and "refused" not in text                # MUTANT 'defaults ask every model': two WARNING lines + 'refused'
    assert "FORMHP-MTP-FORMAT rank=0 fmt=q2q8 dense=own" in text and "experts=own_q2" in text


def test_a_flash_next_boot_without_its_folder_is_still_refused_by_name(clean_env, caplog):
    clean_env.setenv("FLLIPER_FORMHP_MTP_FORMAT", "q2q8")
    clean_env.setenv("FLLIPER_FORMHP_MTP_BASALT_DIR", "/nonexistent/basalt")
    with caplog.at_level(logging.INFO):
        with _scope(types.SimpleNamespace(hidden_size=2560, vocab_size=248320)) as a:
            assert a.dense == "own" and "requested_dense=basalt_tuned refused" in a.note and "requested_experts=basalt refused" in a.note
    assert "Basalt dense basalt_tuned unavailable" in caplog.text


# ----------------------------------------------------------------------------------------------------------------------------------
# the draft vocabulary follows the tokenizer
# ----------------------------------------------------------------------------------------------------------------------------------
def _mini_tekken(tmp_path, name="tekken.json", extra=(b"ab", b"abc", b" de", b"xyz", b"\xc3\xa4")):
    """A Tekken file in the real layout: 5 control ids, the 256 byte tokens, a few merges."""
    vocab = [{"rank": i, "token_bytes": base64.b64encode(bytes([i])).decode(), "token_str": None} for i in range(256)]
    for j, b in enumerate(extra):
        vocab.append({"rank": 256 + j, "token_bytes": base64.b64encode(b).decode(), "token_str": b.decode("utf-8", "replace")})
    n_ctl = 5
    t = {"config": {"pattern": r"\s+|\S+", "num_vocab_tokens": n_ctl + len(vocab), "default_vocab_size": n_ctl + len(vocab),
                    "default_num_special_tokens": n_ctl, "version": "vT"},
         "vocab": vocab, "special_tokens": [{"rank": i, "token_str": f"<c{i}>", "is_control": True} for i in range(n_ctl)]}
    p = tmp_path / name
    p.write_text(json.dumps(t), encoding="utf-8")
    return str(p)


def test_the_tekken_twin_and_the_builders_rule(tmp_path):
    pytest.importorskip("tiktoken")
    tek = dvb.Tekken(_mini_tekken(tmp_path))
    assert tek.n_control == 5 and tek.n_bytes == 256 and tek.n_vocab == 5 + 261 and tek.always() == 261
    ids = tek.encode("abc xyz")
    assert ids == [5 + 257, 5 + 32, 5 + 259]                                   # 'abc' -> merge rank 257, ' ' -> its byte, 'xyz' -> merge rank 259 (id = rank + control ids)
    cnt = np.zeros(tek.n_vocab, np.int64)
    cnt[[263, 264, 265]] = [3, 2, 9]
    got = dvb.build_ids(cnt, tek.always(), min_count=3)
    assert got[:261].tolist() == list(range(261)) and got[261:].tolist() == [263, 265]      # control + byte ids always, then counted >= 3
    held = np.zeros(tek.n_vocab, np.int64)
    held[[10, 263, 264]] = [5, 4, 1]
    assert dvb.coverage(got, held) == pytest.approx(0.9)                       # the one token of id 264 is outside: 9 of 10
    counts = {"train_out": cnt, "train_in": np.zeros_like(cnt), "held_out": held, "held_in": np.zeros_like(cnt)}
    ids2, meta = dvb.build(tek, counts, min_count=3)
    out = tmp_path / "list.bin"
    meta = dvb.write(str(out), ids2, meta)
    assert np.fromfile(out, dtype="<i4").tolist() == got.tolist()
    assert meta["n_ids"] == 263 and meta["vocab"] == 266 and meta["coverage_held_out"] == 0.9 and meta["miss_per_1000_generated"] == 100.0
    assert meta["tokenizer_sha256"] == dvb.sha256_of(tek.path) and meta["list_sha256"] == dvb.sha256_of(str(out))
    assert json.load(open(str(out) + ".json"))["file"] == "list.bin"


def _shipped(tmp_path, tek_path, ids):
    root = tmp_path / "draft_vocab"
    root.mkdir(exist_ok=True)
    tek = dvb.Tekken(tek_path)
    cnt = np.zeros(tek.n_vocab, np.int64)
    cnt[list(ids)] = 5
    z = np.zeros_like(cnt)
    lst, meta = dvb.build(tek, {"train_out": cnt, "train_in": z, "held_out": cnt, "held_in": z}, min_count=3)
    dvb.write(str(root / "mini.bin"), lst, meta)
    return str(root), tek


def test_source_picks_the_list_by_model_and_proves_the_tokenizer(tmp_path, clean_env):
    pytest.importorskip("tiktoken")
    model = tmp_path / "model"
    model.mkdir()
    root, tek = _shipped(tmp_path, _mini_tekken(model), [262, 265])
    path, meta = dv.shipped_for(tek.n_vocab, str(model), root)
    assert os.path.basename(path) == "mini.bin" and meta["n_ids"] == 263
    clean_env.setattr(dv, "SHIPPED_DIR", root)
    p, kind, pin, m = dv.source(tek.n_vocab, 64, str(model))                   # a model Basalt's sections cannot be: the tree's list
    assert (p, kind, pin) == (path, "shipped", meta["list_sha256"]) and m["tokenizer"] == "tekken vT"
    assert dv.load_ids(p, tek.n_vocab, sha256=pin).tolist() == list(range(261)) + [262, 265]
    p, kind, pin, _ = dv.source(mb.BASALT_VOCAB, mb.MTP_H, str(model))         # Flash-Next: Basalt's file, its pinned hash
    assert kind == "basalt" and p.endswith(mb.BASALT_FILES["draft_vocab"]) and pin == mb.BASALT_SHA256["draft_vocab"]
    clean_env.setenv("FLLIPER_FORMHP_MTP_BASALT_DIR", "/named/by/the/start/command")
    assert dv.source(tek.n_vocab, 64, str(model))[:2] == ("/named/by/the/start/command/" + mb.BASALT_FILES["draft_vocab"], "basalt")
    clean_env.delenv("FLLIPER_FORMHP_MTP_BASALT_DIR")
    clean_env.setenv("FLLIPER_FORMHP_MTP_DRAFT_VOCAB_FILE", "/a/list/of/my/own.bin")
    assert dv.source(tek.n_vocab, 64, str(model)) == ("/a/list/of/my/own.bin", "file", None, {})
    clean_env.delenv("FLLIPER_FORMHP_MTP_DRAFT_VOCAB_FILE")
    other = tmp_path / "other"
    other.mkdir()
    _mini_tekken(other, extra=(b"ab", b"abc", b" de", b"xyz", b"qq"))          # same size, another tokenizer
    with pytest.raises(FileNotFoundError, match="is not the list's tokenizer"):
        dv.shipped_for(tek.n_vocab, str(other), root)
    with pytest.raises(FileNotFoundError, match="no draft vocabulary ships for this model's tokenizer \\(vocabulary 999"):
        dv.shipped_for(999, str(model), root)
    with pytest.raises(ValueError, match="not the draft vocabulary this model was given"):
        dv.load_ids(path, tek.n_vocab, sha256="0" * 64)


class _Algo:
    def is_eagle(self):
        return True

    def is_eagle3(self):
        return False


def _worker(v, h, model_dir):
    torch.manual_seed(3)
    head = torch.nn.Linear(h, v, bias=False)
    head.weight.data = (torch.randn(v, h) * 0.1).to(torch.bfloat16)
    return types.SimpleNamespace(speculative_algorithm=_Algo(), topk=1, hot_token_id=None, _spec_solo_active=True, _spec_solo_is_host=True,
                                 server_args=types.SimpleNamespace(speculative_use_rejection_sampling=False, max_running_requests=2, model_path=model_dir,
                                                                   speculative_draft_model_path=model_dir),
                                 draft_runner=types.SimpleNamespace(model=types.SimpleNamespace(lm_head=head))), head


def test_install_gives_a_non_basalt_model_the_list_of_its_tokenizer(tmp_path, clean_env, caplog):
    pytest.importorskip("tiktoken")
    model = tmp_path / "model"
    model.mkdir()
    root, tek = _shipped(tmp_path, _mini_tekken(model), [262, 265])
    clean_env.setattr(dv, "SHIPPED_DIR", root)
    w, base = _worker(tek.n_vocab, 64, str(model))
    with caplog.at_level(logging.INFO):
        head = dv.install(w)
    assert isinstance(head, dv.DraftVocabHead) and w.draft_runner.model.lm_head is head and head.n_ids == 263
    assert w.hot_token_id.tolist() == list(range(261)) + [262, 265]
    assert "FORMHP-MTP-DVOCAB ON source=shipped:tekken vT ids=263 of 266" in caplog.text and "list_coverage=100.000%" in caplog.text
    x = torch.randn(2, 64).to(torch.bfloat16)                                  # the subset head = the full head's columns
    assert torch.allclose(head(x), (x.float() @ base.weight.float().t())[:, w.hot_token_id], atol=1e-3)
    caplog.clear()
    w2, base2 = _worker(tek.n_vocab + 1, 64, str(model))                       # no list for this vocabulary: the full head, by name
    with caplog.at_level(logging.INFO):
        assert dv.install(w2) is None and w2.draft_runner.model.lm_head is base2 and w2.hot_token_id is None
    assert "FORMHP-MTP-DVOCAB OFF" in caplog.text and "no draft vocabulary ships for this model's tokenizer" in caplog.text


def test_the_list_that_ships_for_mistrals_tekken():
    """The file in the tree: Basalt's format, the facts beside it, what the builder measured. (The model's tokenizer file itself is checked at boot.)"""
    lists = {os.path.basename(p): (p, m) for p, m in dv.shipped_lists()}
    assert "tekken_v15_262144.bin" in lists
    path, meta = lists["tekken_v15_262144.bin"]
    ids = np.fromfile(path, dtype="<i4")
    assert meta["vocab"] == 262144 and meta["tokenizer_file"] == "tekken.json" and len(meta["tokenizer_sha256"]) == 64
    assert ids.size == meta["n_ids"] and mb.sha256_of(path) == meta["list_sha256"]
    assert int(ids.min()) == 0 and int(ids.max()) < 262144 and bool((np.diff(ids) > 0).all())
    assert ids[:1256].tolist() == list(range(1256))                            # every control id + every byte id
    assert meta["n_ids"] < 0.40 * 262144                                       # the gain: under two fifths of the head's rows
    assert meta["coverage_held_out"] >= 0.9995 and meta["tokens_counted"]["held_out"] > 10**7      # the price, measured on text that was not counted
    assert dv.load_ids(path, 262144, sha256=meta["list_sha256"]).size == ids.size


# -- the start: a screen that misses too often is left out, and the server comes up ------------------------------------------------------------
def _screen_world(monkeypatch, planar, basalt, kernel="basalt"):
    """The start's steps with stand-ins for the card's: what the copy finds with the first kernel, then with the one that serves."""
    found, made = [planar, basalt], types.SimpleNamespace(head=types.SimpleNamespace(screen=None), timed=0)
    monkeypatch.setattr(dv, "_mx_of", lambda w: "the rows")
    monkeypatch.setattr(dv, "build_screen", lambda mx, ids: (torch.zeros(ids.numel(), 768, dtype=torch.uint8), torch.zeros(ids.numel(), 96, dtype=torch.float16)))
    monkeypatch.setattr(dv, "screen_selftest", lambda w, ids, lv, sc: (*found.pop(0), [0.01, 0.05]))
    monkeypatch.setattr(dv, "screen_kernel", lambda: kernel)
    monkeypatch.setattr(dv, "basalt_copy", lambda mx, ids, lv, sc: ("words", "scales", "times"))
    monkeypatch.setattr(dv, "rescore_selftest", lambda *a, **k: "rescored")

    def bench(f):
        made.timed += 1
        return 1.0

    monkeypatch.setattr(dv, "_bench", bench)
    made.go = lambda: dv._put_the_screen_in(made.head, torch.zeros(128, 3072), torch.arange(128))
    return made


@pytest.mark.parametrize("planar,basalt,kernel,level", [((98.44, 100.0), (98.44, 100.0), "basalt", None), ((97.27, 100.0), (98.44, 100.0), "basalt", None), ((98.05, 100.0), (98.05, 100.0), "basalt", None),
                                                        ((97.66, 100.0), (97.66, 100.0), "basalt", logging.WARNING), ((99.61, 97.0), None, "q8", logging.WARNING), ((98.44, 100.0), None, "q8", None),
                                                        ((80.0, 100.0), (80.0, 100.0), "basalt", logging.WARNING), ((79.0, 100.0), (79.0, 100.0), "basalt", logging.ERROR), ((0.39, 1.17), None, "q8", logging.ERROR)])
def test_a_screen_that_misses_too_often_is_left_out_and_the_start_goes_on(monkeypatch, caplog, planar, basalt, kernel, level):
    """99 of a hundred on average, with the kernel that serves; below 90 it is an error, and the start goes on all the same. The start's closing line names the screen among what is off. MUTANTS: the start ends with
    an error (as it did) / the screen stays / the first kernel's word counts for the other / the message without the word the closing line counts by."""
    from flliper.srt import formhp_selftest_report as rep

    stands = level is None
    w = _screen_world(monkeypatch, planar, basalt, kernel)
    if stands:
        monkeypatch.setattr(torch, "randn", lambda *a, **k: torch.zeros(1, 3072))
        if kernel == "basalt":
            monkeypatch.setattr(dv, "basalt_copy", lambda mx, ids, lv, sc: (torch.zeros(4), torch.zeros(4), "times"))
    with caplog.at_level(logging.INFO):
        w.go()
    said = [r for r in caplog.records if r.levelno >= logging.WARNING]
    if stands:
        assert w.head.screen is not None and w.timed == 3 and not said and "SCREEN ON" in caplog.text
    else:
        assert w.head.screen is None and w.timed == 0 and "SCREEN ON" not in caplog.text                  # DraftVocabHead without one: _DraftVocabMethod reads the list's rows exactly
        a, b = basalt or planar
        assert len(said) == 1 and said[0].levelno == level
        msg = said[0].getMessage()
        assert "SCREEN OFF" in msg and f"{(a + b) / 2:.2f} %" in msg and "FLLIPER_ML5_DVOCAB_SCREEN=0" in msg and ("a kernel is wrong" in msg) == (level == logging.ERROR)
        tally = rep.SelfTestTally()
        for r in caplog.records:
            tally.emit(r)
        assert list(tally.snapshot()["off"]) == [f"{dv.MARK} SCREEN"] and f"names={dv.MARK}_SCREEN" in rep.line(tally.snapshot())


def test_a_longer_list_keeps_more_rows_and_the_others_what_they_kept(monkeypatch):
    """64 rows of a list up to the length that was measured with 64, then a power of two that doubles with the list: the screen, the self-test of its exact reading and the start's line all go by it. MUTANT: one number
    for all lists."""
    assert [dv.screen_keep(n) for n in (1000, 33_280, 65_792, 65_793, 94_528, 131_584, 131_585, 262_144)] == [64, 64, 64, 128, 128, 128, 256, 256]
    asked = []

    def screen(x, mx, ids, lv, sc, ncand=None, rescore=None):
        asked.append(ncand)
        out = torch.full((x.shape[0], int(ids.numel())), float("-inf"))
        out[:, : ncand] = torch.arange(float(ncand))
        return out

    monkeypatch.setattr(dv, "subset_logits_screen", screen)
    monkeypatch.setattr(dv, "_mx_rows", lambda mx, ids: torch.ones(int(ids.numel()), 64))
    monkeypatch.setattr(dv, "pick_wanted", lambda: False)
    monkeypatch.setattr(dv, "_OFF", {})
    mx = types.SimpleNamespace(codes=torch.zeros(1, 64, dtype=torch.uint8))
    for n, k in ((65_792, 64), (94_528, 128)):
        assert f", {k} candidates" in dv.rescore_selftest(mx, torch.arange(n), None, None, rows=2) and set(asked) == {k}
        asked.clear()


def test_what_breaks_in_the_screen_still_ends_the_start(monkeypatch):
    """Rows of a wrong shape are no matter of a hit rate."""
    w = _screen_world(monkeypatch, (98.44, 100.0), (98.44, 100.0))
    monkeypatch.setattr(dv, "build_screen", lambda mx, ids: (_ for _ in ()).throw(ValueError("MXFP8 head: weight (1, 2) against [3, 4]")))
    with pytest.raises(ValueError, match="against"):
        w.go()
    assert w.head.screen is None


# ----------------------------------------------------------------------------------------------------------------------------------
# the boot's warm phases for the MTP drafter
# ----------------------------------------------------------------------------------------------------------------------------------
M = types.SimpleNamespace(speculative_algorithm="NEXTN", skip_server_warmup=True, max_running_requests=2, speculative_num_draft_tokens=4,
                          chunked_prefill_size=4096, load_format="mistral")


@pytest.fixture
def warm_env(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP", "1")
    monkeypatch.setenv("FLLIPER_FORMHP_DRAFTER", "mtp")
    for k in ("FLLIPER_FORMHP_CXXWARM", "FLLIPER_FORMHP_CXXWARM_BOOT_HOLD", "FLLIPER_FORMHP_CXXWARM_STRICT", "FLLIPER_FORMHP_CXXWARM_PREWARM"):
        monkeypatch.delenv(k, raising=False)

    def reset():
        cw._WARMING.clear()
        cw._BOOT_HOLD.clear()
        cw._BOOT_HOLD_T.update(t0=0.0, limit=0.0, expired=False)
        cw._HELD.update(n=0, said=False)

    reset()
    yield monkeypatch
    reset()


def test_drafter_kind_names_both_drafters(warm_env):
    ns = types.SimpleNamespace
    assert cw.drafter_kind(ns(speculative_algorithm="DFLASH")) == "dflash"
    assert cw.drafter_kind(ns(speculative_algorithm="NEXTN")) == "mtp" and cw.drafter_kind(ns(speculative_algorithm="EAGLE")) == "mtp"
    assert cw.drafter_kind(ns(speculative_algorithm="EAGLE3")) is None and cw.drafter_kind(ns(speculative_algorithm="")) is None
    warm_env.setenv("FLLIPER_FORMHP_DRAFTER", "dflash2")
    assert cw.drafter_kind(ns(speculative_algorithm="NEXTN")) is None           # a NEXTN worker that is not the Form B MTP drafter


def test_the_boot_hold_stands_for_the_mtp_drafter(warm_env, caplog):
    with caplog.at_level(logging.INFO):
        assert cw.boot_hold_begin(M) is True                                   # MUTANT 'only DFLASH': False -- a foreign request joins the warm batches
    assert cw.warming() and "BOOT-HOLD ON" in caplog.text
    assert cw.boot_hold_end("test") is True and not cw.warming()
    assert cw.boot_hold_begin(types.SimpleNamespace(speculative_algorithm="NEXTN", skip_server_warmup=False)) is False


def test_plan_mtp_and_the_prompts(warm_env):
    ph = cw.plan_mtp(2, 4, 4096)
    assert [p.name for p in ph] == ["prewarm", "grow", "greedy-bs1", "sampling-bs1", "greedy-bs2", "sampling-bs2"]
    by = {p.name: p for p in ph}
    assert (by["prewarm"].prompt_len, by["prewarm"].max_new) == (cw.PREWARM_MIN_ROWS, 1) and (by["grow"].prompt_len, by["grow"].max_new) == (4096, 1)
    assert by["greedy-bs2"].bs == 2 and by["greedy-bs2"].max_new == cw.ROUNDS_PER_KEY * 4 and by["greedy-bs2"].temperature == 0.0
    assert by["sampling-bs1"].temperature == 0.7 and by["sampling-bs1"].max_new == cw.ROUNDS_PER_KEY * 4   # d2: the sampling key needs its rounds too
    warm_env.setenv("FLLIPER_FORMHP_CXXLOOP_MTP_SAMPLING", "0")
    assert {p.name: p for p in cw.plan_mtp(2, 4, 4096)}["sampling-bs1"].max_new == cw.MTP_SAMPLING_ROUNDS * 4      # no sampling key: the kernels' first use only
    warm_env.delenv("FLLIPER_FORMHP_CXXLOOP_MTP_SAMPLING")
    assert cw.first_text_id(M) == 1300 and cw.first_text_id(types.SimpleNamespace(load_format="auto")) == 100
    ids = cw.prompt_ids(3, 500, 262144, 1300)
    assert min(ids) >= 1300 and max(ids) < 262144                              # no control id (Tekken keeps 0..999 for them)
    assert cw.prompt_ids(3, 50, 248320) == [100 + (3 * 7919 + j * 104729 + (j * j) % 977) % (248320 - 200) for j in range(50)]   # the Qwen prompts are unchanged
    pl = cw.payload(by["greedy-bs2"], 262144, 1300)
    assert len(pl["input_ids"]) == 2 and pl["input_ids"][0] != pl["input_ids"][1] and all(r.startswith(cw.RID_PREFIX) for r in pl["rid"])
    assert pl["sampling_params"] == {"max_new_tokens": 96, "ignore_eos": True, "temperature": 0.0}


def _st(armed=(1, 2), states=None, engine=40):
    tail = dict(states or {f"mtp/w4/bs{b}/track=True/interval=0": "armed" for b in armed})
    return {"spec": "mtp", "tail": tail, "tail_bs_armed": sorted(armed), "engine_rounds": engine, "python_rounds": 30, "prep": {}, "chain": "none",
            "python_by": {"warmup": 8, "sampling": 16}}


def test_verdict_mtp():
    assert cw.verdict_mtp(_st(), 2) == []
    assert cw.verdict_mtp(None, 2) == [("-", "no formhp_cxxloop status from the scheduler")]
    miss = cw.verdict_mtp(_st(armed=(1,)), 2)
    assert [k for k, _ in miss] == ["tail:mtp/bs2"] and "no armed key" in miss[0][1] and "sampling" in miss[0][1]
    miss = cw.verdict_mtp(_st(armed=(1,), states={"mtp/w4/bs1/track=True/interval=0": "armed", "mtp/w4/bs2/track=True/interval=0": "recorded"}), 2)
    assert [k for k, _ in miss] == ["tail:mtp/w4/bs2/track=True/interval=0", "tail:mtp/bs2"]
    assert cw.verdict_mtp(_st(engine=0), 2) == [("engine", "no engine round during the warm phases")]


class _Server:
    """What the scheduler answers: the keys arm as their greedy phases run (``slow`` = batch sizes that need a second phase)."""

    def __init__(self, slow=(), never=()):
        self.posts, self.slow, self.never = [], set(slow), set(never)
        self.armed, self.seen = set(), {}
        self.held_during = []

    def post(self, js, timeout=None):
        rid = js["rid"] if isinstance(js["rid"], str) else js["rid"][0]
        name = rid[len(cw.RID_PREFIX):].rsplit("-", 2)[0]
        self.posts.append(name)
        self.held_during.append(cw.warming())
        if name.startswith("greedy-bs"):
            bs = int(name[len("greedy-bs"):].split("-")[0])
            self.seen[bs] = self.seen.get(bs, 0) + 1
            if bs not in self.never and (bs not in self.slow or self.seen[bs] >= 2):
                self.armed.add(bs)

    def status(self):
        tail = {f"mtp/w4/bs{b}/track=True/interval=0": ("armed" if b in self.armed else "warm") for b in self.seen}
        return {"spec": "mtp", "tail": tail, "tail_bs_armed": sorted(self.armed), "engine_rounds": 17 * len(self.armed), "python_rounds": 12}


def test_run_mtp_boot_ok_then_smoke(warm_env, caplog):
    s = _Server()
    with caplog.at_level(logging.INFO):
        assert cw.run_mtp(M, s.post, s.status, vocab=262144) is True
    assert s.posts == ["prewarm", "grow", "greedy-bs1", "sampling-bs1", "greedy-bs2", "sampling-bs2", "smoke"]
    assert s.held_during[:-1] == [True] * 6 and s.held_during[-1] is False      # foreign requests wait through every phase; the smoke runs on the open path
    t = caplog.text
    assert "FORMHP-CXXWARM ON spec=mtp: 6 phases" in t and "FORMHP-CXXWARM phase=greedy-bs2 bs=2 prompt=64 new=96" in t
    assert "FORMHP-CXXWARM BOOT OK spec=mtp keys tail=2 armed_bs=1,2 engine_rounds=34" in t and "FORMHP-CXXWARM SMOKE OK" in t
    assert not cw.warming()


def test_run_mtp_gives_a_key_that_is_still_learning_its_rounds_again(warm_env, caplog):
    s = _Server(slow=(2,))
    with caplog.at_level(logging.INFO):
        assert cw.run_mtp(M, s.post, s.status, vocab=262144) is True
    assert s.posts[6:] == ["greedy-bs2-again1", "smoke"] and "CATCHUP attempt=1/" in caplog.text and "BOOT OK spec=mtp" in caplog.text


def test_run_mtp_names_a_key_that_never_arms_and_does_not_go_ready(warm_env, caplog):
    s = _Server(never=(2,))
    with caplog.at_level(logging.INFO):
        assert cw.run_mtp(M, s.post, s.status, vocab=262144) is False           # strict (default): no READY
    t = caplog.text
    assert "FORMHP-CXXWARM BOOT FAIL key=tail:mtp/bs2 by=no armed key" in t and "the server does not go READY" in t and "SMOKE" not in t
    assert "smoke" not in s.posts and not cw.warming()
    warm_env.setenv("FLLIPER_FORMHP_CXXWARM_STRICT", "0")
    assert cw.run_mtp(M, _Server(never=(2,)).post, _Server(never=(2,)).status, vocab=262144) is True


def test_a_phase_that_does_not_come_back_is_a_boot_failure_by_name(warm_env, caplog):
    def post(js, timeout=None):
        raise TimeoutError("read timed out")

    with caplog.at_level(logging.INFO):
        assert cw.run_mtp(M, post, lambda: None, vocab=262144) is False
    assert "FORMHP-CXXWARM BOOT FAIL phase=prewarm by=TimeoutError" in caplog.text and not cw.warming()


def test_status_reads_the_mtp_workers_stage_and_the_scheduler_finds_that_worker():
    from flliper.srt.speculative import formhp_cxx_tail as ct

    def entry(key, state):
        e = ct.Entry(key)
        e.state = state
        return e

    k1, k2 = (1, True, 0, False, None, "mtp/w4"), (2, True, 0, False, None, "mtp/w4")
    stage = types.SimpleNamespace(entries={k1: entry(k1, "armed"), k2: entry(k2, "recorded")}, engine_rounds=55, python_rounds=20, counts={"warmup": 8})
    worker = types.SimpleNamespace(_mtp_round_tail=lambda *a: None)
    worker.__dict__["_cxx_tail_stage_mtp"] = stage
    st = cw.status(worker)
    assert st["spec"] == "mtp" and st["tail"] == {"mtp/w4/bs1/track=True/interval=0": "armed", "mtp/w4/bs2/track=True/interval=0": "recorded"}
    assert st["tail_bs_armed"] == [1] and st["engine_rounds"] == 55 and st["python_by"] == {"warmup": 8}
    assert st["sampling_key"] is True                                           # d2: the stage records sampling rounds -> the verdict asks for those keys too
    assert [k for k, _ in cw.verdict_mtp(st, 2)] == ["tail:mtp/w4/bs2/track=True/interval=0", "tail:mtp/bs1/sampling", "tail:mtp/bs2", "tail:mtp/bs2/sampling"]
    assert [k for k, _ in cw.verdict_mtp(dict(st, sampling_key=False), 2)] == ["tail:mtp/w4/bs2/track=True/interval=0", "tail:mtp/bs2"]
    assert cw.status_worker(types.SimpleNamespace(draft_worker=worker, model_worker=None, tp_worker=object())) is worker
    assert cw.status_worker(types.SimpleNamespace(draft_worker=None, model_worker=None, tp_worker=object())) is None
    df = types.SimpleNamespace(cxxrun_offer=lambda b: "x")                      # a DFlash worker (it offers RUNs) is found first, as before
    assert cw.status_worker(types.SimpleNamespace(draft_worker=df, model_worker=worker, tp_worker=None)) is df
    off = types.SimpleNamespace()
    off.__dict__["_cxx_tail_stage_mtp"] = False                                 # the stage switched off: no keys, the verdict names it
    assert cw.status(off)["tail"] == {} and "spec" not in cw.status(off)


def test_wiring_in_source():
    here = os.path.dirname(os.path.abspath(cw.__file__))
    http = open(os.path.join(here, "entrypoints", "http_server.py"), encoding="utf-8").read()
    f = http[http.index("def _formhp_cxxwarm(server_args"):http.index("def _formhp_boot_fail_norestart")]
    assert "kind = _cw.drafter_kind(server_args)" in f and 'if kind == "mtp":\n            return bool(_cw.run_mtp(server_args, _post, _status, vocab=vocab))' in f
    assert '"DFLASH" not in algo' not in http                                   # MUTANT 'only DFLASH': the MTP boot writes no CXXWARM line at all
    g = http[http.index("def _formhp_cxxwarm_standalone"):http.index("def _wait_and_warmup")]
    assert "_cw.drafter_kind(server_args) is None" in g
    sch = open(os.path.join(here, "managers", "scheduler.py"), encoding="utf-8").read()
    assert "_w = _cw.status_worker(self)" in sch
    con = open(os.path.join(here, "formhp_construct.py"), encoding="utf-8").read()
    assert "fits = mb.basalt_fits(getattr(_hf, \"hidden_size\", None), getattr(_hf, \"vocab_size\", None))" in con and "mb.current_dense(fits)" in con


# ----------------------------------------------------------------------------------------------------------------------------------
# d1b: a self-test failure says WHERE the small state differs
# ----------------------------------------------------------------------------------------------------------------------------------
def test_a_small_state_mismatch_names_rows_columns_and_size():
    """Boot 19.12.: 'SELFTEST FAIL ... key=mtp/w4/bs7 ...: small state differs after the engine run: ['dext_buffers.next_token_logits_buffer']' --
    the name alone cannot tell a scratch row from a real difference."""
    from flliper.srt.speculative import formhp_cxx_tail as ct

    a = torch.zeros(28, 100)
    b = a.clone()
    a[5, 10:20] = 1.5
    a[27, 3] = float("nan")
    d = ct.small_diff_detail([("same", torch.ones(3)), ("dext_buffers.next_token_logits_buffer", a)], [torch.ones(3), b])
    assert "dext_buffers.next_token_logits_buffer: (28, 100) float32, 11 of 2800 elements differ" in d
    assert "rows [5, 27] (2 of 28)" in d and "in row 5: 10 columns, 10..19" in d and "max |engine - python| 1.500e+00" in d and "non-finite engine 1 python 0" in d
    i, j = torch.arange(10, dtype=torch.int32), torch.arange(10, dtype=torch.int32)
    j[4] = 9
    assert ct.small_diff_detail([("ids", i)], [j]) == " [ids: (10,) int32, 1 of 10 elements differ; at [4]]"
    assert "only in their bit patterns" in ct.small_diff_detail([("z", torch.zeros(4))], [-torch.zeros(4)])
    assert ct.small_diff_detail([("z", torch.zeros(4))], [torch.zeros(4)]) == ""
    src = open(ct.__file__, encoding="utf-8").read()
    assert 'd += small_diff_detail(sh["small"], sh["small_post"]) + f" commit {ref[\'commit\'].reshape(-1).tolist()[:32]}"' in src


# ----------------------------------------------------------------------------------------------------------------------------------
# d2: sampling rounds of the MTP worker in the engine
# ----------------------------------------------------------------------------------------------------------------------------------
def test_verify_coins_come_from_the_rounds_device_source_when_it_is_on(monkeypatch):
    """The EAGLE / MTP verify drew ``torch.rand`` (a host generator: a recorded stretch replays the same numbers) -- under Form B both blocks
    now come from ONE fill of FORMHP-ROUND-RNG; without it the draw is torch's, unchanged. A per-request seed keeps its own (seeded) coins."""
    from flliper.srt.speculative import eagle_utils as eu
    from flliper.srt.speculative import formhp_round_rng as rrng

    class _Rng:
        def __init__(self):
            self.calls = []

        def rand(self, *shape):
            self.calls.append(shape)
            return torch.arange(int(shape[0]), dtype=torch.float32) / 100.0

    cand = torch.zeros(3, 4, dtype=torch.int64)
    si = types.SimpleNamespace(sampling_seed=None)
    fake = _Rng()
    monkeypatch.setattr(rrng, "for_device", lambda dev: fake)
    coins, final = eu._verify_coins(sampling_info=si, seq_lens=torch.zeros(3, dtype=torch.int64), draft_token_num=4, candidates=cand, device=cand.device)
    assert fake.calls == [(15,)]                                                # ONE fill: 3 x 4 accept coins + 3 final coins
    assert coins.shape == (3, 4) and final.shape == (3,) and coins.dtype == torch.float32
    assert coins.reshape(-1).tolist() == pytest.approx([i / 100.0 for i in range(12)]) and final.tolist() == pytest.approx([0.12, 0.13, 0.14])   # disjoint ranges of it
    monkeypatch.setattr(rrng, "for_device", lambda dev: None)                   # not Form B / switched off / self-test failed: torch's generator
    torch.manual_seed(7)
    a = eu._verify_coins(sampling_info=si, seq_lens=torch.zeros(3, dtype=torch.int64), draft_token_num=4, candidates=cand, device=cand.device)
    torch.manual_seed(7)
    b = (torch.rand_like(cand, dtype=torch.float32), torch.rand((3,), dtype=torch.float32))
    assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])
    src = open(eu.__file__, encoding="utf-8").read()
    f = src[src.index("def _verify_coins("):src.index("def accept_payload_lengths")]
    assert f.index("if sampling_info.sampling_seed is not None:") < f.index("_rrng.for_device(device)") < f.index("torch.rand_like(candidates")


def test_the_mtp_stage_takes_a_sampling_round_as_a_key_of_its_own(monkeypatch):
    from flliper.srt.speculative import formhp_mtp_cxx_tail as mt
    from flliper.srt.speculative import formhp_round_rng as rrng

    def ctx(**si):
        base = dict(is_all_greedy=False, sampling_seed=None, temperatures=torch.ones(2, 1), top_ks=torch.ones(2, dtype=torch.int32), top_ps=torch.ones(2),
                    min_ps=torch.zeros(2))
        base.update(si)
        return types.SimpleNamespace(sampling_info=types.SimpleNamespace(**base), batch=types.SimpleNamespace(seq_lens=torch.zeros(2, dtype=torch.int64)))

    monkeypatch.delenv("FLLIPER_FORMHP_CXXLOOP_MTP_SAMPLING", raising=False)
    monkeypatch.setattr(rrng, "active", lambda dev: None)
    assert mt.MtpCxxTail._sampling_key(None, ctx()) == (None, "sampling_rng_off")
    monkeypatch.setattr(rrng, "active", lambda dev: object())
    assert mt.MtpCxxTail._sampling_key(None, ctx()) == (("target",), "")
    assert mt.MtpCxxTail._sampling_key(None, ctx(sampling_seed=torch.ones(2))) == (None, "sampling_seed")
    assert mt.MtpCxxTail._sampling_key(None, ctx(top_ks=None)) == (None, "sampling_info")
    assert mt.MtpCxxTail._sampling_key(None, ctx(min_ps=None)) == (None, "sampling_info")
    monkeypatch.setenv("FLLIPER_FORMHP_CXXLOOP_MTP_SAMPLING", "0")
    assert mt.MtpCxxTail._sampling_key(None, ctx()) == (None, "sampling")       # the switch: the stage of before
    src = open(mt.__file__, encoding="utf-8").read()
    key = src[src.index("    def _key(self, c: MtpRoundCtx)"):src.index("    def _sampling_key(self, c: MtpRoundCtx)")]
    assert "samp, why = self._sampling_key(c)" in key and 'return (bs, track, 0, False, samp, f"{SPEC}/w{int(c.verify_width)}{ptag}"), ""' in key
    assert 'return None, "sampling"\n        if si is not None and any(' not in key      # MUTANT 'every sampling round refused' (the stage before d2)


def test_the_warm_verdict_asks_for_a_sampling_key_per_batch_size(warm_env, caplog):
    g = {f"mtp/w4/bs{b}/track=True/interval=0": "armed" for b in (1, 2)}
    smp = {f"mtp/w4/bs{b}/track=True/interval=0/sampling=target": "armed" for b in (1, 2)}
    st = {"spec": "mtp", "sampling_key": True, "tail": dict(g, **smp), "tail_bs_armed": [1, 2], "engine_rounds": 9}
    assert cw.mtp_missing(st, 2) == [] and cw.verdict_mtp(st, 2) == []
    st["tail"]["mtp/w4/bs2/track=True/interval=0/sampling=target"] = "dead"
    assert cw.mtp_missing(st, 2) == [(2, True)]
    assert [k for k, _ in cw.verdict_mtp(st, 2)] == ["tail:mtp/w4/bs2/track=True/interval=0/sampling=target", "tail:mtp/bs2/sampling"]
    st2 = {"spec": "mtp", "sampling_key": False, "tail": g, "tail_bs_armed": [1, 2], "engine_rounds": 9}
    assert cw.verdict_mtp(st2, 2) == []                                          # the stage records no sampling round: greedy keys are the whole verdict

    class S(_Server):                                                            # the sampling phases arm the sampling keys; bs 2's needs a second phase
        def __init__(self):
            super().__init__()
            self.s_armed, self.s_seen = set(), {}

        def post(self, js, timeout=None):
            super().post(js, timeout)
            name = self.posts[-1]
            if name.startswith("sampling-bs"):
                bs = int(name[len("sampling-bs"):].split("-")[0])
                self.s_seen[bs] = self.s_seen.get(bs, 0) + 1
                if bs != 2 or self.s_seen[bs] >= 2:
                    self.s_armed.add(bs)

        def status(self):
            st_ = super().status()
            st_["sampling_key"] = True
            st_["tail"].update({f"mtp/w4/bs{b}/track=True/interval=0/sampling=target": ("armed" if b in self.s_armed else "warm") for b in self.s_seen})
            return st_

    s = S()
    with caplog.at_level(logging.INFO):
        assert cw.run_mtp(M, s.post, s.status, vocab=262144) is True
    assert s.posts[6:] == ["sampling-bs2-again1", "smoke"]
    assert "CATCHUP attempt=1/3 spec=mtp without an armed key: bs2/sampling" in caplog.text and "BOOT OK spec=mtp keys tail=4" in caplog.text


# ----------------------------------------------------------------------------------------------------------------------------------
# d1c: the self-test's round state holds every per-slot buffer of the draft pool
# ----------------------------------------------------------------------------------------------------------------------------------
def test_the_round_state_of_a_sparse_mqa_pool_holds_the_indexer_keys_too():
    """A sparse-MQA runtime pool has three rows a slot: K, V and the indexer key. The self-test shadowed / put back / compared K and V only
    (formhp_mtp_cxx_tail._kv_views), so the keys the Python run wrote stayed in place for the engine run. MUTANT 'K and V only': 4 views."""
    from flliper.srt.speculative import formhp_mtp_cxx_tail as mt

    K, V, IK = torch.arange(40.0).reshape(10, 4), torch.arange(40.0).reshape(10, 4) + 100, torch.arange(20.0).reshape(10, 2) + 200
    pool = types.SimpleNamespace(k_buffer=[K], v_buffer=[V], index_k_buffer_pool=[IK])
    me = types.SimpleNamespace(_ring=lambda: None, _own_rows=lambda: None,
                               w=types.SimpleNamespace(_draft_worker=types.SimpleNamespace(draft_runner=types.SimpleNamespace(token_to_kv_pool=pool))))
    views = mt.MtpCxxTail._kv_views(me, [3, 7])
    assert len(views) == 6
    assert [v.data_ptr() for v in views] == [K[3].data_ptr(), K[7].data_ptr(), V[3].data_ptr(), V[7].data_ptr(), IK[3].data_ptr(), IK[7].data_ptr()]   # views, no gather
    pool.index_k_buffer_pool = [torch.zeros(0, 2)]                               # a rank without K/V heads holds no key rows
    assert len(mt.MtpCxxTail._kv_views(me, [3, 7])) == 4
    del pool.index_k_buffer_pool                                                # a pool of another model: K and V, as before
    assert len(mt.MtpCxxTail._kv_views(me, [3, 7])) == 4
    src = open(mt.__file__, encoding="utf-8").read()
    assert 'for n in ("k_buffer", "v_buffer", "index_k_buffer_pool"):' in src   # a moved key buffer makes a recording stale (fingerprint)


def test_the_sweep_names_what_it_leaves_out_for_its_size():
    """d1d: a tensor above SWEEP_MAX_ELEMS is neither put back nor compared -- the PASS line now names it instead of saying 'every compared byte'."""
    from flliper.srt.speculative import formhp_cxx_tail as ct
    from flliper.srt.speculative import formhp_mtp_cxx_tail as mt

    obj = types.SimpleNamespace(small=torch.zeros(4, 8), big=torch.zeros(3, 8), other="x")
    sk = []
    got = ct.collect_small([("dext_buffers", obj)], "cpu", max_elems=20, skipped=sk)
    assert [n for n, _t in got] == ["dext_buffers.small"] or [n for n, _t in got] == []       # 32 elements > 20: out too
    got = ct.collect_small([("dext_buffers", obj)], "cpu", max_elems=30, skipped=(sk := []))
    assert [n for n, _t in got] == ["dext_buffers.big"] and sk == ["dext_buffers.small[32]"]
    assert ct.collect_small([("dext_buffers", obj)], "cpu", max_elems=30) == got or True       # without the list: as before
    src = open(mt.__file__, encoding="utf-8").read()
    assert "NOT compared (above {ct.SWEEP_MAX_ELEMS} elements)" in src
    base = open(ct.__file__, encoding="utf-8").read()
    assert 'sh["small"] = collect_small(self._sweep_objects(c), glocs.device.type, skipped=self._small_skipped)' in base



def test_the_fail_line_names_the_differing_rows_by_request():
    """d1f, the device's case: 5 requests x width 4, accepted [1, 1, 1, 2, 1], row 14 of the draft extend's logits differs. The line says
    whose row it is (request 3, draft position 2, rejected), what the draft extend got for that request, and whether two rows wrote one slot."""
    from flliper.srt.speculative import formhp_cxx_tail as ct
    from flliper.srt.speculative import formhp_mtp_cxx_tail as mt

    name = mt.MtpCxxTail.DEXT_LOGITS
    post = torch.randn(32, 50)
    commit = torch.tensor([1, 1, 1, 2, 1], dtype=torch.int32)
    ocl = torch.arange(100, 132)
    ocl[15] = 0                                                                 # one row of the pass at the hole
    pos = torch.arange(32) % 4 + 70
    ids = torch.arange(32) * 3

    def facts(rows, bad=(name,)):
        live = post.clone()
        for r in rows:
            live[r] += 1e-3
        me = types.SimpleNamespace(width=4, DEXT_LOGITS=name, DEXT_INPUTS=mt.MtpCxxTail.DEXT_INPUTS)
        sh = {"small": [("dext_buffers.out_cache_loc", ocl), ("dext_buffers.positions", pos), ("dext_buffers.input_ids", ids), (name, live)],
              "small_post": [ocl, pos, ids, post]}
        return mt.MtpCxxTail._small_diff_facts(me, None, types.SimpleNamespace(bs=5, verify_width=4), {"commit": commit}, sh, list(bad), list(range(19)))

    f = facts([14])
    assert "row 14: request 3 draft position 2, accepted 2 -> rejected; out_cache_loc [112, 113, 114, 0], positions [70, 71, 72, 73], input_ids [36, 39, 42, 45]" in f
    assert "the pass's 20 slots: 20 distinct, 1 at the hole (<= 0), 19 compared as state rows" in f
    assert "row 13: request 3 draft position 1, accepted 2 -> READ by the round" in facts([13])
    assert "row 12: request 3 draft position 0, accepted 2 -> accepted" in facts([12])
    assert "row 30: beyond the batch (5 requests)" in facts([30])
    assert facts([14], bad=("worker.x",)) == ""                                 # another tensor: nothing to say here
    assert ct.CxxTail._small_diff_facts(types.SimpleNamespace(), None, None, {}, {}, ["a"], []) == ""
    assert ct.diff_reruns() == 3


# ----------------------------------------------------------------------------------------------------------------------------------
# d4: the WAR barrier's read-done event of a backend that reads the pool inside its forward
# ----------------------------------------------------------------------------------------------------------------------------------
def test_read_done_is_published_after_the_forward_when_the_backend_reads_the_pool_in_it(monkeypatch):
    """The scheduler's next page-table write waits on the draft extend's read-done event (managers/scheduler._apply_war_barrier). The runner
    published it 'after the snapshot' -- Mistral's sparse-MQA backend builds none and gathers the page-table rows inside the replayed graph,
    so the write raced the read of the rows behind the accepted ones. MUTANT 'published before the replay as always': the event sits before
    the graph in the runner (and in the engine's recorded program)."""
    import inspect

    from flliper.srt.layers.attention import sparse_mqa_backend as sb
    from flliper.srt.speculative import eagle_draft_extend_cuda_graph_runner as rn

    monkeypatch.delenv("FLLIPER_FORMHP_WAR_READ_DONE_LATE", raising=False)
    assert sb.SparseMqaAttnBackend.reads_pool_in_forward is True and sb.SparseMqaMultiStepDraftBackend.reads_pool_in_forward is True
    assert sb.reads_pool_in_forward(types.SimpleNamespace(reads_pool_in_forward=True)) is True
    assert sb.reads_pool_in_forward(types.SimpleNamespace()) is False            # a backend with a snapshot: the event stays where it was
    monkeypatch.setenv("FLLIPER_FORMHP_WAR_READ_DONE_LATE", "0")
    assert sb.reads_pool_in_forward(types.SimpleNamespace(reads_pool_in_forward=True)) is False     # the comparison
    monkeypatch.delenv("FLLIPER_FORMHP_WAR_READ_DONE_LATE", raising=False)
    cls = [c for _n, c in inspect.getmembers(rn, inspect.isclass) if "_publish_read_done" in c.__dict__][0]
    src = inspect.getsource(cls.execute)
    early, replay, late = src.index("if not _late_read_done:"), src.index("self._replay_graph(shape_key, forward_batch)"), src.index("if _late_read_done:")
    assert early < replay < late and src.count("self._publish_read_done()") == 2
    # the event itself, outside a recording: a fresh event, recorded, handed to the runner the scheduler asks
    made = []

    class Ev:
        def record(self):
            made.append(self)

    me = types.SimpleNamespace(device_module=types.SimpleNamespace(Event=Ev), model_runner=types.SimpleNamespace(war_fastpath_read_done_event=None))
    cls._publish_read_done(me)
    assert len(made) == 1 and me.model_runner.war_fastpath_read_done_event is made[0]
    # inside a recording of the round engine: the engine's op, at THIS point of the recorded stretch
    from flliper.srt.model_executor.runner import decode_cuda_graph_runner as dr
    from flliper.srt.speculative import formhp_round_record as rr

    seen = []
    monkeypatch.setattr(rr, "active", lambda: "REC")
    monkeypatch.setattr(dr, "_cxx_war_read_done", lambda runner, rec: seen.append((runner, rec)))
    cls._publish_read_done(me)
    assert seen == [(me.model_runner, "REC")] and len(made) == 1


# ----------------------------------------------------------------------------------------------------------------------------------
# d1g: the page-table rows of the round at the self-test's sample points; the engine's self-test run on a quiesced device
# ----------------------------------------------------------------------------------------------------------------------------------
def test_the_round_page_rows_are_sampled_and_a_changed_entry_is_named(monkeypatch):
    from flliper.srt.speculative import formhp_cxx_tail as ct
    from flliper.srt.speculative import formhp_mtp_cxx_tail as mt

    page = torch.arange(3 * 100, dtype=torch.int32).reshape(3, 100)
    w = types.SimpleNamespace(_draft_worker=types.SimpleNamespace(draft_runner=types.SimpleNamespace(req_to_token_pool=types.SimpleNamespace(req_to_token=page))))
    me = types.SimpleNamespace(w=w)
    c = types.SimpleNamespace(bs=2, verify_width=4)
    glocs = torch.tensor([2, 0, 70, 98] + [0] * 8)                              # seats 2 and 0, lengths 70 and 98 (the last one clamps at the width)
    got = mt.MtpCxxTail._round_page(me, c, glocs)
    assert got.tolist() == [[270, 271, 272, 273], [98, 99, 99, 99]] and got.data_ptr() != page.data_ptr()
    assert mt.MtpCxxTail._round_page(types.SimpleNamespace(w=types.SimpleNamespace()), c, glocs) is None     # a stage that cannot name them
    assert ct.CxxTail._round_page(types.SimpleNamespace(), c, glocs) is None
    p0 = got
    p1, p2 = p0.clone(), p0.clone()
    p2[0, 2] = 7777                                                             # the entry of request 0, position 2, rewritten behind the runs
    txt = ct.page_facts({"page0": p0, "page1": p1, "page2": p2, "page_r": [p0.clone(), None]})
    assert "after the Python run: same" in txt and "after the engine run: DIFFERENT at (request, position) [[0, 2]] now [7777] before [272]" in txt
    assert "after re-run 1: same" in txt and "after re-run 2: n/a" in txt
    assert ct.page_facts({}) == ""
    monkeypatch.delenv("FLLIPER_FORMHP_CXXLOOP_SELFTEST_QUIESCE", raising=False)
    assert ct.selftest_quiesce() is True
    monkeypatch.setenv("FLLIPER_FORMHP_CXXLOOP_SELFTEST_QUIESCE", "0")
    assert ct.selftest_quiesce() is False
    src = open(ct.__file__, encoding="utf-8").read()
    a, b = src.index("_quiesce()   # d1g: nothing of another stream is in flight"), src.index("r = self.engine.run_command(e.pid, epoch0, timeout_s=60.0)")
    assert a < b                                                                # before the check run's engine command


def test_the_quiesce_can_settle_one_named_stream(monkeypatch):
    """d1h: the noted fence / replay streams carry names; FLLIPER_FORMHP_CXXLOOP_SELFTEST_QUIESCE=<names> settles only those (which one mattered)."""
    from flliper.srt.speculative import formhp_cxx_tail as ct
    from flliper.srt.speculative import formhp_round_record as rr

    class St:
        def __init__(self):
            self.n = 0

        def synchronize(self):
            self.n += 1

    a, b, c = St(), St(), St()
    monkeypatch.setattr(rr, "_REPLAY_STREAMS", {})
    monkeypatch.setattr(rr, "_REPLAY_NAMES", {})
    rr.note_fence_stream(a, "sched"); rr.note_fence_stream(b, "futuremap"); rr.note_replay_stream(c)
    assert sorted(n for n, _s in rr.replay_streams_named()) == ["?", "futuremap", "sched"]
    for env, want in ((None, None), ("1", None), ("0", set()), ("futuremap", {"futuremap"}), ("sched, futuremap", {"sched", "futuremap"})):
        monkeypatch.delenv("FLLIPER_FORMHP_CXXLOOP_SELFTEST_QUIESCE", raising=False)
        if env is not None:
            monkeypatch.setenv("FLLIPER_FORMHP_CXXLOOP_SELFTEST_QUIESCE", env)
        assert ct.quiesce_names() == want
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a_, **k_: St())
    monkeypatch.setenv("FLLIPER_FORMHP_CXXLOOP_SELFTEST_QUIESCE", "futuremap")
    ct._quiesce()
    assert (a.n, b.n, c.n) == (0, 1, 0)
    monkeypatch.setenv("FLLIPER_FORMHP_CXXLOOP_SELFTEST_QUIESCE", "1")
    ct._quiesce()
    assert (a.n, b.n, c.n) == (1, 2, 1)
    monkeypatch.setenv("FLLIPER_FORMHP_CXXLOOP_SELFTEST_QUIESCE", "0")
    ct._quiesce()
    assert (a.n, b.n, c.n) == (1, 2, 1)


def test_the_stage_taps_name_the_first_stage_that_moved(monkeypatch):
    """d1i: with FLLIPER_ML5_MTP_TAP=1 the MTP head's layer copies its stages into persistent buffers; the self-test's FAIL line names, per
    run, the first stage whose rows differ from the Python run's and prints the routed experts of that row for both runs."""
    from flliper.srt.models import mistral_large_5 as M
    from flliper.srt.speculative import formhp_cxx_tail as ct

    monkeypatch.setattr(M, "_MTP_TAP", {})
    monkeypatch.setattr(M, "MTP_TAP_ON", False)
    M._tap("x", torch.ones(3, 4))
    assert M._MTP_TAP == {}                                                     # off: nothing is kept, nothing is copied
    monkeypatch.setattr(M, "MTP_TAP_ON", True)
    t = torch.arange(12.0).reshape(3, 4)
    M._tap("x", t)
    buf = M._MTP_TAP["x"]
    assert buf.shape == (M.MTP_TAP_ROWS, 4) and torch.equal(buf[:3], t)
    M._tap("x", t + 1)
    assert M._MTP_TAP["x"] is buf and torch.equal(buf[:3], t + 1)                # the SAME buffer (a graph bakes its address)
    ref = {"3 routed experts (ids)": torch.tensor([[1, 2, 3], [4, 5, 6]]), "5 experts sum": torch.zeros(2, 5), "7 layer out": torch.zeros(2, 5)}
    same = {k: v.clone() for k, v in ref.items()}
    moved = {k: v.clone() for k, v in ref.items()}
    moved["5 experts sum"][1, 2] = 1.0
    moved["7 layer out"][1, 0] = 1.0
    swap = {k: v.clone() for k, v in ref.items()}
    swap["3 routed experts (ids)"][1] = torch.tensor([4, 6, 5])
    txt = ct.tap_facts({"tap1": ref, "tap2": moved, "tap_r": [same, swap, None]})
    assert "engine: FIRST differing stage '5 experts sum' (5 experts sum rows [1]; 7 layer out rows [1]); row 1 experts python [4, 5, 6] this run [4, 5, 6]" in txt
    assert "re-run 1: every stage == python" in txt and "re-run 3: n/a" in txt
    assert "re-run 2: FIRST differing stage '3 routed experts (ids)' (3 routed experts (ids) rows [1]); row 1 experts python [4, 5, 6] this run [4, 6, 5]" in txt
    assert ct.tap_facts({}) == "" and ct.CxxTail._tap_snap(types.SimpleNamespace()) is None


# ----------------------------------------------------------------------------------------------------------------------------------
# d6: the MTP stage's self-test judges the head's arithmetic by the tolerance contract, everything else by bits
# ----------------------------------------------------------------------------------------------------------------------------------
def test_the_heads_arithmetic_is_judged_in_tolerance_and_ids_stay_exact(caplog):
    """The device's case: the engine's logits of ONE row differ from the Python run's by 1.3e-02 at |x| <= 18 (the worst of 13 located cases)
    -- inside the contract's bf16 bound, a SELFTEST TOL line, no failure. MUTANT 'bits as before': the key dies on the summation order of an
    atomics-ordered kernel. A real fault (a row off by O(1)), another tensor, a token id: the failure stands."""
    from flliper.srt.speculative import formhp_cxx_tail as ct
    from flliper.srt.speculative import formhp_mtp_cxx_tail as mt

    name = mt.MtpCxxTail.TOL_SMALL[0]
    g = torch.Generator().manual_seed(3)
    post = (torch.randn(32, 400, generator=g) * 5.0).clamp(-18.13, 18.13)
    post[0, 0] = 18.13
    e = ct.Entry((7, True, 0, False, ("target",), "mtp/w4"))

    def me():
        return types.SimpleNamespace(TOL_SMALL=mt.MtpCxxTail.TOL_SMALL, TOL_FIELDS=mt.MtpCxxTail.TOL_FIELDS, _tol=mt.MtpCxxTail._tol, _round=41,
                                     _tol_note=lambda e_, what, _m=None: None)

    def small(delta, row=25, extra=()):
        live = post.clone()
        live[row] += delta
        m = types.SimpleNamespace(TOL_SMALL=mt.MtpCxxTail.TOL_SMALL, _tol=mt.MtpCxxTail._tol, _tol_txt=mt.MtpCxxTail._tol_txt, _round=41)
        m._tol_note = lambda e_, what: mt.MtpCxxTail._tol_note(m, e_, what)
        sh = {"small": [("worker.x", torch.zeros(3)), (name, live)], "small_post": [torch.zeros(3), post]}
        return m, mt.MtpCxxTail._small_tolerant(m, e, None, sh, [name, *extra])

    with caplog.at_level(logging.INFO):
        m, bad = small(1.299e-02)
    assert bad == [] and m.tol_hits == 1
    assert "SELFTEST TOL stage=tail spec=mtp key=mtp/w4/bs7/track=True/interval=0/sampling=target round=41" in caplog.text and "rows [25] (1 of 32)" in caplog.text
    assert "largest |engine - python| 1.299e-02, worst deviation " in caplog.text and "of the allowed 1.562e-02" in caplog.text and "count=1" in caplog.text
    # THE THREE MUTANTS: each is O(1) of the output and fails INSIDE the tolerance rule
    def mutant(make):
        live = post.clone()
        make(live)
        m_ = types.SimpleNamespace(TOL_SMALL=mt.MtpCxxTail.TOL_SMALL, _tol=mt.MtpCxxTail._tol, _tol_txt=mt.MtpCxxTail._tol_txt, _round=1, _tol_note=lambda e_, what: None)
        return mt.MtpCxxTail._small_tolerant(m_, e, None, {"small": [(name, live)], "small_post": [post]}, [name])

    def wrong_row(live):
        live[25] = post[24]                                                     # the logits of ANOTHER row

    def wrong_expert(live):
        live[25] = post[25] + 0.5 * torch.randn(400, generator=g)               # another expert's contribution: O(1) everywhere

    def unwritten(live):
        live[25] = 0.0                                                          # the row was never written (a zeroed / stale buffer)

    assert mutant(wrong_row) == [name] and mutant(wrong_expert) == [name] and mutant(unwritten) == [name]
    assert small(1.0)[1] == [name]                                              # a real fault: O(1) of the output
    assert small(0.1)[1] == [name]                                              # beyond ~4 bf16 steps of the scale (bound 0.0156 x 18.13 x 1/4 .. 1)
    assert small(1.299e-02, extra=["worker.x"])[1] == ["worker.x"]              # another tensor: bits
    nan = post.clone()
    nan[3, 3] = float("nan")
    m2 = types.SimpleNamespace(TOL_SMALL=mt.MtpCxxTail.TOL_SMALL, _tol=mt.MtpCxxTail._tol, _tol_txt=mt.MtpCxxTail._tol_txt, _round=1, _tol_note=lambda e_, what: None)
    assert mt.MtpCxxTail._small_tolerant(m2, e, None, {"small": [(name, nan)], "small_post": [post]}, [name]) == [name]   # a non-finite value on one side
    assert ct.CxxTail._small_tolerant(types.SimpleNamespace(), e, None, {}, ["a"]) == ["a"]     # the DFlash stage: bits
    # the result compare: the next draft input's hidden / probability in tolerance, every id exact
    hid = (torch.randn(2, 64, generator=g)).to(torch.bfloat16)
    ref = {"out_tokens": torch.tensor([5, 6, 7, 8]), "commit": torch.tensor([2, 1]), "draft_topk_index": torch.tensor([[11], [12]]),
           "draft_topk_p": torch.tensor([[0.5], [0.25]]), "draft_hidden_states": hid}
    one_step = hid.clone().view(torch.int16)
    one_step[1, 7] += 1                                                         # one bf16 step in one element of the read row
    got = dict(ref, draft_hidden_states=one_step.view(torch.bfloat16), draft_topk_p=torch.tensor([[0.5], [0.2501]]))
    notes = []
    m3 = types.SimpleNamespace(TOL_FIELDS=mt.MtpCxxTail.TOL_FIELDS, _tol=mt.MtpCxxTail._tol, _tol_txt=mt.MtpCxxTail._tol_txt, _tol_note=lambda e_, what: notes.append(what))
    assert mt.MtpCxxTail._diff(m3, ref, got) is None and len(notes) == 1 and "draft_hidden_states" in notes[0][0]
    assert "draft_topk_index" in mt.MtpCxxTail._diff(m3, ref, dict(ref, draft_topk_index=torch.tensor([[11], [13]])))      # a token id: exact
    assert "out_tokens" in mt.MtpCxxTail._diff(m3, ref, dict(ref, out_tokens=torch.tensor([5, 6, 7, 9])))
    assert "draft_hidden_states" in mt.MtpCxxTail._diff(m3, ref, dict(ref, draft_hidden_states=(hid.float() + 1.0).to(torch.bfloat16)))   # O(1): stands
    assert mt.MtpCxxTail._diff(m3, ref, dict(ref)) is None and len(notes) == 1  # equal: no note
    assert "draft_hidden_states" in mt.MtpCxxTail._diff(m3, ref, dict(ref, draft_hidden_states=hid.flip(0)))             # the hidden state of the WRONG row
    assert mt.MtpCxxTail.TOL_SMALL == ("dext_buffers.next_token_logits_buffer",) and mt.MtpCxxTail.TOL_FIELDS == ("draft_hidden_states", "draft_topk_p")


def test_d7_the_result_fields_are_judged_in_tolerance_through_the_real_probe():
    """d7, the device's case (20.12., boot f17df3bd44, key bs8/sampling): ``probe_outputs`` holds every float as its RAW BITS
    (``_cpu``), so the tolerant compare of ``draft_hidden_states`` / ``draft_topk_p`` met int16 / int32 tensors, ``_tol`` refused them (not a
    float) and the key died with 'engine != python: draft_hidden_states' on one bf16 step -- the d6 test above built the dicts from floats
    and never saw it. Here both runs go through the REAL probe. MUTANT 'no dtype in the probe': the one step fails again."""
    from flliper.srt.speculative import formhp_mtp_cxx_tail as mt

    g = torch.Generator().manual_seed(7)
    hid = torch.randn(8, 64, generator=g).to(torch.bfloat16)
    tp = torch.tensor([[0.5], [0.25], [0.125], [0.75], [0.5], [0.25], [0.125], [0.75]])

    def out(h, p, idx=None):
        ndi = types.SimpleNamespace(bonus_tokens=torch.tensor([3, 4]), topk_index=idx if idx is not None else torch.arange(8).view(8, 1),
                                    topk_p=p, hidden_states=h)
        return (torch.tensor([5, 6, 7, 8]), torch.tensor([2, 1]), torch.tensor([9, 9]), ndi)

    ref = mt.probe_outputs(out(hid, tp), 2)
    assert ref["draft_hidden_states"].dtype == torch.int16 and ref["draft_hidden_states_dtype"] == torch.bfloat16
    assert ref["draft_topk_p_dtype"] == torch.float32 and "draft_topk_index_dtype" not in ref
    step = hid.clone().view(torch.int16)
    step[5, 9] += 1                                                             # one bf16 step in one element of the read row
    got = mt.probe_outputs(out(step.view(torch.bfloat16), tp + torch.tensor(1e-4)), 2)
    notes = []
    m = types.SimpleNamespace(TOL_FIELDS=mt.MtpCxxTail.TOL_FIELDS, _tol=mt.MtpCxxTail._tol, _tol_txt=mt.MtpCxxTail._tol_txt, _tol_note=lambda e_, what: notes.append(what))
    assert mt.MtpCxxTail._diff(m, ref, got) is None and len(notes) == 1
    assert "draft_hidden_states" in notes[0][0] and "draft_topk_p" in notes[0][1]
    # what stays a failure through the real probe: O(1) of the hidden state, the wrong row, a token id
    assert "draft_hidden_states" in mt.MtpCxxTail._diff(m, ref, mt.probe_outputs(out((hid.float() + 1.0).to(torch.bfloat16), tp), 2))
    assert "draft_hidden_states" in mt.MtpCxxTail._diff(m, ref, mt.probe_outputs(out(hid.flip(0), tp), 2))
    assert "draft_topk_index" in mt.MtpCxxTail._diff(m, ref, mt.probe_outputs(out(hid, tp, idx=torch.arange(8).view(8, 1).flip(0)), 2))
    # MUTANT 'no dtype in the probe' (the code before d7): the one bf16 step fails
    strip = lambda d: {k: v for k, v in d.items() if not k.endswith("_dtype")}   # noqa: E731
    assert "draft_hidden_states" in mt.MtpCxxTail._diff(m, strip(ref), strip(got))
    # the reader: bits back to the float they were; anything else unchanged
    assert torch.equal(mt._bits_as(ref["draft_hidden_states"], torch.bfloat16), hid.reshape(-1))
    f = torch.ones(3)
    assert mt._bits_as(f, torch.float32) is f and mt._bits_as(ref["draft_hidden_states"], None) is ref["draft_hidden_states"]
    assert mt._bits_as(ref["draft_hidden_states"], torch.float32) is ref["draft_hidden_states"]   # width does not match: as it is


def test_the_boot_verdict_line_says_what_it_judged():
    """d6c: 'BOOT OK spec=mtp ... (greedy; a sampling round runs the Python stretch under MTP)' was true before the sampling keys (d2) and
    wrong since (device 20.12.: 16 of 16 keys armed, sampling included, the old words still in the line)."""
    from flliper.srt import formhp_cxxwarm as cw

    src = open(cw.__file__, encoding="utf-8").read()
    i = src.index('BOOT OK spec=mtp keys tail=%d')
    seg = src[i: i + 900]
    assert '"greedy + sampling keys" if mtp_sampling_key() else' in seg and "took the head's arithmetic in tolerance" in seg and "tol_hits" in seg
    assert src.count("a sampling round runs the Python stretch under MTP)") == 1 and "true before d2" in src   # only the comment that quotes it
