# SPDX-License-Identifier: Apache-2.0
"""DS41 BLOCK-TRACE: what a prompt's blocks leave for two readings to be held against each other. CPU only, the small model of test_deepseek_v41_ahead_1227."""
from __future__ import annotations

import glob
import os
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt.models import deepseek_v41_trace as TR  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402
from test_deepseek_v41_ahead_1227 import text_of  # noqa: E402
from test_deepseek_v41_keep_1227 import chat, toy  # noqa: E402,F401 -- fixtures
from test_deepseek_v41_step_1227 import torch_forms  # noqa: E402,F401 -- the kernels, by torch (Triton's interpreter takes minutes)

register_cpu_ci(est_time=60, suite="base-a-test-cpu")


@pytest.fixture(autouse=True)
def nothing_held():
    TR._FIRST.clear()
    yield
    TR._FIRST.clear()


OURS = "a measurement's own key"


def read(folder):
    return [dict(np.load(f)) for f in sorted(glob.glob(str(folder) + "/trace-*.npz"))]


def test_unset_nobody_listens(chat, monkeypatch, tmp_path):  # noqa: F811
    monkeypatch.delenv(TR.ENV, raising=False)
    x = chat()
    x.ask(text_of(90, 1), 3)
    assert x.s.text.tap is None and not read(tmp_path)


def test_two_readings_and_a_part_that_was_missing(chat, monkeypatch, tmp_path):  # noqa: F811
    """The same text twice says the same; with one block's experts giving back half of a row, only that row's answer differs where the experts and what they read are the same."""
    monkeypatch.setenv(TR.ENV, str(tmp_path))
    ids = text_of(90, 1)
    for bad in (False, False, True):
        x = chat()
        if bad:
            was = x.s.text.experts

            def experts(l, h, i, w, was=was):
                y = was(l, h, i, w).clone()
                if l == 3 and len(y) > 40:
                    y[40] *= 0.5
                return y

            monkeypatch.setattr(x.s.text, "experts", experts)
        x.ask(ids, 2, logprob=True)
        assert x.s.text.tap is None
    got = [d for d in read(tmp_path) if len(d["ids"]) == 90]
    assert len(got) == 3 and all(d["ids"].tolist() == ids and int(d["first"]) == 0 for d in got)
    a, b, c = got
    blocks = x.s.text.cfg.layers
    assert a["route"].shape == (blocks, 90, x.s.text.cfg.top_k) and a["x"].shape == (blocks, 90, TR.WIDTH) and (a["route"] >= 0).any()
    assert all(np.array_equal(a[k], b[k]) for k in ("route", "x", "y", "nx", "ny"))
    d = np.linalg.norm(a["y"] - c["y"], axis=-1) / np.maximum(np.linalg.norm(a["y"], axis=-1), 1e-9)
    assert np.array_equal(a["x"][:4], c["x"][:4]) and abs(d[3, 40] - 0.5) < 1e-3 and (np.delete(d[3], 40) == 0).all() and np.isclose(c["ny"][3, 40], a["ny"][3, 40] / 2)
    assert (np.linalg.norm(a["x"][4:, 40] - c["x"][4:, 40], axis=-1) > 0).any(), "and from there on the row is another one"


def test_the_short_rows_have_the_length_of_the_difference():
    t = TR.Trace.__new__(TR.Trace)
    t.map = None
    a = torch.randn((400, 5120), generator=torch.Generator().manual_seed(1))
    b = a + 0.1 * torch.randn((400, 5120), generator=torch.Generator().manual_seed(2))
    (pa, na), (pb, _nb) = t._short(a), t._short(b)
    r = (pa - pb).norm(dim=-1) / (a - b).norm(dim=-1)
    assert abs(float(r.mean()) - 1) < 0.02 and float(r.std()) < 0.12 and torch.allclose(na, a.norm(dim=-1))


@pytest.mark.parametrize("tokens,wanted", [(TR.MOST + 1, False), (10, True)])
def test_who_is_listened_to(monkeypatch, tmp_path, tokens, wanted):
    monkeypatch.setenv(TR.ENV, str(tmp_path))
    m = types.SimpleNamespace(host=True, text=types.SimpleNamespace(tap=None))
    t = TR.begin(m, tokens)
    assert (t is not None) is wanted
    if t is not None:
        assert TR.begin(m, tokens) is None, "somebody listens already"
        assert t.end(torch.arange(10), 5) is not None and m.text.tap is None


def test_a_piece_that_fails_leaves_nobody_listening(chat, monkeypatch, tmp_path):  # noqa: F811
    """What is gathered lies on the card: a server that lives on behind the failure must not go on gathering, and the next piece is traced again."""
    monkeypatch.setenv(TR.ENV, str(tmp_path))
    x, held = chat(), []
    was = x.s.text.experts

    def experts(l, h, i, w):
        held.append(x.s.text.tap.__self__)
        if l == 3:
            raise RuntimeError("no room")
        return was(l, h, i, w)

    monkeypatch.setattr(x.s.text, "experts", experts)
    with pytest.raises(RuntimeError, match="no room"):
        x.ask(text_of(90, 1), 2)
    assert x.s.text.tap is None and held and not held[-1].got and not read(tmp_path)
    monkeypatch.setattr(x.s.text, "experts", was)
    chat().ask(text_of(90, 1), 2)
    assert read(tmp_path)


def test_every_block_reads_the_first_readings_rows(chat, monkeypatch, tmp_path):  # noqa: F811
    """Experts that are a little different at every reading: two free readings go apart from block to block. Held, every block is given the same rows and chooses the same experts, and what differs is what that block did."""
    monkeypatch.setenv(TR.ENV, str(tmp_path))
    ids, n, own = text_of(90, 1), [0], []

    def reads(bad=None, key=None):
        x = chat()
        own.append(x.s.text.experts if not own else own[0])      # (the chats share their model)
        was, n[0] = own[0], n[0] + 1
        g = torch.Generator().manual_seed(n[0])

        def experts(l, h, i, w):
            y = was(l, h, i, w).float()
            y = y * (1 + 0.05 * torch.randn(y.shape, generator=g))
            if l == bad and len(y) > 40:
                y[40] *= 0.6
            return y

        monkeypatch.setattr(x.s.text, "experts", experts)
        x.ask(ids, 2, logprob=True, judged=False, key=key)
        assert x.s.text.tap is None
        return [d for d in read(tmp_path) if len(d["ids"]) == 90][-1]

    a, b = reads(), reads()
    assert int(a["held"]) == int(b["held"]) == 0 and not np.array_equal(a["x"][-1], b["x"][-1])
    monkeypatch.setenv(TR.HELD, "1")
    assert int(reads(key="1/a")["held"]) == 0, "a key anybody might have is none"
    monkeypatch.setenv(TR.HELD, OURS)
    assert int(reads()["held"]) == int(reads(key="somebody else's key, long")["held"]) == 0 and not TR._FIRST, "only the measurement's own requests, the first of them too"
    last = len(a["x"]) - 1
    a = reads(key=OURS + "/a")
    assert int(reads()["held"]) == 0, "the same text of somebody else is read as ever"
    b, c = reads(key=OURS + "/b"), reads(bad=last, key=OURS + "/c")
    assert [int(d["held"]) for d in (a, b, c)] == [1, 2, 2] and not any(len(d["fault"]) for d in (a, b, c))
    for d in (b, c):
        assert np.array_equal(a["x"], d["x"]) and np.array_equal(a["route"], d["route"]) and np.array_equal(a["nx"], d["nx"])
    far = lambda p, q: np.linalg.norm(p["y"] - q["y"], axis=-1) / np.maximum(p["ny"], 1e-9)  # noqa: E731
    assert 0 < far(a, b).max() < 0.2 and far(a, c)[last, 40] > 0.25 and np.delete(far(a, c)[last], 40).max() < 0.2
    monkeypatch.delenv(TR.HELD)
    d = reads(key=OURS + "/d")
    assert int(d["held"]) == 0 and not TR._FIRST, "off: the rows are let go"


def test_rows_that_do_not_match_are_not_given(monkeypatch, tmp_path):
    monkeypatch.setenv(TR.ENV, str(tmp_path))
    monkeypatch.setenv(TR.HELD, OURS)
    m, ids = types.SimpleNamespace(host=True, text=types.SimpleNamespace(tap=None)), torch.arange(10)
    x = torch.randn(10, 8)

    def passes(cuts, rows, first=0, key=OURS):
        out = []
        with TR.over(m, ids, first, types.SimpleNamespace(extra_key=key)):
            for a, b in cuts:
                y = m.text.tap("read", 0, rows[a:b])
                at = m.text.tap("route", 0, torch.zeros((b - a, 2)))
                m.text.tap("rows", 0, (at, rows[a:b] if y is None else y))
                out.append(y)
        return out, int(read(tmp_path)[-1]["held"])

    assert passes([(0, 10)], x) == ([None], 1)
    out, held = passes([(0, 4), (4, 10)], x + 1)                 # (another cut of the block's rows gets the same rows)
    assert held == 2 and torch.equal(torch.cat(out), x)
    assert passes([(0, 10)], x, first=10) == ([None], 0), "another place"
    assert passes([(0, 10)], x, key=None) == passes([(0, 10)], x, key="else") == ([None], 0), "somebody else"
    assert passes([(0, 6)], x)[1] == -1, "not all of them"
    assert passes([(0, 10), (0, 1)], x)[1] == -1, "more than there were"


def test_a_part_left_out_on_purpose_shows_in_its_block_and_no_other(chat, monkeypatch, tmp_path, caplog):  # noqa: F811
    """The test of the test: one card's part of one block's sum missing, or half of it, in one held reading. Nobody without the measurement's key can ask for it, nor can the reading the others are given."""
    monkeypatch.setenv(TR.ENV, str(tmp_path))
    monkeypatch.setenv(TR.HELD, OURS)
    ids, blocks = text_of(90, 1), chat().s.text.cfg.layers
    tiers = np.random.default_rng(1).integers(0, 3, (blocks, 4096)).astype(np.int8)
    monkeypatch.setattr(TR, "_tiers", lambda: tiers)

    def reads(key):
        chat().ask(ids, 2, logprob=True, judged=False, key=key)
        return [d for d in read(tmp_path) if len(d["ids"]) == 90][-1]

    a = reads(OURS + "/fault=4:1:0/a")
    assert int(a["held"]) == 1 and not len(a["fault"]), "not in the first one"
    assert not len(reads("else/fault=4:1:0")["fault"]) and "ON PURPOSE" not in caplog.text
    b = reads(OURS + "/b")
    assert np.array_equal(a["y"], b["y"])
    for key, factor in (("/fault=4:1:0/c", 0.0), ("/fault=4:1:0.5/d", 0.5)):
        c = reads(OURS + key)
        hit = (tiers[4][a["route"][4]] == 1).any(-1)
        assert c["fault"].tolist() == [4, 1, factor, hit.sum()] and hit.any() and "FAULT ON PURPOSE" in caplog.text
        other = (a["y"] != c["y"]).any(-1)
        assert np.array_equal(other[4], hit) and not np.delete(other, 4, 0).any() and np.array_equal(a["x"], c["x"]) and np.array_equal(a["route"], c["route"])
    assert not len(reads(OURS + "/e")["fault"]), "one reading, not the next"
