# SPDX-License-Identifier: Apache-2.0
"""FORMHP-SHORT-READ, the comparison row by row (speculative/formhp_short_read_check): it has to tell a way that is wrong from two ways that are only as far apart as the pass is from itself.

The world is the one of test_formhp_short_read_1223 with the servers' own forward batch and output head; a noisy card is one whose every forward disturbs the rows it computes, as the real one does (two equal runs of
the 95B name another first token in 13 to 16 rows of 100)."""
from __future__ import annotations

import os
import sys
import types

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_formhp_short_read_1223 as T  # noqa: E402
from test_formhp_short_read_1223 import _env, _lines, _real  # noqa: E402,F401

from flliper.srt.model_executor import forward_batch_info as FB  # noqa: E402
from flliper.srt.speculative import formhp_short_read as SR  # noqa: E402
from flliper.srt.speculative import formhp_short_read_check as CK  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=20, suite="base-a-test-cpu")
BLOCKS = pytest.mark.parametrize("block", [False, True], ids=["95B", "qwen"])


def _noisy(w, monkeypatch, much, rounds=1.0):
    """Every row of every forward is disturbed by ``much`` of its own size (the rounds' by ``rounds`` times that), another way each time."""
    g = torch.Generator().manual_seed(7)
    for name, times in (("prompt_pass", 1.0), ("window", rounds)):
        def f(batch, real=getattr(w.m, name), times=times):
            hid, _logits = real(batch)
            hid = hid + times * much * hid.norm(dim=1, keepdim=True) * torch.randn(hid.shape, dtype=hid.dtype, generator=g) / hid.shape[1] ** 0.5
            return hid, hid @ w.m.out if name == "window" else _logits
        monkeypatch.setattr(w.m, name, f)


def _ask(block, monkeypatch, caplog, much=0.0, rounds=1.0, rests=(300, 211, 128), wrong=None):
    """These rests, one after the other. -> the way's end, or None"""
    for k, n in enumerate(rests):
        w, b = _real(n, block, monkeypatch, check=str(9 + k), seed=k + 1)
        if much:
            _noisy(w, monkeypatch, much, rounds)
        if wrong is not None:
            wrong(w)
        with caplog.at_level("INFO"):
            res = SR.forward(w, b, w._target)
        if not much:                                                             # whatever the rounds did: the answer is the pass's
            m, b0 = T._world([n], 8, seed=k + 1)
            _hid, logits = m.prompt_pass(b0)
            assert torch.allclose(res.logits_output.next_token_logits, logits.float(), atol=1e-5) and torch.allclose(m.p.state, w.m.p.state, atol=1e-9) and torch.allclose(m.p.kv, w.m.p.kv, atol=1e-9)
    off, SR._RUN["off"] = SR._RUN["off"], None
    return off


@BLOCKS
@pytest.mark.parametrize("much", [0.02, 0.1, 0.5])
def test_noise_is_no_error(block, much, monkeypatch, caplog):
    """However much a card disturbs its rows -- the rounds no more than the pass: they go on. The measure is the pass itself, not a number somebody set."""
    assert _ask(block, monkeypatch, caplog, much) is None
    lines = _lines(caplog, "CHECK VERDICT")
    assert len(lines) == 3 and "all so far (639 rows)" in lines[-1] and not _lines(caplog, "OFF")
    (first, *_rest) = _lines(caplog, " CHECK again ")
    assert "another first choice in 0 of" not in first or much < 0.1             # (it IS noisy)


@BLOCKS
def test_rounds_noisier_than_the_pass_end(block, monkeypatch, caplog):
    off = _ask(block, monkeypatch, caplog, much=0.02, rounds=12.0)
    assert off is not None and "times as many other first choices" in off
    (said,) = _lines(caplog, "OFF until the next start: ")                       # named once, as an error; the prompts behind it take the pass
    assert CK.LIMIT_ENV in said and [r.levelname for r in caplog.records if r.getMessage() == said] == ["ERROR"] and len(_lines(caplog, "CHECK VERDICT")) == 1


WRONG = {"the state of the last row of the window": lambda mp, w: mp.setattr(SR, "_commit", lambda *a, real=SR._commit: real(a[0], a[1], [(i, d, 8) for i, d, _v in a[2]], *a[3:])),
         "the narrow window last": lambda mp, w: mp.setattr(SR, "windows", lambda lens, W: [[(0, k, min(W, lens[0] - k))] for k in range(0, lens[0] - W + 1, W)] + ([[(0, lens[0] - W, W)]] if lens[0] % W else [])),
         "rounds that begin without the prefix's state": lambda mp, w: setattr(w.target_worker.model_runner, "_maybe_execute_deferred_mamba_cow_and_clear", lambda fb: None),
         "tokens one place on": lambda mp, w: mp.setattr(w.m, "window", lambda win, real=w.m.window: setattr(win.spec_info, "draft_token", win.spec_info.draft_token.roll(1)) or real(win))}


@BLOCKS
@pytest.mark.parametrize("much, name", [(much, name) for name in WRONG for much in ((0.0, 0.02) if not name.startswith("the state") else (0.0,))])
def test_what_is_wrong_is_found(name, block, much, monkeypatch, caplog):
    """The mistakes this way can make, on a quiet card and on a noisy one: an ERROR, off until the next start -- and no answer was ever theirs. (The state of a row that is not there reaches a handful of rows in this
    small world, whose states forget at once: beside the noise of 300 rows nobody sees it. Row by row it stands in the file: the test below.)"""
    done = []
    off = _ask(block, monkeypatch, caplog, much, rests=(301, 211, 131), wrong=lambda w: done.append(1) or WRONG[name](monkeypatch, w) if name.startswith(("rounds", "tokens")) or not done else None)
    assert off is not None and ("is read where row" if name.startswith("the narrow") else "the rounds do not say what the pass says") in off, _lines(caplog, "VERDICT")


@BLOCKS
def test_the_file_says_where_two_ways_part(block, monkeypatch, caplog, tmp_path):
    """One wrong state behind the first round, on a noisy card: the rows in front of the border are as far from the pass as it is from itself, those behind it are not. Numbers only: no token of the prompt."""
    import json

    from flliper.srt import formhp_pf2b_switches as switches

    monkeypatch.setattr(switches, "path", lambda: str(tmp_path / "switches.json"))
    WRONG["the state of the last row of the window"](monkeypatch, None)
    _ask(block, monkeypatch, caplog, much=1e-4, rests=(85,))
    (name,) = os.listdir(tmp_path / "short-read-check")
    assert str(tmp_path / "short-read-check" / name) in _lines(caplog, "VERDICT")[0]
    f = json.load(open(tmp_path / "short-read-check" / name))
    assert set(f) == {"rows", "behind", "way", "borders", "verdict", "lead", "next", "ways"} and (f["rows"], f["behind"], f["borders"]) == ([85], [130], "0 5 13 21 29 37 45 53 61 69 77")
    r, a, two = (f["ways"][k] for k in ("rounds", "again", "pieces"))
    assert all(len(x[k]) == 85 for x in (r, a, two) for k in ("other", "under", "dlp", "hidden")) and len(r["kv"]) == 1 and len(r["kv"][0]) == 85 and len(r["states"]) == 1
    assert max(r["hidden"][:5]) < 1e-3 and min(r["hidden"][5:7]) > 1e-2 and max(a["hidden"]) < 1e-3 and max(two["hidden"]) < 1e-3


def test_the_limit_is_a_switch(monkeypatch):
    far, near = dict(rows=100, other=30, follow=99, dlp=9.9), dict(rows=100, other=10, follow=99, dlp=4.95)
    found = dict(rounds=far, again=near, pieces=near)
    assert CK.Verdict().add(found)[1] is None and CK.limit() == CK.LIMIT == 3.0      # (31 of 110: 2.82 times)
    monkeypatch.setenv(CK.LIMIT_ENV, "2.5")
    text, wrong = CK.Verdict().add(found)
    assert wrong == "this reading (100 rows): 2.82 times as many other first choices, log probs 1.98 times as far apart" and "(limit 2.5, together 1.25)" in text
    monkeypatch.setenv(CK.LIMIT_ENV, "0")
    assert CK.Verdict().add(found)[1] is None                                    # looked at, never ended
    monkeypatch.setenv(CK.LIMIT_ENV, "x")
    assert CK.limit() == CK.LIMIT


def test_what_one_reading_may_all_together_may_not():
    """The device, 24.12.: single readings up to 2.0 times, every series between 0.9 and 1.14. Twice as many other first choices in one reading is noise, in hundreds of rows it is not."""
    v, found = CK.Verdict(), dict(rounds=dict(rows=100, other=19, follow=99, dlp=5.0), again=dict(rows=100, other=9, follow=99, dlp=4.95))
    assert v.add(found)[1] is None and v.add(found)[1].startswith("all so far (200 rows): 2.00 times")
    calm = dict(rounds=dict(rows=100, other=11, follow=99, dlp=5.0), again=dict(rows=100, other=9, follow=99, dlp=4.95))
    v = CK.Verdict()
    assert not any(v.add(calm)[1] for _ in range(20))


def test_few_rows_say_nothing_alone_but_together(monkeypatch):
    monkeypatch.setenv(CK.LIMIT_ENV, "2")
    v, near = CK.Verdict(), dict(rows=40, other=2, follow=39, dlp=2.0)
    found = dict(rounds=dict(rows=40, other=20, follow=39, dlp=2.0), again=near)
    said = [v.add(found)[1] for _ in range(6)]
    assert said[:4] == [None] * 4 and all("all so far" in x for x in said[4:])   # 200 rows
    assert CK.Verdict().add(dict(rounds=near)) == ("this reading: nothing to measure by; all so far: nothing to measure by as the pass and itself (limit 2, together 1)", None)
    worse = dict(rounds=dict(rows=80, other=1, follow=79, dlp=float("nan")), again=dict(rows=80, other=1, follow=79, dlp=1.0))
    assert CK.Verdict().add(worse)[1] is not None                                # (a value that is no number is no agreement)


def test_the_measure_is_the_larger_of_the_passes_own_two():
    row = lambda other, dlp: [100.0, other, 99.0, dlp]  # noqa: E731
    assert CK.Verdict.ratio({"rounds": row(20, 9.9), "again": row(1, 0.99), "pieces": row(20, 9.9)}) == (1.0, 1.0)
    a, b = CK.Verdict.ratio({"rounds": row(20, 9.9), "again": row(1, 0.99)})
    assert abs(a - 0.21 / 0.02) < 1e-9 and abs(b - 0.101 / 0.011) < 1e-9


def test_a_row_against_a_row():
    nxt = torch.tensor([3, 1, 2, -1])
    p, x = CK.Rows(nxt), CK.Rows(nxt)
    lead = torch.tensor([[0.0, 5.0, 1.0, 0.0], [4.0, 3.5, 0.0, 0.0], [0.0, 0.0, 9.0, 0.0], [2.0, 0.0, 0.0, 1.0]])
    p.put(0, lead)
    x.put(2, lead[2:])
    x.put(0, lead[torch.tensor([1, 1])])                                         # row 0 says what row 1 says; in the order the rounds come
    a = CK.against(x.close(), p.close())
    lp = lead.log_softmax(-1)
    assert (a["rows"], a["other"], a["firm"], a["firm_rows"], a["follow"]) == (4, 1, 1, 2, 3)      # row 0: first choice 0 where the pass has 1, by 4
    assert abs(a["under_max"] - float(lp[0, 1] - lp[0, 0])) < 1e-6 and abs(a["dlp"] - float((lp[1, 3] - lp[0, 3]).abs())) < 1e-6 and a["dlp_mid"] == 0.0
    assert p.nxt.tolist() == CK.follows(torch.tensor([9, 3, 1, 2]), [4]).tolist() and CK.follows(torch.tensor([9, 3, 1, 2]), [1, 3]).tolist() == [-1, 1, 2, -1]
    for bad in ([(0, 2)], [(0, 2), (1, 3)], [(0, 2), (2, 1), (2, 2)]):           # a row nobody looked at, or twice
        r = CK.Rows(nxt)
        for at, n in bad:
            r.put(at, lead[:n])
        with pytest.raises(CK.Gap, match="read"):
            r.close()


def test_where_a_difference_sits():
    g = torch.Generator().manual_seed(3)
    p = torch.randn((40, 400), generator=g)
    x = p + 0.01 * torch.randn(p.shape, generator=g)
    a = CK.profile(x, p)
    assert abs(a["mid"] - 0.01) < 2e-3 and a["worst"] < 0.02 and len(a["blocks"]) == 5 and a["few"] < 0.05      # everywhere alike
    y = x.clone()
    y[17] += 3
    b = CK.profile(y, p)
    assert b["at"] == 17 and b["worst"] > 2 and abs(b["mid"] - a["mid"]) < 1e-3 and b["few"] < 0.05             # one row
    y = x.clone()
    y[:, 7] += 20
    c = CK.profile(y, p)
    assert c["mid"] > 0.5 and c["few"] > 0.99                                                                   # one channel, in every row
    y = x.clone()
    y[24:] += 1
    d = CK.profile(y, p)
    assert max(d["blocks"][:3]) < 0.02 and min(d["blocks"][3:]) > 0.5                                           # everything behind a border


@pytest.mark.parametrize("n, at", [(7, 0), (15, 0), (16, 8), (25, 8), (63, 24), (64, 32), (300, 144)])
def test_where_a_rest_is_cut(n, at):
    assert CK.cut(n) == at


def test_a_piece_is_a_pass_of_its_own(monkeypatch):
    """The server's own ForwardBatch from both pieces: their rows' tokens, places and cells are the whole pass's; only the first one takes the start state's copy."""
    w, b = _real(25, False, monkeypatch, keep=(0,))
    runner, make = w.target_worker.model_runner, FB.ForwardBatch.init_new
    import copy

    whole = make(copy.copy(b), runner)
    one, two = (make(CK.piece(b, x, y), runner) for x, y in ((0, 8), (8, 25)))
    for name in ("input_ids", "positions", "out_cache_loc"):
        assert torch.equal(torch.cat([getattr(one, name), getattr(two, name)]), getattr(whole, name)), name
    assert (one.seq_lens.tolist(), two.seq_lens.tolist()) == ([138], [155]) and (one.seq_lens_cpu.tolist(), two.seq_lens_cpu.tolist()) == ([138], [155]) and two.seq_lens_sum == 155
    assert (one.extend_prefix_lens.tolist(), two.extend_prefix_lens.tolist(), two.extend_seq_lens.tolist()) == ([130], [138], [17])
    assert one.mamba_cow_dst_indices.tolist() == [0] and two.mamba_cow_dst_indices is None and one.mamba_track_indices is None and two.mamba_track_indices is None
    assert b.mamba_cow_dst_indices.tolist() == [0] and b.mamba_track_indices is not None and b.extend_lens == [25] and b.capture_hidden_mode == FB.CaptureHiddenMode.FULL      # (the batch itself is as it was)


def test_a_head_that_is_not_called_once_is_named():
    lp = torch.nn.Identity()
    with CK.head_of(types.SimpleNamespace(logits_processor=lp)) as seen:
        lp(torch.zeros(1))
        lp(torch.zeros(1))
    lp(torch.zeros(1))                                                           # (the hook is gone)
    assert len(seen) == 2
    with pytest.raises(RuntimeError, match="called 2 times"):
        CK.rows_of(None, 0, None, seen, None)
