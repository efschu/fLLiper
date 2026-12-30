# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1's Engram rows of a prompt (models/deepseek_v41.Engram): 48 rows a token out of two tables of some 100 GB on the drive, codes and scales, and block 1 stands there until its half has come.

  * the rows of the piece behind this one are read while this one runs: the next piece asks the drive for nothing;
  * they are looked up by their number in the table: a piece that is cut elsewhere, begins elsewhere or is wider than was foreseen gets the rows of its own tokens, whatever was read;
  * a row that came too late, or whose read failed, is read when the piece asks, as before;
  * they are one piece's distinct rows and no more, and their memory goes back with the piece they were read for, with the request, or after a while when nobody comes for them;
  * of a piece in two ranges block 1's rows go out first, for both of them, then block 14's, which are wanted much later.
"""

from __future__ import annotations

import gc
import json
import os
import struct
import threading
import time
import types
import weakref

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import pytest
import torch

from flliper.srt.models import deepseek_v41 as D
from flliper.srt.models import deepseek_v41_server as S

BLOCKS, HEADS, DIM, VOCAB = (1, 14), 8, 64, 500


def _settings():
    e = dict(engram_max_ngram_size=4, engram_n_heads=HEADS, engram_head_dim=DIM, engram_pad_token_id=0, engram_vocab_size=4000, engram_compressed_vocab_size=VOCAB)
    seen, rows = set(), []
    for _ in BLOCKS:
        total = 0
        for _ in range(e["engram_max_ngram_size"] - 1):
            cur = e["engram_vocab_size"] - 1
            for _ in range(HEADS):
                cur += 1
                while cur in seen or not D._is_prime(cur):
                    cur += 1
                seen.add(cur)
                total += cur
        rows.append(total)
    return {**e, "engram_num_embeddings": rows}


@pytest.fixture()
def engram(tmp_path):
    """Both tables in one small file each, as the checkpoint has them. Every row is another one: a row in the wrong place is seen."""
    e, rng, names = _settings(), np.random.default_rng(1), {}
    for l, n in zip(BLOCKS, e["engram_num_embeddings"]):
        base, file = f"model.layers.{l}.engram.embedding.", f"part-{l}.safetensors"
        codes = rng.integers(0, 0x7F, size=(n, DIM), dtype=np.uint8) | (rng.integers(0, 2, size=(n, DIM), dtype=np.uint8) << 7)
        scales = rng.integers(120, 134, size=(n, DIM // 32), dtype=np.uint8)
        head = json.dumps({base + "weight": {"dtype": "F8_E4M3", "shape": [n, DIM], "data_offsets": [0, codes.size]},
                           base + "scale": {"dtype": "F8_E8M0", "shape": [n, DIM // 32], "data_offsets": [codes.size, codes.size + scales.size]}}).encode()
        (tmp_path / file).write_bytes(struct.pack("<Q", len(head)) + head + codes.tobytes() + scales.tobytes())
        names |= {base + "weight": file, base + "scale": file}
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": names}))
    eng = D.Engram(types.SimpleNamespace(engram=e, engram_layers=BLOCKS), list(range(VOCAB)), str(tmp_path), "cpu")
    yield eng
    _idle()
    for t in eng.table.values():
        for r in t.bulk or ():
            r.close()


def _idle():
    """Both of the readers' threads are through with what they were given, and with what that gave them in turn."""
    for _ in range(3):
        both = threading.Barrier(2)
        for f in [D._readers().submit(both.wait, 60) for _ in range(2)]:
            f.result(60)


def _bulk_or_skip(eng):
    if not all(t._open_bulk() for t in eng.table.values()):
        pytest.skip("no native reader here (no compiler, or a file system that refuses O_DIRECT)")


def _text(n, seed):
    return torch.from_numpy(np.random.default_rng(seed).integers(1, VOCAB, size=n))


class _Drive:
    """What the drive is asked for: rows a call."""

    def __init__(self, monkeypatch):
        self.rows, gather = [], D._Fp8Table._gather
        monkeypatch.setattr(D._Fp8Table, "_gather", lambda t, reader, at, w, rows, out=None: (self.rows.append(len(rows)), gather(t, reader, at, w, rows, out))[1])

    def take(self):
        n, self.rows = sum(self.rows), []
        return n


def _piece(eng, text, a, e, st, ahead=None, ranges=1):
    """The rows a piece a .. e of the text gets, against a plain read of its own tokens' rows."""
    h = eng.hashes(text[a:e], st)
    cut = [round(i * (e - a) / ranges) for i in range(ranges + 1)]
    asked = eng.ask_all([h[x:y] for x, y in zip(cut, cut[1:])], ahead)
    for i, l in enumerate(BLOCKS):
        got = torch.cat([eng.table[l].load(part[i], "cpu")(0, int(part[i].shape[0])) for part in asked])
        assert torch.equal(got, eng.table[l].read(h[:, i])), f"block {l}, tokens {a} to {e}"


def test_the_next_piece_asks_the_drive_for_nothing(engram, monkeypatch):
    _bulk_or_skip(engram)
    drive, text, st, ahead, cut = _Drive(monkeypatch), _text(2100, 3), types.SimpleNamespace(ngram=None), None, [0, 700, 1400, 2100]
    for a, e in zip(cut, cut[1:]):
        _piece(engram, text, a, e, st, ahead, ranges=2)
        assert (drive.take() == 0) == (a > 0)                                                        # all of it had come while the piece before it ran
        ahead = D.Ahead.of(engram, text[e: e + 700], st.ngram)
        _idle()
        drive.take()


@pytest.mark.parametrize("a,e", [(700, 1100), (700, 1900), (900, 1300), (640, 1500), (1500, 2100)])
def test_a_piece_that_is_cut_otherwise_gets_the_rows_of_its_own_tokens(engram, monkeypatch, a, e):
    """The rows of the tokens 700 .. 1 400 were read ahead. Then the piece is narrower, wider, begins later or earlier, or has nothing to do with them."""
    _bulk_or_skip(engram)
    drive, text, st = _Drive(monkeypatch), _text(2100, 4), types.SimpleNamespace(ngram=None)
    engram.hashes(text[:700], st)
    ahead = D.Ahead.of(engram, text[700:1400], st.ngram)
    _idle()
    drive.take()
    st = types.SimpleNamespace(ngram=None)
    engram.hashes(text[:a], st)
    _piece(engram, text, a, e, st, ahead)
    inside = max(0, min(e, 1400) - max(a, 700))
    all_of_it = (e - a) * 3 * HEADS * 2 * 2
    assert drive.take() <= all_of_it - inside * 3 * HEADS * 2 * 2                                     # and none of those that were there is read again


@pytest.mark.parametrize("fails", [0, 1, 3])
def test_what_came_too_late_or_not_at_all_is_read_when_the_piece_asks(engram, monkeypatch, caplog, fails):
    """``fails`` calls go well, then the drive gives an error; for every reader."""
    _bulk_or_skip(engram)
    monkeypatch.setattr(D, "BULK_ROWS", 512)
    text, st, gather, calls, broken = _text(1400, 5), types.SimpleNamespace(ngram=None), D._Fp8Table._gather, {}, [True]

    def some(t, reader, at, w, rows, out=None):
        if broken[0]:
            calls[id(reader)] = calls.get(id(reader), 0) + 1
            if calls[id(reader)] > fails:
                out[:] = 0xAA                                                                        # (it had begun to write)
                raise OSError(5, "Engram table read")
        return gather(t, reader, at, w, rows, out)

    monkeypatch.setattr(D._Fp8Table, "_gather", some)
    engram.hashes(text[:700], st)
    ahead = D.Ahead.of(engram, text[700:], st.ngram)
    _idle()
    assert [c.upto for c in ahead.table.values()] == [[512 * fails] * 2] * 2 and "were read ahead (OSError" in caplog.text
    broken[0] = False
    _piece(engram, text, 700, 1400, st, ahead)


def test_the_piece_does_not_wait_for_what_is_still_under_way(engram, monkeypatch):
    """It takes what has come and reads the rest; the reading ahead ends with the call under way."""
    _bulk_or_skip(engram)
    monkeypatch.setattr(D, "BULK_ROWS", 64)
    text, st, gather, calls = _text(4000, 9), types.SimpleNamespace(ngram=None), D._Fp8Table._gather, []
    ahead = [None]

    def slow(t, reader, at, w, rows, out=None):
        calls.append(len(rows))
        if len(calls) == 6 and ahead[0] is not None:
            ahead[0].over = True                                                                      # (what ask_all does first)
        return gather(t, reader, at, w, rows, out)

    monkeypatch.setattr(D._Fp8Table, "_gather", slow)
    ahead[0] = D.Ahead.of(engram, text, None)
    _idle()
    assert 6 <= len(calls) <= 7                                                                       # of some two thousand
    _piece(engram, text, 0, 1000, st, ahead[0])


def test_its_memory_is_one_pieces_and_goes_back(engram, monkeypatch):
    _bulk_or_skip(engram)
    text, st = _text(1400, 6), D.V41State()
    me = types.SimpleNamespace(engram=engram)
    engram.hashes(text[:700], st)
    D.V41Text._ahead(me, text[700:], st)
    _idle()
    h = engram.hashes(text[700:], types.SimpleNamespace(ngram=st.ngram)).numpy()
    held = [d for c in st.ahead.table.values() for d in c.data]
    assert sum(d.nbytes for d in held) == sum(len(np.unique(h[:, i])) for i in range(2)) * (DIM + DIM // 32)
    maps, gone = [weakref.ref(c) for c in st.ahead.table.values()], weakref.ref(st.ahead)
    del held
    ahead, st.ahead = st.ahead, None                                                                  # (what ``rows`` does; the prompt's last piece reads nothing ahead)
    _piece(engram, text, 700, 1400, st, ahead)
    ahead = None
    _idle()
    gc.collect()
    assert gone() is None and all(m() is None for m in maps)

    if D.Ahead._sweeper is not None:                                                                   # (the look that was set for the usual time)
        D.Ahead._sweeper.cancel()
        monkeypatch.setattr(D.Ahead, "_sweeper", None)
    monkeypatch.setattr(D.Ahead, "KEEP_S", 0.2)                                                        # a request that was given up: nobody comes, its state stays in the slot
    D.V41Text._ahead(me, text[700:], st)
    end = time.monotonic() + 10
    while (st.ahead.table or not st.ahead.over) and time.monotonic() < end:
        time.sleep(0.02)
    assert not st.ahead.table and st.ahead.over
    while D.Ahead._sweeper is not None and time.monotonic() < end:
        time.sleep(0.02)
    assert D.Ahead._sweeper is None                                                                    # and nobody looks any more


def test_block_1_goes_out_first_for_every_range(engram, monkeypatch):
    said = []
    monkeypatch.setattr(D._Fp8Table, "ask", lambda self, rows, came=None: said.append((next(l for l, t in engram.table.items() if t is self), int(rows.shape[0]))))
    h = engram.hashes(_text(100, 7), types.SimpleNamespace(ngram=None))
    asked = engram.ask_all([h[:30], h[30:]])
    assert said == [(1, 30), (1, 70), (14, 30), (14, 70)]
    assert [[tuple(r.shape) for r in part] for part in asked] == [[(30, 3 * HEADS)] * 2, [(70, 3 * HEADS)] * 2]
    said.clear()
    assert engram.ask(h)[1].shape[0] == 100 and said == [(1, 100), (14, 100)]


@pytest.mark.parametrize("a,e,known", [(700, 1400, True), (700, 1390, None), (700, 900, False), (700, 1900, False), (701, 1400, False)])
def test_what_was_foreseen_goes_over_as_it_came(engram, monkeypatch, a, e, known):
    """The rows of the tokens 700 .. 1 400 were read ahead with their places. The piece that has these very tokens searches and copies nothing on the host; any other one gets its own rows the way it always did."""
    _bulk_or_skip(engram)
    text, st, looked = _text(2100, 9), types.SimpleNamespace(ngram=None), []
    text[1000:1100] = text[900:1000]                                                                    # (some rows are asked for twice: fewer of them than tokens' places)
    engram.hashes(text[:700], st)
    gram = None if st.ngram is None else st.ngram.clone()
    ahead = D.Ahead.of(engram, text[700:1400], gram, places=True)
    _idle()
    assert all(c.at is not None and len(c.rows) < len(c.asked) == len(c.at) for c in ahead.table.values())
    monkeypatch.setattr(D._Came, "look", lambda c, k, rows, look=D._Came.look: (looked.append(len(rows)), look(c, k, rows))[1])
    if a > 700:
        engram.hashes(text[700:a], st)
    sizes = {l: (len(c.rows), len(c.asked) // 700 * (e - a)) for l, c in ahead.table.items()}
    _piece(engram, text, a, e, st, ahead)
    if known is None:                                                                                   # a little narrower: whole if the card gets no more than the piece's rows
        known = all(have <= rows for have, rows in sizes.values())
    assert (not looked) == known


def test_what_has_not_all_come_is_looked_up(engram):
    _bulk_or_skip(engram)
    ahead = D.Ahead.of(engram, _text(800, 4), None, places=True)
    _idle()
    c = ahead.table[BLOCKS[0]]
    assert np.array_equal(c.rows[np.concatenate(c.whole([c.asked]))], c.asked)
    cut = [c.asked[:4000], c.asked[4000:9000], c.asked[9000:]]                                           # a piece's ranges, one behind the other
    assert [len(at) for at in c.whole(cut)] == [len(p) for p in cut] and np.array_equal(c.rows[np.concatenate(c.whole(cut))], c.asked)
    assert c.whole([cut[0], cut[2]]) is None and c.whole([cut[1], cut[0], cut[2]]) is None               # one is missing, or they stand otherwise
    c.upto[1] -= 1
    assert c.whole([c.asked]) is None                                                                   # one scale is missing
    c.upto[1] += 1
    assert c.whole([c.asked[: len(c.rows) - 1]]) is None                                                # more has come than the piece has rows
    plain = D.Ahead.of(engram, _text(800, 4), None)
    _idle()
    assert plain.table[BLOCKS[0]].at is None and plain.table[BLOCKS[0]].whole([c.asked]) is None          # in front of a prompt's first piece nobody sorts out places


@pytest.mark.parametrize("ranges", [2, 3])
def test_a_pieces_ranges_share_what_came(engram, monkeypatch, ranges):
    """A pass that runs as ranges: nothing is searched for any of them, the rows go over once, and nothing of them stays with the tables; not where the pass fails between two ranges either."""
    _bulk_or_skip(engram)
    text, went = _text(1400, 12), []
    monkeypatch.setattr(D._Came, "look", lambda *a: pytest.fail("searched"))
    monkeypatch.setattr(D._Came, "on", lambda c, *a, on=D._Came.on: (went.append(c.card is None), on(c, *a))[1])
    for fails in (False, True):
        st = types.SimpleNamespace(ngram=None)
        engram.hashes(text[:700], st)
        ahead = D.Ahead.of(engram, text[700:], st.ngram, places=True)
        _idle()
        gone = [weakref.ref(c) for c in ahead.table.values()]
        went.clear()
        if fails:
            h = engram.hashes(text[700:], st)
            asked = engram.ask_all([h[:300], h[300:]], ahead)
            engram.table[BLOCKS[0]].load(asked[0][0], "cpu")
            engram.forget(asked)
        else:
            _piece(engram, text, 700, 1400, st, ahead, ranges=ranges)
            assert went == [True, *[False] * (ranges - 1)] * len(BLOCKS)
        ahead = asked = None
        gc.collect()
        assert not any(t.under_way for t in engram.table.values()) and not any(c() for c in gone)


def test_who_says_what_comes(monkeypatch):
    """The server knows the prompt behind the piece, and says as much of it as the piece itself has; nothing for a few tokens, behind the prompt's end or when switched off."""
    coming = S.DeepseekV41ForCausalLM._coming
    req = types.SimpleNamespace(origin_input_ids=list(range(5000)))
    assert coming([req], 3000, 1000).tolist() == list(range(3000, 4000)) and coming([req], 4900, 1000).tolist() == list(range(4900, 5000))
    assert coming([req], 4990, 1000) is None and coming([req], 5000, 1000) is None and coming([], 0, 100) is None and coming([types.SimpleNamespace()], 0, 100) is None
    monkeypatch.setattr(D, "AHEAD", False)
    assert coming([req], 3000, 1000) is None
    monkeypatch.setattr(D.Ahead, "of", lambda *a, **k: pytest.fail("read ahead"))
    st = D.V41State()
    D.V41Text._ahead(types.SimpleNamespace(engram=object()), _text(100, 1), st)
    monkeypatch.setattr(D, "AHEAD", True)
    D.V41Text._ahead(types.SimpleNamespace(engram=object()), _text(8, 1), st), D.V41Text._ahead(types.SimpleNamespace(engram=object()), None, st), D.V41Text._ahead(types.SimpleNamespace(engram=None), _text(100, 1), st)
    assert st.ahead is None and "ahead" not in D.V41State.__dataclass_fields__


def test_a_prompts_first_piece_is_read_ahead_while_the_pass_is_made_ready(engram, monkeypatch):
    """The scheduler has built the pass; its lent rows are on their way back. The piece's own rows go out, once: not for one the piece before it has asked for, nor for a few tokens."""
    _bulk_or_skip(engram)
    drive, text = _Drive(monkeypatch), _text(2000, 8)
    me = types.SimpleNamespace(text=types.SimpleNamespace(engram=engram))
    req = lambda a, e: types.SimpleNamespace(origin_input_ids=text.tolist(), extend_range=types.SimpleNamespace(start=a, end=e))      # noqa: E731
    first, cached, short = req(0, 900), req(700, 1500), req(0, 8)
    S.DeepseekV41ForCausalLM.pass_comes(me, [first, cached, short])
    _idle()
    drive.take()
    assert not hasattr(short, "ds41_ahead")
    for r, a, e in ((first, 0, 900), (cached, 700, 1500)):                                            # (the second one begins behind what a cache kept)
        st = types.SimpleNamespace(ngram=None)
        engram.hashes(text[:a], st) if a else None
        assert (engram.behind(r.origin_input_ids, a) is None) if not a else torch.equal(engram.behind(r.origin_input_ids, a), st.ngram)
        _piece(engram, text, a, e, st, r.__dict__.pop("ds41_ahead"))
        assert drive.take() == 0
    assert engram.behind([5], 1).tolist() == [engram.pad, engram.pad, int(engram.map[5])]
    first.extend_range = types.SimpleNamespace(start=900, end=1800)
    assert S.DeepseekV41ForCausalLM._coming([first], 900, 900).tolist() == text[900:1800].tolist()
    S.DeepseekV41ForCausalLM.pass_comes(me, [first])
    assert not hasattr(first, "ds41_ahead")
    first.extend_range = types.SimpleNamespace(start=1200, end=1900)                                  # wide pieces are past this pass's beginning: they have asked for what comes behind them
    me.middle = types.SimpleNamespace(req=first, st=types.SimpleNamespace(pos=1600))
    S.DeepseekV41ForCausalLM.pass_comes(me, [first])
    assert not hasattr(first, "ds41_ahead")
    for middle in (types.SimpleNamespace(req=cached, st=types.SimpleNamespace(pos=1600)), types.SimpleNamespace(req=first, st=None), types.SimpleNamespace(req=first, st=types.SimpleNamespace(pos=1200))):
        me.middle = middle                                                                            # (another prompt's, none yet, not that far: the pass reads its own)
        middle.reach = lambda first, whole: 0
        S.DeepseekV41ForCausalLM.pass_comes(me, [first])
        assert first.__dict__.pop("ds41_ahead") is not None
    again = types.SimpleNamespace(origin_input_ids=text[:700].tolist(), output_ids=text[700:].tolist(), extend_range=types.SimpleNamespace(start=500, end=1500))          # an answer that had to wait, read anew
    me.middle = None
    drive.take()
    S.DeepseekV41ForCausalLM.pass_comes(me, [again])
    _idle()
    drive.take()
    st = types.SimpleNamespace(ngram=None)
    engram.hashes(text[:500], st)
    _piece(engram, text, 500, 1500, st, again.__dict__.pop("ds41_ahead"))
    assert drive.take() == 0                                                                          # (with what it has said: nothing is read twice)
    assert S.DeepseekV41ForCausalLM._coming([again], 600, 900).tolist() == text[600:1500].tolist()
    drive.take(), _idle()
    whole = req(0, 700)
    me.middle = types.SimpleNamespace(req=None, st=None, reach=lambda first, whole: 1600)             # a wide piece comes: it goes on beyond the pass, and so does the reading
    S.DeepseekV41ForCausalLM.pass_comes(me, [whole])
    _idle()
    drive.take()
    _piece(engram, text, 0, 1600, types.SimpleNamespace(ngram=None), whole.__dict__.pop("ds41_ahead"))
    assert drive.take() == 0
    monkeypatch.setattr(D, "AHEAD", False)
    S.DeepseekV41ForCausalLM.pass_comes(me, [cached]), S.DeepseekV41ForCausalLM.pass_comes(types.SimpleNamespace(text=None), [cached])
    assert not hasattr(cached, "ds41_ahead")


def test_the_scheduler_tells_the_model_in_front_of_what_it_waits_for(monkeypatch, caplog):
    """Before the lent rows go back; a model without such a thing, or one that fails, changes nothing."""
    from flliper.srt import formhp_scheduler_hooks as H

    said, reqs = [], [object()]
    for name in ("_lend_before_prefill", "_partner_lend_before_prefill", "_sweep_before_prefill"):
        monkeypatch.setattr(H, name, lambda *a, n=name: said.append(n))
    monkeypatch.setattr(H, "_handback_pre_run_body", lambda self, batch: "done")
    batch = lambda extend: types.SimpleNamespace(reqs=reqs, forward_mode=types.SimpleNamespace(is_extend=lambda: extend, is_target_verify=lambda: False))      # noqa: E731
    sched = lambda model: types.SimpleNamespace(tp_worker=types.SimpleNamespace(model_runner=types.SimpleNamespace(model=model)))      # noqa: E731
    H.handback_pre_run(sched(types.SimpleNamespace(pass_comes=lambda r: said.append(r))), batch(True))
    assert said == [reqs, "_lend_before_prefill", "_partner_lend_before_prefill", "_sweep_before_prefill"]
    said.clear()
    assert H.handback_pre_run(sched(types.SimpleNamespace(pass_comes=lambda r: said.append(r))), batch(False)) == "done" and reqs not in said
    said.clear()
    monkeypatch.setattr(H, "_PASS_COMES_SAID", [False])
    for model in (object(), types.SimpleNamespace(pass_comes=lambda r: 1 / 0), types.SimpleNamespace(pass_comes=lambda r: 1 / 0)):
        assert H.handback_pre_run(sched(model), batch(True)) == "done"
    assert said == ["_lend_before_prefill", "_partner_lend_before_prefill", "_sweep_before_prefill"] * 3 and caplog.text.count("was not told of the coming pass") == 1


def test_the_scheduler_asks_the_model_to_get_ready_behind_what_it_waits_for(monkeypatch, caplog):
    """The very last step in front of a prompt's pass, when every lent row is home; () in front of anything else. A model without such a thing, or one that fails, changes nothing, but cards whose tables do not agree end the
    server."""
    from flliper.srt import formhp_scheduler_hooks as H

    said, reqs = [], [object()]
    for name in ("_lend_before_prefill", "_partner_lend_before_prefill"):
        monkeypatch.setattr(H, name, lambda *a, n=name: said.append(n))
    monkeypatch.setattr(H, "_handback_pre_run_body", lambda self, batch: "done"), monkeypatch.setattr(H, "_sweep_before_prefill", lambda batch: None), monkeypatch.setattr(H, "_PASS_READY_SAID", [0])
    batch = lambda extend: types.SimpleNamespace(reqs=reqs, forward_mode=types.SimpleNamespace(is_extend=lambda: extend, is_target_verify=lambda: False))      # noqa: E731
    sched = lambda model: types.SimpleNamespace(tp_worker=types.SimpleNamespace(model_runner=types.SimpleNamespace(model=model)))      # noqa: E731
    ready = types.SimpleNamespace(pass_ready=lambda r: said.append(r))
    H.handback_pre_run(sched(ready), batch(True))
    assert said == ["_lend_before_prefill", "_partner_lend_before_prefill", reqs]
    said.clear()
    assert H.handback_pre_run(sched(ready), batch(False)) == "done" and H.handback_pre_run(sched(ready), None) == "done" and said == [(), ()]
    for model in (object(), *[types.SimpleNamespace(pass_ready=lambda r: 1 / 0)] * 5):
        assert H.handback_pre_run(sched(model), batch(True)) == "done"
    assert caplog.text.count("could not get ready for the pass") == 3

    class FormhpCommitTorn(RuntimeError):
        pass

    def torn(_reqs):
        raise FormhpCommitTorn("a card has another table")

    with pytest.raises(FormhpCommitTorn):
        H.handback_pre_run(sched(types.SimpleNamespace(pass_ready=torn)), batch(True))
