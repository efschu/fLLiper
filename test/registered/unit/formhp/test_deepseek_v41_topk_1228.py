# SPDX-License-Identifier: Apache-2.0
"""DS41-TOPK (models/deepseek_v41_index.best): a prompt's 512 best rows and 2 048 best blocks by fast_topk.cuh are the ones of torch's ``topk``, whichever rows score the same. The kernel's own source runs
here on the host, a block's threads as fibers (test_v100_fast_topk_exact_1225). CPU only; the card answers for made-up scores at the start (``_wrong``) and in operation (``_look``)."""
import ctypes
import logging
import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import pytest
import torch
from test_v100_fast_topk_exact_1225 import R, compiled, sampled, shapes

from flliper.kernels.ops.elementwise import fast_topk as F
from flliper.srt.models import deepseek_v41_index as I
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=60, suite="base-a-test-cpu")


@pytest.fixture(scope="module")
def pick(tmp_path_factory):
    """(scores [rows, n], k, lengths, sampled from, seen words) -> int32 [rows, k], the places in rising order."""
    libs = {k: compiled(tmp_path_factory.mktemp(f"first{k}"), f"fast_topk_kernel<{k}, false, true>") for k in I.TOPK_OF}

    def call(score, k=512, lengths=None, sampled_from=0, seen=None):
        score = np.ascontiguousarray(score, np.float32)
        rows, n = score.shape
        starts, lengths = np.zeros(rows, np.int32), np.full(rows, n, np.int32) if lengths is None else np.asarray(lengths, np.int32)
        out = np.full((rows + 2, k), -7, np.int32)                               # (a row of places in front and one behind that are nobody's)
        p = lambda x: x.ctypes.data_as(ctypes.c_void_p)  # noqa: E731
        assert not libs[k].run(p(score), ctypes.c_long(n), p(starts), p(lengths), p(out[1:]), ctypes.c_int(rows), None if seen is None else p(seen), ctypes.c_int(sampled_from))
        assert (out[0] == -7).all() and (out[-1] == -7).all() and not (out[1:-1] == -7).any()
        return np.sort(out[1:-1], -1)

    return call


def first(row, k):
    """The k best of a row in rising order, of equal ones the first: by a stable sort."""
    return np.sort(np.argsort(-np.asarray(row, np.float64), kind="stable")[:k])


def equal_ones(n, seed):
    """Rows whose k-th place falls among equal scores: a few of them, thousands, more than the room has places for, all."""
    rng = np.random.default_rng(seed)
    z = rng.standard_normal(n).astype(np.float32)
    some = 10.0 + 0.1 * z
    some[rng.permutation(n)[:700]] = np.sort(some)[-300]
    many = z.copy()
    many[rng.permutation(n)[: n // 2]] = 1.7
    above = np.full(n, 1.0, np.float32)
    above[rng.permutation(n)[:511]] = 2.0                                        # one place is left for all the others
    hidden = np.full(n, -np.inf, np.float32)
    hidden[rng.permutation(n)[:300]] = z[:300]                                   # fewer than k that count: the rest are the first of the masked ones
    last = np.full(n, 1.0, np.float32)
    last[:-600] = 0.0                                                            # the equal ones stand at the row's end
    beat = np.zeros(n, np.float32)
    beat[sampled(np.arange(n // 64))] = 1.0
    return {"coarse steps": np.round(z * 8) / 8, "fine steps": np.round(z * 1024) / 1024, "one value": np.full(n, 3.3, np.float32), "some at the edge": some, "half of them": many, "one place left": above,
            "masked": hidden, "at the end": last, "at the places of the sample": beat, "zero and nearly": np.where(z > 0, z, 0.0) * (z > 2.5)}


@pytest.mark.parametrize("k", I.TOPK_OF)
@pytest.mark.parametrize("n", [2049, 4096, 5003, 16391, 40000])
def test_of_equal_scores_the_first_of_the_row(pick, n, k):
    for name, row in {**equal_ones(n, n), **{a: np.nan_to_num(np.asarray(b, np.float32), nan=1.0) for a, b in shapes(n, n).items()}}.items():
        for sampled_from in (0, 4096):
            got = pick(row[None], k, sampled_from=sampled_from)[0]
            assert (got == first(np.asarray(row, np.float32), k)).all(), (name, sampled_from)


def test_the_places_of_equal_scores_in_every_stretch(pick):
    """The search over places goes 256 stretches at a time: ``free`` places for equal scores that stand close together at some spot of the row, or far apart."""
    rng, n = np.random.default_rng(5), 70001
    for free in (1, 2, 255, 256, 257, 511, 512):
        for at in (0, 255, 256, 65279, n - 700):
            row = np.full(n, -1.0, np.float32)
            row[rng.permutation(n)[: 512 - free]] = 5.0
            spots = np.setdiff1d(np.concatenate([np.arange(at, at + 690), rng.integers(0, n, 40)]), np.nonzero(row > 0)[0])
            row[spots] = 2.5
            for sampled_from in (0, 12288):
                assert (pick(row[None], sampled_from=sampled_from)[0] == first(row, 512)).all(), (free, at, sampled_from)


def test_a_token_that_sees_a_part_of_the_row(pick):
    n, lengths = 20000, [0, 1, 511, 512, 513, 4097, 12288, 19999]
    score = np.random.default_rng(6).standard_normal((len(lengths), n)).astype(np.float32)
    score = np.round(score * 16) / 16
    got = pick(score, 512, lengths, 12288)
    for row, m, places in zip(score, lengths, got):
        want = first(row[:m], 512) if m > 512 else np.arange(m)
        assert (places[places >= 0] == want).all() and (places < 0).sum() == 512 - len(want), m


def test_the_sample_serves_the_rows_it_is_for(pick):
    score, seen = (10.0 + 0.1 * np.random.default_rng(8).standard_normal((4, 44000))).astype(np.float32), np.zeros(R.WORDS, np.int64)
    got = pick(score, sampled_from=I.SAMPLED_FROM, seen=seen)
    assert all((g == first(s, 512)).all() for g, s in zip(got, score)) and seen[5] == 4 and seen[6] == 0


# ---- the module around it
CPU = torch.device("cpu")


@pytest.fixture
def card(monkeypatch, pick):
    """A "card": tensors that say they lie on one, the simulated kernel behind the wrapper, torch's ``topk`` with the card's rule; -> (the kernel's state, calls of it)."""
    calls = []

    def topk(self, k, dim=-1, **kw):
        got = self.sort(dim=dim, descending=True, stable=True)
        return torch.return_types.topk((got.values.narrow(dim, 0, k), got.indices.narrow(dim, 0, k)))

    def kernel(score, lengths, k, row_starts=None, seen=None, *, first_of_equal=False, sampled_from=None):
        assert first_of_equal and lengths.dtype == torch.int32
        calls.append((tuple(score.shape), k, sampled_from))
        got = torch.from_numpy(pick(score.numpy(), k, lengths.numpy(), sampled_from)).clone()
        return got[:, torch.randperm(k, device="cpu")]                            # (the kernel's order is nobody's)

    a = I.Kernel(I.MARK, lambda device: None, I._wrong, "torch's topk picks")
    monkeypatch.setattr(torch.Tensor, "topk", topk), monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    monkeypatch.setattr("flliper.kernels.ops.elementwise.fast_topk.fast_topk", kernel)
    monkeypatch.setattr(I, "_topk_of", lambda device: a if I.topk_on() else None), monkeypatch.setattr(I, "_number", lambda device: 0)
    monkeypatch.setattr(I, "TOPK_FROM", 1024), monkeypatch.setattr(I, "_WATCH", {})
    a.ready = True
    return a, calls


def built(a, monkeypatch, alive=False):
    """As behind the thread that builds, or beside it."""
    a.ready, a.thread = False, types.SimpleNamespace(is_alive=lambda: alive)


def scores(T, n, seed=0, step=64):
    s = torch.randn((T, n), generator=torch.Generator().manual_seed(seed))
    seen = torch.arange(n - T, n) + 1
    seen[0] = 40
    return ((s * step).round() / step).masked_fill_(torch.arange(n)[None] >= seen[:, None], -torch.inf), seen


def test_a_prompt_s_picks_are_those_of_topk(card):
    a, calls = card
    for n in (3000, 17000):
        s, seen = scores(28, n)
        (got, whose), want = I.best(s, seen, 512, True), s.topk(512, -1).indices
        assert calls[-1] == ((28, n), 512, I.SAMPLED_FROM) and got.dtype == torch.int64 and whose is a
        assert int(got.min()) >= 0 and int(got.max()) < n and not any(int(v) for v in I._same(s, seen, got, want))
    s, seen = scores(26, 17000)
    a.off = "for the comparison"
    want = I.candidates(s, seen, 2048, 8, True)
    a.off = ""
    n = len(calls)
    got = I.candidates(s, seen, 2048, 8, True)
    assert torch.equal(got, want) and calls[n:] == [((26, 2125), 2048, I.SAMPLED_FROM)] and got.dtype == torch.int32


def _searches():
    return types.SimpleNamespace(index_sources=(2, 8, 20, 24), index_topk=512, candidate_layer=20, candidate_blocks=2048, candidate_size=8, ratios={2: 2, 8: 2, 20: 1, 24: 1})


def test_which_picks_a_round_has():
    """Of texts of 1 024, 8 192 and 65 536 tokens: half as many rows in the blocks 2 and 8, the blocks of eight rows only where there are more than the 2 048 that are named, 16 384 rows behind that. 512 rows are all of them."""
    got = I.asked_in_rounds(_searches(), (1024, 8192, 65536))
    assert got == sorted([(1024, 512, True), (8192, 512, True), (65536, 512, True), (4096, 512, True), (32768, 512, True), (8192, 2048, False), (16384, 512, False)])


def test_a_round_s_picks_go_the_faster_way(card, monkeypatch, caplog):
    """As it was found at the start, by the number of tokens and scores; the rows are those of ``topk`` either way, and nobody looks at them again in a recording."""
    a, calls = card
    monkeypatch.setattr(I, "ROUNDS", {}), monkeypatch.setattr(a, "prepare", lambda device, wait=False: None)
    timed = []

    def times(ways, device):
        for w in ways:
            w()
        (T, n), k, _ = calls[-1]
        timed.append((T, n, k))
        return [9.0, 5.0] if T == 3 or k == 2048 else [5.0, 9.0]

    with caplog.at_level(logging.INFO):
        I.settle(_searches(), CPU, (1, 3), (6000,), times)
    assert sorted(set(timed)) == sorted((T, n, k) for T in (1, 3) for n, k in ((3000, 512), (6000, 512), (16384, 512))) and "3: 9 -> 5" in caplog.text and "1: 5 -> 9 (stays)" in caplog.text
    assert {key for key, quick in I.ROUNDS.items() if quick} == {(3, 3000, 512, True), (3, 6000, 512, True), (3, 16384, 512, False)}
    monkeypatch.setattr(I, "_due", lambda *x: (_ for _ in ()).throw(AssertionError("looked at in a recording")) if any(w is not None for w in x[3:]) else False)
    for T, asked in ((3, 1), (1, 0), (2, 0)):
        calls.clear()
        s, seen = scores(T, 3000)
        got, whose = I.best(s, seen, 512, True)
        assert whose is None and len(calls) == asked and not any(int(v) for v in I._same(s, seen, got, s.topk(512, -1).indices))
    calls.clear()
    assert I.best(scores(3, 3000)[0], None, 512, True)[1] is None and not calls          # (every row seen: not one of the picks that were timed)
    a.off = "it failed since"
    assert I.best(*scores(3, 3000), 512, True)[1] is None and not calls


@pytest.mark.parametrize("why", ["switched off", "no kernel", "it does not answer", "no clock"])
def test_a_round_keeps_torch_s_topk(card, monkeypatch, caplog, why):
    a, calls = card
    monkeypatch.setattr(I, "ROUNDS", {(3, 3000, 512, True): True}), monkeypatch.setattr(a, "prepare", lambda device, wait=False: None)
    if why == "switched off":
        monkeypatch.setenv(I.ROUNDS_ENV, "0")
    if why == "no kernel":
        monkeypatch.setenv(I.TOPK_ENV, "0")
    if why == "it does not answer":
        a.off = "other rows"

    def times(ways, device):
        raise RuntimeError("no time can be read")

    I.settle(_searches(), CPU, (3,), (3000,), times)
    assert I.ROUNDS == {} and (why == "no kernel" or why != "switched off" and "as before" in caplog.text or why == "switched off")


def test_who_keeps_torch_s_topk(card, monkeypatch):
    a, calls = card
    s, seen = scores(28, 3000)
    for T, n, k, fused in ((16, 3000, 512, True), (28, 1000, 512, True), (28, 3000, 100, True), (28, 3000, 512, False), (28, 2048, 2048, True)):     # a round, few rows, another model, the CPU, all of them
        assert I.best(s[:T, :n], seen[:T], k, fused)[1] is None
    monkeypatch.setenv(I.TOPK_ENV, "0")
    assert I.best(s, seen, 512, True)[1] is None
    monkeypatch.setenv(I.TOPK_ENV, "1")
    a.off = "why not"
    assert I.best(s, seen, 512, True)[1] is None and not calls
    a.off = ""
    assert I.best(s, seen, 512, True)[1] is a and len(calls) == 1


@pytest.mark.parametrize("error,through", [(RuntimeError("CUDA error 1"), False), (torch.OutOfMemoryError("no room"), True)])
def test_a_launch_that_fails_in_a_prompt_ends_the_kernel_s_service_not_the_prompt(card, monkeypatch, caplog, error, through):
    """The second launch fails: torch picks in the same call, and from then on. No room on the card goes through, as ever, and is nobody's fault."""
    a, calls = card
    right = I._kernel

    def second(*args):
        if len(calls) == 1:
            calls.append("failed")
            raise error
        return right(*args)

    monkeypatch.setattr(I, "_kernel", second)
    s, seen = scores(28, 3000)
    assert I.best(s, seen, 512, True)[1] is a
    with caplog.at_level(logging.INFO):
        if through:
            with pytest.raises(torch.OutOfMemoryError):
                I.best(s, seen, 512, True)
            assert not a.off and I.best(s, seen, 512, True)[1] is a
            return
        for _ in range(2):
            got, whose = I.best(s, seen, 512, True)
            assert whose is None and torch.equal(got, s.topk(512, -1).indices)
    said = [r.getMessage() for r in caplog.records if r.levelno >= logging.ERROR]
    assert len(said) == 1 and "a launch failed in operation (RuntimeError: CUDA error 1)" in said[0] and calls[1:] == ["failed"]


def test_no_card_no_kernel(monkeypatch):
    monkeypatch.setenv("FLLIPER_DS41_SEARCH_FP4", "0")                            # (the scores' kernel: test_deepseek_v41_index_fp4_1228)
    assert I._topk_of(CPU) is None and I._each("cpu") == []
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda d: (7, 0))
    assert I._topk_of(torch.device("cuda:0")) is None
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda d: (12, 0)), monkeypatch.setattr(I, "_TOPK", {})
    a = I._topk_of(torch.device("cuda:0"))
    assert a is I._topk_of(torch.device("cuda:0")) and a is not I._topk_of(torch.device("cuda:1")) and I._each("cuda:0") == [a]
    monkeypatch.setenv(I.TOPK_ENV, "0")
    assert I._each("cuda:0") == []


def test_the_check_at_the_start_and_a_kernel_that_is_wrong(card, monkeypatch):
    a, _calls = card
    assert I._wrong(CPU) == ""
    worse = lambda s, of, k, sampled: torch.cat([I._kernel(s, of, k, sampled)[:, 1:], s.argmin(-1, keepdim=True)], 1)  # noqa: E731
    assert "other scores" in I._wrong(CPU, worse) and "(0 other scores)" not in I._wrong(CPU, worse)

    def any_of_equal(s, of, k, sampled):                                          # right by the scores, but from the row's end
        n = int(s.shape[1])
        got = n - 1 - s.flip(-1).topk(k, -1).indices
        return got if of is None else torch.where(got < of[:, None], got, n - 1)

    assert "(0 other scores)" in I._wrong(CPU, any_of_equal)
    built(a, monkeypatch)
    assert a.serves(CPU) and a.ready and not a.off


@pytest.fixture(params=["bfloat16", "another device"])
def loading(request):
    """torch as it is set while the server loads a model: another default type (start 65 lost both kernels to it), or another default device."""
    if request.param == "bfloat16":
        torch.set_default_dtype(torch.bfloat16)
    else:
        torch.set_default_device("meta")
    yield request.param
    torch.set_default_dtype(torch.float32), torch.set_default_device(None)


@pytest.mark.parametrize("inference", [False, True])
def test_the_check_and_the_picks_while_a_model_is_being_loaded(card, loading, inference):
    a, calls = card
    plain = dict(dtype=torch.float32, device="cpu")
    s, seen = torch.arange(28 * 17000, **plain).view(28, 17000) % 977, torch.arange(16972, 17000, device="cpu") + 1
    s.masked_fill_(torch.arange(17000, device="cpu")[None] >= seen[:, None], -torch.inf)
    with torch.inference_mode(inference):
        assert I._wrong(CPU) == "" and calls
        got, whose = I.best(s, seen, 512, True)
        assert whose is a and not any(int(v) for v in I._same(s, seen, got, s.topk(512, -1).indices))
        assert I.candidates(s, seen, 2048, 8, True).shape == (28, 2048) and not a.off


@pytest.mark.parametrize("how", ["wrong", "raises"])
def test_a_card_that_answers_wrong_keeps_torch_s_topk(card, monkeypatch, caplog, how):
    a, calls = card
    built(a, monkeypatch)

    def bad(device):
        if how == "raises":
            raise RuntimeError("no kernel image")
        return "3 of 12 tokens"

    a.wrong = bad
    s, seen = scores(28, 3000)
    with caplog.at_level(logging.INFO):
        for _ in range(3):
            assert torch.equal(I.best(s, seen, 512, True)[0], s.topk(512, -1).indices)
    said = [r for r in caplog.records if r.levelno >= logging.ERROR]
    assert not calls and len(said) == 1 and ("no kernel image" if how == "raises" else "3 of 12 tokens") in said[0].getMessage()


def test_while_the_kernel_is_being_compiled_torch_picks(card, monkeypatch):
    a, calls = card
    built(a, monkeypatch, alive=True)
    I.best(*scores(28, 3000), 512, True)
    assert not calls and not a.off


def test_a_kernel_that_cannot_be_built_is_given_up(monkeypatch, caplog):
    import contextlib

    monkeypatch.setattr(torch.cuda, "device", lambda d: contextlib.nullcontext())

    def build(device):
        raise RuntimeError("no compiler")

    a = I.Kernel("X", build, lambda device: "never asked", "the other way")
    with caplog.at_level(logging.INFO):
        a.prepare(CPU, wait=True)
    assert not a.serves(CPU) and "no compiler" in a.off and "never asked" not in caplog.text and "the other way" in caplog.text


# ---- in operation
class Event:
    done = True

    def record(self):
        pass

    def query(self):
        return Event.done


@pytest.fixture
def looks(card, monkeypatch):
    """-> (the kernel's state, the watch, search(l, n): one piece's picks at block ``l`` with ``n`` rows)."""
    monkeypatch.setattr(torch.cuda, "Event", Event), monkeypatch.setattr(I, "LOOK_FROM", 2000)
    monkeypatch.setattr("flliper.srt.formhp_capture_gate.gated_pin", lambda ctor, *a, what="", **kw: ctor(*a, **kw))
    monkeypatch.setattr(I._Watch, "later", lambda self: None)
    I._WATCH[0] = I._Watch()

    def search(l, n, step=64):
        s, seen = scores(28, n, step=step)
        got, whose = I.best(s, seen, 512, True)
        I._look(l, s, seen, got, whose)
        return s, got

    return card[0], I._WATCH[0], search


def test_a_long_prompt_is_looked_at_once_at_every_doubling(looks, caplog):
    a, watch, search = looks
    told = []
    with caplog.at_level(logging.INFO):
        for l, n in ((2, 1500), (2, 2500), (8, 2500), (2, 4000), (2, 5000), (8, 5100), (2, 9000), (2, 10000), (2, 600), (2, 2100)):
            search(l, n)
            told.append(watch.event is not None)
            assert watch.answered() and watch.event is None
    assert told == [False, True, True, False, True, True, False, True, False, True]                 # (the last two: another prompt)
    assert watch.looks == 6 and not a.off and sum("is searched as before (DS41-TOPK)" in r.getMessage() for r in caplog.records) == 6


def test_a_look_in_and_out_of_inference_mode(looks):
    a, watch, search = looks
    for n, inside in ((2500, True), (5100, False), (10300, True)):
        with torch.inference_mode(inside):
            search(2, n)
        assert watch.answered() and not a.off
    assert watch.looks == 3 and watch.host.device == CPU and not watch.host.is_inference()


def test_nobody_waits_for_a_look(looks, monkeypatch):
    _a, watch, search = looks
    monkeypatch.setattr(Event, "done", False)
    search(2, 2500), search(8, 2500)
    assert watch.what[:2] == (2, 2500) and not watch.answered() and watch.looks == 0                # (block 8's is left out)
    monkeypatch.setattr(Event, "done", True)
    assert watch.answered() and watch.looks == 1
    search(8, 2600)
    assert watch.what[:2] == (8, 2600)


@pytest.mark.parametrize("scores_too", [True, False])
def test_a_wrong_pick_in_operation_ends_the_kernel_s_service(looks, monkeypatch, caplog, scores_too):
    a, watch, search = looks
    right = I._kernel

    def bad(s, seen, k, sampled):
        got = right(s, seen, k, sampled)
        row, places = s[-1], set(got[-1].tolist())
        cut = row[got[-1]].min()
        others = [i for i in ((row < cut) if scores_too else (row == cut)).nonzero().flatten().tolist() if i not in places]
        got[-1, int(row[got[-1]].argmin())] = others[-1]
        return got

    monkeypatch.setattr(I, "_kernel", bad)
    search(2, 2500, step=16)
    with caplog.at_level(logging.INFO):
        assert watch.answered()
    said = [r.getMessage() for r in caplog.records if r.levelno >= logging.ERROR]
    assert len(said) == 1 and "block 2, a token that sees 2500 of 2500 rows: it picks other rows" in said[0] and "searched as before" not in caplog.text
    s, got = search(2, 6000)
    assert torch.equal(got, s.topk(512, -1).indices) and watch.what is None       # (torch's own picks are not looked at)


def test_a_look_that_fails_does_not_end_the_prompt(looks, monkeypatch, caplog):
    a, watch, search = looks
    monkeypatch.setattr(I, "_same", lambda *x: (_ for _ in ()).throw(RuntimeError("out of memory")))
    assert search(2, 2500)[1].shape == (28, 512) and watch.what is None and not a.off and "no look at block 2" in caplog.text


def test_the_search_asks_for_the_look(card, monkeypatch):
    """Through ``pick``: a block that sees every row is looked at, one that reads its candidates alone is not, nor is a round."""
    asked = []
    monkeypatch.setattr(I, "LOOK_FROM", 2000)
    monkeypatch.setattr(I, "_look", lambda l, s, seen, got, whose, *scores: asked.append((l, whose, len(s), len(seen), len(got))))
    s, seen = scores(28, 3000)
    monkeypatch.setattr(I, "scored", lambda *a: s), monkeypatch.setattr(I, "scored_among", lambda *a: s[:, :2048])
    c = types.SimpleNamespace(index_topk=512, candidate_size=8, candidate_blocks=256, candidate_layer=20)
    keys = torch.zeros(3000, 1)
    got, named = I.pick(c, 2, None, None, keys, seen, None, True)
    assert asked == [(2, card[0], 1, 1, 1)] and named is None and got.shape == (28, 512)      # (the last token alone: the others' scores have gone back)
    got, named = I.pick(c, 24, None, None, keys, seen, torch.arange(256, dtype=torch.int32).expand(28, -1), True)
    assert len(asked) == 1 and got.shape == (28, 512)


def test_the_wrapper_asks_for_a_kernel_of_its_own(monkeypatch):
    asked = []
    monkeypatch.setattr(F, "_jit_fast_topk_module", lambda *a: asked.append(a) or types.SimpleNamespace(fast_topk=lambda *b: asked.append(b[5])))
    s, of = torch.zeros(2, 600), torch.full((2,), 600, dtype=torch.int32)
    F.fast_topk(s, of, 512), F.fast_topk(s, of, 512, first_of_equal=True, sampled_from=77)
    assert asked == [(512,), F.DEFAULT, (512, True), 77]
