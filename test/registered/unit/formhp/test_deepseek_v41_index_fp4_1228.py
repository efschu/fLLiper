# SPDX-License-Identifier: Apache-2.0
"""DS41-FP4 (models/deepseek_v41_index_fp4): the scores of the search on the FP4 tensor cores are those of the torch form, and nothing is lost where queries and keys are packed for them. The kernels' own source runs
on the host (formhp_ds41_search_sim.cpp). CPU only."""
import ctypes
import logging
import os
import re
import shutil
import subprocess

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest
import torch
from test_deepseek_v41_index_1227 import REAL, _first, made_up, model

from flliper.srt.models import deepseek_v41 as D
from flliper.srt.models import deepseek_v41_index as I
from flliper.srt.models import deepseek_v41_index_fp4 as P
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=60, suite="base-a-test-cpu")


@pytest.fixture(scope="module")
def lib(tmp_path_factory):
    cxx = shutil.which("g++")
    if cxx is None:
        pytest.skip("no g++")
    so = str(tmp_path_factory.mktemp("fp4") / "sim.so")
    subprocess.run([cxx, "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", "-Wno-unknown-pragmas", "-pthread", "-fPIC", "-shared", os.path.join(P.CSRC, "formhp_ds41_search_sim.cpp"), "-o", so], check=True)
    return P.load(so)


def unpacked(rows):
    code, lut = rows[:, :64], torch.tensor(D._E2M1 + tuple(-v for v in D._E2M1))
    v = lut[torch.stack([code & 15, code >> 4], -1).long()].flatten(-2)
    return (v.unflatten(-1, (4, 32)) * torch.exp2(rows[:, 64:68].float() - 127)[..., None]).flatten(-2)


def keys_of(n, seed=0):
    """Keys as the tables hold them: groups of 32 of very different sizes, some of nothing at all, some whose largest value rounds to 3 steps."""
    g = torch.Generator().manual_seed(seed)
    x = torch.randn((n, P.DIM), generator=g) * torch.logspace(-2, 2, n)[torch.randperm(n, generator=g)][:, None]
    x[0], x[n // 2, 32:64] = 0.0, 0.0
    x[1] = x[1].clamp(-1, 1) * 0.2
    x[1, ::32] = 3.2                                                              # (3.2 of a step of 1: rounded to 3)
    return D.quant_e2m1(x, 32, False)


def test_a_group_whose_largest_value_is_three_steps_is_among_them():
    a = keys_of(300).unflatten(-1, (4, 32)).abs()
    top = a.amax(-1)
    m = torch.frexp(top[top > 0]).mantissa
    assert set(m.unique().tolist()) == {0.5, 0.75} and float(a[1, 0].max()) == 3.0


@pytest.mark.parametrize("n", [2, 64, 65, 300])
def test_the_packed_keys_are_the_keys(lib, n):
    keys = keys_of(n, n)
    fp8 = keys.to(D.KEY_DTYPE)
    assert torch.equal(fp8.float(), keys) and torch.equal(unpacked(P.packed(fp8, lib)), keys)


def case(T, n, seed=0):
    g = torch.Generator().manual_seed(seed)
    q = D.quant_e2m1(torch.randn((T, P.HEADS, P.DIM), generator=g) * torch.logspace(-1, 1, T)[:, None, None], 32, False)
    q[0, 3], q[-1, :, 96:] = 0.0, 0.0
    return q, torch.randn((T, P.HEADS), generator=g) * 0.02, keys_of(n, seed).to(D.KEY_DTYPE), torch.randint(0, n + 1, (T,), generator=g)


@pytest.mark.parametrize("T,n,across", [(1, 3, 1), (8, 64, 0), (11, 130, 0), (3, 460, 2), (9, 200, 1)])
def test_the_scores_are_those_of_the_torch_form(lib, T, n, across):
    q, w, keys, seen = case(T, n, T)
    seen[0] = n                                                                    # (one token sees all, in a tile of tokens of which some see nothing)
    if T > 2:
        seen[1], seen[2] = 0, 1
    close(P.scored(q, w, P.packed(keys, lib), seen, lib, across), I.scored_torch(q.clone(), w, keys, seen))


def close(got, want):
    assert torch.equal(torch.isinf(got), torch.isinf(want))
    f = ~torch.isinf(want)
    assert float((got[f] - want[f]).abs().max()) <= 1e-6 * float(want[f].abs().max())


def test_a_block_none_of_whose_tokens_sees_a_row(lib):
    q, w, keys, seen = case(10, 200, 5)
    seen[:8] = 0
    seen[8:] = 200
    got = P.scored(q, w, P.packed(keys, lib), seen, lib)
    assert bool((got[:8] == -torch.inf).all()) and bool(torch.isfinite(got[8:]).all())


def test_as_few_blocks_as_fill_the_card():
    assert [P._across(tiles, down) for tiles, down in ((8192, 8), (2790, 24), (688, 88), (256, 256), (3, 1), (256, 2048), (256, 6))] == [176, 59, 16, 6, 3, 1, 235]


def test_what_python_and_the_library_agree_on(lib):
    assert lib.formhp_ds41_search_abi() == P.ABI
    text = open(os.path.join(P.CSRC, "formhp_ds41_search.cuh")).read()
    assert [int(re.search(rf"\b{n} = (\d+)", text).group(1)) for n in ("kHeads", "kDim", "kRowBytes")] == [P.HEADS, P.DIM, P.ROW_BYTES]
    assert [int(re.search(rf"\b{n} = (\d+)", text).group(1)) for n in ("kTok", "kRows")] == [P.TOK, P.ROWS]
    assert [ctypes.sizeof(a) for a in (P.Args, P.PackArgs)] == [56, 32]


def test_the_kernels_compile_for_the_5090(tmp_path):
    nvcc = os.environ.get("NVCC") or ("/usr/local/cuda/bin/nvcc" if os.path.exists("/usr/local/cuda/bin/nvcc") else shutil.which("nvcc"))
    if nvcc is None:
        pytest.skip("no nvcc")
    r = subprocess.run([nvcc, *P.FLAGS, "-Xptxas", "-v", os.path.join(P.CSRC, P.SOURCES[0]), "-o", str(tmp_path / "x.so")], capture_output=True, text=True)
    text = r.stdout + r.stderr
    assert r.returncode == 0, text[-3000:]
    print("KERN", re.findall(r"Used \d+ registers[^\n]*", text))
    assert not re.search(r"[1-9]\d* bytes spill", text), text[-2000:]


# ---- in the search
CPU = torch.device("cpu")


def test_the_check_at_the_start(lib, monkeypatch):
    monkeypatch.setattr(I, "scored", lambda q, w, keys, seen: I.scored_torch(q.clone(), w, keys, seen))
    kept, right = [], P.scored
    monkeypatch.setattr(P, "scored", lambda *a: kept.append(right(*a)) or kept[0])
    assert P.wrong(CPU, lib, 11, 300) == ""
    for bad, tokens in ((lambda s: s * (1 + 1e-5), 10), (lambda s: s.masked_fill(torch.arange(s.shape[1])[None] == 74, -torch.inf), 9), (lambda s: s * torch.nan, 11)):      # (token 0 sees nothing)
        monkeypatch.setattr(P, "scored", lambda *a, bad=bad: bad(kept[0]))
        assert P.wrong(CPU, lib, 11, 300).startswith(f"{tokens} of 11 tokens"), P.wrong(CPU, lib, 11, 300)


@pytest.mark.parametrize("default", ["bfloat16", "another device"])
def test_the_check_while_a_model_is_being_loaded(lib, monkeypatch, default):
    """torch's default type is the model's own then, bfloat16; start 65 lost the kernel to it."""
    monkeypatch.setattr(I, "scored", lambda q, w, keys, seen: I.scored_torch(q.clone(), w, keys, seen))
    torch.set_default_dtype(torch.bfloat16) if default == "bfloat16" else torch.set_default_device("meta")
    try:
        assert P.wrong(CPU, lib, 9, 130) == ""
        with torch.inference_mode():
            assert P.wrong(CPU, lib, 9, 130) == ""
    finally:
        torch.set_default_dtype(torch.float32), torch.set_default_device(None)


OWN = I.PROMPT


@pytest.fixture
def search(lib, monkeypatch):
    """A prompt piece's search as on a card that has the kernel: -> (its state, the launches that were asked for, run(block, rows, tokens)). A piece of more than 16 tokens is a prompt's here, so that small ones do."""
    monkeypatch.setattr(I, "PROMPT", 16)
    a, asked = I.Kernel(P.MARK, P.ready, P.wrong, "the Triton launch scores"), []
    a.ready = True
    _first(monkeypatch)
    monkeypatch.setitem(P._LIB, "cuda", lib), monkeypatch.setattr(I, "_fp4_of", lambda device: a if P.on() else None), monkeypatch.setattr(I, "_number", lambda device: 0)
    monkeypatch.setattr(I, "FP4_FROM", 100), monkeypatch.setattr(I, "LOOK_FROM", 200), monkeypatch.setattr(I, "_WATCH", {}), monkeypatch.setattr(D, "_on_card", lambda t: True)
    monkeypatch.setattr(I, "scored", lambda q, w, keys, seen: asked.append(("triton", len(q))) or I.scored_torch(q.clone(), w, keys, seen))
    monkeypatch.setattr(I, "scored_among", lambda q, w, keys, seen, blocks, size: asked.append(("among", len(q))) or I.scored_among_torch(q.clone(), w, keys, seen, blocks, size))
    scored, packed = P.scored, P.packed
    monkeypatch.setattr(P, "scored", lambda q, *b: asked.append(("fp4", len(q))) or scored(q, *b)), monkeypatch.setattr(P, "packed", lambda k: asked.append(("packed", len(k))) or packed(k))
    monkeypatch.setattr("flliper.srt.formhp_capture_gate.gated_pin", lambda ctor, *b, what="", **kw: ctor(*b, **kw)), monkeypatch.setattr(I._Watch, "later", lambda self: None)
    monkeypatch.setattr(torch.cuda, "Event", lambda: type("Event", (), {"record": lambda self: None, "query": lambda self: True})())
    m, _ = model(**{**REAL, "index_topk": 50, "candidate_blocks": 8})

    def run(l, n, T, shared=None):
        x, qr, pos, keys = made_up(m, 4, n, T)
        shared = {} if shared is None else shared
        asked.clear()
        got = m._select(l, x, qr, pos, m.rope[True].at(pos), keys, shared)
        return got, list(asked), shared

    return a, monkeypatch, run


def test_a_prompt_picks_the_rows_it_picked_before(search):
    a, monkeypatch, run = search
    monkeypatch.setenv(P.ENV, "0")
    want, asked, named = run(4, 170, 20)
    assert asked == [("triton", 20)]
    monkeypatch.setenv(P.ENV, "1")
    monkeypatch.setattr(D, "SCORE_BYTES", 2 * (170 * 4 * 16 + 170 * 80))             # (two parts: the rows are packed once and come out of the scores' room)
    got, asked, blocks = run(4, 170, 20)
    assert asked == [("packed", 170), ("fp4", 16), ("fp4", 4)] and torch.equal(got, want) and torch.equal(blocks["blocks"], named["blocks"])
    assert run(6, 170, 20, blocks)[1] == [("among", 20)]                             # (the candidates' own rows are not its business)


def test_who_keeps_the_triton_launch(search):
    a, monkeypatch, run = search
    assert run(4, 170, 16)[1] == [("triton", 16)] and run(4, 90, 20)[1] == [("triton", 20)]          # a round's tokens, few rows
    a.off = "why not"
    assert run(4, 170, 20)[1] == [("triton", 20)]
    c = type("C", (), dict(index_heads=4, index_dim=32))
    a.off = ""
    assert I.packed(c, torch.zeros(300, 32), 20, False, True) is None


def test_the_widest_round_is_no_prompt(search):
    """Its launches stand in a recording, and nobody packs rows in one."""
    from flliper.srt.models.deepseek_v41_server import ROUND_TOKENS

    a, monkeypatch, run = search
    monkeypatch.setattr(I, "PROMPT", OWN)
    assert ROUND_TOKENS[-1] == OWN and run(4, 170, OWN)[1] == [("triton", OWN)] and run(4, 170, OWN + 1)[1] == [("packed", 170), ("fp4", OWN + 1)]


def test_the_look_in_operation_sees_other_scores(search, caplog):
    a, monkeypatch, run = search
    with caplog.at_level(logging.INFO):
        assert run(4, 210, 20)[1] == [("packed", 210), ("fp4", 20), ("triton", 1)] and I._WATCH[0].answered() and not a.off
        assert "is searched as before (DS41-FP4)" in caplog.text
        right = P.scored
        monkeypatch.setattr(P, "scored", lambda *b: right(*b) * 1.001)
        assert ("triton", 1) in run(4, 450, 20)[1] and I._WATCH[0].answered()
    said = [r.getMessage() for r in caplog.records if r.levelno >= logging.ERROR]
    assert len(said) == 1 and "its scores are others than the Triton launch's" in said[0] and a.off
    assert run(4, 450, 20)[1] == [("triton", 20)]


@pytest.mark.parametrize("which", ["scored", "packed"])
def test_a_launch_that_fails_in_a_prompt_ends_the_kernel_s_service_not_the_prompt(search, caplog, which):
    """The second launch of its kind fails: the Triton launch scores in the same call, the rest of the piece, and every piece behind it."""
    a, monkeypatch, run = search
    monkeypatch.setattr(D, "SCORE_BYTES", 2 * (170 * 4 * 8 + 170 * 80)), monkeypatch.setattr(I, "LOOK_FROM", 10000)
    monkeypatch.setenv(P.ENV, "0")
    want = run(4, 170, 20)[0]
    monkeypatch.setenv(P.ENV, "1")
    right, n = getattr(P, which), []

    def second(*b):
        n.append(1)
        if len(n) == 2:
            raise RuntimeError("the launch failed (CUDA error 1)")
        return right(*b)

    monkeypatch.setattr(P, which, second)
    with caplog.at_level(logging.INFO):
        first, then, last = (run(4, 170, 20) for _ in range(3))
    assert all(torch.equal(r[0], want) for r in (first, then, last))
    if which == "scored":
        assert first[1] == [("packed", 170), ("fp4", 8), ("triton", 8), ("triton", 4)]
    else:
        assert first[1] == [("packed", 170), ("fp4", 8), ("fp4", 8), ("fp4", 4)]
    assert all(kind == "triton" for r in (then, last) for kind, _n in r[1])
    said = [r.getMessage() for r in caplog.records if r.levelno >= logging.ERROR]
    assert len(said) == 1 and "a launch failed in operation" in said[0] and a.off


def test_no_room_goes_through_to_who_gives_room(search):
    a, monkeypatch, run = search
    right = P.scored
    monkeypatch.setattr(P, "scored", lambda *b: (_ for _ in ()).throw(torch.OutOfMemoryError("no room")))
    with pytest.raises(torch.OutOfMemoryError):
        run(4, 170, 20)
    monkeypatch.setattr(P, "scored", right)
    assert not a.off and ("fp4", 20) in run(4, 170, 20)[1]


@pytest.mark.parametrize("n", [8192, 44000, 178500, 524288])
def test_scores_and_packed_rows_take_what_the_scores_took_alone(monkeypatch, n):
    """No byte beside what the pass is booked at, and whole tiles of tokens."""
    c = type("C", (), dict(candidate_layer=20, candidate_blocks=2048, candidate_size=8, index_heads=32, index_dim=128))()
    text, parts = D.V41Text.__new__(D.V41Text), []
    text.cfg = c
    monkeypatch.setattr(D, "_on_card", lambda t: True)

    def pick(c, l, q, w, keys, seen, named, fused, rows):
        parts.append((len(q), 4 * n * len(q) + (0 if rows is None else rows.numel())))
        return torch.zeros((len(q), 4), dtype=torch.int64), None

    monkeypatch.setattr(I, "pick", pick)
    q, seen, keys = torch.empty((5000, 0)), torch.full((5000,), n), torch.empty((n, 0))
    for rows in (None, torch.empty((n, P.ROW_BYTES), dtype=torch.uint8, device="meta")):
        parts.clear()
        monkeypatch.setattr(I, "packed", lambda *a, rows=rows: rows)
        text._search(2, q, q, keys, seen, {})
        assert sum(t for t, _b in parts) == 5000 and max(b for _t, b in parts) <= D.SCORE_BYTES // 2 and all(t % P.TOK == 0 for t, _b in parts[:-1]), (n, parts[:2])


def test_no_kernel_without_the_tensor_cores(monkeypatch):
    assert I._fp4_of(CPU) is None
    for has, there in (((8, 6), False), ((7, 0), False), ((12, 0), True)):
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda d, has=has: has)
        assert (I._fp4_of(torch.device("cuda:0")) is not None) == there
    monkeypatch.setenv(P.ENV, "0")
    assert I._fp4_of(torch.device("cuda:0")) is None
