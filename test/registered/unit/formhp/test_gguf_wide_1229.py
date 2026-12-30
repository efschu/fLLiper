# SPDX-License-Identifier: Apache-2.0
"""The launches of a decode round's GGUF experts for several rows an expert (formhp_gguf_wide.cuh) on the host simulation: the bits of gguf_routed's, and the start's choice between the two."""
import logging
import os
import pathlib
import shutil

import pytest
import torch

from flliper.srt.expfmt.kernel_impl import gguf_routed as gr
from flliper.srt.expfmt.kernel_impl import gguf_wide as gw
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

H, I, CPU = 1024, 256, torch.device("cpu")
MIXES = [(19, 19), (19, 16), (16, 16), (16, 19)]


@pytest.fixture(scope="module", autouse=True)
def libs(tmp_path_factory):
    if shutil.which("g++") is None or shutil.which("make") is None:
        pytest.skip("needs make and g++")
    os.environ["FLLIPER_FORMHP_GRAPH_LIB_DIR"] = str(tmp_path_factory.mktemp("lib"))
    assert gr.load("sim") is not None
    yield gw.load("sim")
    del os.environ["FLLIPER_FORMHP_GRAPH_LIB_DIR"]


@pytest.fixture(autouse=True)
def nobody_instead():
    gr.INSTEAD.clear()
    yield
    gr.INSTEAD.clear()


def _experts(t1, t2, n, seed=3):
    g = torch.Generator().manual_seed(seed)
    return gr.made(t1, n, 2 * I, H, 0.03 if t1 == 19 else 0.004, g), gr.made(t2, n, H, I, 0.02 if t2 == 19 else 0.006, g)


def _round(way, x, gu, down, t1, t2, ids, w, **kw):
    """One round, its work area full of 0xFF bytes (no numbers) beforehand: a sum that is not written cannot be the one the call before has left there."""
    gw._by(way, "sim", 0, t1, t2, int(x.shape[0]))
    kept = gr._WORK, gr._OWNER, gr._capturing
    gr._WORK, gr._OWNER, gr._capturing = {CPU: torch.full((gr.work_bytes(int(x.shape[0]), int(ids.shape[1]), H, I) + 512,), 0xFF, dtype=torch.uint8)}, {}, lambda: True
    try:
        return gr.run(x, gu, down, t1, t2, ids, w, kw.pop("limit", 10.0), **kw)
    finally:
        gr._WORK, gr._OWNER, gr._capturing = kept
        gw._by(0, "sim", 0, t1, t2, int(x.shape[0]))


@pytest.mark.parametrize("way", gw.WAYS)
@pytest.mark.parametrize("t1,t2", MIXES)
def test_the_same_bits_as_the_other_launches(t1, t2, way):
    """Experts asked for by one to seven rows, a row without any, a zero weight, places outside, every kind of input, an addend and a scale."""
    gu, down = _experts(t1, t2, 6)
    g = torch.Generator().manual_seed(8)
    ids = torch.full((9, 6), -1, dtype=torch.int32)
    for e, n in enumerate((7, 5, 4, 3, 2, 1)):
        for r in range(n):
            ids[(r + e) % 8, int((ids[(r + e) % 8] >= 0).sum())] = e
    ids[8, 0] = 9
    w, add = torch.rand((9, 6), generator=g), torch.randn((9, H), generator=g)
    w[1, 0] = 0.0
    for kind in (torch.bfloat16, torch.float16, torch.float32):
        x = torch.randn((9, H), generator=g).to(kind)
        x[2, 32:64] = 0.0                                                                  # a block of zeros has no scale
        for limit in (0.0, 10.0):
            old, new = (_round(n, x, gu, down, t1, t2, ids, w, limit=limit, scale=2.0, add=add) for n in (0, way))
            assert torch.equal(old, new), (kind, limit, float((old - new).abs().max()))
    want = gr.exact(x, gu, down, t1, t2, ids, w, 10.0)
    assert float(((_round(way, x, gu, down, t1, t2, ids, w)).double() - want).norm() / want.norm()) < 3e-2 and not _round(way, x, gu, down, t1, t2, ids, w)[8].any()


@pytest.mark.parametrize("groups", [1, 3, 8])
def test_however_many_groups_the_grid_has(monkeypatch, groups):
    gu, down = _experts(16, 19, 7)
    ids, w, x = torch.tensor([[0, 1, 2, 3], [4, 5, 6, 0], [0, 1, 4, -1]], dtype=torch.int32), torch.rand((3, 4)), torch.randn((3, H))
    want = _round(0, x, gu, down, 16, 19, ids, w)
    monkeypatch.setattr(gr, "GROUPS", groups)
    assert all(torch.equal(want, _round(way, x, gu, down, 16, 19, ids, w)) for way in gw.WAYS)


def test_the_work_area_is_the_other_launches(libs):
    for T, K in ((1, 6), (24, 6), (32, 8)):
        assert libs.formhp_gguf_wide_work(T, K, H, I) == gr.load("sim").formhp_gguf_routed_work(T, K, H, I) == gr.work_bytes(T, K, H, I)


def test_the_two_heads_have_the_same_instructions():
    """formhp_gguf_card.cuh repeats what formhp_gguf_routed.cu has at its head (that file's text names its library, so it is left as it is)."""
    src = lambda n: (pathlib.Path(gr.CSRC) / n).read_text(encoding="utf-8")  # noqa: E731
    routed, card = src("formhp_gguf_routed.cu"), src("formhp_gguf_card.cuh")
    for a, e in (("__device__ __forceinline__ int dp4a", "}  // namespace formhp_gguf"), ("cudaError_t go(", "}  // namespace\n")):
        part = routed[routed.index(a):routed.index(e, routed.index(a))]
        assert len(part) > 500 and part in card


# -- the choice --------------------------------------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("experts,entries,rows", [*((e, n, t) for t, (e, n) in gw.SHAPES.items()), (1, 1, 1), (3, 18, 6), (2, 12, 6)])
def test_a_made_up_round(experts, entries, rows):
    ids = gw.asked(experts, entries, rows, 6)
    here = ids[ids >= 0]
    assert ids.shape == (rows, 6) and len(here) == entries and sorted(set(here.tolist())) == list(range(min(experts, entries)))
    assert all(len(set(r[r >= 0].tolist())) == int((r >= 0).sum()) for r in ids)
    n = torch.bincount(here)
    assert int(n.max()) <= rows and int(n[0]) == int(n.max())


def test_a_round_that_does_not_fit_is_refused():
    with pytest.raises(ValueError, match="do not fit"):
        gw.asked(2, 13, 6, 6)
    assert torch.bincount(gw.asked(10, 40, 7, 6, even=True).flatten() + 1)[1:].tolist() == [4] * 10


def _fields(n=5):
    out = []
    for i, (t1, t2) in enumerate(((19, 19), (19, 19), (19, 16), (16, 16))):
        gu, down = _experts(t1, t2, n + 1, seed=20 + i)
        gu[2], down[2] = 255, 255                                                         # a place without an expert: nobody may ask for it
        out.append((gu, down, t1, t2, [s for s in range(n + 1) if s != 2]))
    return out


@pytest.fixture()
def small(monkeypatch):
    monkeypatch.setattr(gw, "SHAPES", {1: (3, 3), 2: (4, 6), 4: (5, 12)})
    monkeypatch.setattr(gw, "CELLS", ((3, 1), (4, 2), (30, 2)))
    monkeypatch.setattr(gw, "ENOUGH", 6)
    monkeypatch.delenv(gw.ENV, raising=False)


@pytest.fixture
def loading():
    """What the start's questions meet: the loader has the model's own type set for all of torch."""
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        yield
    finally:
        torch.set_default_dtype(old)


def test_the_clock_asks_the_same_while_a_model_is_loaded(small, monkeypatch, loading):
    """The kernels get the weights in fp32 as they are: a copy more in every call would be timed with them."""
    seen, real, fields = [], gr.run, _fields()
    monkeypatch.setattr(gr, "run", lambda x, gu, down, t1, t2, ids, w, *a, **k: seen.append((x, ids, w)) or real(x, gu, down, t1, t2, ids, w, *a, **k))
    ask = lambda: gw._clock(fields[:2], 0, "sim", 4, 5, 12, 4, 10.0, lambda ways, device: [w() is None and 1.0 for w in ways])  # noqa: E731
    ask()
    here, seen[:] = list(seen), []
    torch.set_default_dtype(torch.float32)
    ask()
    assert here and len(here) == len(seen) and all(torch.equal(a, b) and a.dtype == b.dtype for one, other in zip(here, seen) for a, b in zip(one, other)) and {w.dtype for *_x, w in here} == {torch.float32}


def test_the_start_takes_what_the_clock_says(small, caplog):
    """Faster from two rows on for one pair of types, never for another; a round of a length nobody asked about keeps its launches."""
    ran = []

    def times(ways, device):
        us = []
        for i, way in enumerate(ways):
            gr_run, seen = gr.run, []
            gr.run = lambda x, *a, **kw: seen.append((int(x.shape[0]), a[2], a[3])) or gr_run(x, *a, **kw)
            try:
                way()
            finally:
                gr.run = gr_run
            T, t1, t2 = seen[0]
            ran.append((T, t1, t2, i, len(seen)))
            us.append([10.0, 5.0 if (t1, t2) == (19, 19) and T >= 2 else 12.0, 8.0 if (t1, t2) != (16, 16) else 10.0][i] * len(seen))
        return us

    with caplog.at_level(logging.INFO, logger=gw.logger.name):
        got = gw.settle(_fields(), (1, 2, 3, 4), 4, 10.0, times=times, sizes=(H, I))
    assert got == {(19, 19, 1): 2, (19, 19, 2): 1, (19, 19, 3): 1, (19, 19, 4): 1, **{(19, 16, T): 2 for T in (1, 2, 3, 4)}, **{(16, 16, T): 0 for T in (1, 2, 3, 4)}}
    assert set(gr.INSTEAD) == {(0, *k) for k, v in got.items() if v}
    assert {n for T, t1, t2, i, n in ran if (t1, t2) == (19, 19) and T == 1} == {2} and all(n == 1 for *_x, n in ran if _x[1:3] != [19, 19])
    text = caplog.text
    assert "types 19 / 19 1: 10 / 12 / 8 -> 2, 2: 10 / 5 / 8 -> 1" in text and "types 16 / 16 1: 10 / 12 / 10 (stays)" in text and "8 of 12 rounds take the new ones" in text
    assert "3 x 1: " in text and "4 x 2: " in text and "5 x 2: " in text and "30 x" not in text and "(types 19 / 19)" in text          # (as many as lie here, and the line says so)
    gu, down, t1, t2, held = _fields()[0]
    ids, w, x = torch.tensor([[0, 1, -1], [1, 3, 4]], dtype=torch.int32), torch.ones((2, 3)), torch.randn((2, H))
    calls = []
    gr.INSTEAD[0, 19, 19, 2] = lambda a, s, f=gr.INSTEAD[0, 19, 19, 2]: calls.append(1) or f(a, s)
    new = gr.run(x, gu, down, t1, t2, ids, w, 10.0)
    gr.INSTEAD.clear()
    assert calls == [1] and torch.equal(new, gr.run(x, gu, down, t1, t2, ids, w, 10.0))


@pytest.mark.parametrize("what", ["another answer", "a pass that leaves a row out", "two experts exchanged", "no library", "switched off", "the clock fails"])
def test_a_start_without_them(small, caplog, monkeypatch, what):
    times = lambda ways, device: [w() is None or 9.0 - i for i, w in enumerate(ways)]  # noqa: E731
    if what == "another answer":
        real = gw._launches

        def wrong(way, kind):
            run = real(way, kind)

            def launch(a, stream):
                a._obj.scale *= 1.001
                return run(a, stream)
            return launch

        monkeypatch.setattr(gw, "_launches", wrong)
    if what == "a pass that leaves a row out":                                             # the launches of rows - 1 rows: the last row's sums stay as the call before has left them
        real = gw._launches

        def short(way, kind):
            run = real(way, kind)

            def launch(a, stream):
                a._obj.T -= 1
                return run(a, stream)
            return launch

        monkeypatch.setattr(gw, "_launches", short)
    if what == "two experts exchanged":
        monkeypatch.setattr(gr, "distances", lambda *a: (0.5, 0.01))
    if what == "no library":
        monkeypatch.setattr(gw, "load", lambda kind: (_ for _ in ()).throw(RuntimeError("build failed: planted")))
    if what == "switched off":
        monkeypatch.setenv(gw.ENV, "0")
    if what == "the clock fails":
        times = lambda ways, device: (_ for _ in ()).throw(RuntimeError("no time can be read"))  # noqa: E731
    with caplog.at_level(logging.INFO, logger=gw.logger.name):
        assert gw.settle(_fields(), (1, 2), 4, 10.0, times=times, sizes=(H, I)) == {}
    assert gr.INSTEAD == {} and ("off (" if what == "switched off" else "NOT IN USE") in caplog.text


FAULTS = {
    "the rows' codes are one block off": ("eight_words(x.codes + i, b.v);", "eight_words(x.codes + (i ^ 1), b.v);"),
    "the sums of the codes are left out": ("b.sum = (float) (int) (int16_t) (w >> 16);", "b.sum = 0.0f * (float) w;"),
    "the third and fourth row of a pass are the first two": ("Format<TY>::load(row + j * bytes, k, grid);", "Format<TY>::load(row + (j & 1) * bytes, k, grid);"),
    "the second turn reads the first one's rows": ("Format<TY>::load(row + j * kFar * bytes, k, grid);", "Format<TY>::load(row + 0 * j * kFar * bytes, k, grid);"),
    "an expert of three rows loses one": ("if (n == 3) four_rows<TY, 3, KC>", "if (n == 3) four_rows<TY, 2, KC>"),
    "a place behind the last one is read": ("if (e < 0 || e >= a.slots || a.w[me] == 0.0f)", "if (e < 0 || a.w[me] == 0.0f)"),
}


def test_the_bits_show_every_planted_fault(tmp_path, monkeypatch):
    """What test_the_same_bits.. rests on: it is red for each of these."""
    here = pathlib.Path(gr.CSRC)
    root = tmp_path / "python" / "flliper"
    shutil.copytree(here, root / "srt" / "layers" / "moe" / "formhp_csrc")
    ggml = pathlib.Path("jit_kernel/csrc/gguf_llama_mmq/ggml/src")
    shutil.copytree(here.parents[3] / ggml, root / ggml)
    wide = root / "srt" / "layers" / "moe" / "formhp_csrc" / "formhp_gguf_wide.cuh"
    text = wide.read_text(encoding="utf-8")
    monkeypatch.setattr(gr, "CSRC", str(wide.parent))
    for i, (name, (old, new)) in enumerate(FAULTS.items()):
        assert text.count(old) == 1, name
        wide.write_text(text.replace(old, new), encoding="utf-8")
        monkeypatch.setattr(gw, "_LIB", {})
        monkeypatch.setenv("FLLIPER_FORMHP_GRAPH_LIB_DIR", str(tmp_path / str(i)))
        try:
            test_the_same_bits_as_the_other_launches(19, 19, 1)
        except (AssertionError, RuntimeError):                                             # (other bits, or a read outside the fields)
            continue
        pytest.fail(f"not seen: {name}")
