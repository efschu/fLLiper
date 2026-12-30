"""The Engram blocks' matrices in six bits, the GGUF set's or the checkpoint's own rounded (models/deepseek_v41_engram_pack.py): the format against the gguf package's own decoder, the kernels over the host simulation against torch, and which matrix is loaded."""
import json
import types

import numpy as np
import pytest
import torch

from flliper.srt.models import deepseek_v41 as D
from flliper.srt.models import deepseek_v41_engram_pack as P
from flliper.srt.models import deepseek_v41_small as S

HC, H, COLS, EPS = 4, 64, 2048, 1e-6
ROWS = (HC + 1) * H


def _raw(rows=ROWS, cols=COLS, seed=0):
    """Blocks of llama.cpp with every bit pattern, and scales as they are met."""
    g = np.random.default_rng(seed)
    b = g.integers(0, 256, (rows, cols // 256, P.BLOCK), dtype=np.uint8)
    b[..., 208:] = g.uniform(1e-5, 4e-5, (rows, cols // 256, 1)).astype(np.float16).view(np.uint8)
    return torch.from_numpy(b)


def _true(raw):
    gguf = pytest.importorskip("gguf")
    from gguf import quants

    return torch.from_numpy(quants.dequantize(raw.flatten(1).numpy(), gguf.GGMLQuantizationType.Q6_K).copy())


def _made(*s, seed=0):
    return torch.randn(s, generator=torch.Generator().manual_seed(seed))


@pytest.fixture(scope="module")
def sim():
    return S.Small("sim")


def _pack(small, cols=COLS, blocks=(1, 14)):
    w = {l: P.repack(_raw(cols=cols, seed=l)) for l in blocks}
    return P.Pack(w, {l: _made(HC, H, seed=50 + l) for l in blocks}, EPS, small)


def _dense(pack, l, h, x, image=None):
    """What the model computes with the opened matrix, in fp32 (D.Engram.mix as it stands for the checkpoint's)."""
    m = types.SimpleNamespace(raw=lambda name: P.opened(pack.w[l]), get=lambda name: pack.gate[l] if "q_weight" in name else torch.ones(HC, H))
    me = types.SimpleNamespace(cfg=types.SimpleNamespace(hidden=H, hc=HC, eps=EPS), pack=None)
    return D.Engram.mix(me, m, l, h, x, image)


def test_the_format_is_llama_cpp_s():
    raw = _raw(rows=70)
    w = P.repack(raw)
    assert w.shape == (70, COLS // 256 * 210) and torch.allclose(P.opened(w), _true(raw), rtol=1e-6, atol=0)


@pytest.mark.parametrize("cols, tokens", [(2048, 1), (2048, 2), (2048, 3), (6144, 4), (2048, 5), (4096, 6), (2048, 7), (2048, 8), (2048, 11)])
def test_a_round(sim, cols, tokens):
    """Eleven tokens take two launches of each."""
    pack = _pack(sim, cols)
    h, x = _made(tokens, HC, H, seed=3), _made(tokens, 8, cols // 8, seed=4)
    assert pack.takes(h)
    out = pack.mix(14, h, x)
    want = _dense(pack, 14, h, x)
    assert S._off(out - h, want - h) < 1e-5 and out.data_ptr() != h.data_ptr()
    last = (tokens - 1) % 8 + 1
    parts = pack.part[: cols // 2048 * last * ROWS].view(-1, last, ROWS)
    assert S._off(parts.sum(0), x[-last:].flatten(1) @ P.opened(pack.w[14]).T) < 1e-5


@pytest.mark.parametrize("bad", ["half", "apart", "narrow", "many", "rows"])
def test_streams_the_kernels_would_write_past_are_refused(sim, bad):
    pack, h, x = _pack(sim), _made(3, HC, H), _made(3, COLS)
    h = {"half": h.half(), "apart": h.transpose(1, 2).contiguous().transpose(1, 2), "narrow": h[..., :32].contiguous(), "many": _made(25, HC, H)}.get(bad, h)
    with pytest.raises(ValueError, match="in fp32 and"):
        pack.few(1, h, x[:2] if bad == "rows" else _made(25, COLS) if bad == "many" else x)


@pytest.mark.parametrize("typ", [torch.bfloat16, torch.float16])
def test_the_start_s_checks_hold_whatever_type_the_loader_has_set(sim, monkeypatch, typ):
    """The clock makes streams of its own; so does the check, for both kernels."""
    pack, seen, few = _pack(sim), [], P.Pack.few
    monkeypatch.setattr(S, "card_times", lambda ways, device: [w() and 180.0 for w in ways])
    pack.few = lambda l, h, x: seen.append((int(h.shape[0]), h.dtype, x.dtype)) or few(pack, l, h, x)
    old = torch.get_default_dtype()
    try:
        torch.set_default_dtype(typ)
        assert P._wrong(pack) == ""
        assert P._clock(pack).startswith("1: 90 -> 90 (stays), 2: 90 -> 90 (stays), ") and not any(pack.wide.values())
    finally:
        torch.set_default_dtype(old)
    monkeypatch.setattr(S, "card_times", lambda ways, device: (_ for _ in ()).throw(RuntimeError("no time can be read")))
    assert P._clock(pack).startswith("no time (no time can be read)") and pack.wide == {}
    assert {t for t, _, _ in seen} == {1, 2, 3, 4, 5, 6, 8, 12, 16} and all(a == b == torch.float32 for _, a, b in seen)


# ---- on the tensor cores
def _wide(small, **kw):
    pack = _pack(small, **kw)
    pack.wide = dict.fromkeys(P.SIZES, True)
    return pack


def _sums(pack, tokens):
    return pack.part[: pack.cols // P.COLS * tokens * pack.rows].view(-1, tokens, pack.rows).double().sum(0)


@pytest.mark.parametrize("cols, tokens", [(2048, 1), (6144, 5), (2048, 8), (2048, 9), (4096, 12), (6144, 16)])
def test_the_products_on_the_tensor_cores_are_the_exact_ones(sim, cols, tokens):
    """Against the matrix opened in fp64, within what an fp16 weight costs; a token's sums are the same bits whoever else is in the launch."""
    pack = _wide(sim, cols=cols)
    h, x = _made(tokens, HC, H, seed=3), _made(tokens, cols, seed=4).half()
    out = pack.few(14, h, x)
    want, got = x.double() @ P.opened(pack.w[14]).double().T, _sums(pack, tokens)
    assert S._off(got, want) < 5e-4 and S._off(out - h, _dense(pack, 14, h, x.float()) - h) < 2e-3
    swapped = torch.cat([want[:, 1:], want[:, :1]], 1)
    assert S._off(got, swapped) > 0.5
    pack.few(14, h[-1:].contiguous(), x[-1:])
    assert torch.equal(_sums(pack, 1)[0], got[-1])


def test_rows_with_tiny_scales_lose_nothing(sim):
    """A whole row below 1e-3: its scales are no normal numbers of fp16, 256 times as large they are."""
    raw = _raw(seed=7)
    raw[..., 208:] = torch.from_numpy(np.full((ROWS, COLS // 256, 1), 2e-7, dtype=np.float16).view(np.uint8))
    pack = P.Pack({1: P.repack(raw)}, {1: _made(HC, H, seed=51)}, EPS, sim)
    pack.wide = dict.fromkeys(P.SIZES, True)
    x = _made(3, COLS, seed=4).half()
    pack.few(1, _made(3, HC, H), x)
    assert float(P.opened(pack.w[1]).abs().max()) < 1e-3 and S._off(_sums(pack, 3), x.double() @ P.opened(pack.w[1]).double().T) < 5e-4


def test_how_many_tokens_a_launch_takes(sim, monkeypatch):
    pack, said = _pack(sim), []
    monkeypatch.setattr(sim, "_go", lambda f, a, like: said.append((type(a).__name__, int(a.T))), raising=False)
    go = lambda n: (said.clear(), pack.few(1, _made(n, HC, H), _made(n, COLS)), [v for v in said if v[0] != "Mix"], [v[1] for v in said if v[0] == "Mix"])[2:]  # noqa: E731
    assert go(12) == ([("Six", 8), ("Six", 4)], [8, 4]) and go(24) == ([("Six", 8)] * 3, [8] * 3)
    pack.wide = {8: True, 12: True, 16: True}
    assert go(4) == ([("Six", 4)], [4]) and go(8) == ([("SixWide", 8)], [8]) and go(12) == ([("SixWide", 12)], [12]) and go(9) == ([("SixWide", 9)], [9])
    assert go(20) == ([("SixWide", 16), ("Six", 4)], [16, 4]) and go(24) == ([("SixWide", 16), ("SixWide", 8)], [16, 8])
    pack.wide = {8: True, 12: False, 16: False}
    assert go(12) == ([("SixWide", 8), ("Six", 4)], [8, 4])


@pytest.mark.parametrize("rows", [torch.float16, torch.float32])
def test_a_round_that_takes_both(sim, rows):
    """Twenty tokens: sixteen in one launch, four by the first kernel behind it, each with the rows in the form it reads."""
    pack = _pack(sim)
    pack.wide = {16: True}
    h, x = _made(20, HC, H, seed=3), _made(20, COLS, seed=4).half()
    out = pack.few(1, h, x.to(rows))
    assert S._off(out - h, _dense(pack, 1, h, x.float()) - h) < 2e-3


def test_the_start_takes_the_faster_one_for_every_number_of_tokens(sim, monkeypatch):
    pack = _pack(sim)
    monkeypatch.setattr(P, "_wrong", lambda p: "" if p.wide else pytest.fail("the check has to go by the tensor cores"))
    monkeypatch.setattr(pack, "few", lambda l, h, x: None)
    n = iter(P.SIZES)
    monkeypatch.setattr(S, "card_times", lambda ways, device: (lambda t: [2 * 25.0 * t, 2 * 85.0])(next(n)))
    text = P._clock(pack)
    assert pack.wide == {1: False, 2: False, 3: False, 4: True, 6: True, 8: True, 12: True, 16: True} and "3: 75 -> 85 (stays), 4: 100 -> 85, " in text
    monkeypatch.setenv(P.ENV_TILES, "0")
    monkeypatch.setattr(S, "card_times", lambda ways, device: [100.0] if len(ways) == 1 else pytest.fail("both"))
    assert f"left out: {P.ENV_TILES}=0" in P._clock(pack) and pack.wide == {}


@pytest.mark.parametrize("fault", ["the high bits", "the scale", "the other row", "another column", "the last tokens"])
def test_the_start_sees_a_wrong_product(tmp_path, monkeypatch, caplog, fault):
    import pathlib
    import shutil

    old, new = {"the high bits": ("(((k.hi >> (2 * i + 2)) & 3u) << 20);", "(((k.hi >> (2 * i)) & 3u) << 20);"),
                "the scale": ("half_bits(now[p][i].s * 256.0f), two", "half_bits(now[p][0].s * 256.0f), two"),
                "the other row": ("+ r + (i >> 1)] = d[s][i]", "+ r + 1 - (i >> 1)] = d[s][i]"),
                "another column": ("mma16816(d[s], f[0][2], f[1][2], f[0][3], f[1][3], u[p][s].z, u[p][s].w);", "mma16816(d[s], f[0][2], f[1][2], f[0][3], f[1][3], u[p][s].w, u[p][s].z);"),
                "the last tokens": ("if (t < a.T) a.part[((size_t) seg * a.T + t) * a.R + r + (i >> 1)]", "if (t < a.T && t < 11) a.part[((size_t) seg * a.T + t) * a.R + r + (i >> 1)]")}[fault]
    d = tmp_path / "csrc"
    d.mkdir()
    for n in S.sources("sim"):
        shutil.copy(pathlib.Path(S.CSRC) / n, d / n)
    text = (d / "formhp_ds41_small.cuh").read_text(encoding="utf-8")
    assert text.count(old) == 1, text.count(old)
    (d / "formhp_ds41_small.cuh").write_text(text.replace(old, new), encoding="utf-8")
    monkeypatch.setattr(S, "CSRC", str(d))
    monkeypatch.setenv("FLLIPER_FORMHP_GRAPH_LIB_DIR", str(tmp_path / "lib"))
    monkeypatch.setattr(S, "card_times", lambda ways, device: [w() and 1.0 for w in ways] if len(ways) == 1 else pytest.fail("a wrong kernel is not clocked"))
    pack = _pack(S.Small("sim"))
    assert "left out: the products of" in P._clock(pack) and pack.wide == {} and "NOT IN USE" in caplog.text

def test_no_block_counts_on_another_ones_having_run(sim):
    pack, h, x = _pack(sim), _made(3, HC, H, seed=3), _made(3, COLS, seed=4)
    first = pack.few(1, h, x)
    sim.lib.formhp_ds41_small_sim_backwards(1)
    try:
        assert torch.equal(pack.few(1, h, x), first)
    finally:
        sim.lib.formhp_ds41_small_sim_backwards(0)


@pytest.mark.parametrize("kernels", [True, False])
@pytest.mark.parametrize("image", [False, True])
def test_a_prompt(sim, monkeypatch, kernels, image):
    """Pieces of four tokens; the matrix is opened once a fifth, however many pieces there are."""
    monkeypatch.setattr(D, "PIECE_ROWS", 4), monkeypatch.setattr(P, "STEP", 48)
    pack = _pack(sim if kernels else None)
    h, x = _made(P.FEW + 3, HC, H, seed=3), _made(P.FEW + 3, COLS, seed=4)
    picture = torch.arange(P.FEW + 3) % 3 == 0 if image else None
    opened, real = [], pack.open
    pack.open = lambda l, c, *a: opened.append(c) or real(l, c, *a)
    out = pack.mix(1, h, x, picture)
    want = _dense(pack, 1, h, x, picture)
    assert opened == [0, 1, 2, 3, 4] and S._off(out - h, want - h) < 2e-3
    assert not image or torch.equal(out[picture], h[picture])


@pytest.mark.parametrize("T", [3, 32])
def test_a_round_s_matrix_keeps_its_place(monkeypatch, T):
    """A recording has the address its matrix is opened at. RED before: the first prompt that needed a larger scratch gave that memory up, and the rounds that read prompts wrote on into it. (Without the kernels every round opens it.)"""
    from flliper.srt.layers.quantization import exl3

    monkeypatch.setattr(exl3, "_UNPACK_BUF", {})
    pack, opened_at = _pack(None), []
    h, x = _made(T, HC, H, seed=1), _made(T, COLS, seed=2)
    pack.stands()
    want = pack.mix(1, h, x)
    at, size = pack.place.data_ptr(), int(pack.place.numel())
    exl3._unpack_buffer(pack.part.device, 4 * size)                                             # (a prompt's log probabilities)
    assert exl3._unpack_buffer(pack.part.device, 1).data_ptr() != at
    monkeypatch.setattr(P.Pack, "open", lambda self, *a, was=P.Pack.open: (lambda w: (opened_at.append(w.data_ptr()), w)[1])(was(self, *a)))
    with D.few_rows(T):
        got = pack.mix(1, h, x)
    assert set(opened_at) == {at} and torch.equal(got, want)
    del opened_at[:]
    pack.mix(1, h, x)
    assert (at in opened_at) == (T <= D.FEW_ROWS[0])                                            # (a prompt's pass: the card's scratch, whichever that is)
    pack.place = None
    with D.few_rows(T), pytest.raises(RuntimeError, match="nobody holds"):
        pack.mix(1, h, x)


def test_the_model_s_own_calls_go_there(sim):
    """A round's (mix) and a prompt's (add), streams in fp16 too."""
    pack, x = _pack(sim), _made(11, COLS, seed=4)
    me = types.SimpleNamespace(pack=pack, table={1: types.SimpleNamespace(load=lambda rows, device: lambda a, e: x[a:e])}, device=torch.device("cpu"))
    h = _made(3, HC, H, seed=3)
    assert torch.equal(D.Engram.mix(me, None, 1, h, x[:3]), pack.few(1, h, x[:3]))
    for kind in (torch.float32, torch.bfloat16):
        h = _made(11, HC, H, seed=3).to(kind)
        want = _dense(pack, 1, h.float(), x)
        got = D.Engram.add(me, None, 1, h, None)
        assert got is h and h.dtype == kind and S._off(got, want) < (1e-3 if kind == torch.float32 else 5e-3)


@pytest.mark.parametrize("narrow", [False, True])
@pytest.mark.parametrize("image", [False, True])
def test_a_stage_s_streams(sim, monkeypatch, narrow, image):
    """The pipeline's home card: streams in fp16 with a scale each, or in fp32."""
    from flliper.srt.models import deepseek_v41_stage as ST

    monkeypatch.setattr(D, "PIECE_ROWS", 4), monkeypatch.setattr(ST.Part.__mro__[1], "block", lambda self, l: None)
    pack, x, true = _pack(sim), _made(11, COLS, seed=4), _made(11, HC, H, seed=3) * torch.tensor([1e-3, 1.0, 40.0, 9e4])[None, :, None]
    me = object.__new__(ST.Part)
    h, scale = torch.empty_like(true).half() if narrow else true.clone(), None
    if narrow:
        scale = ST.narrow(true, h)
    clock = types.SimpleNamespace(part=lambda name: __import__("contextlib").nullcontext())
    engram = types.SimpleNamespace(pack=pack, table={14: types.SimpleNamespace(load=lambda rows, device: lambda a, e: x[a:e])})
    picture = torch.arange(11) % 3 == 0 if image else None
    me.__dict__.update(text=types.SimpleNamespace(cfg=types.SimpleNamespace(engram_layers=(1, 14), window=4), engram=engram, taps=(), back=0), rows=[None, "rows"], h=h, scale=scale, n=11, image=picture, ends=0, comes=[], here=0,
                       supply=types.SimpleNamespace(clock=clock))
    before = me.wide(0, 11).clone()
    ST.Part.block(me, 14)
    want = _dense(pack, 14, before, x, picture)
    assert all(S._off(me.wide(0, 11)[:, c], want[:, c]) < 2e-3 for c in range(HC)) and all(torch.equal(me.stream(2, 9, c), me.wide(2, 9)[:, c]) for c in range(HC))


@pytest.mark.parametrize("what", ["", "six", "mix", "open_rows"])
def test_the_check_at_the_start(sim, what):
    """Right over the kernels as they stand; a launch that does nothing is seen."""
    k = types.SimpleNamespace(_go=lambda f, a, like: S.Small._go(f, a, like), **{f"_{n}": getattr(sim, f"_{n}") for n in ("six", "mix", "open_rows")})
    if what:
        setattr(k, f"_{what}", lambda a, stream: 0)
    why = P._wrong(_pack(k))
    assert bool(why) == bool(what), why


def test_it_refuses_what_it_is_not_written_for(sim):
    b = torch.zeros(4096, dtype=torch.float32)
    p = b.data_ptr() + (-b.data_ptr() % 16)
    for bad in (dict(R=65), dict(D=1024), dict(T=0), dict(T=9), dict(w=p + 2)):
        with pytest.raises(RuntimeError, match="does not take"):
            sim._go(sim._six, S.Six(**{**dict(w=p, x=p, part=p, R=64, D=2048, T=1), **bad}), b)
    with pytest.raises(RuntimeError, match="does not take"):
        sim._go(sim._mix, S.Mix(p, p, p, p, 1, 4, 62, 1, EPS), b)


# ---- which matrix is loaded ------------------------------------------------------------------------------------------------------------------------------
@pytest.fixture()
def folders(tmp_path, monkeypatch):
    """A checkpoint and a GGUF set beside it with the same matrices. ``make(kind, spoil)``."""
    gguf = pytest.importorskip("gguf")
    from safetensors.torch import save_file

    from flliper.srt.layers.moe import gguf_layout

    monkeypatch.delenv(P.ENV, raising=False)
    cfg = types.SimpleNamespace(hidden=H, hc=HC, engram_layers=(1, 14), engram={"engram_max_ngram_size": 3, "engram_n_heads": 8, "engram_head_dim": 128}, eps=EPS)
    monkeypatch.setattr(D.V41Config, "from_dir", classmethod(lambda cls, path: cfg))

    def make(spoil="", kind=None):
        P._find.cache_clear(), P._own.cache_clear()
        own, theirs = tmp_path / f"own{spoil}", tmp_path / f"set{spoil}"
        own.mkdir(), theirs.mkdir()
        raws = {l: _raw(seed=l) for l in cfg.engram_layers}
        save_file({P.name_of(l): (_true(r) * (1 + 0.02 * _made(ROWS, COLS, seed=l))).half() for l, r in raws.items()}, str(own / "a.safetensors"))
        (own / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {P.name_of(l): "a.safetensors" for l in raws}}))
        w = gguf.GGUFWriter(str(theirs / "x.gguf"), "deepseek4")
        for l, r in raws.items():
            if spoil == "one is missing" and l == 14:
                continue
            r = r.flip(0) if spoil == "another model's" else r
            if spoil == "another type":
                w.add_tensor(f"blk.{l}.engram_kv.weight", _true(r).numpy())
            else:
                w.add_tensor(f"blk.{l}.engram_kv.weight", r.flatten(1).numpy(), raw_dtype=gguf.GGMLQuantizationType.Q6_K)
        w.add_tensor("blk.0.ffn_gate_exps.weight", np.zeros((2, 4, 32), np.float32))
        w.write_header_to_file(), w.write_kv_data_to_file(), w.write_tensors_to_file(), w.close()
        file = str(theirs / "x.gguf")
        monkeypatch.setattr(gguf_layout, "experts_source", lambda model, env=None: str(theirs) if spoil != "no set" else str(own))
        import flliper.srt.expfmt.loaders.gguf as G

        monkeypatch.setattr(G, "open_checkpoint", lambda d: types.SimpleNamespace(files=[file], _reader=lambda path: gguf.GGUFReader(path)))
        return str(own), raws

    yield make
    P._find.cache_clear(), P._own.cache_clear()


def test_the_set_s_matrices_are_loaded(folders, monkeypatch):
    monkeypatch.setattr(P, "STEP", 96)
    own, raws = folders()
    got = P.load(own, "cpu")
    assert sorted(got) == [1, 14] and all(torch.equal(got[l], P.repack(raws[l])) for l in raws)
    names, beside = P.booked(own)
    pack = P.Pack(got, {l: torch.ones(HC, H) for l in got}, EPS)
    assert names == {P.name_of(l): got[l].numel() for l in got} and beside == pack.part.nbytes
    assert P.replaces(own, P.name_of(1)) and not P.replaces(own, "layers.1.engram.q_weight")


@pytest.mark.parametrize("spoil", ["no set", "one is missing", "another model's", "another type"])
def test_without_the_set_s_the_checkpoint_s_are_rounded(folders, monkeypatch, spoil):
    """The same six bits, the same bytes booked as loaded, and as far off the checkpoint as llama.cpp's own rounding is."""
    from safetensors.torch import load_file

    monkeypatch.setattr(P, "STEP", 96)
    own, _ = folders(spoil)
    got, true = P.load(own, "cpu"), load_file(own + "/a.safetensors")
    assert sorted(got) == [1, 14] and all(g.at == P.OWN for g in P.find(own)[0].values())
    for l, w in got.items():
        x = true[P.name_of(l)].float()
        assert torch.equal(w, P.repack(P.six_bits(x))) and float(((P.opened(w) - x).norm(dim=1) / x.norm(dim=1)).max()) < 0.03
    names, beside = P.booked(own)
    assert names == {P.name_of(l): got[l].numel() for l in got} and beside == P.part_bytes(ROWS, COLS) and P.replaces(own, P.name_of(1))


@pytest.mark.parametrize("spoil", ["switched off", "a shape the kernels do not take"])
def test_the_checkpoint_s_stay(folders, monkeypatch, spoil):
    own, _ = folders("no set" if spoil != "switched off" else spoil)
    monkeypatch.setenv(P.ENV, "0") if spoil == "switched off" else monkeypatch.setattr(P, "COLS", 4096)
    says = {"switched off": "=0"}.get(spoil, f"no matrix of {ROWS} x {COLS}")
    assert says in P.find(own)[1] and P.load(own, "cpu") == {} and P.booked(own) == ({}, 0) and not P.replaces(own, P.name_of(1)) and P.of({}, None) is None


def _at_most(w):
    """[rows, B, 16]: the squares of what sixteen values can be off at most in the blocks ``w``. A value is half a step of its scale off, the largest one, which the scale is made for, up to a whole one; and it counts the scale up
    to 32 times, which itself is off by half of one of its eight-bit steps and by its part of the fp16's rounding."""
    d, s = w[..., 208:210].contiguous().view(torch.float16).double().abs(), w[..., 192:208].contiguous().view(torch.int8).double().abs()
    last = torch.where(d < 2.0**-14, 2.0**-24, 2.0 ** (torch.floor(torch.log2(d.clamp_min(2.0**-14))) - 10))
    step, scale = (s + 0.5) * d, 16 * d + 16 * s * last
    return 15 * (step / 2 + scale) ** 2 + (step + scale) ** 2


def test_the_rounding_is_llama_cpp_s():
    """Against its own function in the library the processor's GGUF experts are computed with: nearly every byte, and over many rows no larger an error.

    Both take the scale that leaves the least error of nineteen, and add sixteen products up in fp32 for it, in another order. Where two scales are equally good up to that rounding (nine of ten differences in random rows: to 3e-7) either may
    win. They are as good by the measure that weighs a value with its square; a plain sum of squares, as here, may be larger or smaller by it. So a single row says little: of 3 000 random ones 412 come out larger and 429 smaller, the
    worst by 1.5 %, of 384 of the checkpoint's 56 and 69, by 0.2 %. The mean does, and a row is held to what the groups that differ can make of it."""
    import ctypes

    from flliper.srt.expfmt.kernel_impl import gguf_cpu

    theirs = ctypes.CDLL(gguf_cpu.build_library()).quantize_row_q6_K_ref
    theirs.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]
    x = torch.cat([_made(340, COLS, seed=5) * 0.02, _made(340, COLS, seed=6) ** 3, _made(8, COLS, seed=7).half().float()])
    x[3, 256:512], x[4, 16:32], x[5], x[6, 7] = 0.0, 0.0, x[5] * 1e-20, 50.0
    want = np.zeros((len(x), COLS // 256, P.BLOCK), np.uint8)
    theirs(x.contiguous().numpy().ctypes.data, want.ctypes.data, x.numel())
    mine, want = P.six_bits(x), torch.from_numpy(want)
    assert mine.shape == want.shape and float((mine == want).float().mean()) > 0.995
    rest = lambda w: (P.opened(P.repack(w)).double() - x.double()).square().view(len(x), -1, 16).sum(-1)  # noqa: E731 -- [rows, groups]
    a, b, rows = rest(mine), rest(want), torch.arange(len(x)) != 5
    ratio = lambda e: float((e.sum(1) / b.sum(1))[rows].sqrt().mean())  # noqa: E731
    assert ratio(a) < 1.0003                                                            # (measured with 300 to 1 500 rows of either kind: 0.99985 to 1.00008)
    other = (P.opened(P.repack(mine)) != P.opened(P.repack(want))).view(len(x), -1, 16).any(-1)
    most = torch.maximum(_at_most(mine), _at_most(want)).view(len(x), -1)
    assert bool((a[other] <= most[other]).all()) and bool((a.sum(1) <= b.sum(1) + (other * (most - b)).sum(1) + 1e-12 * b.sum(1)).all())
    assert float((a.sum(1).sqrt() / x.double().norm(dim=1).clamp_min(1e-30))[rows].max()) < 0.06
    spoilt = mine.clone()
    spoilt[:, 1::4, 192] = (spoilt[:, 1::4, 192].view(torch.int8).int() * 15 // 16).to(torch.int8).view(torch.uint8)      # one scale of 64 a sixteenth too small: the bytes alone do not show it
    assert float((spoilt == want).float().mean()) > 0.995 and ratio(rest(spoilt)) > 1.0003
    assert not P.opened(P.repack(mine))[3, 256:512].any() and not P.opened(P.repack(mine))[5].any()
    assert torch.equal(P.six_bits(x[:9]), mine[:9])                                    # a row's bytes do not depend on the rows beside it


def test_the_sizes_of_the_model():
    """123 MiB a block where the checkpoint has 300, and 4.7 MiB for a round's sums, of sixteen tokens."""
    g = P.Found("", 0, 25600, 6144)
    assert g.nbytes == 129_024_000 and P.part_bytes(g.rows, g.cols) == 4 * 16 * 25600 * 3
