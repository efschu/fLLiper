"""The packed products of a round of one to four tokens through ExLlamaV3's kernels for few rows (models/deepseek_v41_few_rows.py): which calls may leave the number of blocks open, and that no other ever does."""
import logging
import types

import pytest
import torch

from flliper.srt.expfmt.kernel_impl import exl3_cuda
from flliper.srt.layers.quantization import exl3
from flliper.srt.models import deepseek_v41_exl3_rows as W
from flliper.srt.models import deepseek_v41_few_rows as F
from flliper.srt.models import deepseek_v41_server as S

SMS = 170


class Ext:
    """The library: a product by a matrix the trellis stands for. ``asked`` = (rows, words, how many blocks were asked for, a list of products was given). ``off`` = how wrong its kernels for few rows are, ``idle`` = they write
    nothing, ``says`` = what it returns for them."""

    def __init__(self, path, off=0.0, idle=False, says=0):
        self.asked, self.off, self.idle, self.says, self.__file__ = [], off, idle, says, str(path)

    def _done(self, sms, places):
        for y, a, tr in places if sms or not self.idle else ():
            y.copy_(a.float() @ self._weight(tr) * (1.0 + (self.off if sms == 0 else 0.0)))
        return 7 if sms else self.says

    def _weight(self, tr):
        return torch.randn((int(tr.shape[0]) * 16, int(tr.shape[1]) * 16), generator=torch.Generator().manual_seed(int(tr[0, 0, 0])))

    def exl3_gemm(self, a, tr, y, suh, had, svh, shape, mcg, mul1, sms):
        assert shape == -1 and (mcg, mul1) == (False, True)
        self.asked.append((int(a.shape[0]), int(tr.shape[2]), sms, None))
        return self._done(sms, [(y, a, tr)])

    def exl3_mgemm(self, a, tr, c, suh, had, svh, idx, weights, K, shape, mcg, mul1, lo, hi, sms, tokens, n, ptrs):
        assert shape == -1 and weights is None and (lo, hi) == (-1, -1) and tokens == 1
        self.asked.append((int(a.shape[1]), round(K * 16), sms, idx is not None))
        return self._done(sms, [(y, a[i if int(a.shape[0]) > 1 else 0], w) for i, (y, w) in enumerate(zip(c if ptrs is None else ptrs, tr or ()))])


class Wide:
    """The kernel for more rows: as many sums, asked for with the products themselves. ``sides`` = (tokens, whose workspace)."""

    def __init__(self, ext, off=0.0):
        self.ext, self.off, self.sides = ext, off, []

    def launch(self, a, packs, outs, side=False, split=0):
        self.sides.append((int(a.shape[-2]), side))
        for i, (p, y) in enumerate(zip(packs, outs)):
            assert W.takes(int(a.shape[-1]), [int(v["trellis"].shape[1]) * 16 for v in packs], int(p["trellis"].shape[2]), int(a.shape[-2])) and y.is_contiguous()
            y.copy_((a if a.dim() == 2 else a[i]).float() @ self.ext._weight(p["trellis"]) * (1.0 + self.off))
        return 0


class Trunk(S._Trunk):
    """Several products in one launch without a card: the tensors stand where their addresses do."""

    def _bundle(self, names, rows, apart):
        if (names, rows) not in self._bundles:
            ps, shape = [self.packed[n]["trellis"] for n in names], (rows, apart, *names[0].split(".")[2:])
            out = [int(p.shape[1]) * 16 for p in ps]
            c = self._scratch.setdefault(shape, torch.full((len(ps), rows, max(out)), float("nan")).half())
            self._bundles[names, rows] = {"names": names, "c": c, "had": None, "c_ptrs": [v.flatten()[: rows * n].view(rows, n) for v, n in zip(c, out)], "n": out, "idx": torch.arange(len(ps))[None], "out": out, "apart": apart,
                                          "K": int(ps[0].shape[2]) / 16.0, "trellis": ps, "suh": None, "svh": None}
        return self._bundles[names, rows]


def _trunk(bits=5, search_bits=6, layers=3, kind=Trunk):
    c = types.SimpleNamespace(layers=layers, groups=2)
    t = kind(c, torch.device("cpu"))
    seed = iter(range(1, 999))

    def put(name, k, n, b):
        tr = torch.zeros((k // 16, n // 16, 16 * b), dtype=torch.int16)
        tr[0, 0, 0] = next(seed)
        t.put(name + ".trellis", tr), t.put(name + ".suh", torch.ones(k).half()), t.put(name + ".svh", torch.ones(n).half())

    for l in range(layers):
        put(f"layers.{l}.attn.wq_a", 256, 128, bits), put(f"layers.{l}.attn.wkv", 256, 256, bits), put(f"layers.{l}.attn.wq_b", 128, 512, bits), put(f"layers.{l}.attn.wo_b", 256, 256, bits)
        for g in range(2):
            put(f"layers.{l}.attn.wo_a.slice.{g}", 256, 128, bits)
        put(f"layers.{l}.ffn.shared_experts.w1", 256, 384, bits), put(f"layers.{l}.ffn.shared_experts.w3", 256, 384, bits), put(f"layers.{l}.ffn.shared_experts.w2", 384, 256, bits)
    put("layers.1.attn.indexer.wq_b", 128, 128, search_bits), put("head", 256, 1024, 6), put("mtp.0.attn.wq_b", 128, 512, 3)
    return t


@pytest.fixture()
def lib(tmp_path, monkeypatch):
    def make(text=b"..exl3_mgemm_fp32_try_launch..", wide=0.0, **how):
        p = tmp_path / "ext.so"
        p.write_bytes(text)
        e = Ext(p, **how)
        monkeypatch.setattr(exl3_cuda, "ext", lambda: e)
        monkeypatch.setattr(W, "of", lambda device: (None, wide) if isinstance(wide, str) else (Wide(e, wide), ""))
        return e

    monkeypatch.setattr(exl3, "gemm_force_sms", lambda device: SMS)
    monkeypatch.setattr(W, "misplaced", lambda packed: "")          # (the processor's small tensors lie anywhere)
    monkeypatch.delenv(F.ENV, raising=False), monkeypatch.delenv("EXL3_FP32_GEMV", raising=False)
    return make


@pytest.mark.parametrize("k, out, words, tokens, may", [
    (1280, (32768,), 80, 3, True), (5120, (1280, 512), 80, 4, True), (4096, (1024,) * 8, 80, 2, True), (8192, (5120,), 80, 1, True), (5120, (129280,), 96, 4, True),
    (1280, (32768,), 80, 5, False), (1280, (32768,), 80, 0, False),          # more tokens than they take
    (1280, (32768,), 48, 2, False), (1280, (32768,), 40, 1, False), (1280, (32768,), 144, 1, False),          # three bits, half steps, nine
    (1280, (32704,), 80, 1, False), (1200, (32768,), 80, 1, False), (1280, (512, 100), 80, 1, False),          # not in parts of 128
    (16384, (1048576 + 128,), 80, 1, False), (8192, (1040384,), 80, 4, False)])          # more columns than counters; more partial sums than there is room for
def test_which_calls_they_take(k, out, words, tokens, may):
    assert F.fits(k, out, words, tokens) is may


def test_every_product_of_a_round_goes_the_faster_way(lib, caplog, monkeypatch):
    """The second way is faster for two, three and eight tokens only."""
    e, t = lib(), _trunk()
    asked = []
    monkeypatch.setattr(F, "key_of", lambda packed, names, T, apart, real=F.key_of: asked.append(T) or real(packed, names, T, apart))
    with caplog.at_level(logging.INFO):
        F.settle(t, times=lambda ways, device: [w() and 0 or 0 for w in ways] and ([9.0, 5.0] if asked[-1] in (2, 3, 8) else [5.0, 9.0]))
    assert t.few and all(quick is (key[3] in (2, 3, 8)) for key, quick in t.few.items())
    assert {key[3] for key in t.few} == {1, 2, 3, 4, 6, 8, 12} and all((F.fits if key[3] <= 4 else W.takes)(*key[:4]) for key in t.few)
    assert {key[1] for key in t.few} == {(128, 256), (512,), (128, 128), (256,), (384, 384), (128,), (1024,)}          # (w2 has the head's inputs and wo_b's outputs, but rows of its own size)
    assert "wq_b 1: " in caplog.text and "(stays)" in caplog.text and "NOT IN USE" not in caplog.text
    assert all(rows <= 4 and words >= 80 for rows, words, sms, _ in e.asked if sms == 0)
    e.asked.clear(), t.wide.sides.clear()
    for T in (1, 2, 3, 4, 5, 6, 8, 12, 100):
        for name in ("layers.0.attn.wq_b", "layers.2.attn.wo_b", "layers.1.attn.indexer.wq_b", "head", "mtp.0.attn.wq_b"):
            t.lin(name, torch.ones(T, t.packed[name]["trellis"].shape[0] * 16))
    assert {(rows, words) for rows, words, sms, _ in e.asked if sms == 0} == {(T, w) for T in (2, 3) for w in (80, 96)}
    assert all(sms == (0 if rows in (2, 3) and words != 48 else SMS) for rows, words, sms, _ in e.asked)
    assert t.wide.sides == [(8, False)] * 4 and [words for rows, words, _, _ in e.asked if rows == 8] == [48]
    t.lin("layers.0.ffn.shared_experts.w2", torch.ones(8, 384)), t.many(("layers.0.ffn.shared_experts.w1", "layers.0.ffn.shared_experts.w3"), torch.ones(8, 256)), t.many(("layers.0.attn.wq_a", "layers.0.attn.wkv"), torch.ones(8, 256))
    assert t.wide.sides[4:] == [(8, True), (8, True), (8, False)]


@pytest.mark.parametrize("quick", [True, False])
@pytest.mark.parametrize("apart", [True, False])
def test_several_products_in_one_launch(lib, quick, apart):
    """The kernels for few rows take no list of products; the fixed launch keeps it."""
    e, t = lib(), _trunk()
    out = [128, 128] if apart else [128, 256]
    b = {"c": torch.zeros(2, 3, max(out)).half(), "had": None, "c_ptrs": None, "n": None, "idx": torch.arange(2)[None], "out": out, "K": 5.0, "apart": apart, "trellis": None, "suh": None, "svh": None}
    t.few = {(256, tuple(out), 80, 3, apart): quick, (256, tuple(out), 80, 3, not apart): not quick}
    t._run(b, torch.zeros(2 if apart else 1, 3, 256).half(), apart)
    t._run({**b, "c": torch.zeros(2, 6, max(out)).half()}, torch.zeros(2 if apart else 1, 6, 256).half(), apart)
    assert e.asked == [(3, 80, 0 if quick else SMS, not quick), (6, 80, SMS, True)] and t.launched == 7


OFF = {"switched off": (F.ENV, "0"), "their own switch": ("EXL3_FP32_GEMV", "0"), "a word is a zero there": ("EXL3_FP32_GEMV", "off"), "prompts beside the rounds": ("FLLIPER_FORMHP_PREFILL_FIRST", "0")}


@pytest.mark.parametrize("why", ["another answer", "it writes nothing", "another kernel ran", "it does not say which", "no such kernels", "it fails", *OFF])
def test_the_fixed_launch_stays(lib, monkeypatch, caplog, why):
    """(For the rounds of more tokens there is no kernel here either.)"""
    how = {"another answer": {"off": 0.1}, "it writes nothing": {"idle": True}, "another kernel ran": {"says": 90}, "it does not say which": {"says": None}, "no such kernels": {"text": b"nothing"}}
    e, t = lib(wide="none here", **how.get(why, {})), _trunk()
    if why in OFF:
        monkeypatch.setenv(*OFF[why])

    def times(ways, device):
        raise RuntimeError("no clock")

    with caplog.at_level(logging.INFO):
        F.settle(t, times=times if why == "it fails" else lambda ways, device: [9.0, 5.0])
    assert t.few == {}
    assert ("off (" if why in OFF else "NOT IN USE") in caplog.text and F.booked_mib() == (0 if why in OFF else 24) and t.wide is None
    assert why != "it writes nothing" or "off the fixed launch's answer" in caplog.text
    e.asked.clear()
    t.lin("layers.0.attn.wq_b", torch.ones(2, 128))
    assert e.asked == [(2, 80, SMS, None)]


@pytest.mark.parametrize("wrong", ["the library's", "ours", "ours is not there", "a matrix of the last block"])
def test_one_of_the_two_alone(lib, caplog, monkeypatch, wrong):
    """What is wrong with one kernel takes nothing from the other one's rounds."""
    monkeypatch.setattr(W, "misplaced", lambda packed: "layers.2 lies in pieces" if wrong == "a matrix of the last block" else "")
    e, t = lib(**({"off": 0.1} if wrong == "the library's" else {"wide": 0.1 if wrong == "ours" else "no compiler" if wrong == "ours is not there" else 0.0})), _trunk()
    F.settle(t, times=lambda ways, device: [9.0, 5.0])
    assert {key[3] for key in t.few} == ({6, 8, 12} if wrong == "the library's" else {1, 2, 3, 4}) and all(t.few.values())
    assert (t.wide is not None) is (wrong == "the library's") and caplog.text.count("NOT IN USE") == 1
    e.asked.clear()
    for T in (2, 8):
        t.lin("layers.0.attn.wo_b", torch.ones(T, 256))
    assert e.asked == ([(2, 80, SMS, None)] if wrong == "the library's" else [(2, 80, 0, None), (8, 80, SMS, None)])


def test_a_workspace_nobody_uses_goes_back(lib):
    e, t = lib(), _trunk()
    F.settle(t, times=lambda ways, device: [5.0, 9.0])
    assert t.few and not any(t.few.values()) and t.wide is None
    t.lin("layers.0.attn.wo_b", torch.ones(8, 256))


def test_beside_routed_experts_of_the_same_library_the_shared_one_keeps_the_fixed_launch(lib):
    e, t = lib(), _trunk()
    F.settle(t, shared=False, times=lambda ways, device: [9.0, 5.0])
    e.asked.clear()
    for part, k in (("ffn.shared_experts.w1", 256), ("ffn.shared_experts.w2", 384), ("attn.wo_b", 256)):
        t.lin(f"layers.0.{part}", torch.ones(2, k))
    assert [sms for _, _, sms, _ in e.asked] == [SMS, SMS, 0]


def test_every_block_is_compared(lib, monkeypatch, caplog):
    """One block's product is another one: none goes that way."""
    e, t = lib(wide="none here"), _trunk()
    bad, right = int(t.packed["layers.2.attn.wo_b"]["trellis"][0, 0, 0]), e._done
    monkeypatch.setattr(e, "_done", lambda sms, places: right(sms, [(y, a * 2 if sms == 0 and int(tr[0, 0, 0]) == bad else a, tr) for y, a, tr in places]))
    F.settle(t, times=lambda ways, device: [9.0, 5.0])
    assert t.few == {} and "layers.2.attn.wo_b" in caplog.text


def test_products_that_are_no_single_launch_are_left_alone(lib):
    e, t = lib(), _trunk(kind=S._Trunk)          # (no card: no bundles)
    F.settle(t, times=lambda ways, device: [9.0, 5.0])
    assert t.few and all(len(key[1]) == 1 for key in t.few)


def test_the_plan_holds_their_workspace(monkeypatch):
    import flliper.srt.formhp_loader_plan as LP
    import flliper.srt.formhp_model_geometry as MG
    from flliper.srt import formhp_construct as FC
    from flliper.srt.formhp_plan import FormHPPosts

    text = dict(num_hidden_layers=40, sliding_window=128, head_dim=512, index_head_dim=128, compress_ratios=[0, 0] + [2] * 18 + [1] * 20, kv_source_layer_ids=[2, 8, 14, 20], num_nextn_predict_layers=3)
    monkeypatch.setattr(LP, "read_tensor_table", lambda d: []), monkeypatch.setattr(MG, "read_config", lambda d: {"text_config": text})
    monkeypatch.delenv(F.ENV, raising=False), monkeypatch.delenv("EXL3_FP32_GEMV", raising=False)
    mib = lambda: FC._measure_posts_ds41(FormHPPosts.section_2_3(mtp_gib=0.0), "a model")[0].dense_gib * 1024  # noqa: E731
    with_ = mib()
    monkeypatch.setenv(F.ENV, "0")
    assert mib() == pytest.approx(FC.DS41_WORK_MIB) and with_ == pytest.approx(FC.DS41_WORK_MIB + 16 + 8)


def test_a_card_that_is_none_asks_nobody(lib):
    e, t = lib(), _trunk()
    assert F.settle(t) == {} and e.asked == []


def test_what_a_round_multiplies():
    t = _trunk(layers=12)
    got = {what: (len(blocks), apart) for what, blocks, apart in F.products(t.cfg, t.packed)}
    assert got == {"wq_a + wkv": (8, False), "wq_b": (8, False), "wo_a": (8, True), "wo_b": (8, False), "w1 + w3": (8, False), "w2": (8, False), "search": (1, False), "head": (1, False)}
