# SPDX-License-Identifier: Apache-2.0
"""A round's router in two launches (models/deepseek_v41_choice.py): the joint kernel over the host simulation against the router's own and the window's preparation behind it, bit for bit; the start that asks both ways;
and the window that finds its tables made."""
import contextlib
import logging
import os
import pathlib
import shutil
import sys
import types

import pytest
import torch

import test_deepseek_v41_step_1227 as ST
from flliper.srt import formhp_graph_window as gw
from flliper.srt.layers.moe import formhp_window_prep as wp
from flliper.srt.models import deepseek_v41 as D
from flliper.srt.models import deepseek_v41_choice as C
from flliper.srt.models import deepseek_v41_kernels as K
from flliper.srt.models import deepseek_v41_small as M
from flliper.srt.models import deepseek_v41_step as S
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

first_of_equals, torch_forms = ST.first_of_equals, ST.torch_forms
E = 384


@pytest.fixture(scope="module")
def sim():
    return M.Small("sim")


def _dots(x, w, w2=None, scale=1.0):
    """The products a row at a time: the same bits however many rows there are, as the kernel has it (:func:`test_products_of_twelve_and_sixteen_tokens`)."""
    return torch.cat([v[None] @ w.T.float() for v in x]) * scale


@pytest.fixture
def kernels(sim):
    return types.SimpleNamespace(dots=_dots, pick=sim.pick, choose=sim.choose, wide=())


def _made(*s, seed=0, by=5.0):
    return torch.randn(s, generator=torch.Generator().manual_seed(seed)) * by


# ---- the kernel
@pytest.mark.parametrize("experts, k, tokens", [(384, 6, 1), (384, 6, 3), (384, 6, 12), (384, 6, 24), (512, 10, 7), (384, 1, 2)])
def test_the_joint_choice_is_the_two_launches_bit_for_bit(sim, experts, k, tokens):
    s, bias = _made(tokens, experts, seed=tokens), _made(experts, seed=1, by=0.3)
    assert C.differs(sim, s, bias, k, 1.5, seed=tokens) == ""
    a, b = C.alike(s, bias)
    order = torch.nn.functional.softplus(a).sqrt()
    assert bool((order.topk(3, -1).values.amax(-1) == order.topk(3, -1).values.amin(-1)).all()), "no equal ones at the top: the test shows nothing"
    assert C.differs(sim, a, b, k, 1.5, seed=1) == ""
    s[0, ::3], s[-1] = float("nan"), float("nan")
    assert C.differs(sim, s, bias, k, 1.5, seed=2) == ""


def test_of_equal_ones_the_lower_number_comes_first(sim):
    """Across lanes and within one, whatever their order in the card's registers."""
    s, bias = torch.full((2, E), -9.0), torch.zeros(E)
    for e in (300, 44, 12, 332, 13, 76):                                                # (12, 44, 76, 300, 332 share a lane)
        s[:, e] = 7.0
    ids, *_rest = sim.choose(s, bias, 6, 1.0, C._tables(E, "cpu", 0, 2))
    assert ids.tolist() == [[12, 13, 44, 76, 300, 332]] * 2


def test_without_a_mask_a_count_or_a_bound(sim):
    s, bias, at = _made(5, E, seed=3), _made(E, seed=4, by=0.2), C._tables(E, "cpu", 5, 5)
    bare, same = (at._replace(cold=torch.zeros(1, dtype=torch.int64), heat=None, counts=None, bound=None, beyond=None) for _ in range(2))
    got, want = sim.choose(s, bias, 6, 1.5, bare), C.as_before(sim, s, bias, 6, 1.5, same)
    assert all(torch.equal(a, b) for a, b in zip(got, want)) and torch.equal(bare.cold, same.cold) and int(bare.cold) > 0


def test_what_it_does_not_take_is_left_to_the_two(sim):
    at = C._tables(E, "cpu", 0, 25)
    assert sim.choose(_made(25, E), _made(E), 6, 1.0, at) is None and sim.choose(_made(2, 256), _made(256), 6, 1.0, C._tables(256, "cpu", 0, 2)) is None
    assert sim.choose(_made(2, E).half(), _made(E), 6, 1.0, at) is None and sim.choose(_made(2, E), _made(E), 6, 1.0, at._replace(slot=at.slot.repeat(2)[::2])) is None


@pytest.mark.parametrize("tokens", [12, 16])
def test_products_of_twelve_and_sixteen_tokens(sim, tokens):
    x, w = _made(tokens, 64, seed=1, by=1.0), (_made(9, 64, seed=2, by=0.02)).half()
    want = torch.cat([sim.dots(v.contiguous(), w) for v in x.split(8)])
    sim.wide = M.WIDE
    try:
        assert torch.equal(sim.dots(x, w), want)
    finally:
        sim.wide = ()
    assert [M.pieces(n, M.WIDE) for n in (3, 8, 12, 16, 20, 24, 128)] == [[3], [8], [12], [16], [16, 4], [16, 8], [16] * 8] and M.pieces(20) == [8, 8, 4] and M.pieces(24, (12,)) == [12, 12]


FAULTS = {
    "of equal ones the higher": ("if (ob > best || (ob == best && oe < be)) {\n                best = ob;\n                be = oe;\n                bp = op;\n            }\n        }\n        sum += bp;\n        if (lane == r) {\n            my_e = be;\n            my_p = bp;\n        }\n        if ((be & 31) == lane) gone |= 1u << (be >> 5);\n    }\n    if (lane < a.K) {\n        const size_t at",
                                 "if (ob > best || (ob == best && oe > be)) {\n                best = ob;\n                be = oe;\n                bp = op;\n            }\n        }\n        sum += bp;\n        if (lane == r) {\n            my_e = be;\n            my_p = bp;\n        }\n        if ((be & 31) == lane) gone |= 1u << (be >> 5);\n    }\n    if (lane < a.K) {\n        const size_t at"),
    "weights of another scale": ("const float w = my_p / (sum + 1e-20f) * a.scale;\n        const int tier", "const float w = my_p / (sum + 1e-6f) * a.scale;\n        const int tier"),
    "a place without memory": ("stands = slot < room;", "stands = slot <= room + 30;"),
    "a row that does not count": ("const bool counts = !a.counts || a.counts[t] != 0;", "const bool counts = true;"),
    "a cold one counted twice": ("n += __popc(cold[i]);", "n += 2 * __popc(cold[i]);"),
    "nobody is asked for": ("if (counts && a.heat) atomicAdd(a.heat + my_e, 1);", "if (counts && a.heat && t) atomicAdd(a.heat + my_e, 1);"),
    "scores that are no numbers": ("key[j] = number ? b : -1.0e30f;", "key[j] = number ? b : 1.0e30f;"),
}


@pytest.mark.parametrize("fault", FAULTS)
def test_the_start_sees_every_planted_fault(tmp_path, monkeypatch, fault):
    old, new = FAULTS[fault]
    src = pathlib.Path(M.CSRC)
    d = tmp_path / "csrc"
    d.mkdir()
    for n in M.sources("sim"):
        shutil.copy(src / n, d / n)
    text = (d / "formhp_ds41_small.cuh").read_text(encoding="utf-8")
    assert text.count(old) == 1, text.count(old)
    (d / "formhp_ds41_small.cuh").write_text(text.replace(old, new), encoding="utf-8")
    monkeypatch.setattr(M, "CSRC", str(d))
    monkeypatch.setenv("FLLIPER_FORMHP_GRAPH_LIB_DIR", str(tmp_path / "lib"))
    bad = M.Small("sim")
    k = types.SimpleNamespace(dots=_dots, pick=bad.pick, choose=bad.choose, wide=())
    text = _text()
    rows = {l: _made(24, text.cfg.hidden, seed=l, by=1.0) for l in range(text.cfg.layers)}
    assert C._check(text, k, rows, (3, 12)), fault


# ---- the start
def _text(**kw):
    m, emb = ST.model(experts=E, top_k=6, **kw)
    m.raw, m.emb = m.get, emb
    return m


def _clock(us):
    def times(ways, device):
        return [w() is None and us(i, len(ways)) for i, w in enumerate(ways)]
    return times


@pytest.fixture
def heard(monkeypatch):
    """The start reads a text, by the tokenizer of the model's folder."""
    mod = types.ModuleType("tokenizers")
    said = []
    mod.Tokenizer = types.SimpleNamespace(from_file=lambda p: said.append(p) or types.SimpleNamespace(encode=lambda s: types.SimpleNamespace(ids=[ord(ch) % ST.VOCAB for ch in s[:40]])))
    monkeypatch.setitem(sys.modules, "tokenizers", mod)
    return said


def _rows_of(m):
    """The tokens' rows as the server hands them out: the model itself has no table of them (its embedding stands in RAM)."""
    real = m.get
    m.get = lambda name: pytest.fail("the model's tensors have no embedding") if name == "embed.weight" else real(name)
    return lambda ids: m.emb[ids]


def test_the_rows_the_routers_read_of_a_text(heard):
    m = _text()
    mine = lambda l, x, ids, w: pytest.fail("the experts of other cards are not there yet")  # noqa: E731
    m.experts, m.tap = mine, None
    embed = _rows_of(m)
    got = C.states(m, embed, "/a/model")
    assert heard == [os.path.join("/a/model", "tokenizer.json")] and sorted(got) == list(range(m.cfg.layers))
    assert all(v.dtype == torch.float32 and int(v.shape[1]) == m.cfg.hidden and int(v.shape[0]) >= 1 for v in got.values())
    assert m.experts is mine and m.tap is None and "wave" in m.__dict__ and m.wave is None
    ref = {}
    m.experts, m.tap = (lambda l, x, ids, w: torch.zeros_like(x)), lambda what, l, v: ref.setdefault(l, v.clone()) is None or None if what == "read" else None          # (whatever it returned would be read in the rows' place)
    ids = torch.tensor([ord(ch) % ST.VOCAB for ch in C.TEXT[:40]])
    m.rows(ids, D.V41State.new(m.cfg), embed(ids))                                              # (this model has no head, and nobody asks for one)
    n = int(ref[0].shape[0])
    at = C.spread(n, M.CHOICES)                                                                 # (the first row, the last one, and what lies between them)
    assert at[0] == 0 and at[-1] == n - 1 and len(set(at)) == len(at) == min(n, M.CHOICES)
    assert all(torch.equal(got[l], ref[l][at].float()) for l in got)


def test_rows_from_all_over_a_text_of_any_length():
    for n in (1, 5, 24, 25, 40, 255, 256, 257, 511, 512, 5000):
        at = C.spread(n, 24)
        assert at[0] == 0 and at[-1] == n - 1 and at == sorted(set(at)) and len(at) == min(n, 24)


@pytest.fixture(params=[torch.float32, torch.bfloat16], ids=["as it serves", "while it is loaded"])
def loader(request):
    """The type the loader has set for all of torch while the start asks: the checkpoint's own, bf16."""
    old = torch.get_default_dtype()
    torch.set_default_dtype(request.param)
    try:
        yield request.param
        assert torch.get_default_dtype() == request.param, "the start has left another type behind"
    finally:
        torch.set_default_dtype(old)


def _built(make):
    """Made with torch's usual type, as the tests' numbers are."""
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float32)
    try:
        return make()
    finally:
        torch.set_default_dtype(old)


def test_what_the_text_is_computed_with_while_it_is_loaded(kernels, heard, monkeypatch, loader):
    """The rows the routers read are the bits the server's rounds would read, not those of a pass whose small tensors were made in the loader's type."""
    m = _built(_text)
    embed, got, real = _rows_of(m), [], C.states
    want = _built(lambda: real(m, embed, "/m"))
    monkeypatch.setattr(C, "states", lambda *a: got.append(real(*a)) or got[-1])
    assert C.settle(m, kernels, (3,), "/m", embed, times=_clock(lambda i, n: [9.0, 5.0][i]), window=lambda T: None).quick == {3: True}
    assert len(got) == 1 and all(torch.equal(got[0][l], want[l]) for l in want)


def test_the_start_takes_it_where_it_is_right_and_faster(kernels, heard, caplog, loader):
    m = _built(_text)
    rows = _rows_of(m)
    with caplog.at_level(logging.INFO, logger=C.logger.name):
        got = C.settle(m, kernels, (1, 3, 12, 16, 32), "/m", rows, times=_clock(lambda i, n: [100.0, 60.0, 50.0][i]), window=lambda T: None)
    assert got.quick == {1: True, 3: True, 12: True, 16: True} and kernels.wide == (16, 12)
    assert "over the rows its routers read of a text" in caplog.text and "4 of 4 rounds take it" in caplog.text and "every block chooses the same experts" in caplog.text
    got = C.settle(m, kernels, (3, 12), "/m", rows, times=_clock(lambda i, n: [100.0, 60.0, 70.0][i]), window=lambda T: None)
    assert got.quick == {3: True, 12: True} and kernels.wide == ()
    got = C.settle(m, kernels, (3, 12), "/m", rows, times=_clock(lambda i, n: ([50.0, 60.0] if n == 2 else [90.0, 95.0, 60.0])[i]), window=lambda T: None)
    assert got.quick == {3: False, 12: True} and kernels.wide == (12,)
    assert C.settle(m, kernels, (3, 12), "/m", rows, times=_clock(lambda i, n: 5.0), window=lambda T: None) is None and kernels.wide == ()


@pytest.mark.parametrize("what", ["another expert", "another weight", "other scores", "the clock", "switched off", "no kernels", "no text"])
def test_a_start_that_leaves_it_out(kernels, heard, monkeypatch, caplog, loader, what):
    m, times, real = _built(_text), _clock(lambda i, n: [9.0, 5.0, 4.0][i]), kernels.choose
    rows = _rows_of(m)
    if what == "another expert":
        kernels.choose = lambda s, b, *a: real(s, b * 1.5, *a)
    if what == "another weight":
        kernels.choose = lambda *a: (lambda g: (g[0], g[1] * (1 + 2e-7), *g[2:]))(real(*a))
    if what == "other scores":
        kernels.dots = lambda x, w: _dots(x, w) * (1.0 if len(x) <= 8 else 1 + 1e-6)
    if what == "the clock":
        times = lambda ways, device: (_ for _ in ()).throw(RuntimeError("planted: no time"))  # noqa: E731
    if what == "switched off":
        monkeypatch.setenv(C.ENV, "0")
    if what == "no text":
        rows = lambda ids: (_ for _ in ()).throw(RuntimeError("planted: no table"))  # noqa: E731
    with caplog.at_level(logging.INFO, logger=C.logger.name):
        got = C.settle(m, None if what == "no kernels" else kernels, (3, 12), "/m", rows, times=times, window=lambda T: None)
    if what == "no text":
        assert got.quick == {3: True, 12: True} and "no rows of a text at the start (RuntimeError: planted: no table)" in caplog.text and "over made-up rows" in caplog.text
        return
    assert got is None and kernels.wide == ()
    says = {"another expert": "other experts", "another weight": "other weights", "other scores": "other scores in one launch", "the clock": "planted: no time", "switched off": f"{C.ENV}=0", "no kernels": ""}
    assert says[what] in caplog.text


def _recorder(kernels, fault):
    """What stands in for a recording: ``call`` again for every play. In the second play of each the first choice reads scores of which only seven are written: always, or only where it may begin while the products end; or that
    ``fault`` of its :data:`C.PARTS` alone is another."""
    real, now = kernels.choose, {"play": 0, "first": False}

    def choose(s, *a):
        if now["play"] == 2 and now["first"] and (fault == "always" or fault == "while they end" and kernels.early):
            s = torch.cat([s[:, :7], torch.full_like(s[:, 7:], float("nan"))], 1)
        first, now["first"] = now["first"], False
        got = real(s, *a)
        if now["play"] == 2 and first and fault in C.PARTS:
            got = tuple(v + (v == v.flatten()[0]) if name == fault else v for name, v in zip(C.PARTS, got))
        return got

    def tape(call):
        now.update(play=0)
        call()

        def play():
            now.update(play=now["play"] + 1, first=True)
            call()
        return play

    kernels.choose = choose
    return tape


@pytest.mark.parametrize("fault", ["", "while they end", "always", *C.PARTS])
def test_a_choice_that_reads_too_early_is_seen_in_a_recording(kernels, heard, monkeypatch, caplog, loader, fault):
    """One by one it is right, whatever the start asks: there the products are done before the choice begins. One wrong choice in all plays is enough; without the overlap it is asked again."""
    monkeypatch.setattr(C, "PLAYS", 3)
    m = _built(_text)
    n, rows = 3 * 2 * m.cfg.layers, _rows_of(m)
    with caplog.at_level(logging.INFO, logger=C.logger.name):
        got = C.settle(m, kernels, (3, 12), "/m", rows, times=_clock(lambda i, n: [9.0, 5.0, 4.0][i]), window=lambda T: None, tape=_recorder(kernels, fault))
    if fault == "always" or fault in C.PARTS:
        assert got is None and kernels.wide == () and f"NOT IN USE: ValueError: 1 of {n} choices in a recording are not those of the products" in caplog.text
        return
    assert got.quick == {3: True, 12: True} and kernels.wide == (12,) and kernels.early is (not fault)
    assert f"{n} choices of a recording right, begun {'behind the products' if fault else 'while the products end'}" in caplog.text
    assert (f"1 of {n} choices in a recording are not those of the products in front of them, where it may begin while they end" in caplog.text) is bool(fault)


def test_the_choice_begins_early_only_where_it_may(kernels, heard, sim, monkeypatch):
    seen = []
    with monkeypatch.context() as p:
        p.setattr(M.Small, "_go", staticmethod(lambda f, a, like: seen.append(int(a.early))))
        p.setattr(M.Small, "overlaps", staticmethod(lambda device: True))
        for early in (True, False):
            p.setattr(sim, "early", early, raising=False)
            sim.choose(_made(3, E), _made(E, seed=1), 6, 1.0, C._tables(E, "cpu", 0, 3))
    assert seen == [1, 0] and M.Small.early is True
    m, times = _text(), _clock(lambda i, n: [9.0, 5.0][i])
    for said, early in (("late", False), ("1", True)):
        monkeypatch.setenv(C.ENV, said)
        assert C.settle(m, kernels, (3,), "/m", _rows_of(m) if said == "late" else lambda ids: m.emb[ids], times=times, window=lambda T: None).quick == {3: True} and kernels.early is early


# ---- .. and what it takes of the card
def test_the_question_is_booked_and_gone_behind_it(kernels, heard, monkeypatch, caplog):
    """A post in the card's books for as long as it runs; no room for it = nothing is launched, and the start goes on as before."""
    from flliper.srt import formhp_vram_ledger as ledger

    m, log, room = _text(), [], [True]

    @contextlib.contextmanager
    def scope(name, mib, lent=False):
        if not room[0]:
            raise ledger.ScopeOverFreeError("planted: no room")
        log.append(("booked", name, mib))
        try:
            yield
        finally:
            log.append(("gone", name))

    monkeypatch.setattr(ledger, "scope", scope)
    ask = C._ask
    monkeypatch.setattr(C, "_ask", lambda *a: log.append("asked") or ask(*a))
    rows, go = _rows_of(m), lambda: C.settle(m, kernels, (3, 12), "/m", rows, times=_clock(lambda i, n: [9.0, 5.0, 4.0][i]), window=lambda T: None)  # noqa: E731
    assert go().quick == {3: True, 12: True} and log == [("booked", C.POST, C.price_mib(m.cfg)), "asked", ("gone", C.POST)]
    log.clear()
    real, kernels.choose = kernels.choose, lambda *a: (_ for _ in ()).throw(torch.cuda.OutOfMemoryError("planted: the card is full"))
    assert go() is None and log[-1] == ("gone", C.POST) and kernels.wide == () and "the card is full" in caplog.text
    kernels.choose, room[0] = real, False
    log.clear()
    assert go() is None and log == [] and kernels.wide == () and "NOT IN USE: ScopeOverFreeError: planted: no room" in caplog.text


def test_a_text_that_finds_the_card_full_asks_nothing_else(kernels, heard, monkeypatch, caplog):
    m = _text()
    monkeypatch.setattr(C, "_check", lambda *a: pytest.fail("no made-up rows on a full card"))
    assert C.settle(m, kernels, (3,), "/m", lambda ids: (_ for _ in ()).throw(torch.cuda.OutOfMemoryError("planted: full")), times=_clock(lambda i, n: 1.0)) is None
    assert "NOT IN USE: OutOfMemoryError: planted: full" in caplog.text


@pytest.mark.parametrize("where", ["in RAM", "a file"])
def test_the_server_gives_the_rows_from_where_its_embedding_is(where):
    from flliper.srt.models.deepseek_v41_server import DeepseekV41ForCausalLM as Server

    table, home = _made(9, 4), torch.device("cpu")
    them = {"in RAM": table, "a file": types.SimpleNamespace(on=lambda ids, dev: table[ids].to(dev))}[where]
    me = types.SimpleNamespace(trunk=types.SimpleNamespace(embed=them), home=home)
    assert torch.equal(Server._embedded(me, torch.tensor([3, 1])), table[[3, 1]])
    src = pathlib.Path(sys.modules[Server.__module__].__file__).read_text(encoding="utf-8")
    assert "deepseek_v41_choice.settle(self.text, self.fixed.small, [n for n in ROUND_TOKENS if n <= self.fixed.most], self.model_dir, self._embedded)" in src


# ---- a round
def _window(layers=3, rows=24):
    """The window with its tables, its kernel's verdict in, on the processor."""
    w = object.__new__(gw.FormhpGraphWindow)
    at = [C._tables(E, "cpu", l, rows) for l in range(layers)]
    w.tmap = types.SimpleNamespace(num_experts=E, tier_of=torch.stack([a.tier for a in at]), slot_of=torch.stack([a.slot for a in at]), cpu_row=torch.stack([a.row for a in at]))
    w.stats = types.SimpleNamespace(cold=torch.zeros(layers, dtype=torch.int64), heat=torch.zeros((layers, E), dtype=torch.int32), err=torch.zeros(1, dtype=torch.int64))
    w.rmask, w.chosen, w._prep = torch.ones(rows, dtype=torch.int8), None, types.SimpleNamespace(ok=True)
    return w


def test_the_window_finds_its_tables_made(kernels, caplog, monkeypatch):
    w = _window()
    monkeypatch.setattr(wp, "readguard_tensors", lambda tmap, layer: None)
    choice = C.Choice(kernels, {5: True, 6: False}, lambda T: w)
    s, bias = _made(5, E, seed=8), _made(E, seed=9, by=0.2)
    ids, p = choice(1, s, bias, 6, 1.5)
    want = _window()
    err = torch.zeros(1, dtype=torch.int64)
    old = wp.reference_prep(*kernels.pick(s, bias, 6, 1.5), want.tmap.tier_of[1], want.tmap.slot_of[1], want.tmap.cpu_row[1], err, want.stats.cold[1:2], want.stats.heat[1], tier_host=0, tier_cpu=3, rmask=want.rmask)
    got = w._fused_prep(1, ids, p)
    assert all(torch.equal(a, b) for a, b in zip(got, old)) and torch.equal(w.stats.cold, want.stats.cold) and torch.equal(w.stats.heat, want.stats.heat) and int(w.stats.heat.sum()) == 30
    assert w.chosen is None, "it is for one window"
    # tables of another block, or of other experts, are nobody's: the window makes its own, and says so
    own = []
    monkeypatch.setattr(wp, "window_prep", lambda *a, **k: own.append(a) or "its own")
    for other in (lambda: w._fused_prep(2, *choice(1, s, bias, 6, 1.5)), lambda: w._fused_prep(1, choice(1, s, bias, 6, 1.5)[0].clone(), p)):
        with caplog.at_level(logging.ERROR, logger=gw.logger.name):
            caplog.clear()
            assert other() == "its own" and "it makes its own" in caplog.text
    assert w._fused_prep(1, ids, p) == "its own" and len(own) == 3


def test_a_window_that_has_not_shown_its_kernel_right_makes_its_own(kernels, monkeypatch):
    monkeypatch.setattr(wp, "readguard_tensors", lambda tmap, layer: None)
    w = _window()
    choice = C.Choice(kernels, {5: True}, lambda T: w)
    s, bias = _made(5, E), _made(E)
    for prep in (None, False, types.SimpleNamespace(ok=None), types.SimpleNamespace(ok=False)):
        w._prep = prep
        assert choice(0, s, bias, 6, 1.5) is None and w.chosen is None and not w.stats.heat.any()
    w._prep = types.SimpleNamespace(ok=True)
    w.rmask = torch.ones(4, dtype=torch.int8)
    assert choice(0, s, bias, 6, 1.5) is None
    w.rmask = None
    assert choice(0, s, bias, 6, 1.5) is not None
    assert C.Choice(kernels, {5: False}, lambda T: pytest.fail("not asked for"))(0, s, bias, 6, 1.5) is None
    assert C.Choice(kernels, {5: True}, lambda T: None)(0, s, bias, 6, 1.5) is None


def test_a_block_takes_the_joint_choice_or_the_router_s(monkeypatch):
    """deepseek_v41_step.moe: what the choice gives goes to the window as it is; None = the router's kernel, as before. The drafter's blocks have none."""
    m = _text()
    monkeypatch.setattr(D, "small", lambda x: True)
    monkeypatch.setattr(K, "score", lambda x, w: x.float() @ w.float().T)
    routed = []
    monkeypatch.setattr(K, "route", lambda s, b, k, scale: routed.append(1) or ("ids", "w"))
    x = _made(3, m.cfg.hidden, by=1.0)
    seen = []
    mixture = lambda x, ids, w, shared: seen.append((ids, w)) or x  # noqa: E731
    S.moe(m, "layers.0.ffn.", x, x, 6, mixture, None, lambda s, b, k, scale: ("its ids", "its w") if k == 6 and s.shape == (3, E) else pytest.fail("other scores"))
    S.moe(m, "layers.0.ffn.", x, x, 6, mixture, None, lambda *a: None)
    S.moe(m, "layers.0.ffn.", x, x, 6, mixture)
    assert seen == [("its ids", "its w"), ("ids", "w"), ("ids", "w")] and len(routed) == 2 and S.Fixed.choice is None
    from flliper.srt import formhp_worker_forward as wf

    monkeypatch.setattr(wf, "host_window_forks", lambda rows: rows == 3)
    monkeypatch.setattr(wf, "get_formhp_host_runtime", lambda: "rt")
    monkeypatch.setattr(wf, "_window_graph", lambda rt, rows: (rt, types.SimpleNamespace(window=f"the window of {rows}")))
    assert wf.host_window_choice(3) == "the window of 3" and wf.host_window_choice(4) is None
