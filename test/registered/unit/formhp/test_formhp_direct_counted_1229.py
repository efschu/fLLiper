# SPDX-License-Identifier: Apache-2.0
"""A prompt's experts out of host RAM are added where the window's sums stand, and FORMHP-PASS-TALLY counts them there, too.

The count puts a look around the experts' call at the first prompt and leaves it there (``formhp_pass_tally.watch``). Whoever then asked ``self.tier_fn is _default_tier_fn`` was told no for the rest of the run, and nobody said so: in a
server that counts, GGUF experts never went the direct way, and EXL3's, whose kernel is lent the window's sums before anybody asks, were copied once more behind it for nobody. CPU only, one file, plain pytest; the pass runs through the server's own window (the rig of test_v100_pass_tally_1225)."""
from __future__ import annotations

import ast
import contextlib
import os
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")

import pytest  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))

import test_v100_pass_tally_1225 as PT  # noqa: E402
from test_v100_pass_tally_1225 import counted, lib, rig  # noqa: E402, F401

from flliper.srt import formhp_pass_tally as T  # noqa: E402
from flliper.srt import formhp_worker_forward as fw  # noqa: E402
from flliper.srt.formhp_placement import TIER_CPU  # noqa: E402
from flliper.srt.layers.moe import formhp_cold_stream as cs  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

ROWS = PT.ROWS


class Direct(PT.Cold):
    """The host's cold stream with GpuStreamColdWave's own choice of the way: its ``_tier_calls`` as it stands, its own call for the experts."""

    sub_chunk_rows = 8
    _tier_calls, pass_begins = cs.GpuStreamColdWave._tier_calls, cs.GpuStreamColdWave.pass_begins

    def __init__(self, r, n):
        super().__init__(r, n)
        self.tier_fn, self._iss_n = cs._default_tier_fn, {}

    #: windows left that break off behind their calls
    breaks = 0

    def __call__(self, layer, h, slots, w, rows=None):
        if rows is not None:
            slots, w = PT.PC.restrict_slots(slots, w, sorted({*rows, *self.also}), len(self.arenas[layer]))
        out = torch.zeros((h.shape[0], h.shape[1]), dtype=torch.float32)
        self._tier_calls(layer, h, slots, w, out)
        if self.breaks:
            self.breaks -= 1
            raise RuntimeError("the ring did not fit")
        return out


@pytest.fixture
def ways(rig, monkeypatch):  # noqa: F811
    """The host streams through :class:`Direct`. -> which way every call took; ``serves``: does the kernel that adds of itself serve; ``spoil``: what happens to the places it is handed."""
    import formhp_wp11_kit as kit

    say = types.SimpleNamespace(took=[], serves="straight", spoil=lambda slot: None, into=None)
    ref = lambda layer, h, slots, w: fw.reference_masked_partial(rig.arenas[TIER_CPU].apply, layer, h, slots, w)  # noqa: E731

    def straight(layer, h, slot, w, out):
        if say.serves != "straight":
            return False
        say.spoil(slot)
        say.took.append("straight")
        out += ref(layer, h, slot, w)
        return True

    @contextlib.contextmanager
    def into(rows, add=False):
        say.into = rows
        yield
        say.into = None

    def default(layer, h, slot, w):                             # (what a call by name costs beside the sums: copies)
        say.took.append("by name")
        return cs._tier_sums(layer, h, slot, w).to(torch.float32)

    def sums(layer, h, slot, w):
        y = ref(layer, h, slot, w)
        if say.into is None:
            say.took.append("a call")
            return y
        say.spoil(slot)
        say.took.append("into")
        say.into += y
        return y

    monkeypatch.setattr(cs._tc, "straight", straight)
    monkeypatch.setattr(cs._tc, "adds_there", lambda *_a: say.serves == "into")
    monkeypatch.setattr(cs._tc, "into", into)
    monkeypatch.setattr(cs._tc, "pieces", lambda n, sub: [(a, min(sub, n - a)) for a in range(0, n, sub)])
    monkeypatch.setattr(cs, "_tier_sums", sums)
    monkeypatch.setattr(cs, "_default_tier_fn", default)
    rig.host.cold_stream = Direct(rig, kit.COUNTS[TIER_CPU])
    return say


@pytest.mark.parametrize("way", ["straight", "into"])
def test_a_server_that_counts_takes_the_direct_way(rig, counted, ways, way):  # noqa: F811
    """Pass after pass, although the count's look lies around the call from the first one on; every lookup is counted once, and the result is the dense reference's (the rig holds it against that).
    MUTANT (``_tier_calls`` asks ``self.tier_fn is _default_tier_fn``): "by name" from the first counted pass on, both ways."""
    ways.serves = way
    for _ in range(3):
        rig.forward(ROWS)
        p, wrong, _n = counted()
        assert not p.failed and wrong == []
        assert isinstance(rig.host.cold_stream.tier_fn, T.Watched)
        assert ways.took and set(ways.took) == {way}
        ways.took.clear()


def test_where_no_kernel_adds_of_itself_nobody_is_counted_twice(rig, counted, ways):  # noqa: F811
    ways.serves = ""
    rig.forward(ROWS)
    p, wrong, _n = counted()
    assert not p.failed and wrong == [] and set(ways.took) == {"by name", "a call"}


@pytest.mark.parametrize("way", ["straight", "into"])
def test_an_expert_left_out_on_the_direct_way_is_found(rig, counted, ways, way):  # noqa: F811
    """One lookup of one row is not handed to the kernel: that row, and no other. MUTANT (the direct way is not counted): every row with an expert the host streams."""
    ways.serves, lost = way, []

    def spoil(slot):
        there = (slot >= 0).nonzero()
        if not lost and len(there):
            lost.append(tuple(there[-1].tolist()))
            slot[lost[0]] = -1

    ways.spoil = spoil
    rig.forward(ROWS, check=False)
    p, wrong, _n = counted()
    assert not p.failed and lost and len(wrong) == 1
    import formhp_wp11_kit as kit

    got, need = (T.digits(wrong[0][k], kit.K) for k in ("total", "need"))
    assert [a - b for a, b in zip(need, got)] == [int(j == lost[0][1]) for j in range(kit.K)]
    assert wrong[0]["row"] == lost[0][0] if way == "straight" else wrong[0]["row"] % Direct.sub_chunk_rows == lost[0][0]           # (all rows in one call, or a sub-chunk's)


def test_the_switch_holds_for_whole_passes(rig, counted, ways, monkeypatch):  # noqa: F811
    """Turned in the running server, in the middle of a pass at that: this pass ends the way it began, the next one goes the other way, and every lookup is counted once either way. MUTANT (asked at every call): both ways in one
    pass."""
    from flliper.srt.expfmt.kernel_impl import gguf_tiles as gt

    monkeypatch.delenv(gt.ENV_ADD, raising=False)
    for value, now, then in (("0", {"straight"}, {"by name", "a call"}), ("1", {"by name", "a call"}, {"straight"})):
        turned, whole = [], cs._tc.pieces if value == "1" else cs._tc.straight

        def turns(*a, value=value, whole=whole, turned=turned):
            if not turned:
                monkeypatch.setenv(gt.ENV_ADD, value)
            turned.append(1)
            return whole(*a)

        monkeypatch.setattr(cs._tc, "pieces" if value == "1" else "straight", turns)
        for expected in (now, then):
            ways.took.clear()
            rig.forward(ROWS)
            p, wrong, _n = counted()
            assert not p.failed and wrong == [] and set(ways.took) == expected
        assert len(turned) > 1, "it was turned in front of the pass's last call"
    monkeypatch.setenv(gt.ENV_ADD, "0")
    rig.forward(3)                                              # a decode round is no pass's begin: a prompt that is being read beside it keeps its way. MUTANT (every window of layer 0 asks): False
    assert rig.host.cold_stream.adds_direct is True
    rig.forward(ROWS)
    counted()
    assert rig.host.cold_stream.adds_direct is False


def test_a_stream_that_gives_up_leaves_nothing_counted_behind(rig, counted, ways):  # noqa: F811
    """The processor computes the whole share of such a window: the pass has a verdict, and it is good. MUTANT (nothing is taken back): the lookups count twice here, where all tables lie in one memory; on a card nobody could add them
    up, and the pass went without a verdict."""
    rig.host.cold_stream.breaks = 2
    rig.forward(ROWS)
    p, wrong, _n = counted()
    assert rig.host.cold_stream_fallbacks == 2 and rig.cold_calls >= 2 and "straight" in ways.took
    assert not p.failed and wrong == []


def test_a_partner_whose_share_fails_behind_its_count_leaves_none(rig, counted):  # noqa: F811
    """The kernel has run and is counted, then the partner's executor fails (a clock's event, no memory): the host computes the share and counts it. The card's own experts stay counted. MUTANT (the partner takes nothing back): the
    lookups count twice, and right answers end as wrong sums."""
    left = {}
    for rank, peer in rig.peers.items():
        left[rank] = 1

        def apply(*a, rank=rank, whole=peer.cold.apply, **k):
            y = whole(*a, **k)
            if left[rank] and bool(y.any()):
                left[rank] -= 1
                raise RuntimeError("no event left")
            return y

        peer.cold.apply = apply
    rig.forward(ROWS)
    p, wrong, _n = counted()
    failed = [rank for rank, n in left.items() if not n]
    assert failed and all(rig.peers[rank].cold.stats["failures"] == 1 for rank in failed)
    assert not p.failed and wrong == []


def test_only_what_came_behind_the_mark_goes():
    p = T.Pass(True, 0, 1, 4, 1)
    h, ids, w = torch.zeros(4, 8), torch.zeros((4, 2), dtype=torch.int32), torch.ones(4, 2)
    assert T.mark() is None and T.back(None) is None
    T._HERE.p = p
    try:
        p.open(0, 0, h, ids, w)
        p.part("own", h, ids, w)
        at = T.mark()
        p.part("own", h, ids, w), p.part("cold", h, ids, w), p.part("cold", h, ids, w)
        T.back(at)
        assert {who: len(calls) for who, calls in p.open_.parts.items()} == {"want": 1, "own": 1}
        p.part("cold", h, ids, w)
        p.open(1, 0, h, ids, w)                                 # (another window by now: it keeps what it has)
        p.part("cold", h, ids, w)
        T.back(at)
        assert {who: len(calls) for who, calls in p.open_.parts.items()} == {"want": 1, "cold": 1}
    finally:
        T._HERE.p = None


def test_a_pass_without_a_verdict_is_no_good_one(rig, counted, ways, monkeypatch, caplog):  # noqa: F811
    """It says so itself, and the line about the good ones has the number of them."""
    whole = T.Pass._part
    monkeypatch.setattr(T.Pass, "_part", lambda self, *a: (_ for _ in ()).throw(RuntimeError("no room")))
    with caplog.at_level("INFO"):
        rig.forward(ROWS)
        p, wrong, _n = counted()
        assert "no room" in p.failed and wrong is None
        monkeypatch.setattr(T.Pass, "_part", whole)
        rig.forward(ROWS)
        _p, wrong, _n = counted()
    said = [r.getMessage() for r in caplog.records if T.MARK in r.getMessage()]
    assert wrong == [] and len(said) == 2 and "not judged (1 so far, 0 judged)" in said[0] and "no room" in said[0]
    assert "every lookup computed once" in said[1] and "passes not judged: 1;" in said[1]


def test_the_look_and_what_lies_behind_it():
    fn = lambda *_a: None  # noqa: E731
    owner = types.SimpleNamespace(fn=fn)
    T.watch(owner, "fn", "cold")
    assert owner.fn is not fn and T.plain(owner.fn) is fn and T.plain(fn) is fn and T.plain(T.Watched(owner.fn, "x")) is fn
    T.past(owner.fn, None, None, None)                          # (no pass is counted: nothing to say)


# -- that it does not go out in silence again ------------------------------------------------------------------------------------------
def _srt():
    import flliper.srt

    return list(flliper.srt.__path__)[0]                        # (a folder without an __init__.py has no file)


def _watched_names():
    """The attributes the server's windows put a look around: the names in formhp_worker_forward's own tuples."""
    with open(os.path.join(_srt(), "formhp_worker_forward.py")) as f:
        tree = ast.parse(f.read())
    names = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.For) and any(isinstance(c, ast.Call) and isinstance(c.func, ast.Attribute) and c.func.attr == "watch" for c in ast.walk(n)):
            names |= {t.elts[1].value for t in ast.walk(n.iter) if isinstance(t, ast.Tuple) and len(t.elts) == 3 and isinstance(t.elts[1], ast.Constant)}
    return names


def _asked(source, names):
    """The lines that ask whether such an attribute IS a certain function, or of a certain kind, without looking behind the look."""
    found = []
    for n in ast.walk(ast.parse(source)):
        if isinstance(n, ast.Compare) and any(isinstance(o, (ast.Is, ast.IsNot, ast.Eq, ast.NotEq)) for o in n.ops):
            sides = [n.left, *n.comparators]
            if any(isinstance(s, ast.Attribute) and s.attr in names for s in sides) and not any(isinstance(s, ast.Constant) for s in sides):
                found.append(n.lineno)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in ("isinstance", "type") and n.args and isinstance(n.args[0], ast.Attribute) and n.args[0].attr in names:
            found.append(n.lineno)
    return found


def test_nobody_asks_a_watched_call_which_one_it_is():
    names = _watched_names()
    assert {"tier_fn", "cold_wave"} <= names
    assert _asked("if self.tier_fn is _default:\n    pass\nif self.tier_fn is None or plain(self.tier_fn) is _default:\n    pass\nisinstance(x.cold_wave, Y)", names) == [1, 5]
    bad = {}
    for folder, _dirs, files in os.walk(_srt()):
        for f in files:
            if f.endswith(".py"):
                with open(os.path.join(folder, f), encoding="utf-8") as src:
                    text = src.read()
                if any(n in text for n in names):
                    lines = _asked(text, names)
                    if lines:
                        bad[f] = lines
    assert not bad, f"behind formhp_pass_tally.watch these are the look, not the function: ask formhp_pass_tally.plain(...): {bad}"
