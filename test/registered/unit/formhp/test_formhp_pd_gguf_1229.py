# SPDX-License-Identifier: Apache-2.0
"""FORMHP-PD with GGUF experts: the kernel of a supply over ggml rows, where an expert's bytes stand in a GGUF set, and a card's room where the layers that make room have larger experts than those the prompt's pieces run
through (DeepSeek-V4.1's UD-IQ1_S: 6.6 MiB in blocks 0 to 19, up to 8.7 above). CPU only, plain pytest."""

from __future__ import annotations

import os
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402
import torch  # noqa: E402

import test_formhp_pd_room_1228 as RT  # noqa: E402
from test_formhp_pd_room_1228 import E, L, scribble  # noqa: E402
from flliper.srt import formhp_pd_form as form  # noqa: E402
from flliper.srt import formhp_pd_room as R  # noqa: E402
from flliper.srt.expfmt import entry  # noqa: E402
from flliper.srt.formhp_pd_supply import Lanes  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

NS = types.SimpleNamespace


@pytest.fixture(autouse=True)
def gguf():
    was = entry.told()
    entry.set_current(entry.FORMATS["gguf"])
    yield
    entry.set_current(was)


# ---- the kernel ------------------------------------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def kernel(monkeypatch, tmp_path_factory):
    """:func:`form.kernel` of a machine without a card: the launches' host simulation, the products of exllamav3_ext by their contract."""
    import shutil

    pytest.importorskip("gguf")
    from test_gguf_unpack_1229 import H, I, Real

    from flliper.srt.expfmt.kernel_impl import exl3_cuda, exl3_recon, gguf_routed

    if shutil.which("g++") is None or shutil.which("make") is None:
        pytest.skip("needs make and g++")
    monkeypatch.setenv("FLLIPER_FORMHP_GRAPH_LIB_DIR", str(tmp_path_factory.getbasetemp()))
    assert gguf_routed.load("sim") is not None
    ext = Real()
    for name in exl3_recon._NEEDS:
        if not hasattr(ext, name):
            setattr(ext, name, lambda *a: None)
    monkeypatch.setattr(exl3_cuda, "ext", lambda: ext), monkeypatch.setattr(exl3_cuda, "kind_words", lambda shards, _ext: (True, 0, 0, 10.0))
    monkeypatch.setattr(exl3_recon, "_BUF", {})
    monkeypatch.setenv(exl3_recon.ENV_ROWS, "40")
    return form.kernel("cpu", H, I)


def test_a_wave_of_a_block_s_experts(kernel, monkeypatch):
    """Experts 5, 0, 3 and 7 stand in places 1, 4, 0 and 2 of the block, the others come with another wave: their lanes add nothing here. MUTANT (place = expert): another sum."""
    from test_gguf_unpack_1229 import H, I

    from flliper.srt.expfmt.kernel_impl import gguf_routed as gr, gguf_unpack as U
    from flliper.srt.expfmt.formats import gguf as F

    monkeypatch.setattr(U, "_TABLES", {})
    g = torch.Generator().manual_seed(2)
    block = F._cold_identity(gr.made(19, 6, 2 * I, H, 0.05, g), gr.made(19, 6, H, I, 0.02, g), types=(19, 19, 19))
    assert form.sizes_of(block) == (H, I)
    T, where = 90, [(5, 1), (0, 4), (3, 0), (7, 2)]
    ids = torch.stack([torch.randperm(8, generator=g)[:3] for _ in range(T)])
    ids[8:][ids[8:] == 7] = 1                                                             # (expert 7 has a handful of rows)
    ids[:, 1:][ids[:, 1:] == ids[:, :1]] = 2
    w, x, plus = torch.rand((T, 3), generator=g) + 0.1, torch.randn((T, H), generator=g).half(), torch.randn((T, H), generator=g)
    lanes, out = Lanes(ids, w, 8), plus.clone()
    lanes.by_expert()
    kernel.know(block), kernel.open()
    kernel(out, x, block, where, lanes)
    kernel.settle(), kernel.close()
    place = torch.full((8,), -1)
    for e, s in where:
        place[e] = s
    want = gr.exact(x, block.w13, block.w2, 19, 19, place[ids], w, 10.0)
    assert 0 < lanes.count[7] < 9 and float((out.double() - plus - want).norm() / want.norm()) < 3e-3
    assert float((gr.exact(x, block.w13, block.w2, 19, 19, torch.where(ids < 6, ids, -1), w, 10.0) - want).norm() / want.norm()) > 0.3
    assert not U._TABLES, "a table made in a piece would lie in the piece's memory, and be read when experts live there again"


@pytest.mark.parametrize("room", ["all at once", "two calls", "a row's worth"])
def test_a_wave_by_the_kernel_that_reads_the_blocks_as_they_lie(kernel, monkeypatch, room):
    """GGUF-TILES, for a card that has it: in as few calls as its area has room for, an expert who alone has more in several over his rows. The other way's buffers are not made. Switched off in the middle of a prompt the next wave goes
    that way, and its buffers are gone behind the prompt. MUTANT (a count too small): sums that are no numbers."""
    from test_gguf_unpack_1229 import H, I

    from flliper.srt.expfmt.formats import gguf as F
    from flliper.srt.expfmt.kernel_impl import exl3_recon, gguf_routed as gr

    tiles = kernel.T
    if tiles.load("sim") is None:
        pytest.skip("its host simulation does not build here")
    served, calls, run = [True], [], tiles.run
    monkeypatch.setattr(tiles, "takes", lambda *a: served[0]), monkeypatch.setattr(tiles, "run", lambda *a, **k: calls.append((int(a[0].shape[0]), k["lanes"])) or run(*a, **k))
    g = torch.Generator().manual_seed(4)
    block = F._cold_identity(gr.made(19, 6, 2 * I, H, 0.05, g), gr.made(16, 6, H, I, 0.006, g), types=(19, 19, 16))
    T, where = 90, [(5, 1), (0, 4), (3, 0), (7, 2)]
    ids = torch.stack([torch.randperm(8, generator=g)[:3] for _ in range(T)])
    ids[:, 0], ids[:, 1:][ids[:, 1:] == 0] = 0, 1                                          # (expert 0 has a lane of every row)
    w, x, plus = torch.rand((T, 3), generator=g) + 0.1, torch.randn((T, H), generator=g).half(), torch.randn((T, H), generator=g)
    w[4, 0], w[7, 0] = 0.0, 1e-9                                                           # (no lane, and one that is none in fp16, by which they are counted)
    lanes, out = Lanes(ids, w, 8), plus.clone()
    most = {"all at once": 1000, "two calls": 88 + lanes.count[5], "a row's worth": 40}[room]
    monkeypatch.setattr(type(kernel), "lanes_at_once", lambda self, rows, k, places: most)
    kernel.know(block), kernel.open()
    kernel(out, x, block, where, lanes)
    place = torch.full((8,), -1)
    for e, s in where:
        place[e] = s
    want = gr.exact(x, block.w13, block.w2, 19, 16, place[ids], w, 10.0)
    assert float((out.double() - plus - want).norm() / want.norm()) < 3e-3 and not exl3_recon._BUF
    assert len(calls) == {"all at once": 1, "two calls": 2}.get(room, len(calls)) and all(n <= most for _t, n in calls)
    if room == "a row's worth":
        assert (10, 40) in calls, "90 rows of one expert, 40 at a time"
    served[0], out = False, plus.clone()
    kernel(out, x, block, where, lanes)
    assert float((out.double() - plus - want).norm() / want.norm()) < 3e-3 and exl3_recon._BUF
    kernel.settle(), kernel.close()
    assert not exl3_recon._BUF


def test_as_many_lanes_a_call_as_the_booked_area_has(kernel, monkeypatch):
    """The room of a prompt is laid out with ``bytes``, whichever way the experts go."""
    from flliper.srt.expfmt.kernel_impl import gguf_tiles as T

    monkeypatch.setattr(kernel, "size", (5120, 2304, True)), monkeypatch.setattr(kernel, "inter", 2304), monkeypatch.setattr(kernel, "bytes", 246 << 20)
    for rows, places in ((34000, 128), (65536, 384), (2048, 384)):
        n = kernel.lanes_at_once(rows, 6, places)
        assert T.work_bytes(rows, 6, places, 5120, 2304, lanes=n, fp16=True) <= kernel.bytes and (n == rows * 6 or n > 50_000)


# ---- the bytes -------------------------------------------------------------------------------------------------------------------------------------------------
SMALL = {"w13": ((64, 40), torch.uint8), "w2": ((32, 24), torch.uint8)}
LARGE = {"w13": ((64, 56), torch.uint8), "w2": ((32, 40), torch.uint8)}


def shapes(layer):
    return LARGE if layer >= 5 else SMALL


class Set:
    """A GGUF set of one file: of every layer gate, up and down, each of them all experts one behind the other."""

    num_experts = E

    def __init__(self, path):
        g, at, self.at, self.bytes, blob = torch.Generator().manual_seed(5), 0, {}, {}, []
        self.path = str(path / "experts.gguf")
        for l in range(L):
            for p, field, k in (("gate", "w13", 2), ("up", "w13", 2), ("down", "w2", 1)):
                n = shapes(l)[field][0][0] * shapes(l)[field][0][1] // k
                t = torch.randint(0, 256, (E, n), generator=g, dtype=torch.uint8)
                self.at[(l, p)] = self.path, at, n, n
                at += E * n
                blob.append(t.numpy().tobytes())
                for e in range(E):
                    row = self.bytes.setdefault((l, e), {})
                    row[field] = t[e].clone() if field not in row else torch.cat([row[field], t[e]])
        with open(self.path, "wb") as f:
            f.write(b"".join(blob))

    def run_of(self, layer, proj):
        return self.at[(layer, proj)]


@pytest.fixture
def rig(tmp_path, monkeypatch):
    from flliper.srt.expfmt.loaders import gguf as loader

    made = Set(tmp_path)
    monkeypatch.setattr(loader, "open_checkpoint", lambda _dir: made)
    return lambda **k: RT.Rig((str(tmp_path), made.bytes), monkeypatch=monkeypatch, shapes=shapes, **k)


def test_an_expert_s_bytes_in_the_set(rig):
    w = rig()
    files = form.Files("x")
    files.want([1, 7])
    assert files.runs(7, E) is None and files.runs(2, 0) is None
    for l, e in ((1, 0), (7, E - 1)):
        got = {}
        for path, off, n, field, at in files.runs(l, e):
            with open(path, "rb") as f:
                f.seek(off)
                assert at == len(got.get(field, b""))
                got[field] = got.get(field, b"") + f.read(n)
        assert {f: bytes(v.numpy().tobytes()) for f, v in w.bytes[(l, e)].items()} == got


def row_bytes(l):
    return sum(s[0] * s[1] for s, _d in shapes(l).values())


@pytest.mark.parametrize("kind", ["read back", "in the exchange's ring", "on a shelf in RAM"])
def test_layers_of_two_sizes_make_room_and_everybody_comes_home(rig, monkeypatch, tmp_path, kind):
    """MUTANT (the places are cut by the first layer's size): an expert of a larger layer lies over the next one's place, and other bytes come home."""
    w = rig()
    assert row_bytes(9) > row_bytes(0)
    asked = "shelf" in kind
    stride, ram = row_bytes(9) + 24, torch.zeros(64 << 10, dtype=torch.uint8)
    if "ring" in kind:
        w.card.spots = lambda: [R.Spots("RAM", [int(ram.data_ptr()) + i * stride for i in range(12)], names=[(R.IN_RING, i * stride, 0) for i in range(12)])]
    if asked:
        w.card.ram = lambda: [R.InRam(str(tmp_path / "shelf"), 1, w.card.home, lambda: 1 << 20)]
    w.card.home.source.want(range(L))                                                     # (as ``formhp_pd_room.ready`` has it, in front of the first prompt)
    # as many layers as it takes that both sizes are out
    room = w.card.take({"streams": sum(w.layers[l].nbytes for l in range(3, L)) - RT.GRANULE}, list(range(L - 1, 0, -1)), asked=asked)
    assert {row_bytes(l) for l in room.laid.layers} == {row_bytes(0), row_bytes(9)}
    out = [(l, r, e) for l, some in room.away.items() for r, e in some]
    ends = {l: R.Run(w.layers[l].ptr + w.layers[l].nbytes - 48, 48) for l in w.layers}    # (what a V100's kernel reads behind a layer's last row: zeros)
    w.card.tails = {l: ends[l] for l in (0, 4, 9)}
    if "ring" in kind:
        some = [(k, i) for k, (s, i) in room.kept.items() if s.kind == "RAM"]
        assert len(some) == 12 and {row_bytes(l) for (l, _r, _e), _i in some} == {row_bytes(0), row_bytes(9)}
        for (l, _r, e), i in some:                                                        # (another card reads him there by his number)
            want = torch.cat([w.bytes[(l, e)][f] for f in form.row()])
            assert torch.equal(ram[i * stride: i * stride + row_bytes(l)], want)
    elif asked:
        assert len(room.kept) == len(out)
    scribble(room)
    assert all(R.view(*ends[l], "cpu").any() for l in room.laid.layers)
    room.back()
    assert w.as_ever() and {l for l in room.laid.layers if not R.view(*ends[l], "cpu").any()} == {4, 9} and R.view(*ends[0], "cpu").any(), "of the layers it had, and of no other"
    # MUTANT (the rows nobody lives in stay as the stage left them): the kernel that reads on behind the expert in front of one finds a piece's rows there
    for l in {0, *room.laid.layers}:
        empty = [r for r in range(w.layers[l].rows) if r not in w.lives[l]]
        assert empty and all(bool(w.row(l, r, f)[: R.READS_ON].any()) == (l not in (4, 9)) for r in empty for f in form.row()), l


def test_the_host_s_places_are_as_large_as_the_largest(monkeypatch):
    """The host's card holds what a partner's layers of two sizes give away, each in a place of its own; :meth:`Guests.arena` reads those of the lower blocks as a block of experts."""
    far = {(l, r): torch.randint(0, 256, (row_bytes(l),), dtype=torch.uint8) for l in (0, 9) for r in range(3)}

    def row(_card, layer, field, r):
        return int(far[(layer, r)].data_ptr()) + (0 if field == "w13" else shapes(layer)["w13"][0][0] * shapes(layer)["w13"][0][1])

    import ctypes

    fields = lambda _card, layer: {f: s[0] * s[1] for f, (s, _d) in shapes(layer).items()}  # noqa: E731
    words = R.Words(__import__("numpy").zeros(R.Words.size(3), "int64"), 3)
    g = R.Guests(words, row, fields, lambda runs: [ctypes.memmove(to, at, n) for to, at, n in runs])
    per = row_bytes(9)
    g.memory, g.per = torch.zeros(6 * per + 7, dtype=torch.uint8), per
    who = [(0, 1, 0), (9, 2, 1), (0, 2, 2), (9, 0, 5)]
    g._copy(1, R.FETCH, who)
    for l, r, p in who:
        assert torch.equal(g.memory[p * per: p * per + row_bytes(l)], far[(l, r)])
    block = g.arena(shapes(0))
    assert block["w13"].shape == (6, 64, 40) and torch.equal(block["w2"][2].reshape(-1), far[(0, 2)][64 * 40:])
    was = {k: v.clone() for k, v in far.items()}
    [v.zero_() for v in far.values()]
    g._copy(1, R.BRING, who)
    assert all(torch.equal(far[(l, r)], was[(l, r)]) for l, r, _p in who)
    with pytest.raises(RuntimeError, match="for place 6 of 6"):
        g._copy(1, R.FETCH, [(0, 1, 6)])
    g.per = row_bytes(0)
    with pytest.raises(RuntimeError, match="an expert of"):
        g._copy(1, R.FETCH, [(9, 1, 0)])


def test_nobody_moves_where_no_other_layer_has_rows_of_his_size(monkeypatch):
    """The plan asks the same function as the cards: it does not count on experts that come once a prompt where every piece has to bring them."""
    from flliper.srt import formhp_pd_place as PL
    from flliper.srt.expfmt.formats import gguf as F

    small, large = (19, 19, 19), (16, 16, 16)
    monkeypatch.delenv(PL.ENV, raising=False)
    for types_, moves in (([small] * 20 + [large] * 20, False), ([small] * 20 + [large] * 15 + [small] * 5, True), ([small] * 40, True)):
        monkeypatch.setitem(F._BOOT, "types", dict(enumerate(types_)))
        assert PL.from_pieces() == (PL.FROM if moves else 0)
    entry.set_current(entry.FORMATS["exl3"])
    assert PL.from_pieces() == PL.FROM


def test_what_an_expert_takes_goes_by_the_format():
    from flliper.srt.models import deepseek_v41_pd as PD

    mine = PD.Paces(NS(top_k=6, experts=384, layers=40, kv_sources=(28,))).experts
    assert mine is PD.EXPERTS["gguf"] and mine.bytes == 6_912_000 and PD.Paces().load == mine.load
    entry.set_current(entry.FORMATS["exl3"])
    assert PD.Paces().experts is PD.EXPERTS["exl3"] and PD.Paces().load == 0.58


def test_a_wave_on_a_v100_whose_start_has_shown_its_kernel_right(kernel, monkeypatch):
    """GGUF-FUSED: two waves of a block, sorted once, no buffer of the other way, nobody waits for a count. Switched off in the middle of a prompt the next wave is unpacked to whole matrices."""
    from test_gguf_unpack_1229 import H, I

    from flliper.srt.expfmt.formats import gguf as F
    from flliper.srt.expfmt.kernel_impl import exl3_recon, gguf_fused_sm70 as fused, gguf_routed as gr

    lib = fused.load("sim")
    if lib is None:
        pytest.skip("its host simulation does not build here")
    monkeypatch.setitem(fused._LIB, "sm70", lib), monkeypatch.setattr(fused, "ROWS", 70)
    monkeypatch.setattr(fused, "_CHECKED", {(0, 19, 16): True}), monkeypatch.setattr(fused, "_counts", lambda *_a: pytest.fail("the host waits for a count it has"))
    g = torch.Generator().manual_seed(6)
    block = F._cold_identity(gr.made(19, 6, 2 * I, H, 0.05, g), gr.made(16, 6, H, I, 0.006, g), types=(19, 19, 16))
    T, waves = 90, [[(5, 1), (0, 4)], [(3, 0), (7, 2), (6, 5)]]
    ids = torch.stack([torch.randperm(8, generator=g)[:3] for _ in range(T)])
    ids[:, 0], ids[:, 1:][ids[:, 1:] == 0] = 0, 1                                          # (expert 0 has a lane of every row: more than one pair of launches takes)
    ids[ids == 6] = 7                                                                      # (nobody asks for 6)
    w, x, plus = torch.rand((T, 3), generator=g) + 0.1, torch.randn((T, H), generator=g).half(), torch.randn((T, H), generator=g)
    w[4, 0], w[7, 0] = 0.0, 1e-9
    lanes, out = Lanes(ids, w, 8), plus.clone()
    kernel.know(block), kernel.open()
    place = torch.full((8,), -1)
    for wave in waves:
        kernel(out, x, block, wave, lanes)
        for e, s in wave:
            place[e] = s
    want = gr.exact(x, block.w13, block.w2, 19, 16, place[ids], w, 10.0)
    assert float((out.double() - plus - want).norm() / want.norm()) < 1.5e-3 and not exl3_recon._BUF
    monkeypatch.setenv(fused.ENV, "0")
    out = plus.clone()
    for wave in waves:
        kernel(out, x, block, wave, lanes)
    assert float((out.double() - plus - want).norm() / want.norm()) < 3e-3 and exl3_recon._BUF
    kernel.settle(), kernel.close()
