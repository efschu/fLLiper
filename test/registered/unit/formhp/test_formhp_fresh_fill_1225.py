# SPDX-License-Identifier: Apache-2.0
"""FORMHP-FRESH-FILL: what a prompt pass is given without a value is filled before anybody writes to it. CPU only.

The small Qwen on the server's own runner answers the same with every filling and without -- a prompt in one pass, and a second piece behind a first one --, and a layer that reads one row nobody wrote does
not. The window over the cards (the host's runtime and two partners in threads of their own, the rig of test_formhp_worker_forward_wp11) gives the reference with every part filled; a copy that did not come, an
answer that came without its rows and a byte written into a row that had been taken away are seen, each by the part it belongs to."""
from __future__ import annotations

import os
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt import formhp_fresh_fill as F  # noqa: E402
from flliper.srt.model_executor.forward_batch_info import ForwardMode  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=150, suite="base-a-test-cpu")

NAMES = ("zero", "odd", "big", "nan")


def batch(mode=ForwardMode.EXTEND, rows=64):
    return types.SimpleNamespace(forward_mode=mode, input_ids=torch.zeros(rows, dtype=torch.int64))


@pytest.fixture(autouse=True)
def fresh(monkeypatch):
    monkeypatch.setattr(F, "_STATE", {"passes": 0, "tensors": 0, "bytes": 0, "ring": 0, "inbox": 0, "page": F.PAGE_BYTE, "strays": 0, "words": None})
    monkeypatch.delenv(F.ENV, raising=False)
    monkeypatch.delenv(F.WHAT_ENV, raising=False)


MADE = (lambda d: torch.empty((3, 5), dtype=d), lambda d: torch.empty_like(torch.zeros(3, 5, dtype=d)), lambda d: torch.zeros(2, dtype=d).new_empty((3, 5)),
        lambda d: torch.empty_strided((3, 5), (5, 1), dtype=d))


# -- what is written ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("make", MADE)
@pytest.mark.parametrize("how, number, byte, whole", [("1", 48.5, 0x42, -1), ("odd", 48.5, 0x42, -1), ("wait", 48.5, 0x42, -1), ("big", 30000.0, 0x46, -1), ("zero+wait", 0.0, 0, 0)])
def test_what_is_made_without_a_value_gets_one_nobody_can_take_for_its_own(monkeypatch, make, how, number, byte, whole):
    monkeypatch.setenv(F.ENV, how)
    with F.scope(batch()):
        for d in (torch.float32, torch.bfloat16, torch.float16):
            x = make(d)
            assert (x == torch.tensor(number, dtype=d)).all() and x.isfinite().all() and (x * 0 == 0).all(), d
        for d in (torch.int16, torch.int32, torch.int64):
            assert (make(d) == whole).all(), d                                  # -1: nobody, never an address
        assert (make(torch.int8) == byte).all() and make(torch.bool).all() == (whole != 0)
        raw = make(torch.uint8)[0, :4].clone()                                  # bytes: finite, whatever they are read as
        assert (raw == byte).all() and raw.view(torch.bfloat16).isfinite().all() and raw.view(torch.float32).isfinite().all()
        if number == 48.5:
            assert (raw.view(torch.bfloat16) == 48.5).all() and 48 < raw.view(torch.float32).item() < 49


@pytest.mark.parametrize("make", MADE)
def test_every_bit_set(monkeypatch, make):
    monkeypatch.setenv(F.ENV, "nan")
    with F.scope(batch()):
        assert all(make(d).isnan().all() for d in (torch.float32, torch.bfloat16, torch.float16))
        assert all((make(d) == -1).all() for d in (torch.int8, torch.int16, torch.int32, torch.int64))
        raw = make(torch.uint8)[0, :4].clone()
        assert (raw == 255).all() and raw.view(torch.int32).item() == -1 and raw.view(torch.bfloat16).isnan().all()


def test_what_has_a_value_keeps_it(monkeypatch):
    monkeypatch.setenv(F.ENV, "1")
    with F.scope(batch()):
        assert (torch.zeros(4) == 0).all() and (torch.ones_like(torch.empty(4)) == 1).all() and torch.arange(4).tolist() == [0, 1, 2, 3]
        out = torch.empty(4)
        torch.add(torch.ones(4), 1, out=out)
        assert (out == 2).all() and (torch.empty(4).copy_(out) == 2).all()


def test_whole_numbers_are_a_part_of_their_own(monkeypatch):
    """A row number or an address nobody wrote ends in a fault of the card: they are asked for last."""
    monkeypatch.setenv(F.ENV, "odd")
    seen = []
    monkeypatch.setattr(F, "fill", lambda t, v: seen.append(t.dtype) or 0)
    kinds = (torch.float32, torch.bfloat16, torch.uint8, torch.int8, torch.int32, torch.int64, torch.bool)
    for what, want in (("pass", kinds[:4]), ("whole", kinds[4:]), ("pass,whole", kinds), ("ring,page,inbox", ())):
        seen.clear()
        monkeypatch.setenv(F.WHAT_ENV, what)
        with F.scope(batch()):
            for d in kinds:
                torch.empty(3, dtype=d)
        assert tuple(seen) == tuple(want), what


# -- when ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def test_only_a_prompt_pass_and_only_with_the_switch(monkeypatch):
    seen = []
    monkeypatch.setattr(F, "fill", lambda t, v: seen.append(v.number) or 0)
    with F.scope(batch()):                                                      # off: the default
        torch.empty(3)
    monkeypatch.setenv(F.ENV, "0")
    with F.scope(batch()):
        torch.empty(3)
    monkeypatch.setenv(F.ENV, "1")
    for mode in (ForwardMode.DECODE, ForwardMode.TARGET_VERIFY):
        with F.scope(batch(mode)):
            torch.empty(3)
    torch.empty(3)
    assert seen == []
    for mode, how in ((ForwardMode.EXTEND, "1"), (ForwardMode.MIXED, "zero")):   # (from one pass to the next)
        monkeypatch.setenv(F.ENV, how)
        with F.scope(batch(mode)):
            torch.empty(3)
    assert seen == [48.5, 0.0]


@pytest.mark.parametrize("how, what", [("odds", "all"), ("odd+later", "all"), ("odd", "pass,rings"), ("odd", ",")])
def test_a_word_nobody_knows_fills_nothing_and_is_said_once(monkeypatch, caplog, how, what):
    monkeypatch.setenv(F.ENV, how)
    monkeypatch.setenv(F.WHAT_ENV, what)
    monkeypatch.setattr(F, "fill", lambda t, v: pytest.fail("filled"))
    for _ in range(3):
        with F.scope(batch()):
            torch.empty(3)
        F.slot(torch.empty(3))
    assert len([r for r in caplog.records if "is not understood" in r.getMessage()]) == 1


def test_the_host_waits_for_every_filling_when_it_is_asked_to(monkeypatch):
    seen = []
    monkeypatch.setattr(F, "settle", lambda t: seen.append(float(t[0])))
    for how, waits in (("1", []), ("nan", []), ("zero", []), ("wait", [48.5, 48.5]), ("odd+wait", [48.5, 48.5]), ("zero+wait", [0.0, 0.0])):
        seen.clear()
        monkeypatch.setenv(F.ENV, how)
        with F.scope(batch()):
            torch.empty(4)
            torch.zeros(4).new_empty(4)
            torch.ones(4)
        assert seen == waits, how


def test_the_line_says_what_was_filled_and_what_was_not(monkeypatch, caplog):
    monkeypatch.setenv(F.ENV, "big")
    with caplog.at_level("INFO"):
        for _ in range(70):
            with F.scope(batch(rows=64)):
                torch.empty((256, 1024), dtype=torch.float32)
                torch.empty(0)
                F.slot(torch.empty(8, dtype=torch.uint8), torch.empty(8, dtype=torch.uint8))
    said = [r.getMessage() for r in caplog.records if F.MARK in r.getMessage()]
    assert len(said) == F.SAID + 1 + 1                                          # (a copy ahead of the first pass has a line of its own)
    assert "copy 1 of streamed experts" in said[0]
    for word in ("64 rows with big", "pass+whole+ring+page+inbox", "4 tensors", "1.0 MiB", "1 copies of streamed experts", "not filled: recorded rounds and recorded pieces"):
        assert word in said[1], word


def test_a_partner_without_such_a_pass_says_its_copies(monkeypatch, caplog):
    monkeypatch.setenv(F.ENV, "odd")
    with caplog.at_level("INFO"):
        for _ in range(F.RING_SAID + 1):
            F.slot(torch.empty(2, dtype=torch.uint8))
    said = [r.getMessage() for r in caplog.records]
    assert len(said) == 2 and "copy 1 of" in said[0] and f"copy {F.RING_SAID + 1} of" in said[1] and "recorded pieces are not filled" in said[0]


# -- the small model ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def tensors(x):
    """What a pass left behind, piece by piece: its answer, the hidden rows, the states, K/V, the index keys."""
    return [x] if torch.is_tensor(x) else [t for y in x for t in tensors(y)] if isinstance(x, (list, tuple)) else []


def test_the_small_model_reads_only_what_was_written(monkeypatch):
    """A prompt, then a longer one behind it (its second piece alone is computed): the runner's own passes, with fresh memory filled with two values and without. (Its kernels run in the interpreter: some
    ten seconds a pass; ``big``, ``wait`` and ``nan`` were asked the same way by hand.)"""
    import test_qwen_conversation_1224 as T

    talk, filled = T.Talk(monkeypatch), []
    real = F.fill
    monkeypatch.setattr(F, "fill", lambda t, v: filled.append(v) or real(t, v))

    def all_ways(rid, prompt):
        monkeypatch.delenv(F.ENV, raising=False)
        want = talk.ask(rid, prompt, "pass")
        talk.drop(want.req)
        assert not filled
        for n, how in enumerate(("zero", "odd")):
            if n:
                talk.drop(got.req)                                              # noqa: F821
            monkeypatch.setenv(F.ENV, how)
            got = talk.ask(rid + how, prompt, "pass")
            assert len(filled) > 20 and got.cached == want.cached and got.new == want.new
            filled.clear()
            g, w = tensors(got.left), tensors(want.left)
            assert len(g) == len(w) > 5
            for k, (x, y) in enumerate(zip(g, w)):
                assert x.shape == y.shape and T.rel(x, y) < 1e-5, (how, k)
        return got

    first = all_ways("a", T.TEXT[:128])
    assert first.cached == 0
    talk.finish(first.req, T.TEXT[128])
    second = all_ways("b", T.TEXT[:128] + [9, 8, 7] + T.TEXT[131:200])
    assert second.cached > 0
    talk.drop(second.req)


def test_a_layer_that_reads_a_row_nobody_wrote_is_seen_by_two_values(monkeypatch):
    """The same passes, and the experts of the first layer add one row they made and never wrote: zeros by luck, so nobody notices, the filling with zeros neither, until a second value is asked for."""
    import test_qwen_conversation_1224 as T

    talk = T.Talk(monkeypatch)
    experts = talk.runner.model.model.layers[0].mlp
    real = experts.forward

    def sloppy(*a, **k):
        out = real(*a, **k)
        extra = torch.empty_like(out)
        extra[1:] = 0
        return out + extra

    def ask(rid, how):
        monkeypatch.setenv(F.ENV, how)
        got = talk.ask(rid, T.TEXT[:128], "pass")                               # (the kit itself refuses numbers that are not finite)
        talk.drop(got.req)
        return got.left[1]

    want = ask("a", "zero")
    monkeypatch.setattr(experts, "forward", sloppy)
    assert T.rel(ask("b", "zero"), want) < 1e-5                                 # by luck
    assert T.rel(ask("c", "odd"), want) > 1e-2


# -- the window over the cards ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def cards(monkeypatch):
    import test_formhp_worker_forward_wp11 as wp11

    r = wp11.Rig()
    monkeypatch.setattr(F, "_exchange", lambda: r.host.exchange)

    def ask(rows, how, what="all", check=True):
        """A prompt's pass over the host and two partners; the rig holds it against the dense reference."""
        monkeypatch.setenv(F.ENV, how)
        monkeypatch.setenv(F.WHAT_ENV, what)
        with F.scope(batch(rows=rows)):
            return r.forward(rows, check=check)

    r.ask = ask
    yield r
    r.stop.set()
    for t in r.threads:
        t.join(10.0)
    assert not r.errors, r.errors


@pytest.mark.parametrize("how", NAMES)
def test_a_pass_over_three_cards_is_right_with_everything_filled(cards, how):
    cards.ask(12, "0")
    cards.ask(12, how)
    assert F._STATE["inbox"] > 0 and F._STATE["bytes"] > 0
    cards.ask(12, "0")
    cards.ask(3, "0")


def test_the_payload_of_every_answer_slot_is_filled_and_nothing_else(cards):
    from flliper.srt.layers.moe.formhp_exchange import HEADER_BYTES

    cards.ask(12, "0")
    ex = cards.host.exchange
    g, before = ex.geometry, ex.window.clone()
    F.inbox(F.Asked("odd", F.VALUES["odd"], False, frozenset(("pass", "ring"))), ex)
    assert torch.equal(ex.window, before)
    F.inbox(F.Asked("odd", F.VALUES["odd"], False, frozenset(("inbox",))), ex)
    mine = torch.zeros(ex.window.numel(), dtype=torch.bool)
    for seat in range(g.n_peers):
        for s in range(g.buffer_depth):
            o = g.host_part_slot(seat, s)
            mine[o + HEADER_BYTES: o + g.part_chunk_bytes] = True
    assert mine.any() and (ex.window[mine] == 0x42).all() and torch.equal(ex.window[~mine], before[~mine])


def test_an_answer_that_came_without_its_rows_is_seen(cards, monkeypatch):
    """One partner's first answer leaves with its header and its flag, and its rows stay behind. The same prompt was asked before: what lies in the slot is right by luck, and nobody notices."""
    peer = cards.ex[1]
    real, left = peer._put_payload, []

    def put(dst, payload, offset):
        from flliper.srt.layers.moe.formhp_exchange import HEADER_BYTES

        if left and payload.numel() > HEADER_BYTES:
            left.pop()
            payload = payload[:HEADER_BYTES].clone()
        return real(dst, payload, offset)

    import formhp_wp11_kit as kit

    monkeypatch.setattr(peer, "_put_payload", put)
    same_h, same_route = kit.make_h, kit.make_route                             # the same prompt every time, and the same layer over and over
    monkeypatch.setattr(kit, "make_h", lambda rnd, layer, T: same_h(0, 0, T))
    monkeypatch.setattr(kit, "make_route", lambda rnd, layer, T: same_route(0, 0, T))
    monkeypatch.setattr(kit, "dense_reference", lambda *a: None)
    want = cards.ask(8, "0", check=False)
    left.append(1)
    luck = cards.ask(8, "0", check=False)
    assert not left
    left.append(1)
    got = cards.ask(8, "odd", "inbox", check=False)
    assert not left
    if torch.equal(want[0], want[1]):                                           # (the layers of the rig share their experts: only then is the slot right by luck)
        assert torch.equal(luck[0], want[0])
    assert not torch.equal(got[0], want[0]) and torch.equal(got[2], want[2])


# -- the ring ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def stream(seen, n=5, wave=2):
    from flliper.srt.layers.moe.formhp_cold_stream import GpuStreamColdWave

    rows = [types.SimpleNamespace(gu=torch.full((4,), r + 1, dtype=torch.uint8), down=torch.full((4,), 100 + r, dtype=torch.uint8), sg=1.0, su=1.0, sd=1.0) for r in range(n)]
    return GpuStreamColdWave({0: rows}, device="cpu", wave=wave, convert=lambda a, b, sg, sd: seen.append((a.clone(), b.clone())) or len(a),
                             tier_fn=lambda block, h, slots, w: torch.zeros(h.shape[0], h.shape[1]), sub_chunk_rows=3)


@pytest.mark.parametrize("how", NAMES)
def test_streamed_experts_arrive_in_filled_buffers(monkeypatch, how):
    monkeypatch.setenv(F.ENV, how)
    seen = []
    slots, w = torch.tensor([[0, 4], [1, -1], [2, 3], [4, 0]]), torch.full((4, 2), 0.5)
    stream(seen)(0, torch.zeros(4, 16), slots, w, rows=[0, 1, 2, 3, 4])
    assert F._STATE["ring"] == 3
    assert torch.cat([a for a, _b in seen])[:, 0].tolist() == [1, 2, 3, 4, 5] and torch.cat([b for _a, b in seen])[:, 0].tolist() == [100, 101, 102, 103, 104]


def test_a_copy_that_did_not_come_is_seen(monkeypatch):
    """An expert that is not copied: its place in the ring holds what was asked for, and two values tell it from bytes that belong there."""
    from flliper.srt.layers.moe import formhp_cold_stream as CS

    seen = []
    s = stream(seen, n=2, wave=2)
    slots, w = torch.tensor([[0, 1]]), torch.full((1, 2), 0.5)

    def ask(how):
        seen.clear()
        monkeypatch.setenv(F.ENV, how)
        s(0, torch.zeros(1, 16), slots, w, rows=[0, 1])
        return torch.cat([a for a, _b in seen])[:, 0].tolist()

    assert ask("zero") == ask("odd") == ask("0") == [1, 2]
    monkeypatch.setattr(CS.torch, "_foreach_copy_", lambda dst, src, non_blocking=False: [d.copy_(x) for d, x in list(zip(dst, src))[1:]])
    assert ask("zero") == [0, 2] and ask("odd") == [0x42, 2]


# -- the page behind the rows without memory --------------------------------------------------------------------------------------------------------------------------------------------------------
def test_a_byte_written_into_a_row_that_was_taken_away_is_said(monkeypatch, caplog):
    pages = [torch.full((4096,), 0xFF, dtype=torch.uint8), torch.full((4096,), 0xFF, dtype=torch.uint8)]
    monkeypatch.setattr(F, "_pages", lambda: pages)
    said = lambda: [r.getMessage() for r in caplog.records if r.levelname == "ERROR"]       # noqa: E731
    F.begin(64, "rank 3")
    assert all((p == 0xFF).all() for p in pages)                                # off: nobody touches it
    monkeypatch.setenv(F.ENV, "odd")
    F.begin(64, "rank 3")
    assert all((p == 0x42).all() for p in pages) and not said()
    pages[1][100:103] = 7
    monkeypatch.setenv(F.ENV, "zero")
    F.begin(64, "rank 3")
    assert len(said()) == 1 and "rank 3: 3 bytes" in said()[0] and "page 2 of 2" in said()[0] and "byte 100: [7, 7, 7, 66" in said()[0]
    assert all((p == 0).all() for p in pages)
    monkeypatch.setenv(F.WHAT_ENV, "pass")
    F.begin(64, "rank 3")
    assert all((p == 0xFF).all() for p in pages) and len(said()) == 1           # its own bytes again, once
    pages[0][5] = 1
    monkeypatch.setenv(F.ENV, "0")
    F.begin(64, "rank 3")
    assert pages[0][5] == 1 and len(said()) == 1


def test_the_page_is_found_where_an_arena_has_one(monkeypatch):
    """The names this module reads on an arena and beside it are the arena's own."""
    import inspect

    from flliper.srt.layers.moe import formhp_arena_vmm as AV
    from flliper.srt.mem_cache import kv_vmm_backing as KV

    src = inspect.getsource(KV.KvVmmArena)
    assert f"cuMemsetD8(home, 0x{F.PAGE_BYTE:02X}, g)" in src and "self._sink_handle, self._sink_home = handle, home" in src and "self._closed" in src and "self.granularity" in src
    asked = []
    monkeypatch.setattr(AV, "device_tensor", lambda ptr, n, dev: asked.append((ptr, n, dev.index)) or torch.zeros(1))
    arenas = {1: types.SimpleNamespace(_sink_home=4096, granularity=2 << 20, device_id=0, _closed=False), 2: types.SimpleNamespace(_sink_home=None, granularity=2 << 20, device_id=0, _closed=False),
              3: types.SimpleNamespace(_sink_home=8192, granularity=2 << 20, device_id=0, _closed=True)}
    monkeypatch.setattr(KV, "_LIVE_ARENAS", arenas)
    assert len(F._pages()) == 1 and asked == [(4096, 2 << 20, 0)]


# -- the way in ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def test_the_switches_are_live():
    from flliper.srt import formhp_pf2b_switches as W

    assert F.ENV in W.NAMES and F.WHAT_ENV in W.NAMES


def test_the_runner_puts_it_around_the_layers():
    """Both ends: the runner's eager branch opens the scope, and what it encloses is the pass itself."""
    import inspect

    from flliper.srt.model_executor.model_runner import ModelRunner

    src = inspect.getsource(ModelRunner)
    at = src.index("with formhp_fresh_fill.scope(forward_batch):")
    assert src[at:].split("\n")[1].strip().startswith("ret = self.eager_runner.execute(")


def test_a_v100_looks_at_its_page_in_front_of_a_prompts_pieces():
    import inspect

    from flliper.srt.layers.moe.formhp_v100_peer import V100Peer

    src = inspect.getsource(V100Peer._serve_prefill_window)
    assert src.index("_fresh.begin(dense0,") < src.index("pfg = self.pfg")
