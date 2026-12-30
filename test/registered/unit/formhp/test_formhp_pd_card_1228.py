# SPDX-License-Identifier: Apache-2.0
"""FORMHP-PD on a card (skipped without one): the real joint kernel over a ring that real copies fill, experts of DeepSeek-V4.1's size with random codes. Against the grouped kernel over the same experts standing
on the card whole; and what a prompt's middle takes of the card goes back to the driver."""
import logging
import multiprocessing
import os
import tempfile
import time
import traceback
import types

import numpy as np
import pytest
import torch

from flliper.srt.formhp_pd_supply import OWN, RAM

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a card")
HID, INTER, EXPERTS, BLOCKS, TOP = 5120, 2304, 48, 3, 6


def books(L, path, total=32607, reserve=0):
    """The card's books as a server has them open."""
    b = L.CardBooking(card=0, role="host", total_mib=total, user_reserve_mib=reserve, oom_step_mib=0, oom_note="", remainder_mib=64, remainder_note="", side_mib={})
    return L.CardLedger(card=0, role="host", rank=0, nvml_total_mib=total, booking=b, path=str(path), async_io=False)


@pytest.fixture
def world(monkeypatch):
    from flliper.srt.expfmt import entry
    from flliper.srt.expfmt.kernel_impl import exl3_arena as A
    from flliper.srt.expfmt.kernel_impl import exl3_rows as R
    from flliper.srt.expfmt.registry import ExpertKind
    from flliper.srt.formhp_placement import TIER_CPU, TIER_HOST

    kind = ExpertKind(clamp=10.0)
    monkeypatch.setattr(entry, "current_kind", lambda: kind)
    dev, g = torch.device("cuda", 0), torch.Generator().manual_seed(1)
    ng, nd = R.row_bytes(HID, INTER, 2.5, 2.5, 2)
    lay, per = R.row_layout(HID, INTER, 2.5, 2.5, 2), ng + nd
    rows = torch.empty((BLOCKS * EXPERTS, per), dtype=torch.uint8, pin_memory=True)
    rows.random_(0, 256, generator=g)
    for f, at in (("su13", 0), ("sv13", 0), ("su2", ng), ("sv2", ng)):                          # signs and small scales, no wild numbers
        _run, off, nb = lay[f]
        v = torch.where(torch.rand((len(rows), nb // 2), generator=g) < 0.5, -1.0, 1.0) * (1.0 if f.startswith("su") else 0.02)
        rows[:, at + off: at + off + nb] = v.half().contiguous().view(torch.uint8)
    whole = [R.block_from_rows(rows[b * EXPERTS: (b + 1) * EXPERTS, :ng].to(dev), rows[b * EXPERTS: (b + 1) * EXPERTS, ng:].to(dev), HID, INTER, 2.5, 2.5, "mul1") for b in range(BLOCKS)]
    way = torch.rand((BLOCKS, EXPERTS), generator=g)
    tier = torch.where(way < 0.2, TIER_HOST, TIER_CPU)
    share = types.SimpleNamespace(base_ptr=lambda: int(rows.data_ptr()), offs=np.array([[((b * EXPERTS + e) * per, (b * EXPERTS + e) * per + ng) for e in range(EXPERTS)] for b in range(BLOCKS)]),
                                  rows_here=lambda: (way < 0.8).numpy())                        # (the last fifth: page-locked by nobody, as the card is told)
    e = torch.arange(EXPERTS).expand(BLOCKS, EXPERTS)
    return types.SimpleNamespace(dev=dev, whole=whole, tier=tier, map=types.SimpleNamespace(host_tables=lambda: (tier, e, e)), share=share, bytes=(ng, nd), rows=rows,
                                 view=lambda gu, down: R.block_from_rows(gu, down, HID, INTER, 2.5, 2.5, "mul1", views=True), A=A)


def stand_in(monkeypatch, dev, hidden=HID, inter=INTER, experts=EXPERTS, blocks=BLOCKS, top=TOP):
    """The model's own text without weights (so it has every name a piece asks for), and in the place of its pieces the same rows through every block's experts. test_deepseek_v41_pd_1228 runs a piece of it on the
    CPU: a name that is lacking shows there."""
    from test_deepseek_v41_step_1227 import small

    from flliper.srt.models import deepseek_v41 as D
    from flliper.srt.models import deepseek_v41_pd as PD

    cfg = small(dict(kv_sources=(blocks,), index_sources=(blocks,), ratios=(2,) * (blocks + 1), hidden=hidden, inter=inter, experts=experts, layers=blocks, max_positions=1 << 20, top_k=top))
    text, routes, g = D.V41Text(cfg, None, None, None, dev), {}, torch.Generator().manual_seed(2)

    def route(l, x):
        n = int(x.shape[0])
        if (l, n) not in routes:
            skew = torch.rand((n, experts), generator=g) * (0.2 + torch.rand(experts, generator=g))          # some experts are asked often, some hardly
            routes[(l, n)] = skew.topk(top).indices, torch.rand((n, top), generator=g) + 0.05
        return tuple(t.to(dev) for t in routes[(l, n)])

    class Rows:
        def __init__(self, text, supply, ids, st, embeds, coming=None, tail=0):
            self.supply, self.st, self.h = supply, st, embeds().half()

        def block(self, l):
            out = torch.zeros((len(self.h), hidden), device=dev)
            self.supply.add(l, out, self.h, *route(l, self.h))
            text.seen.append((l, self.h.cpu(), out.cpu()))

        def sources(self, _l):
            pass

        def end(self):
            self.st.pos += len(self.h)
            return None

    monkeypatch.setattr(PD, "Piece", Rows)
    text.route, text.seen = route, []
    return text


def middle(w, monkeypatch, rows=8192):
    from flliper.srt import formhp_pd_home as H
    from flliper.srt.formhp_pd_exl3 import Together
    from flliper.srt.models import deepseek_v41 as D
    from flliper.srt.models import deepseek_v41_pd as PD

    monkeypatch.setenv(PD.ENV, "2"), monkeypatch.setenv(PD.ENV_ROWS, str(rows)), monkeypatch.setenv(PD.ENV_RING, "64")
    text = stand_in(monkeypatch, w.dev)
    store = H.HomeStore(device=w.dev, tier_map=w.map, share=w.share, own=w.whole.__getitem__, bytes=w.bytes, as_block=w.view, landing=H.Landing("", sum(w.bytes)))
    kernel = Together(w.dev, HID, INTER)
    [kernel.know(b) for b in w.whole]
    m = PD.Middle(text, lambda: store, lambda: kernel, w.dev)
    return m, text, D.V41State(window=[], rows={}, keys={}, open={}), store


def test_the_sums_and_the_memory(world, monkeypatch, caplog):
    from flliper.srt.expfmt.kernel_impl import exl3_cuda as G

    m, text, st, store = middle(world, monkeypatch)
    x = torch.randn((8192, HID), generator=torch.Generator().manual_seed(3)).to(torch.bfloat16)
    m._open(), torch.cuda.empty_cache()
    free = torch.cuda.mem_get_info(0)[0]
    with caplog.at_level(logging.INFO):
        for _ in range(3):
            assert m.run(torch.arange(8192), st, lambda: x.to(world.dev)), m.off
    said = [r.getMessage() for r in caplog.records if "tokens in" in r.getMessage()]
    print("ZEIT", *said, sep="\n     ")
    assert all("experts" in s.split("the card's ms:")[1] and "waiting" in s for s in said) and store.clock["copies ms"] > 0 and store.clock["RAM MB"] > 0 and store.clock["landed MB"] > 0
    assert free - torch.cuda.mem_get_info(0)[0] > 64 * sum(world.bytes) + m.kernel.bytes and m.kernel.R._BUF
    m.give_back()
    assert not m.kernel.R._BUF                                                                  # (nobody else has made any here)
    assert m.pool is None and not m.count.get("kept pools") and free - torch.cuda.mem_get_info(0)[0] < 64 << 20
    assert m.supply.total[OWN] == 3 * int((world.tier == 0).sum()) and m.supply.total[RAM] == 3 * int((world.tier != 0).sum())
    for l, h, got in text.seen[: BLOCKS] + text.seen[-BLOCKS:]:
        ids, w = text.route(l, h)
        want = G.masked_moe(h.to(world.dev), world.whole[l], ids, w, out_fp32=True).cpu()
        off = ((got - want).norm(dim=1) / want.norm(dim=1)).quantile(0.99)
        assert float(off) < 1e-2, (l, float(off))


def test_from_how_many_rows_on_unpacking_pays(world, monkeypatch):
    """The threshold as the kernel measures it, against both ways' times over the whole range; and a wave of 32 experts asked as unevenly as those of a block that stand in RAM (start 55: 444 rows for the first in a
    piece of 33 654 tokens, a third as many 57 experts on), unpacked all of them and as the threshold says: the same sums, in less time."""
    from flliper.srt import formhp_pd_exl3 as X
    from flliper.srt.formhp_pd_supply import Lanes

    k, block = X.Together(world.dev, HID, INTER), world.whole[0]
    k.know(block)
    few = k.learn(block)
    k.open()
    us = {r: [1e3 * min(k._ms(way, block, X.SOME, r) for _ in range(3)) / X.SOME for way in ("packed", "unpacked")] for r in (8, 16, 32, 48, 64, 96, 128, 160, 192, 224, 256)}
    print(f"\nSCHWELLE {torch.cuda.get_device_name(world.dev)[-8:]}: gepackt unter {few} Zeilen | us je Experte gepackt / entpackt: " + ", ".join(f"{r}: {a:.0f} / {b:.0f}" for r, (a, b) in us.items()))
    n, g = 33654, torch.Generator().manual_seed(9)
    count = [int(444 * 2.718 ** (-j * 6.8 / 57)) for j in range(32)]                            # (every seventh of the 217)
    ids = torch.full((n, TOP), EXPERTS - 1)
    for e, c in enumerate(count):
        ids[torch.randperm(n, generator=g)[:c], e % TOP] = e
    x, w = torch.randn((n, HID), generator=g).half().to(world.dev), torch.rand((n, TOP), generator=g).to(world.dev) + 0.05
    where, card, got, ms = [(e, e) for e in range(32)], torch.cuda.current_stream(world.dev), {}, {}
    for f in (0, few, 0, few):
        monkeypatch.setenv(X.ENV_FEW, str(f))
        lanes, out = Lanes(ids.to(world.dev), w, EXPERTS), torch.zeros((n, HID), device=world.dev)
        lanes.by_expert(), card.synchronize()
        a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        a.record(card)
        k(out, x, block, where, lanes)
        b.record(card), b.synchronize()
        got[f], ms[f] = out, a.elapsed_time(b)
    k.settle(), k.close()
    print(f"WELLE mit {min(count)} bis {count[0]} Zeilen je Experte: alle entpackt {ms[0]:.2f} ms, gemischt {ms[few]:.2f} ms")
    some = got[0].norm(dim=1) > 0
    off = ((got[few] - got[0])[some].norm(dim=1) / got[0][some].norm(dim=1)).quantile(0.99)
    assert float(off) < 1e-2 and not bool(got[few][~some].any()), float(off)
    pays = [r for r, (a, b) in us.items() if a < b]
    assert 0 < few <= X.MOST + 1 and pays and abs(few - max(pays)) <= 64, (few, us, ms)         # (what a mixed wave takes is printed: 28.12. 5.01 ms against 4.67, so nobody is computed packed by default)


def test_a_card_that_computes_what_it_holds(world):
    """formhp_pd_help with the real kernel and real streams; the other card is this one, on a thread and a stream of its own: its places are runs of bytes as lent rows are, the kernel's buffers lie in two of them.
    What a range's dense part computes stands in the block's tensors no sooner than it is through: rows that go out too early are no numbers. The wide pieces go over in three goes, the first two while the dense part is
    computed: it takes half as long again as the experts do, whatever card this is. (Every expert is the other card's: two kernels of one process share their buffers.)"""
    from flliper.srt import formhp_pd_help as PH
    from flliper.srt.distributed.device_communicators import barlink_bar1 as bb
    from flliper.srt.expfmt.kernel_impl import exl3_cuda as G
    from flliper.srt.formhp_pd_exl3 import Together
    from flliper.srt.formhp_pd_here import rows_in
    from flliper.srt.formhp_pd_supply import CARD, THERE, Source, Supply

    n, dev, dims = 26640, world.dev, (1, BLOCKS, EXPERTS, 26640, TOP)
    t = torch.zeros(PH.Shared.nbytes(*dims), dtype=torch.uint8, pin_memory=True)
    shared, places = PH.Shared(t, dims), [torch.empty(m, dtype=torch.uint8, device=dev) for m in (2 * n * HID + PH.routing_bytes(n, TOP), 2 * n * HID, 138 << 20, 138 << 20)]
    kernel = Together(dev, HID, INTER)
    [kernel.know(b) for b in world.whole]
    part = PH.Part(PH.Shared(t), 0, rows_in(places[0], n, HID), places[0][2 * n * HID:], rows_in(places[1], n, HID), world.whole.__getitem__, kernel, lambda: kernel.open_in(places[2:]) or "", kernel.close)
    thread, cuda = PH.start(part), bb._Cuda()
    copy = lambda to, frm, m: cuda.memcpy_async(to, frm, m, int(torch.cuda.current_stream(dev).cuda_stream))   # noqa: E731
    help = PH.Help(shared, PH.Wire({0: int(part.x.data_ptr())}, {0: int(part.routing.data_ptr())}, {0: int(part.sums.data_ptr())}, copy), [0], HID, dev)
    store = types.SimpleNamespace(sources=lambda b: [Source(CARD, (b, 0, e)) for e in range(EXPERTS)], ahead=lambda c: None, ring=None)
    sup, g = Supply(store, None, lambda _b: EXPERTS, 64, 32, dev, help=help), torch.Generator(dev).manual_seed(7)
    t0 = time.perf_counter()
    torch.cuda._sleep(40_000_000), torch.cuda.synchronize(dev)
    turns_a_ms, dense = 0.04 / (time.perf_counter() - t0) * 1e6, 16.0                           # (``_sleep`` counts turns)
    try:
        for piece, n in enumerate((8192, 33654, 33654)):
            edges = [*range(0, n - 512, 4096), n]
            sup.begin(range(BLOCKS), edges)
            for b in range(BLOCKS):
                all_ = [torch.randn((n, HID), generator=g, device=dev).half(), torch.randn((n, HID), generator=g, device=dev), torch.rand((n, EXPERTS), generator=g, device=dev).topk(TOP).indices,
                        torch.rand((n, TOP), generator=g, device=dev) + 0.05]
                x, base, ids, w = all_
                x_, out, ids_, w_ = mine = [torch.full_like(t, float("nan") if t.is_floating_point() else 0) for t in all_]
                torch.cuda.synchronize(dev)
                for a, e in zip(edges, edges[1:]):
                    torch.cuda._sleep(int(dense * turns_a_ms))
                    for to, t in zip(mine, all_):
                        to[a:e] = t[a:e]
                    sup.lay(b, a, e, out, x_, ids_, w_)
                sup.add(b, out, x_, ids_, w_)
                want = torch.cat([G.masked_moe(x[a: a + 4096], world.whole[b], ids[a: a + 4096], w[a: a + 4096], out_fp32=True) for a in range(0, n, 4096)])
                off = ((out - base - want).norm(dim=1) / want.norm(dim=1)).quantile(0.99)
                assert float(off) < 1e-2, (piece, b, float(off))
            sup.end()
            print(f"HELFER {torch.cuda.get_device_name(dev)[-8:]}, {n} Zeilen, {dense:.0f} ms je Bereich: {help.goes_ms()}")
            dense = max(dense, 1.5 * help.clock[0][2] / BLOCKS / help.cut[1] * 4096)            # (a range's experts, as the piece before took them)
        print("HELFER", {k: round(v, 1) for k, v in help.total.items()})
        assert sup.total[THERE] == 3 * BLOCKS * EXPERTS and len(help.cut) == 4 and not help.off and not kernel.R._BUF and int(part.mine[PH.STATE]) == 1
        assert help.clock[0][1] < 0 and help.clock[1][1] < 0 and max(help.clock[0][3], help.clock[1][3]) < BLOCKS, help.goes_ms()                       # (asked before the dense part's end, not waited for)
    finally:
        part.stop = True
        thread.join(5)


def waiting_round(path, dev):
    """A partner card's next round: a stream that stands until the first word of the file ``path`` is 1 -> what says whether it has come, and ``mark(stream, k)``: the card writes k into the file's second word when
    it is through with what the stream has been given. (Whoever reads the file sees how far the card is, whatever stands in the process.)"""
    import ctypes
    import mmap

    with open(path, "r+b") as f:
        mm = mmap.mmap(f.fileno(), 4096)
    if dev.type == "cpu":
        return types.SimpleNamespace(query=lambda: mm[0] == 1), lambda _stream, k: mm.__setitem__(slice(4, 8), int(k).to_bytes(4, "little"))
    word, at, cu, stream = ctypes.c_void_p(ctypes.addressof(ctypes.c_char.from_buffer(mm))), ctypes.c_uint64(), ctypes.CDLL("libcuda.so.1"), torch.cuda.Stream(dev)
    for call, *a in (("cuMemHostRegister_v2", word, ctypes.c_size_t(4096), ctypes.c_uint(3)), ("cuMemHostGetDevicePointer_v2", ctypes.byref(at), word, ctypes.c_uint(0)),             # (3: portable, mapped)
                     ("cuStreamWaitValue32_v2", ctypes.c_void_p(stream.cuda_stream), at, ctypes.c_uint32(1), ctypes.c_uint(0))):                                                      # (0: >=)
        rc = getattr(cu, call)(*a)
        if rc:
            raise RuntimeError(f"{call} returned {rc}")
    return stream.record_event(), lambda s, k: cu.cuStreamWriteValue32_v2(ctypes.c_void_p(s.cuda_stream), ctypes.c_uint64(at.value + 4), ctypes.c_uint32(k), ctypes.c_uint(0))


def partner(said, path, how, card, n=8192, held=32):
    """The process of a partner card, from its boot to a part in a wide piece, with its next round on the card (:func:`waiting_round`): taken off it in front of the piece as the host's word has it done
    (``how`` = "off"), or not ("beside"; "unrehearsed": and without the boot's rehearsal). It is another process because the first launches of a process matter; what it says goes through the pipe ``said`` at once,
    for it may stand with Python's lock in hand. ``card`` None = the CPU, where test_formhp_pd_here_1228 runs it with a kernel of its own."""
    import threading

    from test_formhp_exl3_together_card_1228 import block

    from flliper.srt import formhp_pd_help as PH
    from flliper.srt import formhp_pd_here as HR
    from flliper.srt.expfmt import entry
    from flliper.srt.expfmt.kernel_impl import exl3_cuda as G
    from flliper.srt.expfmt.registry import ExpertKind
    from flliper.srt.layers.moe import formhp_lent_stage as LS

    lock = threading.Lock()

    def say(*what):
        with lock:
            said.send(what)

    class Named:
        """The module's launches, numbered: each says when it is called and when it is back, and has the card say when it is through."""

        def __init__(self, ext, mark):
            self._ext, self._n, self._mark = ext, 0, mark

        def __getattr__(self, name):
            f = getattr(self._ext, name)

            def fn(*a):
                self._n += 1
                n = self._n
                say("calls", n, name)
                got = f(*a)
                self._mark(part.stream, n)
                say("back", n, name)
                return got

            return fn if callable(f) else f

    try:
        kind, dev = ExpertKind(clamp=10.0), torch.device("cpu") if card is None else torch.device("cuda", card)
        entry.current_kind = lambda: kind
        if card is not None:
            torch.cuda.set_device(dev)
        own, runs = block(dev, kind), [torch.empty(m, dtype=torch.uint8, device=dev) for m in (2 * n * HID + PH.routing_bytes(n, TOP), 138 << 20) * 2]
        stage = types.SimpleNamespace(areas=[LS.Area(l, held, 37, *runs[2 * l: 2 * l + 2], {}) for l in range(2)], data=types.SimpleNamespace(arenas=types.SimpleNamespace(blocks={0: own, 1: own})),
                                      take=lambda s=None: "", give=lambda s=None: None)
        LS.HERE["stage"] = stage
        HR.wanted(dev)
        if how != "unrehearsed":
            assert HR.rehearse() == "", HR._HERE["why"]
        g, dims = torch.Generator().manual_seed(7), (1, 1, EXPERTS, n, TOP)
        x, ids, w = torch.randn((n, HID), generator=g).half(), torch.rand((n, EXPERTS), generator=g).topk(TOP).indices, (torch.rand((n, TOP), generator=g) + 0.05).half()
        shared, mine = PH.Shared(torch.zeros(PH.Shared.nbytes(*dims), dtype=torch.uint8, pin_memory=card is not None), dims), ids < held
        shared.slots[:] = -1
        shared.slots[0, 0, :held], shared.count[:], shared.head[PH.NEED] = range(held), torch.bincount(ids.reshape(-1), minlength=EXPERTS).numpy(), int(mine.any(1).sum())

        def free():
            while how == "off" and not come.query():
                time.sleep(1e-4)

        part = HR._part(stage, stage.data.arenas.blocks, shared, 0, HID, free)
        part.x.copy_(x)
        for at, t in zip(shared.routed(0, n, TOP), (ids.to(torch.int16), w)):
            part.routing[at].copy_(t.contiguous().view(-1).view(torch.uint8))
        if card is not None:
            torch.cuda.synchronize()
        come, mark = waiting_round(path, dev)
        part.kernel.ext = Named(part.kernel.ext, mark)
        say("stands", str(dev) if card is None else torch.cuda.get_device_name(dev), come.query())
        PH.start(part)
        took = []
        for seq, k in enumerate((PH.BEGIN, PH.COMPUTE, PH.END), 1):
            t0 = time.perf_counter()
            shared.head[PH.KIND], shared.head[PH.ROWS], shared.head[PH.ROUTES] = k, n, TOP
            shared.head[PH.SEQ] = seq
            while int(shared.words[0][PH.DONE]) != seq:
                time.sleep(5e-5)
            took.append(1e3 * (time.perf_counter() - t0))
            assert int(shared.words[0][PH.STATE]) == 1, shared.said(0)
        part.stop = True
        say("computed", took, come.query())
        while not come.query():
            time.sleep(1e-3)
        got = part.sums[: int(mine.any(1).sum())].float().cpu()
        want = torch.cat([G.masked_moe(x[a: a + 4096].to(dev), own, torch.where(mine, ids, -1)[a: a + 4096].to(dev), w[a: a + 4096].to(dev), out_fp32=True).cpu() for a in range(0, n, 4096)])[mine.any(1)]
        say("off by", float(((got - want).norm(dim=1) / want.norm(dim=1)).quantile(0.99)))
    except BaseException:  # noqa: BLE001
        say("failed", traceback.format_exc())


@pytest.mark.parametrize("how", ["off", "beside", "unrehearsed"])
def test_a_part_and_the_round_that_waits_on_its_card(monkeypatch, how):
    """Starts 54 and 55, 28.12.: with their next round on them both 3080s did not come back from their first block, and here neither card does (it stood in a launch, silu_mul's, of kernels that had been loaded).
    So the round leaves the card in front of a piece, and then the part computes. Beside it nothing is asked of the card: what it does is printed."""
    monkeypatch.setenv("CUDA_DEVICE_MAX_CONNECTIONS", "32")                                      # (as the ranks have it: a waiting stream keeps a hardware queue)
    fd, path = tempfile.mkstemp(dir="/dev/shm")
    os.truncate(fd, 4096)
    word, ctx = np.memmap(path, dtype=np.uint32, mode="r+"), multiprocessing.get_context("spawn")
    here, there = ctx.Pipe(duplex=False)
    p = ctx.Process(target=partner, args=(there, path, how, torch.cuda.device_count() - 1), daemon=True)
    p.start(), there.close()                                                                    # (a process that is gone is heard as the end of its pipe)
    said = []

    def hears(seconds, until):
        t0 = time.monotonic()
        while not said or said[-1][0] not in (until, "failed"):
            if not here.poll(max(0.0, seconds - (time.monotonic() - t0))):
                return False
            said.append(here.recv())
        assert said[-1][0] != "failed", said[-1][1]
        return True

    try:
        assert hears(45, "stands") and said[-1][2] is False, said
        name = said[-1][1]
        if how == "off":
            time.sleep(0.05)
            word[0] = 1
        alone, stood = hears(3, "computed"), ""
        if not alone:
            called, back = ([w[1:] for w in said if w[0] == what] for what in ("calls", "back"))
            stood = f"stand 3 s, gerufen bis {called[-1:]}, zurueck bis {back[-1:]}, auf der Karte fertig bis Nr. {int(word[1])}, kam erst mit der Runde zurueck: "
        word[0] = 1
        assert alone or hears(20, "computed")
        took = said[-1][1]
        what = {"off": "Runde vorher von der Karte genommen", "beside": "neben der Runde", "unrehearsed": "neben der Runde, ohne Probe beim Start"}[how]
        print(f"\nPARTNERKARTE {name[-8:]}, {what}: {stood}Beginn {took[0]:.1f} ms, Block {took[1]:.1f} ms, Ende {took[2]:.1f} ms")
        assert hears(20, "off by") and said[-1][1] < 1e-2, said[-1]
        assert how != "off" or alone and took[1] < 1000, (took, said)
    finally:
        word[0] = 1
        p.join(10)
        if p.is_alive():
            p.kill()
        os.close(fd), os.unlink(path)


def test_a_piece_that_fails_leaves_the_card_as_it_was(world, monkeypatch):
    m, _text, st, store = middle(world, monkeypatch)
    m._open(), torch.cuda.empty_cache()
    free, real, n = torch.cuda.mem_get_info(0)[0], m.kernel.__class__.__call__, [0]

    def fails(self, *a):
        n[0] += 1
        if n[0] == 4:
            raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 320.00 MiB")
        return real(self, *a)

    monkeypatch.setattr(m.kernel.__class__, "__call__", fails)
    x = torch.randn((8192, HID)).to(torch.bfloat16)
    assert not m.run(torch.arange(8192), st, lambda: x.to(world.dev)) and st.pos == 0 and not m.off
    assert m.pool is None and free - torch.cuda.mem_get_info(0)[0] < 64 << 20
    assert m.run(torch.arange(8192), st, lambda: x.to(world.dev)) and st.pos == 8192
    m.give_back()


def test_how_wide_by_the_free_memory(world, monkeypatch):
    from flliper.srt import formhp_chunk_fit as cf

    m, _text, _st, _store = middle(world, monkeypatch, 24576)
    monkeypatch.setitem(cf._USER_RESERVE, "bytes", 0)
    m._open()
    wide = m.widest()
    block = torch.empty(max(1, torch.cuda.mem_get_info(0)[0] - (4 << 30)), dtype=torch.uint8, device=world.dev)
    narrow = m.widest()
    monkeypatch.setitem(cf._USER_RESERVE, "bytes", 512 << 20)
    less = m.widest()
    print("BREITE", wide, narrow, less)
    assert wide == 24576 and 4096 <= narrow < 20480 and narrow % 512 == 0, (wide, narrow)
    assert abs((narrow - less) * m.token_bytes - (512 << 20)) <= 512 * m.token_bytes, (narrow, less)       # what the user keeps free stays free
    del block
    torch.cuda.empty_cache()


def test_two_pieces_as_wide_as_the_card_allows_with_its_books_open(world, monkeypatch, tmp_path):
    """As in the server: the second piece stands in memory the first one has taken, the card is never booked over its total, and all of it goes back, out of the books as well. (That a booking which asks the card
    once more is refused there is shown with set figures: test_deepseek_v41_pd_1228.test_the_cards_books.)"""
    from flliper.srt import formhp_chunk_fit as cf
    from flliper.srt import formhp_vram_ledger as L

    led = books(L, tmp_path / "books.json", torch.cuda.mem_get_info(0)[1] >> 20, 640)
    monkeypatch.setitem(L._CARD, "ledger", led), monkeypatch.setitem(cf._USER_RESERVE, "bytes", 640 << 20)
    m, _text, st, _store = middle(world, monkeypatch, 24576)
    m._open(), torch.cuda.empty_cache()
    block = torch.empty(max(1, torch.cuda.mem_get_info(0)[0] - (4 << 30)), dtype=torch.uint8, device=world.dev)
    free, n = torch.cuda.mem_get_info(0)[0], 0
    for k in range(2):
        rows = m.widest()
        assert 4096 <= rows
        x = torch.randn((rows, HID)).to(torch.bfloat16)
        assert m.run(torch.arange(rows), st, lambda: x.to(world.dev)), m.off
        n += rows
        (_name, mib), = led.scopes.items()
        print("BUCH", rows, "Token,", m.slots, "Plätze, gebucht", round(mib), "MiB, frei", torch.cuda.mem_get_info(0)[0] >> 20)
        assert led.booked_mib("serve") <= led.nvml_total_mib and torch.cuda.mem_get_info(0)[0] >= m._stays_free()
    m.give_back()
    assert st.pos == n and not led.scopes and free - torch.cuda.mem_get_info(0)[0] < 64 << 20
    del block
    torch.cuda.empty_cache()
