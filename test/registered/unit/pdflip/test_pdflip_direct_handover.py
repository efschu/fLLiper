"""From card to card (pdflip/direct_handover.py): whole changes from prefill to decode on host memory. Three stages with their own rows, three ranks with
their own share of every token, the lanes' own code, a memory saver whose unmapped pages must not be touched, and the allocators of the server."""
from __future__ import annotations

import ctypes
import json
import math
import os
import random
import re
import struct
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace as NS

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest
import torch

from flliper.srt.mem_cache.allocator.mamba import MambaSlotAllocator
from flliper.srt.mem_cache.allocator.paged import PagedTokenToKVPoolAllocator
from flliper.srt.mem_cache.allocator.token import TokenToKVPoolAllocator
from flliper.srt.mem_cache.hicache_migrate import MambaBlobSpec, conv_extents, temporal_extents
from flliper.srt.mem_cache.unified_cache_components.tree_component import ComponentType
from flliper.srt.pdflip import bar1_lanes as b1
from flliper.srt.pdflip import d_token_placement as TPL
from flliper.srt.pdflip import direct_handover as DH
from flliper.srt.pdflip import direct_legs as DL
from flliper.srt.pdflip import direct_sheet as S
from flliper.srt.pdflip.direct_sheet import sheet_of
from flliper.srt.pdflip.weight_exchange_region import CROSS_PAIRS

TOKEN_RATIOS, PREFIX = (6, 5, 5), (0, 6, 11, 16)
PLACEMENT = '{"fill_switch": 0.85, "lookahead": 0.02, "policy": "bandwidth", "reapply_every": 32, "shares": [937.0, 604.0, 604.0]}'
CELL = 32
ATTN = ((0, 4, 8), (12,), (16, 20))                                    # the attention layers of each stage
GDN = ((0, 9), (9, 12), (12, 18))                                      # its layers of the whole state
STATE_RATIOS = (2, 1, 1)
BLOB = MambaBlobSpec(num_layers=18, num_heads=16, head_dim=2, state_size=2, conv_dim=48, conv_width=2, key_dim=16, value_dim=16, units=4,
                     temporal_itemsize=4, conv_itemsize=2)
P_ROWS, D_ROWS, SLOTS = 900, 1600, 12
PAGE = 512


def _up(n: int) -> int:
    return -(-n // PAGE) * PAGE


class Memory:
    """One card's pages as a process sees them: tables of a tag that can be unmapped, planned and mapped, and raw allocations."""

    def __init__(self):
        self.alloc, self.raw, self.opened = {}, {}, 0

    def table(self, nbytes: int) -> torch.Tensor:
        t = torch.randint(0, 255, (_up(nbytes),), dtype=torch.uint8)
        self.alloc[t.data_ptr()] = NS(t=t, size=t.numel(), mapped=[(0, t.numel())], plan=[], active=True, pieces=1)
        return t[:nbytes]

    # -- TmsSpans
    def info(self, ptr):
        a = self.alloc.get(ptr)
        if a is None:
            return None
        return NS(size=a.size, mapped=sum(e - b for b, e in a.mapped), planned=sum(e - b for b, e in a.plan or [(0, a.size)]), active=a.active)

    def set_spans(self, ptr, spans, now):
        a = self.alloc[ptr]
        for b, e in spans:
            assert b % PAGE == 0 and e % PAGE == 0 and 0 <= b < e <= a.size
        a.plan = list(spans)
        if now and a.active:
            self._map(a, a.plan or [(0, a.size)])
        return 0

    def _map(self, a, want):
        had, now = _pages(a.mapped), _pages(want)
        for p in range(0, a.size, PAGE):
            if (p in now) != (p in had):                               # a page that goes is lost, a fresh one holds somebody else's bytes
                a.t[p: p + PAGE] = torch.randint(0, 255, (PAGE,), dtype=torch.uint8)
        fresh = now - had
        a.mapped, a.pieces = list(want), (a.pieces if now else 0) + sum(p - PAGE not in fresh for p in fresh)       # one handle a range, as the saver maps it

    def pause(self):
        for a in self.alloc.values():
            if a.active:
                self._map(a, [])
                a.active = False

    def resume(self):
        for a in self.alloc.values():
            if not a.active:
                a.active = True
                self._map(a, a.plan or [(0, a.size)])

    def check(self, ptr, n):
        for base, a in self.alloc.items():
            if base <= ptr < base + a.size:
                pages = _pages(a.mapped)
                assert all(p in pages for p in range((ptr - base) // PAGE * PAGE, ptr - base + n, PAGE)), "an unmapped page is touched"


def _pages(ranges):
    return {p for b, e in ranges for p in range(b, e, PAGE)}


def beside(mem, room, more=lambda: 0):
    """-> what is left of ``room`` bytes beside the pool: pages of the pool that go are more of it, a parcel takes whole ones. The parcels of other cards are there
    before it is asked for the first time."""
    first, held = [], lambda: sum(mem.info(p).mapped for p in mem.alloc)

    def left():
        if not first:
            first.extend([held(), set(Ops.raw)])
        return room + more() + first[0] - held() - sum(_up(t.numel()) for p, t in list(Ops.raw.items()) if p not in first[1])
    return left


class Ops:
    """The device calls of the lanes on host memory; ``cards`` = every process' memory, each access is checked against its pages."""

    name = "host"
    raw = {}                        # of the process, not of one change: the lanes keep a little scratch memory for good

    def __init__(self, cards):
        self.cards = cards

    def raw_malloc(self, _device, n):
        t = torch.randint(0, 255, (int(n),), dtype=torch.uint8)
        self.raw[t.data_ptr()] = t
        return t.data_ptr()

    def raw_free(self, ptr):
        self.raw.pop(ptr).fill_(0xEE)

    def ipc_get_handle(self, ptr):
        return struct.pack("<Q", ptr).ljust(64, b"\0")

    def ipc_open_handle(self, handle):
        assert len(handle) == 64
        return struct.unpack("<Q", handle[:8])[0]

    def ipc_close_handle(self, _ptr):
        pass

    def ptr_attrs(self, ptr):
        """What the driver says of an address: 2 = memory of the card, with a page behind it."""
        for card in self.cards:
            for base, a in card.alloc.items():
                if base <= ptr < base + a.size:
                    return 0, 2 if (ptr - base) // PAGE * PAGE in _pages(a.mapped) else 0, 0
        return 0, 2, 0

    def set_device(self, _device):
        pass

    def create_stream(self, _device):
        return 0

    def destroy_stream(self, _stream):
        pass

    def synchronize(self, _stream):
        pass

    def memcpy_async(self, dst, src, n, _stream):
        for card in self.cards:
            card.check(dst, n)
            card.check(src, n)
        ctypes.memmove(dst, src, n)

    def memcpy2d_async(self, dst, dpitch, src, spitch, width, height, _stream):
        for r in range(height):
            self.memcpy_async(dst + r * dpitch, src + r * spitch, width, _stream)


def _layout(ratios, rank, lo, hi):
    t, c = temporal_extents(BLOB, list(ratios), rank)[lo:hi], conv_extents(BLOB, list(ratios), rank)[3 * lo: 3 * hi]
    return {"L": hi - lo, "t_ext": t, "c_ext": [c[3 * i: 3 * i + 3] for i in range(hi - lo)]}


def _states(mem, layout, slots):
    t = layout["t_ext"][0][1]
    c = sum(n for _o, n in layout["c_ext"][0])
    shape = (layout["L"], slots + 1)
    temporal = mem.table(shape[0] * shape[1] * t).view(torch.float32).view(*shape, -1, 2, 2)
    conv = mem.table(shape[0] * shape[1] * c).view(torch.float16).view(*shape, -1, 2)
    return NS(temporal=temporal, conv=[conv])


def server_states(mem, layout, slots):
    """The pool of states as the server builds it for the 27B's group D, small: its own class, with the windows and the ring of a verify round (dflash, --enable-linear-replayssm-spec), in this card's memory."""
    from flliper.srt.configs.mamba_utils import Mamba2CacheParams, Mamba2StateDType, Mamba2StateShape
    from flliper.srt.mem_cache.memory_pool import MambaPool

    heads, dim = layout["t_ext"][0][1] // 16, sum(n for _o, n in layout["c_ext"][0]) // 4
    params = Mamba2CacheParams(dtype=Mamba2StateDType(conv=torch.float16, temporal=torch.float32), layers=list(range(layout["L"])),
                               shape=Mamba2StateShape(conv=[(dim, 2)], temporal=(heads, 2, 2), intermediate_size=dim, conv_dim=dim, ssm_state_size=heads * 2, num_heads=heads, head_dim=2, state_size=2,
                                                      conv_kernel=3, num_k_heads_per_tp=heads))
    real, like = torch.zeros, torch.zeros_like

    def zeros(*shape, size=None, dtype=torch.float32, device=None):
        size = tuple(size if size is not None else shape[0] if isinstance(shape[0], (tuple, list, torch.Size)) else shape)
        t = mem.table(max(1, math.prod(size)) * real((), dtype=dtype).element_size())
        return t.zero_().view(dtype).view(size)
    try:
        torch.zeros, torch.zeros_like = zeros, lambda t: zeros(t.shape, dtype=t.dtype)
        return MambaPool(size=slots, spec_state_size=4, cache_params=params, mamba_layer_ids=list(range(layout["L"])), device="cpu", speculative_num_draft_tokens=8, linear_replayssm_cache_len=16,
                         enable_linear_replayssm_spec=True)
    finally:
        torch.zeros, torch.zeros_like = real, like


def _store(mem, layers, rows, layout, slots, pool=None):
    k = [mem.table((rows + 1) * CELL).view(rows + 1, 2, CELL // 2) for _ in layers]
    v = [mem.table((rows + 1) * CELL).view(rows + 1, 2, CELL // 2) for _ in layers]
    return DH.Store(list(layers), k, v, _states(mem, layout, slots) if pool is None else pool.mamba_cache, layout)


def requests(d):
    """The pool of requests of a model with recurrent states, as the server has it: its own clear over the slots of ``d``, whose tables are ``d``'s."""
    from flliper.srt.mem_cache.memory_pool import HybridReqToTokenPool, ReqToTokenPool

    pool = HybridReqToTokenPool.__new__(HybridReqToTokenPool)
    ReqToTokenPool.__init__(pool, size=4, max_context_len=16, device="cpu", enable_memory_saver=False)
    states = d.pool
    nothing = NS(clear=lambda: None)
    vars(pool).update(mamba_allocator=d.states_of, mamba_pool=states, short_conv_pool=nothing, ngram_pool=nothing, mamba_ckpt_pool=None,
                      req_index_to_mamba_index_mapping=torch.zeros(5, dtype=torch.int32), enable_mamba_extra_buffer=False)
    return pool


def drafting(d):
    """The drafting worker as a scheduler has it (speculative/dflash_worker_v2.py): ``model_runner`` is the target's, its own is ``draft_model_runner``."""
    return NS(model_runner=NS(token_to_kv_pool=NS(full_kv_pool=NS(k_buffer=d.store.k, v_buffer=d.store.v))), draft_model_runner=NS(token_to_kv_pool=NS(k_buffer=[], v_buffer=[])),
              clear_cache_pool=lambda: None)


def updater(**methods):
    """An updater of the real class: what it has no field for cannot be set on it, and what the steps ask of it has to be there."""
    from flliper.srt.managers.scheduler_components.weight_updater import SchedulerWeightUpdaterManager as Real

    return has(object.__new__(type("Updater", (Real,), {"__slots__": ()})), **methods)


def has(wu, **methods):
    for name, fn in methods.items():
        assert callable(getattr(wu, name)), name
        setattr(type(wu), name, staticmethod(fn))
    return wu


class Rig:
    """Three cards. On each a stage of group P with what it has read, and an empty rank of group D asleep."""

    def __init__(self, tmp_path, monkeypatch, conversations, seed=0):
        """``conversations``: {rid: [(node, tokens), ...]}, the nodes of its path from the root."""
        monkeypatch.setattr("flliper.srt.distributed.utils.get_cp_token_ratios", lambda: list(TOKEN_RATIOS))
        monkeypatch.setattr(b1, "_RB_SCRATCH", {})                      # the address another file's device calls have left there is somebody else's memory by now
        monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
        monkeypatch.setattr(torch.cuda, "set_device", lambda _d: None)
        torch.manual_seed(seed)
        self.dir, self.conv, self.heavy = str(tmp_path), conversations, 1                            # heavy: how much a piece of the weights weighs
        self.p_mem, self.d_mem = [Memory() for _ in range(3)], [Memory() for _ in range(3)]
        self.ops = Ops(self.p_mem + self.d_mem)
        self.givers, self.truth = [], {}
        rids = list(conversations)
        for s in range(3):
            store = _store(self.p_mem[s], ATTN[s], P_ROWS, _layout([1], 0, *GDN[s]), SLOTS)
            tree = NS(root_node=NS(parent=None))
            free, nodes, slot = torch.randperm(P_ROWS) + 1, {}, 1
            for rid, path in conversations.items():
                parent, key = tree.root_node, ""
                for name, n in path:
                    key += f"/{name}"
                    if key not in nodes:
                        rows, free = free[:n], free[n:]
                        nodes[key] = NS(parent=parent, key=range(n), get_last_hash_value=lambda key=key: key,
                                        component_data=[NS(value=rows), NS(value=None), NS(value=None)])
                    parent = nodes[key]
                if parent.component_data[ComponentType.MAMBA].value is None:
                    parent.component_data[ComponentType.MAMBA].value = torch.tensor([slot])
                    slot += 1
                DH.note(tree, rid, parent, sum(n for _x, n in path))
                rows = torch.cat([nodes["/" + "/".join(x for x, _n in path[: i + 1])].component_data[0].value for i in range(len(path))])
                for i, layer in enumerate(store.layers):
                    for x, tab in (("k", store.k), ("v", store.v)):
                        self.truth[rid, layer, x] = tab[i][rows].reshape(len(rows), CELL).clone()
                at = int(parent.component_data[ComponentType.MAMBA].value)
                for i, layer in enumerate(range(*GDN[s])):
                    self.truth[rid, layer, "t"], self.truth[rid, layer, "c"] = store.states.temporal[i, at].clone(), store.states.conv[0][i, at].clone()
            items, rows, slots, left = DH.collect(tree, rids)
            self.givers.append(DH.Giver(s, items, rows, slots, left, store, self.ops))
            for at in set(range(SLOTS + 1)) - set(slots):              # the flush leaves the rows and spares these slots
                store.states.temporal[:, at].zero_()
                store.states.conv[0][:, at].zero_()
        self.d = []
        for r in range(3):
            layers, lo, hi = [x for a in ATTN for x in a], PREFIX[r], PREFIX[r + 1]
            layout = _layout(STATE_RATIOS, r, 0, 18)
            pool = server_states(self.d_mem[r], layout, SLOTS)
            store = _store(self.d_mem[r], layers, (D_ROWS // 16 + 1) * (hi - lo), layout, SLOTS, pool)
            rows_of = PagedTokenToKVPoolAllocator(D_ROWS, 1, torch.float16, "cpu", None, False)      # what the 27B's group D has (model_runner_kv_cache_mixin)
            TPL.arm_on_allocator(rows_of, TPL.PlacementSpec.from_json(PLACEMENT))
            ring = self.d_mem[r].table(6 * PAGE)
            more = [t for field, v in vars(pool.mamba_cache).items() if field not in ("temporal", "conv") for t in (v if isinstance(v, list) else [v]) if t is not None]
            pages = DH.Pages(self.d_mem[r], [*store.k, *store.v], [store.state_table("t"), store.state_table("c")],
                             {"the ring": [ring], "the states' other tables": more, "the convolution's windows": pool._intermediate_conv_window_phys}, PAGE)
            assert len(pages.others) == 1 + len(more) == 7                 # the ring, five tables of a verify round and the windows, which two of them name
            self.d.append(NS(store=store, rows_of=rows_of, states_of=MambaSlotAllocator(SLOTS, "cpu"), pages=pages, r=r, pool=pool))
            self.d_mem[r].pause()
        self.lanes = self._lanes()

    def _lanes(self):
        slot, ring, out = 1024, 4, {}
        for g in "PD":
            for r in range(3):
                out[g, r] = b1.Bar1Lanes("n", g, r, 0, CROSS_PAIRS, log=lambda *_a: None, root=self.dir)
        for i, (s, r) in enumerate(CROSS_PAIRS):
            w = torch.zeros(slot * ring, dtype=torch.uint8)
            out["P", s].peers[f"p{i}"] = NS(dev_ptr=w.data_ptr(), slot_bytes=slot, ring=ring, keep=w)
            out["D", r].recv[f"p{i}"] = NS(dptr=w.data_ptr(), slot_bytes=slot, ring=ring)
        return out

    def owned(self, r):
        lo, hi = PREFIX[r], PREFIX[r + 1]

        def rows(slots):
            off = slots % 16
            mask = (off >= lo) & (off < hi)
            return mask, ((slots // 16) * (hi - lo) + off - lo)[mask]
        return rows

    def wu(self, group, r):
        wu = updater(_pdflip_rank=lambda: r, _pdflip_xchg_device_ops=lambda: self.ops, _pdflip_cocard_peer_alive=lambda: True)
        wu._pdflip_bar1 = self.lanes[group, r]
        return wu

    # -- the steps -------------------------------------------------------------------------------------------------------------------------------
    def say(self, r):
        d = self.d[r]
        return DH.say(r, d.store, d.rows_of, d.pages, sum(a.size for a in self.d_mem[r].alloc.values()), SLOTS, {"w0": 700 * self.heavy, "w1": 900 * self.heavy})

    def agree(self, room=1 << 30, free=1 << 30, line=0):
        """D's words, the parcels, the pool gone, the answers; -> (sheet as it goes over the wire, why not). ``free``: of the first card, the others have
        plenty."""
        self.takers = [self.say(r) for r in range(3)]
        for g, mem in zip(self.givers, self.p_mem):
            g.pack(self.takers, lambda _need, left=beside(mem, room): left(), lambda tables, mem=mem: [mem.set_spans(t.data_ptr(), [(0, PAGE)], now=True) for t in tables])
            mem.pause()
            for t in g.cut:
                mem.set_spans(t.data_ptr(), [], now=False)
        answers = [g.answer(free if g.stage == 0 else 1 << 30, line, {"w0": 800 * self.heavy, "w1": 300 * self.heavy}) for g in self.givers]
        wire, why = sheet_of(answers, self.takers, ["w0", "w1"])
        return (None if wire is None else json.loads(json.dumps(wire))), why

    def carry(self, wire, refuse=()):
        """The legs' part: every parcel over, the pool whole again and cleared around what came."""
        sheet, self.bad = DH.sheet_from(wire), []
        parcels = {p["ptr"] for g in self.givers for ps in g.parcels.values() for p in ps}
        folder = lambda r: os.path.join(self.dir, f"own{r}")  # noqa: E731
        for d in self.d:
            t = d.taker = DH.Taker(d.r, sheet, d.store, self.ops, log=lambda *_a: None)
            try:
                if d.r in refuse:
                    raise DH.Refused("no room")
                t.find(d.rows_of, d.states_of, self.owned(d.r))
                d.pages.plan(t.first + int(t.owned.numel()), sheet.n)
                self.d_mem[d.r].resume()
                t.pages = d.pages
                assert t.places(self.ops.ptr_attrs) > 0
            except DH.Refused as exc:
                t.refuse(str(exc))
                d.pages.whole()
            self.lanes["D", d.r].register_turns((7, DH.TURN))
            t.start(DL._carry(self.wu("D", d.r), 7, "dst", no_write=lambda t=t: t.names() if t.why else None), lambda r=d.r: b1.post_flag(folder(r), "copied", 7, 0))

        def give(g):
            try:
                self.bad += g.send(sheet, DL._carry(self.wu("P", g.stage), 7, "src"), lambda: b1.take_flag(folder(g.stage), "copied", 7, 0, 20.0) is not None)["why"]
            except BaseException as exc:  # noqa: BLE001
                self.bad.append(exc)
        threads = [threading.Thread(target=give, args=(g,)) for g in self.givers]
        for t in threads:
            t.start()
        for d in self.d:
            d.taker.join()
        for t in threads:
            t.join(30)
        assert not self.bad, self.bad
        assert parcels and not parcels & set(self.ops.raw), "a parcel stays"
        ok = not any(d.taker.why for d in self.d)
        for d in self.d:
            if not ok:
                d.taker.refuse("another rank has refused")
            self.d_mem[d.r].resume()
            assert d.pages.rest() == "" and d.pages.missing() == 0
            assert all(a.mapped == [(0, a.size)] or _pages(a.mapped) == _pages([(0, a.size)]) for a in self.d_mem[d.r].alloc.values())
            for at in set(range(SLOTS + 1)) - set(d.taker.state_slots):
                d.store.states.temporal[:, at].zero_()
                d.store.states.conv[0][:, at].zero_()
            d.states_of.clear()
            d.rows_of.clear()
            keep = d.taker.settle(d.rows_of, d.states_of)
            for t in (*d.store.k, *d.store.v):
                t[keep:].zero_()
        return sheet

    def ask(self, rid, tokens=None):
        n = sum(x for _n, x in self.conv[rid])
        key = "/" + "/".join(x for x, _n in self.conv[rid])
        return [d.taker.offer(rid, n, n if tokens is None else tokens, key) for d in self.d]

    def check(self, rid, offers, tokens=None):
        """What the ranks take is the conversation, byte for byte: every token's rows on its owner, every rank its part of the state."""
        n = sum(x for _n, x in self.conv[rid])
        first = n - (n if tokens is None else tokens)
        got = [o.claim() for o in offers]
        assert all(torch.equal(rows, got[0][0]) and torch.equal(slot, got[0][1]) for rows, slot in got), "the ranks differ"
        assert len(set(got[0][0].tolist())) == n - first
        for d, (rows, slot) in zip(self.d, got):
            mask, mine = self.owned(d.r)(rows)
            at = mask.nonzero(as_tuple=True)[0] + first
            for i, layer in enumerate(d.store.layers):
                for x, tab in (("k", d.store.k), ("v", d.store.v)):
                    assert torch.equal(tab[i][mine].reshape(len(mine), CELL), self.truth[rid, layer, x][at]), (d.r, layer, x)
            heads = torch.arange(16).split([8, 4, 4])[d.r]
            for layer in range(18):
                part = torch.cat([heads + 16 * j for j in range(3)])
                for t, x, its in ((d.store.states.temporal, "t", heads), (d.store.states.conv[0], "c", part)):
                    assert torch.equal(t[layer, int(slot)].contiguous().view(torch.uint8), self.truth[rid, layer, x][its].view(torch.uint8)), (d.r, layer, x)
            assert not bool(torch.isin(d.rows_of.free_pages, rows).any()) and int(slot) not in d.states_of.free_slots.tolist()
            assert bool(d.states_of.slot_used[int(slot)])


ONE = {"a": [("x", 211)]}
THREE = {"a": [("x", 211)], "b": [("s", 64), ("y", 130)], "c": [("s", 64), ("z", 97)]}


@pytest.mark.parametrize("conv", [ONE, THREE], ids=["one", "three, two with a common beginning"])
@pytest.mark.parametrize("room", [1 << 30, 0, 700], ids=["beside the pool", "table by table", "and the states by themselves"])
def test_every_row_and_state_comes_over_byte_for_byte(tmp_path, monkeypatch, conv, room):
    rig = Rig(tmp_path, monkeypatch, conv)
    table = CELL * int(rig.givers[0].rows.numel())
    wire, why = rig.agree(room=room if room == 1 << 30 else 3 * PAGE + room + table * (1 if room == 0 else 2 * len(ATTN[1])))
    assert why == "" and wire["n"] == len(conv)
    rounds = [g.rounds for g in rig.givers]
    assert rounds == [1, 1, 1] if room == 1 << 30 else min(rounds) >= 2
    if room == 700:                                                     # the second stage's tables fit all at once, its states do not beside them
        assert rounds[1] == 2 and all([p["tables"] for p in ps] == [[f"{l}.{x}" for l in ATTN[1] for x in "kv"], []] for ps in rig.givers[1].parcels.values())
    rig.carry(wire)
    for rid in conv:                                                    # "c" shares its beginning with "b": by then only its own tokens are missing
        tail = 97 if rid == "c" else None
        rig.check(rid, rig.ask(rid, tail), tail)
    n = 211 + (64 + 130 + 97 if conv is THREE else 0)
    assert all(d.taker.count == {"direct": n, "arena": 0} and d.rows_of.drawn is None and d.states_of.drawn is None for d in rig.d)
    assert all(int(d.rows_of.free_pages.numel()) == D_ROWS - n for d in rig.d)


def test_every_way_is_said_with_its_speed(tmp_path, monkeypatch, caplog):
    rig = Rig(tmp_path, monkeypatch, THREE)
    wire, _ = rig.agree()
    with caplog.at_level("INFO"):
        rig.carry(wire)
    said = [r.getMessage() for r in caplog.records if " way card " in r.getMessage()]
    ways = {tuple(int(x) for x in re.findall(r"card (\d)", m)): m for m in said}
    assert len(said) == 9 and sorted(ways) == [(s, r) for s in range(3) for r in range(3)]
    for (s, r), m in ways.items():
        n = sum(size for _name, size in DH.sheet_from(wire).pieces(wire["givers"][s], r, int(rig.d[r].taker.owned.numel())))
        assert f": {n / 1e6:.1f} MB in " in m and re.search(r"[\d.]+ GB/s", m)
        assert ("CUDA IPC" in m) if s == r else (f"lane {DL.lanes_of(s, 'src')[r]}" in m)


def test_what_comes_out_of_ram_is_an_error_line(tmp_path, monkeypatch, caplog):
    rig = Rig(tmp_path, monkeypatch, ONE)
    wire, _ = rig.agree()
    rig.carry(wire)
    assert not [r for r in caplog.records if r.levelname == "ERROR"]
    assert rig.d[0].taker.offer("a", 211, 211, "/y") is None
    said = [r.getMessage() for r in caplog.records if r.levelname == "ERROR"]
    assert len(said) == 1 and said[0].startswith("PDFLIP-DIRECT ERROR rank 0: a: 211 tokens and a state come out of the host's RAM") and "key /y" in said[0]


class Checked:
    """A rank that holds every third token of a conversation of 240, two K/V layers and one state, and the RAM's pools with the whole of it; host row i is token i. Its numbers are those of a server: BF16,
    every token's row its own."""

    def __init__(self, tokens=240):
        g = torch.Generator().manual_seed(5)
        self.n, self.log = tokens, []
        self.ram = {x: [torch.randn(tokens, 4, 32, generator=g).to(torch.bfloat16) for _ in range(2)] for x in "KV"}
        self.mine = torch.arange(1, tokens, 3)
        self.at = torch.randperm(400, generator=g)[: int(self.mine.numel())]                                 # where they lie on the card
        self.card = {x: [torch.randn(400, 4, 32, generator=g).to(torch.bfloat16) for _ in range(2)] for x in "KV"}
        for x in "KV":
            for there, here in zip(self.ram[x], self.card[x]):
                here[self.at] = there[self.mine]
        states = NS(temporal=torch.randn(3, 5, 6, generator=g).to(torch.bfloat16), conv=[torch.randn(3, 5, 4, generator=g).to(torch.bfloat16)])
        store = DH.Store([3, 7], self.card["K"], self.card["V"], states, {})
        self.states = {part: store.state_of(part, 2).clone() for part in "tc"}
        self.taker = NS(store=store, rank=1, owned_rows=lambda rows: (torch.arange(int(rows.numel())) % 3 == 1, self.at))
        self.kv = NS(cells=lambda rows, layer, x: self.ram[x][layer][rows])

    def otherwise(self, tokens, how=lambda row: row * 1.01):
        """What the card has of these tokens was computed again: every table's numbers are a little off."""
        for i in tokens:
            if i % 3 == 1:
                at = int(self.at[i // 3])
                for here in (*self.card["K"], *self.card["V"]):
                    here[at] = how(here[at].float()).to(torch.bfloat16)

    def compare(self, caplog, twice=(), first=0):
        older = torch.zeros(self.n, dtype=torch.bool)
        for a, b in twice:
            older[a:b] = True
        o = DH.Offer(self.taker, "b", torch.arange(first, first + self.n), torch.tensor([2]), first + self.n, older)
        both = [x.clone() for x in (*self.card["K"], *self.card["V"], *self.ram["K"], *self.ram["V"], *self.states.values(), self.taker.store.states.temporal, self.taker.store.states.conv[0])]
        caplog.clear()
        with caplog.at_level("INFO"):
            ok = o.compare(self.mine, self.at, self.kv, NS(state_of=lambda part, row: self.states[part]), 77)
        now = (*self.card["K"], *self.card["V"], *self.ram["K"], *self.ram["V"], *self.states.values(), self.taker.store.states.temporal, self.taker.store.states.conv[0])
        assert all(torch.equal(_wide_bytes(x), _wide_bytes(y)) for x, y in zip(both, now)), "the check has written"
        (said,) = [x for x in caplog.records if "CHECK" in x.getMessage()]
        assert said.levelname == ("INFO" if ok else "ERROR") and ("ERROR" in said.getMessage()) is not ok
        return ok, said.getMessage()


def _wide_bytes(t):
    return t.contiguous().view(-1).view(torch.uint8)


def test_the_check_reads_both_and_writes_neither(caplog):
    assert Checked().compare(caplog) == (True, "PDFLIP-DIRECT CHECK rank 1: b: 240 tokens, all 10 tables and states are the RAM's")


@pytest.mark.parametrize("first", [0, 1000], ids=["from the start", "behind what lies there already"])
def test_a_row_that_was_computed_once_is_the_same_to_the_bit(caplog, first):
    c = Checked()
    c.card["V"][1][c.at[-1]].view(torch.int16)[1, 5] ^= 1
    c.taker.store.states.temporal.view(torch.int16)[1, 2, 3] ^= 1
    ok, said = c.compare(caplog, first=first, twice=[(0, 238)])                                               # token 238 is this rank's last
    assert not ok and f"of 10 tables and states 2 are not the RAM's: V7 tokens {first + 238} to {first + 238} (1 rows, 1 of them computed once; up to 0.0" in said and "; recurrent 1;" in said, said


def test_a_row_that_was_computed_twice_may_be_rounded_otherwise_and_no_more(caplog):
    c = Checked()
    c.otherwise(range(100, 140))
    ok, said = c.compare(caplog, twice=[(95, 145)])
    assert ok and said.startswith("PDFLIP-DIRECT CHECK rank 1: b: 240 tokens, all 10 tables and states are the RAM's; 16 of its rows, tokens 97 to 142, were computed twice: rounded otherwise in 4 of 4 tables, up to 14 rows of one, at most 1.")
    far = re.search(r"at most ([\d.]+)% off \(([KV][37]) token (\d+)\), where the next token's row is (\d+)% off$", said)
    assert far and 0.8 < float(far[1]) < 1.3 and 100 <= int(far[3]) < 140 and 110 < int(far[4]) < 170, said
    ok, said = c.compare(caplog, twice=[(95, 100), (103, 145)])                                               # token 100 was computed once: that one row makes it wrong
    assert not ok and "K3 tokens 100 to 100 (1 rows, 1 of them computed once" in said and "of 10 tables and states 4 are not" in said, said
    ok, said = c.compare(caplog)
    assert not ok and "K3 tokens 100 to 139 (14 rows, 14 of them computed once; up to 1." in said, said


@pytest.mark.parametrize("how", ["the next token's rows", "another row", "nothing", "no numbers"])
def test_a_row_in_a_wrong_place_is_no_rounding(caplog, how):
    c = Checked()
    for x in "KV":
        for there, here in zip(c.ram[x], c.card[x]):
            for i in range(100, 140):
                if i % 3 == 1:
                    here[c.at[i // 3]] = {"the next token's rows": there[i + 1], "another row": there[7], "nothing": torch.zeros_like(there[i]), "no numbers": torch.full_like(there[i], float("nan"))}[how]
    ok, said = c.compare(caplog, twice=[(100, 140)])
    assert not ok and "of 10 tables and states 4 are not the RAM's: K3 tokens 100 to 139 (14 rows, 0 of them computed once" in said and said.endswith("; 14 of its rows, tokens 100 to 139, were computed twice"), said


def test_one_row_in_a_wrong_place_among_the_ones_computed_twice(caplog):
    c = Checked()
    c.otherwise(range(100, 140))
    c.card["K"][1][c.at[40]] = c.ram["K"][1][122]                                                             # token 121 is this rank's 40th
    ok, said = c.compare(caplog, twice=[(100, 140)])
    assert not ok and "of 10 tables and states 1 are not the RAM's: K7 tokens 121 to 121 (1 rows, 0 of them computed once; up to 1" in said, said


def test_what_was_computed_twice_and_came_out_the_same(caplog):
    ok, said = Checked().compare(caplog, twice=[(100, 140)])
    assert ok and said.endswith("; 14 of its rows, tokens 100 to 139, were computed twice: all the same")


def test_which_tokens_the_ram_has_from_an_earlier_computation(tmp_path, monkeypatch):
    """Along the whole prefix, of this rank's tokens alone, and only when the check is on. A node that is not in the RAM says nothing."""
    marks = torch.zeros(100, dtype=torch.bool)
    marks[[12, 13, 14, 40, 41, 60]] = True
    pool = NS(older_than_mine=lambda rows: marks[rows])
    tree = NS(cache_controller=NS(mem_pool_host=NS(entry_map={"kv": NS(host_pool=pool)})))
    chain = [NS(key=range(n), component_data=[NS(value=torch.arange(a, a + n) + 500, host_value=host)]) for a, n, host in (
        (0, 20, torch.arange(20)), (20, 7, None), (27, 30, torch.arange(35, 65)))]
    monkeypatch.setenv("FLLIPER_PDFLIP_SWITCH_FILE", str(tmp_path / "s.json"))
    assert DH.older_in_ram(tree, chain) == []
    (tmp_path / "s.json").write_text('{"FLLIPER_PDFLIP_DIRECT_CHECK": "1"}')
    assert DH.older_in_ram(tree, chain) == [(12, 15), (32, 34), (52, 53)]
    assert DH.older_in_ram(tree, chain, lambda rows: rows % 2 == 0) == [(12, 13), (14, 15), (32, 33), (52, 53)]
    assert DH.older_in_ram(NS(cache_controller=None), chain) == [] == DH.older_in_ram(tree, [])
    item = DH.Item("a", 57, "/a", [(0, 57)], [(12, 15)])
    assert DH.older([item, DH.Item("b", 5, "/b", [(57, 62)])]) == {"a": [[12, 15]]}
    sheet = DH.Sheet([{"older": {"a": [[12, 15]]}}, {}, {"older": {"a": [[14, 20], [90, 95]], "b": [[1, 2]]}}], [], 1)
    assert sheet.older("a", 57).nonzero()[:, 0].tolist() == [*range(12, 20)] and not sheet.older("c", 57).any()


def test_the_parcels_hold_exactly_what_the_ranks_need(tmp_path, monkeypatch):
    rig = Rig(tmp_path, monkeypatch, THREE)
    wire, _ = rig.agree()
    tokens, states = 211 + 64 + 130 + 97, 3 * (BLOB.temporal_bytes + BLOB.conv_bytes)
    assert sum(g["bytes"] for g in wire["givers"]) == tokens * 2 * CELL * 6 + states


def test_the_weights_need_room_whatever_their_order():
    assert DH.walk({}, {}) == 0
    assert DH.walk({"a": 5, "b": 1}, {"a": 4, "b": 6}) == max(5 + 4, 0 + 6)          # b first and still held by nobody else: then a asks for its 4
    assert DH.walk({}, {"a": 4, "b": 6}) == 10
    for _ in range(200):
        tags = "abcde"
        mine, its = {t: random.randint(0, 9) for t in tags}, {t: random.randint(1, 9) for t in tags}
        worst = 0
        for _i in range(30):
            order, held = random.sample(tags, 5), 0
            for t in order:
                worst = max(worst, held + its[t])
                held += its[t] - mine[t]
        assert worst <= DH.walk(mine, its)


@pytest.mark.parametrize("rule", ["at once", "through the weights"])
def test_what_does_not_fit_stays_with_the_arena(tmp_path, monkeypatch, rule):
    rig = Rig(tmp_path, monkeypatch, THREE)
    d, say = rig.d[0], rig.say(0)
    # the first rank's card has room for the places of two conversations and not of three
    rows = [int((DH.RowOrder.of(d.rows_of).owners(torch.device("cpu"))[:n] == 0).sum()) for n in (405, 502)]
    need = [12 * ((x + 1) * CELL + PAGE) + say["small"] + say["states"][i] for x, i in zip(rows, (1, 2))]
    assert need[0] < need[1]
    parcels = 2 * CELL * 3 * 502 + 3 * 9 * (BLOB.temporal_layer_bytes + BLOB.conv_layer_bytes)
    rig.heavy = 1 if rule == "at once" else 1000
    # w0 goes through a staging of 700, whose room is kept to the end. It takes 700 of what P's w0 leaves, 800; then w1 needs 900 of the 100 that are over, of the 300 of P's w1 and of the card
    least = 1200 * rig.heavy
    assert (least > parcels) == (rule == "through the weights")
    wire, why = rig.agree(free=1000 + need[1] - 1 + max(0, least - parcels), line=1000)
    me, *others = wire["givers"]
    assert why == "" and wire["n"] == 2 and (me["stage"], me["bytes"], me["want"][1:]) == (0, parcels, need) and least <= me["walk"]
    assert sheet_of([dict(me, free=me["free"] + 1), *others], wire["takers"], ["w0", "w1"])[0]["n"] == 3
    rig.carry(wire)
    assert rig.ask("c") == [None] * 3 and all(x.taker.count["arena"] == 0 for x in rig.d)   # nobody promised it
    rig.check("a", rig.ask("a"))
    rig.check("b", rig.ask("b"))


def test_one_rank_refuses_and_none_takes_any(tmp_path, monkeypatch):
    rig = Rig(tmp_path, monkeypatch, THREE)
    wire, _ = rig.agree()
    rig.carry(wire, refuse=(1,))                                        # the lanes are emptied all the same; an unmapped page would have been noticed
    assert rig.ask("a") == [None] * 3
    for d in rig.d:
        assert d.taker.keep == 0 and d.taker.state_slots == [] and d.taker.count == {"direct": 0, "arena": 211}
        assert torch.equal(d.rows_of.free_pages, DH.RowOrder.of(d.rows_of).rows(torch.device("cpu"))), "the free list is another one"
        assert not any(bool(t.any()) for t in (*d.store.k, *d.store.v, d.store.states.temporal, d.store.states.conv[0]))


def test_a_place_that_was_given_out_is_never_offered_again(tmp_path, monkeypatch):
    rig = Rig(tmp_path, monkeypatch, THREE)
    wire, _ = rig.agree()
    rig.carry(wire)
    for d in rig.d:                                                     # one request takes all that is free but 100, and gives it back in the same order
        taken = d.rows_of.alloc(D_ROWS - 100)
        d.rows_of.free(taken)
    assert rig.ask("a") == [None] * 3
    assert all("given out" not in d.taker.why and d.taker.count["arena"] == 211 for d in rig.d)
    rig.check("c", rig.ask("c", 97), 97)                                # the last hundred places were never touched


def test_a_slot_that_was_given_out_is_never_offered_again(tmp_path, monkeypatch):
    rig = Rig(tmp_path, monkeypatch, THREE)
    wire, _ = rig.agree()
    rig.carry(wire)
    for d in rig.d:
        got = d.states_of.alloc(SLOTS - 2)                              # reaches the first of the three
        d.states_of.free(got)
    assert rig.ask("a") == [None] * 3
    rig.check("b", rig.ask("b"))


def test_a_new_order_of_the_free_list_changes_nothing(tmp_path, monkeypatch):
    rig = Rig(tmp_path, monkeypatch, THREE)
    wire, _ = rig.agree()
    rig.carry(wire)
    for d in rig.d:
        got = d.rows_of.alloc(50)
        d.rows_of.free(got)
        d.rows_of._apply_owner_placement()
    for rid, tail in (("a", None), ("b", None), ("c", 97)):
        rig.check(rid, rig.ask(rid, tail), tail)


def test_the_rows_are_given_out_last(tmp_path, monkeypatch):
    rig = Rig(tmp_path, monkeypatch, ONE)
    wire, _ = rig.agree()
    rig.carry(wire)
    d = rig.d[0]
    rows, slot = d.taker.rows.tolist(), d.taker.state_slots
    assert d.rows_of.free_pages[-211:].tolist() == rows and d.states_of.free_slots[-1:].tolist() == slot == [SLOTS]
    assert int(d.rows_of.free_pages.numel()) == D_ROWS and sorted(d.rows_of.free_pages.tolist()) == list(range(1, D_ROWS + 1))


@pytest.mark.parametrize("which", ["rows_of", "states_of"])
def test_behind_a_clear_nothing_is_offered(tmp_path, monkeypatch, which):
    rig = Rig(tmp_path, monkeypatch, THREE)
    wire, _ = rig.agree()
    rig.carry(wire)
    d = rig.d[0]
    getattr(d, which).clear()
    assert d.taker.offer("a", 211, 211, "/x") is None and d.taker.count["arena"] == 211
    getattr(d, which).drawn = mine = object()                           # somebody else's table is left alone
    d.taker.over()
    assert getattr(d, which).drawn is mine


def test_the_padding_row_is_empty(tmp_path, monkeypatch):
    rig = Rig(tmp_path, monkeypatch, ONE)
    wire, _ = rig.agree()
    rig.carry(wire)
    assert [d.taker.first for d in rig.d] == [1, 0, 0]
    assert not any(bool(t[0].any()) for t in (*rig.d[0].store.k, *rig.d[0].store.v))


@pytest.mark.parametrize("end, tokens, key", [(210, 210, "/x"), (211, 211, "/other"), (211, 211, None)])
def test_another_prompt_under_the_same_name_is_not_taken(tmp_path, monkeypatch, end, tokens, key):
    rig = Rig(tmp_path, monkeypatch, ONE)
    wire, _ = rig.agree()
    rig.carry(wire)
    assert rig.d[0].taker.offer("a", end, tokens, key) is None
    assert rig.d[0].taker.count == {"direct": 0, "arena": tokens} and rig.d[0].rows_of.drawn is None


def test_a_load_that_asks_for_more_than_rows_and_one_state_goes_to_the_arena(tmp_path, monkeypatch):
    rig = Rig(tmp_path, monkeypatch, ONE)
    wire, _ = rig.agree()
    rig.carry(wire)
    root = NS(parent=None)
    node = NS(parent=NS(parent=root, key=range(200)), key=range(11), get_last_hash_value=lambda: "/x")
    assert rig.d[0].taker.offer_node("nobody", node, root, 11, []) is None and rig.d[0].taker.count["arena"] == 0
    assert rig.d[0].taker.offer_node("a", node, root, 11, []) is None and rig.d[0].taker.count["arena"] == 11
    one = [NS(name="mamba", host_indices=torch.tensor([3]), device_indices=None)]
    got = rig.d[1].taker.offer_node("a", node, root, 11, one)
    assert torch.equal(got.rows, rig.d[1].taker.rows[200:])
    # what goes wrong in here goes on: caught, this rank alone would load him into other rows than the others
    node.get_last_hash_value = lambda: 1 / 0
    with pytest.raises(ZeroDivisionError):
        rig.d[2].taker.offer_node("a", node, root, 11, one)


def test_what_the_tree_asks_for_when_a_request_loads_is_taken(tmp_path, monkeypatch):
    """The transfers as mamba_component builds them for a request: the node's state and the request's own, from one slot of the host."""
    from flliper.srt.mem_cache.unified_cache_components import mamba_component as MC

    rig = Rig(tmp_path, monkeypatch, ONE)
    wire, _ = rig.agree()
    rig.carry(wire)
    ct = MC.ComponentType.MAMBA
    comp = MC.MambaComponent.__new__(MC.MambaComponent)
    comp.component_type, comp.cache = ct, NS()
    root = NS(parent=None)
    node = NS(id=7, parent=NS(parent=root, key=range(200)), key=range(11), get_last_hash_value=lambda: "/x", component_data={ct: NS(value=None, host_value=torch.tensor([3]))})
    extra = comp.build_hicache_transfers(node, MC.CacheTransferPhase.LOAD_BACK, req=NS(rid="a", mamba_pool_idx=torch.tensor(2)))
    assert [None if x.device_indices is None else x.device_indices.tolist() for x in extra] == [None, [2]]
    got = rig.d[1].taker.offer_node("a", node, root, 11, extra)
    assert got is not None and rig.d[1].taker.count["arena"] == 0


def test_only_the_node_and_the_requests_own_state_are_one_state():
    def x(host, device, name="mamba"):
        return NS(name=name, host_indices=None if host is None else torch.tensor(host), device_indices=None if device is None else torch.tensor(device))
    assert DH.one_state([x([3], None)]) and DH.one_state([x([3], None), x([3], [2])])
    for extra in ([], [x(None, None)], [x([3, 4], None)], [x([3], [2])], [x([3], None), x([4], [2])], [x([3], None), x([3], None)], [x([3], None), x([3], [2, 5])],
                  [x([3], None), x([3], [2], "side")]):
        assert not DH.one_state(extra), extra


def test_what_left_the_card_before_the_flush_is_named():
    root = NS(parent=None)
    node = NS(parent=root, key=range(4), get_last_hash_value=lambda: "h", component_data=[NS(value=torch.arange(4)), NS(value=None), NS(value=None)])
    tree = NS(root_node=root)
    DH.note(tree, "a", node, 4)
    items, rows, slots, left = DH.collect(tree, ["a", "b"])
    assert (items, rows, slots) == ([], None, []) and left == [("a", 4, S.STATE_GONE), ("b", 0, "not noted")]
    assert not hasattr(tree, "_direct_noted")
    node.component_data = [NS(value=torch.arange(3)), NS(value=torch.tensor([1])), NS(value=None)]
    DH.note(tree, "a", node, 4)
    assert DH.collect(tree, ["a"])[3] == [("a", 4, S.ROWS_GONE)]


def test_the_front_hands_nothing_out_that_the_stages_do_not_agree_on(tmp_path, monkeypatch):
    rig = Rig(tmp_path, monkeypatch, THREE)
    wire, _ = rig.agree()
    g, t = wire["givers"], wire["takers"]
    sheet = lambda a, b: sheet_of(a, b, ["w0", "w1"])  # noqa: E731
    assert sheet(g, t)[0]["n"] == 3
    assert sheet(None, t)[0] is None and sheet([g[0], None, g[2]], t)[0] is None
    assert sheet(g, None)[0] is None and sheet(g, [t[0], None, t[2]])[0] is None
    for a, b in ((g, [t[1], t[0], t[2]]), ([g[2], g[1], g[0]], t), (g, t[:2])):              # each would take another one's part of every state
        assert sheet(a, b) == (None, "the answers do not stand in the order of the ranks")
    for change in ({"items": g[0]["items"][:2]}, {"crc": 1}, {"cell": 64}):
        assert "the same conversations" in sheet([g[0], dict(g[1], **change), g[2]], t)[1]
    assert sheet([g[0], dict(g[1], why="no direct lane"), g[2]], t) == (None, "no direct lane")
    assert sheet([g[0], dict(g[1], short="no room for a table"), g[2]], t) == (None, "no room on a card: no room for a table")
    nothing, why = sheet([g[0], dict(g[1], free=0), g[2]], t)
    assert nothing is None and why == "no room on a card: card 1 lacks 1 MiB for their places"
    assert sheet([g[0], dict(g[1], free=g[1]["line"] + g[1]["want"][1] - 1), g[2]], t)[0]["n"] == 1
    assert sheet([dict(x, items=[], want=[]) for x in g], t) == (None, "no conversation to hand over")


def test_a_rank_whose_free_list_is_another_one_refuses(tmp_path, monkeypatch):
    rig = Rig(tmp_path, monkeypatch, ONE)
    wire, _ = rig.agree()
    sheet, d = DH.sheet_from(wire), rig.d[2]

    def find(change):
        rows_of, states_of = NS(free_pages=d.rows_of.free_pages.clone()), NS(free_slots=d.states_of.free_slots.clone())
        change(rows_of, states_of)
        DH.Taker(2, sheet, d.store, rig.ops).find(rows_of, states_of, rig.owned(2))
    find(lambda r, s: None)
    for change in (lambda r, s: setattr(r, "free_pages", torch.arange(1, D_ROWS + 1)), lambda r, s: setattr(r, "free_pages", r.free_pages[5:]),
                   lambda r, s: setattr(s, "free_slots", s.free_slots[:-1])):
        with pytest.raises(DH.Refused):
            find(change)
    wire["givers"][0]["crc"] += 1
    with pytest.raises(DH.Refused, match="same owners"):
        find(lambda r, s: None)


def test_the_pages_under_the_last_slots(tmp_path, monkeypatch):
    rig = Rig(tmp_path, monkeypatch, ONE)
    p = rig.d[0].pages
    random.seed(5)
    for _ in range(60):
        layers, slots, row, n = random.randint(1, 20), random.randint(2, 40), random.randint(1, 3000), 0
        n = random.randint(1, slots)
        size = _up(layers * slots * row)
        got = p.of_slots(size, layers, slots, row, slots - n, slots)
        want = {b // PAGE for layer in range(layers) for b in range((layer * slots + slots - n) * row, (layer + 1) * slots * row)}
        assert {x // PAGE for a, b in got for x in range(a, b, PAGE)} == want
        assert all(a % PAGE == 0 and a < b <= size for a, b in got) and all(b < c for (_a, b), (c, _d) in zip(got, got[1:]))


def test_the_first_step_maps_what_it_says(tmp_path, monkeypatch):
    rig = Rig(tmp_path, monkeypatch, THREE)
    d, mem = rig.d[1], rig.d_mem[1]
    whole = sum(a.size for a in mem.alloc.values())
    say = rig.say(1)
    monkeypatch.setattr(DH, "_BIG", 4 * PAGE)                           # the ring is large now
    assert d.pages.large() == d.pages.others
    d.pages.plan(100, 2)
    mem.resume()
    mapped = sum(mem.info(p).mapped for p in mem.alloc)
    large = {p for p, *_ in (*d.pages.tables, *d.pages.states)} | set(d.pages.others)
    small = sum(a.size for p, a in mem.alloc.items() if p not in large) + len(d.pages.others) * PAGE
    assert mapped == 12 * _up(100 * CELL) + say["states"][1] + small and small == d.pages.small(whole)
    assert d.pages.missing() == whole - mapped
    assert d.pages.rest() == "" and sum(mem.info(p).mapped for p in mem.alloc) == whole


def test_a_table_of_the_states_is_mapped_whole_where_there_is_room(tmp_path, monkeypatch):
    """What is mapped in pieces is unmapped in pieces: a table of the states has two a layer when the last slots come first. As many tables are whole at once as fit into what the card has to spare,
    those of the states before the others."""
    monkeypatch.setattr(DH, "_BIG", 4 * PAGE)
    rig = Rig(tmp_path, monkeypatch, THREE)
    d, mem, count = rig.d[1], rig.d_mem[1], {}
    p, tables = d.pages, [*(ptr for ptr, *_ in (*d.pages.tables, *d.pages.states)), *d.pages.others]
    states = [ptr for ptr, *_ in p.states]
    for room in (0, *(sum(mem.info(x).size for x in states[:n]) for n in (1, 2)), 1 << 30):
        asked = []
        need = p.plan(100, 2, lambda first: asked.append(first) or room)
        mem.resume()
        assert need == sum(mem.info(x).mapped for x in tables) and asked[0] <= need <= asked[0] + room
        whole = [x for x in (*states, *p.others) if x not in p.cut]
        assert whole == {0: [], 1 << 30: [*states, *p.others]}.get(room, whole) and len(whole) >= (room > 0)
        said = p.pieces()
        assert p.rest() == "" and not p.cut
        count[room] = sum(mem.alloc[x].pieces for x in tables)
        assert said == (count[room], len(tables), 2 - sum(x in whole for x in states))
        assert all(mem.alloc[x].pieces == 1 for x in whole) and all(mem.alloc[ptr].pieces == 2 for ptr, *_ in p.tables)
        mem.pause()
    assert count[0] > count[1 << 30] + 18 and sorted(count.values(), reverse=True) == list(count.values())


def test_a_pool_that_keeps_rows_over_its_sleep_gets_none(tmp_path, monkeypatch):
    rig = Rig(tmp_path, monkeypatch, ONE)
    d, mem = rig.d[2], rig.d_mem[2]
    rig.say(2)
    mem.alloc[d.store.k[3].data_ptr()].mapped = [(0, PAGE)]
    with pytest.raises(DH.Refused, match="keeps rows"):
        rig.say(2)
    with pytest.raises(DH.Refused, match="mapped already"):
        d.pages.plan(3, 1)


def test_a_depositor_of_these_rows_is_never_taken_for_blocked(tmp_path, monkeypatch):
    """Rank 1 waits for the room of a piece of the weights that stage 1 gives up, and stage 1 for rank 0, which waits for stage 0: with a piece of the
    weights that is a ring, with these rows, which every rank takes off beside its wait, it is none."""
    rig = Rig(tmp_path, monkeypatch, ONE)
    blocked = {(1, 0): {"seq": f"7-{DH.TAG}", "since": 0.0}, (0, 1): {"seq": f"7-{DH.TAG}", "since": 0.0}}
    wu = NS(scheduler=NS(_direct_taker=NS(settled=False)))
    waits = {r: {"tag": "weights_0", "since": 0.0, "submitted": DL.submitted(wu)} for r in (0, 1)}
    assert b1.credit_cycle(0, waits, blocked, 0.1, 9.0) is None
    for w in waits.values():
        w["submitted"] = []
    assert b1.credit_cycle(0, waits, blocked, 0.1, 9.0)


def test_a_lane_without_a_piece_does_not_hold_the_weights(tmp_path, monkeypatch):
    rig = Rig(tmp_path, monkeypatch, ONE)
    lanes = rig.lanes["D", 1]
    lanes.register_turns((3, DH.TURN))
    lanes.register_turns((3, 0))
    carry, said = DL._carry(rig.wu("D", 1), 3, "dst"), []
    carry(0, 1, lambda: [], said.append)
    assert not said
    lane = DL.lanes_of(1, "dst")
    assert lanes.take_turn(lane[0], (3, 0), 0.05) and not lanes.take_turn(lane[2], (3, 0), 0.05)
    assert lane == {0: "p0", 2: "p5"} and DL.lanes_of(1, "src") == {0: "p2", 2: "p3"}
    lanes.register_turns((4, DH.TURN))

    def broken():
        raise ValueError("no place")
    carry(2, 1, broken, said.append)
    assert said == ["stage 2 -> rank 1: ValueError: no place"]
    lanes.leave_turn(lane[2], (3, 0))
    assert lanes.take_turn(lane[2], (5, 0), 0.05)


def test_what_fails_on_a_lane_is_said_at_once_on_both_sides(tmp_path, monkeypatch, caplog):
    """The parcels go all the same, and the rank takes nothing of this change."""
    rig = Rig(tmp_path, monkeypatch, ONE)
    wire, _ = rig.agree()
    sheet = DH.sheet_from(wire)
    g = rig.givers[0]
    with pytest.raises(RuntimeError, match="rank 0 did not say that it has done with its parcel"):
        g.send(sheet, lambda s, r, _d, failed: None, lambda: False)
    assert g.parcels, "somebody may still read it"
    did = g.send(sheet, lambda s, r, _d, failed: failed("gone") if r == 2 else None, lambda: True)
    assert did["why"] == ["gone"] and not g.parcels and did["bytes"] > 0
    t, done = DH.Taker(1, sheet, rig.d[1].store, rig.ops), []
    t.start(lambda s, r, _d, failed: failed("stage 0 -> rank 1: gone") if s == 0 else None, lambda: done.append(1))
    t.join()
    assert t.why and not t.state_slots and done == [1], "its own parcel is let go whatever becomes of it"
    said = [r.getMessage() for r in caplog.records if r.levelname == "ERROR"]
    assert any("stage 0: gone" in x for x in said) and any("rank 1: stage 0 -> rank 1: gone" in x for x in said)


def test_who_hangs_up_is_connected_anew_over_the_sockets_a_window_is_served_on(tmp_path):
    """What the receiver sends to a new connection (serve_window) is the window's handle; it is mapped already. Where nobody answers the lane keeps its window and has no connection."""
    import socket

    try:
        listening = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    except PermissionError:
        pytest.skip("no unix sockets here")
    lanes = b1.Bar1Lanes("n", "P", 0, 0, CROSS_PAIRS, log=lambda _line: None, root=str(tmp_path))
    path = b1.socket_path("n", "p0", "D", str(tmp_path))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    listening.bind(path)
    listening.listen(4)
    window = NS(conn=None)

    def serve():
        for _ in range(2):
            conn, _addr = listening.accept()
            old, window.conn = window.conn, conn
            r, w = os.pipe()
            socket.send_fds(conn, [b"{}"], [r])
            os.close(r)
            os.close(w)
            if old is not None:
                old.close()
    server = threading.Thread(target=serve, daemon=True)
    server.start()
    first = lanes._connect_credits("p0")
    lanes.peers["p0"] = NS(sock=first)
    lanes.hang_up("p0", "dst", None, "a tag without a connection has nothing to hang up")
    assert lanes.peers["p0"].sock is first
    lanes.hang_up("p0", "src", first, "a credit is missing")
    server.join(5)
    new = lanes.peers["p0"].sock
    assert new is not first and first.fileno() == -1 and new.gettimeout() is None and lanes.lane_mode("p0", "src", seq="8-w") == b1.MODE_BAR1
    b1.SocketCredits(new).send("full", 3)
    assert b1.SocketCredits(window.conn).recv("full", 3, 5.0) == {}
    listening.close()
    lanes.hang_up("p0", "src", new, "and again")
    assert lanes.peers["p0"].sock is None and lanes.lane_mode("p0", "src", seq="9-w") == b1.MODE_BAR1


@pytest.mark.parametrize("held", ["the old connection", "none"])
def test_without_a_new_connection_the_lane_stays_what_its_receiver_takes_it_for(tmp_path, monkeypatch, held):
    """The receiver reads from a marker that a lane is mapped, and keeps no order between its tags on the host's ring for it. A lane that went over the host all the same
    would mix two tags; it keeps its window, and both sides count its credits by flags."""
    said = []
    card, there = (b1.Bar1Lanes("n", g, r, 0, CROSS_PAIRS, log=said.append, root=str(tmp_path)) for g, r in (("P", 0), ("D", 1)))
    ring = torch.zeros(4096, dtype=torch.uint8)
    closed = NS(close=lambda: None, shutdown=lambda _how: None)
    card.peers["p0"] = NS(dev_ptr=ring.data_ptr(), slot_bytes=1024, ring=4, sock=closed)
    there.recv["p0"] = NS(dptr=ring.data_ptr(), slot_bytes=1024, ring=4, conn=closed if held == "the old connection" else None)
    card._mark_mapped("p0")
    monkeypatch.setattr(card, "_connect_credits", lambda _lane: (_ for _ in ()).throw(ConnectionRefusedError("nobody listens")))
    card.hang_up("p0", "src", closed, "a credit is missing")
    assert there.collect_rides_bar1("p0") is (card.lane_mode("p0", "src", seq="8-w") == b1.MODE_BAR1) and any("its credits go by flags" in x for x in said)
    assert there.lane_mode("p0", "dst", seq="8-w", timeout_s=5.0) == b1.MODE_BAR1 and there.channel("p0", "dst") is None is card.channel("p0", "src")
    src, dst = torch.randint(0, 255, (9000,), dtype=torch.uint8), torch.zeros(9000, dtype=torch.uint8)
    ops, why = Ops([]), []
    legs = [threading.Thread(target=lambda lanes=lanes, role=role, ptr=ptr: why.append(b1.run_bar1_units([DH._flat("w", 9000, 0, 1, **{f"{role}_ptr": ptr.data_ptr()})], ops, lanes=lanes, lane_key="p0",
                                                                                                         role=role, seq="8-w", phase="deposit" if role == "src" else "collect", budget_s=20.0)))
            for lanes, role, ptr in ((card, "src", src), (there, "dst", dst))]
    monkeypatch.setattr(b1, "_RB_SCRATCH", {})
    for t in legs:
        t.start()
    for t in legs:
        t.join(30)
    assert why == ["", ""] and torch.equal(src, dst)


def test_no_memory_is_named_twice(tmp_path, monkeypatch):
    """Two owners would each have another part of it mapped, and the last word would be the only one: one page of a table that holds more."""
    rig = Rig(tmp_path, monkeypatch, ONE)
    store, mem = rig.d[0].store, rig.d_mem[0]
    states = [store.state_table("t"), store.state_table("c")]
    ring = mem.table(PAGE)
    half = ring.numel() // 2
    for others, names in (({"the drafter's rows": [ring, store.k[1]]}, "the K/V rows and of the drafter's rows"), ({"a": [store.states.temporal]}, "the states and of a"),
                          ({"a": [ring], "b": [ring[half:]]}, f"a and of b, {half} bytes of {half} and {2 * half}"), ({"a": [ring[:half + 1], ring[half:]]}, "a and of a, 1 bytes of"),
                          ({"a": [ring], "b": [ring.view(2, half)[:, :9]]}, "a and of b, "), ({"a": [store.states.temporal[1:2]]}, "the states and of a, ")):
        with pytest.raises(DH.Refused, match=f"named twice, as part of {names}"):
            DH.Pages(mem, [*store.k, *store.v], states, others, PAGE)
    for others in ({"a": [ring, ring]}, {"a": [ring], "b": [ring.view(2, half)]}, {"a": [ring], "b": [ring.as_strided((half + 1, half), (1, 1))]}, {"a": [ring[:half], ring[half:]]}):
        got = DH.Pages(mem, [*store.k, *store.v], states, others, PAGE).others          # two looks at the same bytes are one table, bytes side by side are two
        assert got == [ring.data_ptr()] + [ring.data_ptr() + half] * (len(others) == 1 and others["a"][0] is not ring)


@pytest.mark.parametrize("who", ["the saver", "the plan", "the driver"])
@pytest.mark.parametrize("what", ["rows", "a state"])
def test_a_place_without_its_page_is_found_before_anything_is_written(tmp_path, monkeypatch, what, who):
    """Each of the three looks finds what it is for: pages that were planned and not mapped, a place outside of the plan, and pages other than the planned ones."""
    rig = Rig(tmp_path, monkeypatch, THREE)
    wire, _ = rig.agree()
    d, mem = rig.d[1], rig.d_mem[1]
    t = DH.Taker(1, DH.sheet_from(wire), d.store, rig.ops)
    t.pages = d.pages
    t.find(d.rows_of, d.states_of, rig.owned(1))
    d.pages.plan(t.first + int(t.owned.numel()), t.sheet.n)
    mem.resume()
    asked = t.places(rig.ops.ptr_attrs)
    assert asked > len(t.pieces) and pytest.raises(DH.Refused, t.places, None)
    ptr = (d.store.v[-1] if what == "rows" else d.store.states.temporal).data_ptr()
    a = mem.alloc[ptr]
    last, probe = max(_pages(a.mapped)), rig.ops.ptr_attrs
    without = [(p, p + PAGE) for p in sorted(_pages(a.mapped) - {last})]
    if who == "the saver":
        a.mapped, said = without, "bytes of a table are mapped, not the"
    elif who == "the plan":
        a.mapped, d.pages.first[ptr], said = without, without, "do not lie inside what was planned"
    else:
        probe, said = (lambda x: (1, 0, -1) if last <= x - ptr < last + PAGE else (0, 2, 0)), "the driver knows no page behind byte"
    with pytest.raises(DH.Refused, match=said):
        t.places(probe)


# ---------------------------------------------------------------------------------------------------------------------------------------------------
# the steps as the weight updater calls them
# ---------------------------------------------------------------------------------------------------------------------------------------------------
class Legs(Rig):
    """The same change through :mod:`direct_legs`, every rank on a thread of its own."""

    def __init__(self, tmp_path, monkeypatch, conversations):
        super().__init__(tmp_path, monkeypatch, conversations)
        from flliper.srt.pdflip import d_seat_vram

        monkeypatch.setattr(d_seat_vram, "granule_for", lambda _device: PAGE)
        monkeypatch.setattr(d_seat_vram, "tms", lambda: self)
        monkeypatch.setenv("FLLIPER_PDFLIP_DIRECT_HANDOVER", "1")
        monkeypatch.setenv("FLLIPER_PDFLIP_SWITCH_FILE", "")
        monkeypatch.setattr(DL, "_weights", lambda _wu: {"w0": 700})
        monkeypatch.setattr(DL.WR, "_NEAR_OOM", 0)
        monkeypatch.setattr(DL, "_LOOKED", set(), raising=False)
        self.stores = stores = {}
        monkeypatch.setattr(DH.Store, "of", lambda sched: stores[id(sched)])
        self.free, self.credit, self.votes, self.gate, self.book, self.stood = 1 << 30, [], [None] * 3, threading.Barrier(3), None, {}
        self.p, self.q = [], []
        for g in self.givers:
            wu = self.wu("P", g.stage)
            wu.scheduler = NS(_direct_giver=g, forward_ct=0, token_to_kv_pool_allocator=NS(size=P_ROWS), req_to_token_pool=NS(mamba_allocator=NS(size=SLOTS)))
            stores[id(wu.scheduler)] = g.store
            g.ops = None
            self._more(wu, "P", self.p_mem[g.stage])
            self.p.append(wu)
        for d in self.d:
            wu = self.wu("D", d.r)
            wu.scheduler = NS(token_to_kv_pool_allocator=d.rows_of, draft_worker=drafting(d), req_to_token_pool=requests(d),
                              tree_cache=NS(cache_controller=NS(_dcp_owned_device_rows=self.owned(d.r))),
                              _kv_pools_for_flush=lambda d=d: [NS(k_buffer=d.store.k, v_buffer=d.store.v)],
                              _flush_zero_kv_buffers=lambda d=d: [t.zero_() for t in (*d.store.k, *d.store.v)])
            stores[id(wu.scheduler)] = d.store
            self._more(wu, "D", self.d_mem[d.r])
            self.q.append(wu)

    def _more(self, wu, group, mem):
        has(wu, _pdflip_oncard_sizes=lambda *_a: None, _pdflip_group_name=lambda: group, _pdflip_free_bytes=lambda: self.free, _pdflip_corridor_floor_bytes=lambda: 0, _pdflip_card_uuid=lambda: f"card {rank}",
            _pdflip_credit_reader=lambda epoch: (None, None) if self.book is None else (self.book[rank], epoch),
            _pdflip_tag_bytes=lambda _tag: sum(mem.info(p).planned if not a.active else mem.info(p).mapped for p, a in mem.alloc.items()))
        rank = wu._pdflip_rank()
        wu.memory_saver_adapter, wu.offload_tags = NS(resume_rc=lambda _tag: mem.resume() or 0), set()

        def vote(mine, _what):
            self.votes[rank] = bool(mine)
            self.gate.wait(20)
            verdict = all(self.votes)
            self.gate.wait(20)
            return verdict
        has(wu, _pdflip_kv_group_all=vote)

    # the memory saver of whichever process owns the table
    def _mem(self, ptr):
        return next((m for m in (*self.p_mem, *self.d_mem) if ptr in m.alloc), None)

    def info(self, ptr):
        m = self._mem(ptr)
        return None if m is None else m.info(ptr)

    def set_spans(self, ptr, spans, *, now):
        return self._mem(ptr).set_spans(ptr, spans, now)

    def run(self, mapped=lambda wu: None, taken=lambda wu: None):
        """The change; ``mapped`` and ``taken``: called on every rank of D before and behind its first step."""
        kv, epoch = ["kv_cache", "cuda_graph"], "17.7"
        takers = [DL.given(wu, kv) for wu in self.q]
        assert DL.given(self.q[0], ["w0"]) is None
        for wu, mem in zip(self.p, self.p_mem):
            DL.pack(wu, NS(epoch=epoch, direct={"takers": takers}))
            mem.pause()
            DL.pool_gone(wu)
            assert all(not a.plan for a in mem.alloc.values()), "the pool's next resume does not map all of it"
        self.wire, self.why = sheet_of([DL.given(wu, kv) for wu in self.p], takers, ["w0"])
        req, bad = NS(epoch=epoch, direct=None if self.wire is None else {"sheet": json.loads(json.dumps(self.wire))}), []

        def one(wu, leg):
            try:
                leg(wu)
            except BaseException as exc:  # noqa: BLE001
                bad.append(exc)
                self.gate.abort()

        def sleep(wu):
            if self.book is not None:
                self.book[wu._pdflip_rank()].begin_leg(epoch)
            DL.give(wu, req, NS(publish=lambda tag, n: self.credit.append((wu._pdflip_rank(), tag, n))))
            DL.given_all(wu)
            assert not hasattr(wu.scheduler, "_direct_giver") and not hasattr(wu.scheduler, "_direct_giving")

        def wake(wu):
            mapped(wu)
            sched, d, mem = wu.scheduler, self.d[wu._pdflip_rank()], self.d_mem[wu._pdflip_rank()]
            DL.take(wu, req)
            taken(wu)
            size = sum(a.size for a in mem.alloc.values())
            left, taker = DL.missing(wu), DL._of(sched, "_direct_taker")
            assert taker is None or taker.placed.is_set(), "the leg touches the pool while its first pages are still being mapped"
            assert left is None or left == size - sum(mem.info(p).mapped for p in mem.alloc)
            mem.resume()
            assert DL.submitted(wu) == ([DH.TAG] if hasattr(sched, "_direct_taker") else [])
            assert DL.arrived(wu) == "" and DL.missing(wu) is None
            assert sum(mem.info(p).mapped for p in mem.alloc) == size
            DL.agreed(wu)
            taken_early = [] if self.book is None else self.book[wu._pdflip_rank()].read().get("posts")
            DL.WR.over(wu)
            self.stood[wu._pdflip_rank()] = taken_early
            assert wu._pdflip_wake_restore_pools() is True               # the updater's own, over the pools as the server has them
            assert DL.settle(wu) == (0, set()) and DL.arrived(wu) == "" and DL.submitted(wu) == []     # once a change
            DL.agreed(wu)
            d.taker = getattr(sched.tree_cache, "_direct_taker", None)
        threads = [threading.Thread(target=one, args=(wu, leg)) for wus, leg in ((self.p, sleep), (self.q, wake)) for wu in wus]
        for t in threads:
            t.start()
        for t in threads:
            t.join(60)
        if bad:
            raise next((x for x in bad if not isinstance(x, threading.BrokenBarrierError)), bad[0])


def test_the_whole_change_through_the_updaters_steps(tmp_path, monkeypatch):
    legs = Legs(tmp_path, monkeypatch, THREE)
    legs.run()
    assert legs.why == "" and legs.wire["n"] == 3
    assert sorted(legs.credit) == [(s, DH.TAG, legs.wire["givers"][s]["bytes"]) for s in range(3)]
    legs.check("b", legs.ask("b"))
    legs.check("c", legs.ask("c", 97), 97)
    assert DL.given(legs.q[0], ["kv_cache"]) is None                     # the pool is still mapped, or keeps rows
    for mem in legs.d_mem:
        mem.pause()
    takers = [DL.given(wu, ["kv_cache"]) for wu in legs.q]                # the next sleep: the phase is over, and D says it anew
    assert all(t["rank"] == r for r, t in enumerate(takers)) and not any(hasattr(wu.scheduler, "_direct_taker") for wu in legs.q)
    assert all(wu.scheduler.tree_cache._direct_taker is None for wu in legs.q) and all(d.rows_of.drawn is None for d in legs.d)
    monkeypatch.setenv("FLLIPER_PDFLIP_DIRECT_HANDOVER", "0")
    assert DL.given(legs.q[0], ["kv_cache"]) is None


@pytest.mark.parametrize("late", [0, 5], ids=["at once", "said late"])
def test_packed_table_by_table_the_pool_comes_back_whole(tmp_path, monkeypatch, late):
    """``late``: so many times the driver is asked before it says that pages of the pool have gone."""
    def free(mem, left, said):
        if not any(a.active for a in mem.alloc.values()):
            return 1 << 30
        held = sum(mem.info(p).mapped for p in mem.alloc)
        if said and held < said[0] and said[1] < late:
            said[1] += 1
            return left() - (said[0] - held)
        said[:] = [held, 0]
        return left()
    legs = Legs(tmp_path, monkeypatch, THREE)
    for wu, mem in zip(legs.p, legs.p_mem):
        has(wu, _pdflip_free_bytes=lambda mem=mem, left=beside(mem, CELL * 502 + 3 * PAGE), said=[]: free(mem, left, said))
    legs.run()
    assert legs.wire["n"] == 3 and min(g.rounds for g in legs.givers) >= 2
    legs.check("a", legs.ask("a"))


RESERVE = "FLLIPER_PDFLIP_USER_RESERVE_MIB_BY_CARD"


@pytest.mark.parametrize("case", ["all at once", "room for one table beside it", "the graphs have the room", "not even for one table", "somebody else takes the room in between"])
def test_the_reserve_of_a_card_stays_free_while_the_rows_are_packed(tmp_path, monkeypatch, caplog, case):
    """The card holds the pool, the parcels, the recorded graphs and a reserve of 2 MiB."""
    legs = Legs(tmp_path, monkeypatch, THREE)
    monkeypatch.setenv(RESERVE, json.dumps({"card 0": 2, "card 1": 7}))
    wu, table, whole = legs.p[0], CELL * 502 + 3 * PAGE, 2 * CELL * 3 * 502 + 3 * 9 * (BLOB.temporal_layer_bytes + BLOB.conv_layer_bytes)
    paused, lowest, make = [], [], Ops.raw_malloc
    room = {"all at once": whole + 3 * PAGE, "room for one table beside it": table, "somebody else takes the room in between": table}.get(case, table - 1)
    others = lambda: (1 << 20) * (case.startswith("somebody") and len(lowest) >= 3)  # noqa: E731 -- behind the three parcels of the first round
    free = beside(legs.p_mem[0], (2 << 20) + room, lambda: 5 * table * len(paused) - others())

    def malloc(self, device, n):
        ptr = make(self, device, n)
        lowest.append(free())
        return ptr
    monkeypatch.setattr(Ops, "raw_malloc", malloc)
    has(wu, _pdflip_free_bytes=free)
    wu.memory_saver_adapter = NS(pause=lambda tag: (paused.append(tag), lowest and pytest.fail("too late")))
    wu.offload_tags = {"kv_cache"} if case in ("not even for one table", "somebody else takes the room in between") else {"kv_cache", "cuda_graph"}
    takers = [DL.given(q, ["kv_cache"]) for q in legs.q]
    DL.pack(wu, NS(direct={"takers": takers}))
    g, near, answer = legs.givers[0], [], DH.Giver.answer
    monkeypatch.setattr(DH.Giver, "answer", lambda self, free, line, weights, stays: (near.append(line), answer(self, free, line, weights, stays))[1])
    with caplog.at_level("INFO"):
        assert DL.given(wu, ["kv_cache"]) is not None and near == [2 << 20]
    assert not g.why and paused == (["cuda_graph"] if case.startswith(("room", "the graphs")) else [])
    if case == "not even for one table":
        assert not lowest and not g.parcels and "do not fit beside what stays free" in g.short
        for other in legs.p[1:]:
            DL.pack(other, NS(direct={"takers": takers}))
        said = [DL.given(x, ["kv_cache"]) for x in legs.p]
        assert all((x["pool"], x["slots"]) == (P_ROWS, SLOTS) for x in said), "what its cards hold at once"
        assert [x["rid"] for x in said[0]["items"]] == ["a", "b", "c"] and sheet_of(said, takers, ["w0"]) == (None, f"no room on a card: {g.short}")
    elif case.startswith("somebody"):
        assert len(lowest) == 3 and lowest[1] >= 2 << 20 and not g.parcels and g.cut and "do not fit beside what stays free" in g.short
    else:
        assert g.bytes == whole and min(lowest) >= 2 << 20 and (g.rounds == 1) == (case == "all at once")
        assert g.least == min(lowest) - (2 << 20) and f"rounds) with {g.least >> 20} MiB free beside the 2 that stay so, " in caplog.text
    assert DL._keep(legs.p[1]) == 7 << 20 and DL._keep(legs.p[2]) == 0
    monkeypatch.setattr(DL.WR, "_NEAR_OOM", 400 << 20)
    assert DL._keep(legs.p[1]) == 400 << 20


@pytest.mark.parametrize("why", ["nothing free", "only the reserve", "the driver has none"])
def test_a_rank_without_room_takes_the_bytes_and_none_keeps_them(tmp_path, monkeypatch, caplog, why):
    caplog.set_level("INFO")
    legs, wrote, copy = Legs(tmp_path, monkeypatch, THREE), [], Ops.memcpy_async
    monkeypatch.setattr(Ops, "memcpy_async", lambda self, dst, *more: (wrote.append(dst), copy(self, dst, *more)))
    monkeypatch.setenv(RESERVE, json.dumps({"card 2": 2}))

    def short(wu):
        if wu._pdflip_rank() != 2:
            return
        if why == "the driver has none":         # tms_resume_rc: the driver's number, and every allocation of the tag is asleep again
            wu.memory_saver_adapter = NS(resume_rc=lambda _tag: 2)
        else:
            has(wu, _pdflip_free_bytes=(lambda: 1) if why == "nothing free" else lambda: wu._pdflip_tag_bytes("kv_cache") + (2 << 20) - 1)
    now = iter(range(0, 10 ** 6, 3))
    monkeypatch.setattr(DL, "time", NS(monotonic=lambda: next(now), sleep=lambda _s: None, perf_counter=DL.time.perf_counter))
    legs.run(mapped=short)
    said = "the driver says 2" if why == "the driver has none" else "MiB of the card may be taken"
    assert said in legs.d[2].taker.why and [d.taker.why for d in legs.d[:2]] == ["another rank has refused"] * 2 and legs.ask("a") == [None] * 3
    assert [d.taker.count["arena"] for d in legs.d] == [211] * 3 and not any(g.parcels for g in legs.givers)
    into = lambda r: [p for p in wrote for b, a in legs.d_mem[r].alloc.items() if b <= p < b + a.size]  # noqa: E731
    assert into(0) and into(1) and not into(2), "a page may be missing there: its pieces are taken off the lanes and go nowhere"
    errors = [r.getMessage() for r in caplog.records if r.levelname == "ERROR" and "rank 2: " in r.getMessage() and "come out of the host's RAM" not in r.getMessage()]
    assert len(errors) == 1 and said in errors[0], "it says it once: no lane tries to write there"


def test_a_stage_says_what_of_the_weights_stays_on_its_card(tmp_path, monkeypatch):
    """As it is planned for a change in which this group falls asleep: the front leaves the room for its staging."""
    legs, asked = Legs(tmp_path, monkeypatch, ONE), []
    for wu in legs.p:
        r = wu._pdflip_rank()
        has(wu, _pdflip_oncard_sizes=lambda *a, r=r: (asked.append(a), {"w0": 10 + r})[1])
    legs.run()
    assert sorted(asked) == [("source", "P", r, r) for r in range(3)] and [g["stays"] for g in legs.wire["givers"]] == [{"w0": 10 + r} for r in range(3)]


def test_a_rank_that_cannot_even_begin_is_heard_by_the_others(tmp_path, monkeypatch, caplog):
    """Its own store cannot be read: it takes everything off its lanes all the same, so no stage waits for it, and the other two take nothing."""
    legs, t0 = Legs(tmp_path, monkeypatch, THREE), time.monotonic()
    legs.run(mapped=lambda wu: legs.stores.pop(id(wu.scheduler)) if wu._pdflip_rank() == 1 else None)
    assert time.monotonic() - t0 < DL.BUDGET_S and "nothing (" not in caplog.text and "given" not in "".join(g.why for g in legs.givers)
    assert legs.d[1].taker.why.startswith("KeyError") and [legs.d[r].taker.why for r in (0, 2)] == ["another rank has refused"] * 2
    assert [d.taker.offer("a", 211, 211, "/x") for d in legs.d] == [None] * 3 and not any(g.parcels for g in legs.givers)
    assert "PDFLIP-DIRECT ERROR rank 1: KeyError" in caplog.text


def test_a_rank_without_a_turn_empties_its_lanes_before_the_weights_begin(tmp_path, monkeypatch, caplog):
    """The weights that come behind these pieces know of no turn before theirs."""
    legs, over = Legs(tmp_path, monkeypatch, ONE), []
    takers = [DL.given(wu, ["kv_cache"]) for wu in legs.q]
    for wu, mem in zip(legs.p, legs.p_mem):
        DL.pack(wu, NS(epoch="17.7", direct={"takers": takers}))
        mem.pause()
    wire, why = sheet_of([DL.given(wu, ["kv_cache"]) for wu in legs.p], takers, ["w0"])
    assert not why

    def slow(s, r, _pieces, _failed):
        time.sleep(0.3)
        over.append((s, r))
    monkeypatch.setattr(DL, "_carry", lambda *_a, **_k: slow)
    monkeypatch.setattr(legs.q[1]._pdflip_bar1, "register_turns", lambda _key: 1 / 0)
    DL.take(legs.q[1], NS(epoch="17.7", direct={"sheet": wire}))
    assert sorted(over) == [(0, 1), (2, 1)] and legs.q[1].scheduler._direct_taker.why.startswith("ZeroDivisionError")
    assert "PDFLIP-DIRECT ERROR rank 1: ZeroDivisionError" in caplog.text


def test_what_fails_on_one_rank_behind_the_first_vote_is_the_others_too(tmp_path, monkeypatch):
    legs = Legs(tmp_path, monkeypatch, THREE)
    legs.run(taken=lambda wu: wu.scheduler._direct_taker.failed("a lane is gone") if wu._pdflip_rank() == 1 else None)
    assert [d.taker.why for d in legs.d] == ["another rank has refused", "a lane is gone", "another rank has refused"]
    assert legs.ask("a") == [None] * 3 and [d.taker.count for d in legs.d] == [{"direct": 0, "arena": 211}] * 3


def test_a_lane_that_is_not_there_is_said_before_anything_is_packed(tmp_path, monkeypatch):
    legs = Legs(tmp_path, monkeypatch, THREE)
    legs.p[1]._pdflip_bar1.peers.clear()
    legs.run()
    assert legs.wire is None and "no direct lane ['p2', 'p3']" in legs.why and not legs.credit
    assert all(d.taker is None for d in legs.d) and all(not g.parcels for g in legs.givers)


def test_the_weights_of_group_d_begin_at_once(tmp_path, monkeypatch, caplog):
    """The driver's work for the places, and every look at them, is done beside the leg: it goes on while the pool still sleeps, and meets the pool again where it needs it itself."""
    caplog.set_level("INFO")
    legs, gate, here = Legs(tmp_path, monkeypatch, THREE), threading.Event(), threading.Barrier(3)
    for wu in legs.q:
        wu.memory_saver_adapter = NS(resume_rc=lambda tag, real=wu.memory_saver_adapter.resume_rc: real(tag) if gate.wait(20) else 1)

    def taken(wu):
        taker, mem = wu.scheduler._direct_taker, legs.d_mem[wu._pdflip_rank()]
        assert DL.submitted(wu) == [DH.TAG] and not taker.placed.is_set() and not any(a.active for a in mem.alloc.values())
        here.wait(20)
        threading.Timer(0.3, gate.set).start()
    legs.run(taken=taken)
    assert not any(d.taker.why for d in legs.d)
    legs.check("b", legs.ask("b"))
    said = [r.getMessage() for r in caplog.records if " tables lie in " in r.getMessage()]
    assert len(said) == 3 and all(re.search(r"^PDFLIP-DIRECT rank \d: \d+ rows from row [01] and 3 states: .* tables lie in \d+ pieces$", x) for x in said), said


@pytest.mark.parametrize("on", [True, False])
def test_switched_off_the_weights_begin_when_all_of_it_is_over(tmp_path, monkeypatch, on):
    """Each side for itself: group D has its places before its first piece, and group P's first piece waits for every parcel."""
    monkeypatch.setenv("FLLIPER_PDFLIP_DIRECT_BESIDE", str(int(on)))
    legs, seen, gate = Legs(tmp_path, monkeypatch, ONE), [], threading.Event()
    legs.run(taken=lambda wu: seen.append(wu.scheduler._direct_taker.placed.is_set()))
    assert len(seen) == 3 and (on or all(seen))
    legs.check("a", legs.ask("a"))
    wu, began = legs.p[0], []
    wu.scheduler._direct_giver = NS(stage=0, send=lambda *_a: {"bytes": 3, "ms": 1.0, "why": [], "x": gate.wait(20)}, free=lambda: None)
    DL.give(wu, NS(epoch="18.1", direct={"sheet": legs.wire}), None)
    first = threading.Thread(target=lambda: began.append(DL.given_first(wu)))
    first.start()
    first.join(0.3)
    assert first.is_alive() == (not on)
    gate.set()
    first.join(20)
    assert DL.given_all(wu) is on and began == [None]
    DL.given_first(wu)


def test_switched_off_the_states_are_mapped_in_pieces(tmp_path, monkeypatch, caplog):
    caplog.set_level("INFO")
    monkeypatch.setenv("FLLIPER_PDFLIP_WAKE_STATES_WHOLE", "0")
    legs = Legs(tmp_path, monkeypatch, THREE)
    legs.run()
    assert sum("of the states' among them" in r.getMessage() for r in caplog.records) == 3
    legs.check("a", legs.ask("a"))


def test_where_a_card_has_no_room_for_the_states_in_one_piece_it_says_so(tmp_path, monkeypatch, caplog):
    caplog.set_level("INFO")
    legs = Legs(tmp_path, monkeypatch, THREE)
    monkeypatch.setattr(DL.WR, "spare", lambda wu, *_a, **_k: 0 if wu._pdflip_rank() == 1 else 1 << 30)
    legs.run()
    assert not any(d.taker.why for d in legs.d)
    cut = {r: f"rank {r}: " for r in range(3)}
    said = {r: next(x.getMessage() for x in caplog.records if cut[r] in x.getMessage() and " tables lie in " in x.getMessage()) for r in range(3)}
    assert re.search(r" pieces, [12] of the states' among them, which had no room in one$", said[1]) and said[0].endswith("pieces") and said[2].endswith("pieces")
    n = {r: int(re.search(r"lie in (\d+) pieces", said[r])[1]) for r in range(3)}
    assert n[1] > n[2] + 10
    legs.check("a", legs.ask("a"))


def test_a_lane_of_the_weights_waits_for_what_goes_first_on_it_and_for_nothing_else(tmp_path, monkeypatch, caplog):
    caplog.set_level("INFO")
    legs = Legs(tmp_path, monkeypatch, ONE)
    legs.run()
    wu, gate, passed = legs.p[0], {x: threading.Event() for x in (1, 2, "own")}, []
    g = wu.scheduler._direct_giver = legs.givers[0]
    monkeypatch.setattr(DL, "_carry", lambda *_a, **_k: lambda s, r, pieces, failed: gate[r].wait(20))
    monkeypatch.setattr(b1, "take_flag", lambda *_a, **_k: gate["own"].wait(20) or None)
    DL.give(wu, NS(epoch="18.1", direct={"sheet": legs.wire}), None)
    assert list(g.over) == [1, 2]

    def weights(lane):
        DL.lane_over(wu, lane)
        passed.append(lane)
    waiting = {k: threading.Thread(target=weights, args=(k,)) for k in (0, 1)}
    for t in waiting.values():
        t.start()
    DL.lane_over(wu, 4)                                                 # no lane of this stage
    waiting[1].join(0.2)
    assert not passed
    gate[2].set()
    waiting[1].join(20)
    assert passed == [1] and waiting[0].is_alive(), "each lane has its own order, and the piece that stays on the card holds none"
    gate[1].set()
    waiting[0].join(20)
    DL.lane_over(wu, 0)
    assert passed == [1, 0] and wu.scheduler._direct_giving.thread.is_alive()
    gate["own"].set()
    assert DL.given_all(wu) is True and DL.given_all(wu) is False
    DL.lane_over(wu, 1)
    assert [bool(re.search(rf"lane p{k}: the weights waited [\d.]+ ms for it", caplog.text)) for k in (0, 1, 4)] == [True, True, False]


@pytest.mark.parametrize("lanes, asked", [(None, ["all"]), ("diag", []), (1, [1])])
def test_a_piece_of_the_weights_asks_for_its_own_lane(monkeypatch, lanes, asked):
    """The depositor's one door for a tag: a worker of a lane, the on-card lane on the leg's thread, or all of them where the lanes are not told apart. What a lane has no piece of asks for nothing."""
    from flliper.srt.pdflip import weight_exchange as wx
    from flliper.srt.pdflip import weight_exchange_region as xr
    from flliper.srt.pdflip import xchg_bounce as xb

    order, piece = [], lambda tag, dst: NS(tag=tag, src_rank=0, dst_rank=dst, kind=wx.FLAT)  # noqa: E731
    monkeypatch.setenv(xr.ENV_REGION_BOOT, "1")
    monkeypatch.setattr(wx, "exchange_armed", lambda: True)
    monkeypatch.setattr(wx, "leg_enabled", lambda *_a: True)
    monkeypatch.setattr(xb, "read_published_terms", lambda: NS())
    monkeypatch.setattr(DL, "given_all", lambda _wu, _tag: order.append("all"))
    monkeypatch.setattr(DL, "lane_over", lambda _wu, lane, _tag: order.append(lane))
    nothing = lambda *_a, **_k: None  # noqa: E731
    wu = updater(_pdflip_group_name=lambda: "P", _pdflip_rank=lambda: 0, _pdflip_device_index=lambda: 0, _pdflip_tag_resident_bytes=lambda _tag: 1, _pdflip_xchg_wake_source_gap=nothing,
                 _pdflip_shadow_plan=lambda *_a, **_k: (NS(descs=[piece("w0", 0), piece("w0", 2), piece("w1", 1)]), ""), _pdflip_xchg_device_ops=nothing, _pdflip_shadow_region=nothing,
                 _pdflip_xchg_sems=nothing, _pdflip_xchg_bounce_leg=lambda **kw: order.append([(d.tag, d.dst_rank) for d in kw["descs"]]))
    wu._pdflip_xchg_deposit_before_sleep(flip_index=3, tag="w0", lanes=lanes)
    assert order == [*asked, [("w0", r) for r in (0, 2) if lanes is None or r == {"diag": 0, 1: 2}[lanes]]]
    order.clear()
    wu._pdflip_xchg_deposit_before_sleep(flip_index=3, tag="w1", lanes=lanes)
    assert order == ([] if lanes is not None else ["all", [("w1", 1)]])


def test_the_leg_gives_nothing_more_before_the_parcels_are_over():
    """The order of the steps in the sleeper's leg: the parcels go out at its beginning, no piece of the weights stands behind all of them, and the word that this rank gives nothing more does."""
    import ast
    import inspect
    import textwrap

    from flliper.srt.managers.scheduler_components.weight_updater import SchedulerWeightUpdaterManager as M

    tree = ast.parse(textwrap.dedent(inspect.getsource(M.release_memory_occupation)))
    at = lambda what: [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Call) and ast.unparse(n.func) == what]  # noqa: E731
    (give,), (begin,), (all_,), (over,), (first,) = (at(x) for x in ("_direct_w.give", "_direct_w.given_first", "_direct_w.given_all", "credit.leg_complete", "self._pdflip_xchg_deposit_before_sleep"))
    assert give < begin < first < all_ < over
    tree = ast.parse(textwrap.dedent(inspect.getsource(M.resume_memory_occupation)))
    (take,), (first,), (gone,), fence = at("_direct_w.take"), at("pdflip_tms_resume"), at("_wake_room.over"), at("self._pdflip_group_fence")
    assert take < first < gone < fence[-1], "what was taken early is in the book until the leg is over"
    (wait,), read = at("_direct_k.missing"), at("self._pdflip_free_bytes")
    assert read and wait < min(read), "the card's free bytes are read behind what still maps the first pages of the pool"


def test_a_lane_that_nobody_runs_holds_no_piece_of_the_weights(tmp_path, monkeypatch):
    legs = Legs(tmp_path, monkeypatch, ONE)
    legs.run()
    wu = legs.p[0]

    def broken(*_a, **_k):
        raise RuntimeError("no thread")
    wu.scheduler._direct_giver = NS(stage=0, send=broken, free=lambda: None, over={})
    DL.give(wu, NS(epoch="18.1", direct={"sheet": legs.wire}), None)
    DL.lane_over(wu, 0)
    DL.lane_over(wu, 1)
    with pytest.raises(RuntimeError, match="no thread"):
        DL.given_all(wu)


def ms_hidden(credit):
    from flliper.srt.managers.pdflip_memory_saver import not_yet_taken

    return not_yet_taken(credit.read())


@pytest.mark.parametrize("line", ["the reserve", "the corridor's floor"])
@pytest.mark.parametrize("room", ["enough beside them", "only without them", "not even then"])
def test_a_staging_of_the_weights_waits_for_the_parcels_only_where_the_room_is_short(tmp_path, monkeypatch, room, line):
    """The on-card lane stages its piece beside the parcels. It takes no more than the card has beside them, what is kept free and what the waking rank was promised."""
    from flliper.srt.managers.pdflip_memory_saver import VramCredit

    monkeypatch.setattr(DL.WR, "line", lambda _wu: 100 if line == "the reserve" else None)
    wu, credit, gate = updater(), VramCredit("card", credit_dir=str(tmp_path)), threading.Event()
    credit.begin_leg("7")
    post = credit.hold("rows:P", 400, epoch="7")
    post.live()
    free = [{"enough beside them": 1100, "only without them": 1099, "not even then": 699}[room]]

    def parcels():
        assert gate.wait(20)
        post()
        free[0] += 400
    t = threading.Thread(target=parcels, daemon=True)
    has(wu, _pdflip_rank=lambda: 0, _pdflip_free_bytes=lambda: free[0], _pdflip_corridor_floor_bytes=lambda: 100 if line != "the reserve" else 10 ** 6)
    wu.scheduler, wu._pdflip_leg_credit = NS(_direct_giving=DL._Giving(t, [], {})), credit
    t.start()
    got, charge = [], wu._pdflip_stage_charge()
    lane = threading.Thread(target=lambda: got.append(charge(1000)))
    lane.start()
    lane.join(0.3)
    assert lane.is_alive() == (room != "enough beside them")
    assert credit.read().get("staging_waits", 0) == (0 if room == "enough beside them" else 1000), "meanwhile the waking group leaves its bytes alone"
    if room == "enough beside them":
        assert credit.read()["staged_bytes"] == 1400 and ms_hidden(credit) == 1000
    gate.set()
    lane.join(20)
    t.join(20)
    if room == "not even then":
        assert got == [None] and not credit.read()["staged_bytes"]
        return
    got[0].live()
    assert credit.read()["staged_bytes"] == credit.read()["live_bytes"] == 1000
    got[0]()
    assert credit.read()["staged_bytes"] == 0


def test_what_is_taken_beside_the_weights_stands_in_the_cards_book(tmp_path, monkeypatch):
    """The parcels from before the first one until the last one is gone, the places from before the leg's first piece until they are mapped, on every card; whichever of the two processes opens the
    record. Nothing of it is left behind."""
    from flliper.srt.managers import pdflip_memory_saver as ms

    legs, hold, seen, had = Legs(tmp_path, monkeypatch, THREE), ms.VramCredit.hold, [], []
    legs.book = [ms.VramCredit(f"card{r}", credit_dir=str(tmp_path / "book")) for r in range(3)]

    def held(self, name, n, *, epoch):
        post = hold(self, name, n, epoch=epoch)
        seen.append((legs.book.index(self), name, n, sum(p["bytes"] for ps in legs.givers[legs.book.index(self)].parcels.values() for p in ps), ms.not_yet_taken(self.read()) >= n))
        return post
    monkeypatch.setattr(ms.VramCredit, "hold", held)
    for wu in legs.q:
        def mapped(tag, wu=wu, real=wu.memory_saver_adapter.resume_rc):
            r = wu._pdflip_rank()
            had.append((r, dict(legs.book[r].read()["posts"])["kv_direct:D"]))
            return real(tag)
        wu.memory_saver_adapter = NS(resume_rc=mapped)
    legs.run()
    assert not any(d.taker.why for d in legs.d)
    parcels = {r: g["bytes"] for r, g in enumerate(legs.wire["givers"])}
    assert sorted(x[:3] for x in seen if x[1] == "kv_direct:P") == [(r, "kv_direct:P", parcels[r]) for r in range(3)] and all(x[4] for x in seen)
    assert not any(x[3] for x in seen if x[1] == "kv_direct:P"), "booked behind the first parcel"
    places = {x[0]: x[2] for x in seen if x[1] == "kv_direct:D"}
    assert sorted(had) == [(r, [places[r], 0]) for r in range(3)] and all(places.values()), "booked, and not yet taken, when the driver is asked for them"
    assert {r: posts.get("kv_direct:D") for r, posts in legs.stood.items()} == {r: [places[r], places[r]] for r in range(3)}, "and there until the leg is over"
    for book in legs.book:
        state = book.read()
        assert state["epoch"] == "17.7" and not state["posts"] and [state[k] for k in ("staged_bytes", "live_bytes", "overdraw_bytes", "consumed_bytes")] == [0] * 4


def test_without_room_the_book_is_as_before(tmp_path, monkeypatch):
    """A rank that refuses gives back what it had promised itself, and a stage whose parcels do not fit as well."""
    from flliper.srt.managers import pdflip_memory_saver as ms

    legs = Legs(tmp_path, monkeypatch, THREE)
    legs.book = [ms.VramCredit(f"card{r}", credit_dir=str(tmp_path / "book")) for r in range(3)]
    legs.q[2].memory_saver_adapter = NS(resume_rc=lambda _tag: 2)
    legs.run()
    assert "the driver says 2" in legs.d[2].taker.why
    assert all(not b.read().get("posts") and not b.read().get("staged_bytes") for b in legs.book)
    legs = Legs(tmp_path, monkeypatch, THREE)
    legs.book = [ms.VramCredit(f"card{r}b", credit_dir=str(tmp_path / "book")) for r in range(3)]
    has(legs.p[1], _pdflip_free_bytes=lambda: 0)
    legs.run()
    assert legs.wire is None and legs.why.startswith("no room on a card: ") and "do not fit beside what stays free" in legs.why and all(not b.read().get("posts") and not b.read().get("staged_bytes") for b in legs.book)


def test_group_p_takes_its_stack_reservation_at_the_beginning_of_its_leg(tmp_path, monkeypatch):
    """It has the front's word of what group D gives up beside it on this card."""
    from flliper.srt.pdflip.sleep_lmem import LmemPark

    legs, back = Legs(tmp_path, monkeypatch, ONE), []
    wu, size = legs.p[1], 1024 * 512
    wu._pdflip_lmem_park = LmemPark(saved_stack_bytes=1024, parked_stack_bytes=0, threads=512)
    has(wu, _pdflip_restore_lmem_at_wake=lambda: back.append(1), _pdflip_free_bytes=lambda: size + 700 - 400 + 700 - 1)
    monkeypatch.setattr(DL, "_weights", lambda _wu: {"w0": 700, "w1": 700})
    beside = [{}, {"w0": 400, "w1": 0}, {}]                               # w1 comes while w0 is still there: 300 more for w0 and 700 for w1
    assert DH.walk(beside[1], {"w0": 700, "w1": 700}) == 1400
    DL.take(wu, NS(epoch="19.0", direct={"beside": beside}))
    assert not back
    has(wu, _pdflip_free_bytes=lambda: size + 1400)
    DL.take(wu, NS(epoch="19.0", direct={"beside": beside}))
    assert back == [1] and DL._of(wu.scheduler, "_direct_taker") is None
    DL.take(wu, NS(epoch="19.0", direct={"beside": [1]}))                 # a word nobody understands costs nothing


@pytest.mark.parametrize("fails", [False, True])
def test_the_weights_wait_for_the_parcels_and_hear_what_went_wrong(tmp_path, monkeypatch, fails):
    legs = Legs(tmp_path, monkeypatch, ONE)
    legs.run()
    wu, gate, heard = legs.p[0], threading.Event(), []

    def send(_sheet, _carry, _own_done, _turn_s):
        assert gate.wait(20)
        if fails:
            raise DH.Refused("a lane is gone")
        return {"bytes": 3, "ms": 1.0, "why": []}

    def weights():
        try:
            heard.append(DL.given_all(wu))
        except DH.Refused as exc:
            heard.append(str(exc))
    wu.scheduler._direct_giver = NS(stage=0, send=send, free=lambda: None)
    DL.give(wu, NS(epoch="18.1", direct={"sheet": legs.wire}), None)
    first = threading.Thread(target=weights)
    first.start()
    first.join(0.3)
    assert first.is_alive() and not heard, "the first piece of the weights did not wait"
    gate.set()
    first.join(20)
    assert heard == (["a lane is gone"] if fails else [True])
    assert DL.given_all(wu) is False                                    # once a change


def test_what_a_change_leaves_behind_is_never_looked_for_where_it_cannot_stand():
    assert DL._of(None, "_direct_giving") is None and DL._of(NS(), "_direct_giving") is None
    with pytest.raises(TypeError):
        DL._of(updater(), "_direct_giving")


@pytest.mark.parametrize("where, on", [("put_last", (0, 1, 2)), ("put_last", (1,)), ("watch", (2,)), ("clear", (0, 1, 2)), ("clear", (1,))])
def test_what_goes_wrong_costs_the_direct_way_and_nothing_else(tmp_path, monkeypatch, caplog, where, on):
    """On all ranks or on one of them alone: the wake goes on, every rank has the same free list as without the direct way, and says what came out of RAM."""
    legs = Legs(tmp_path, monkeypatch, THREE)

    def broken(*_a, **_k):
        raise RuntimeError("broken")

    def breaks(wu):
        d = legs.d[wu._pdflip_rank()]
        if wu._pdflip_rank() in on:
            if where == "clear":                                       # before settle: the updater's own way out is the full flush
                monkeypatch.setattr(wu.scheduler.req_to_token_pool, "clear", broken)
                has(wu, _l15_wake_hold_signal=lambda: (None, None, 0, False))
                wu.flush_cache = lambda: bool(d.rows_of.clear() or d.states_of.clear() or DL.settle(wu) == (0, set()))
            else:
                monkeypatch.setattr(d.rows_of if where == "put_last" else d.states_of, where, broken)
    legs.run(mapped=breaks)
    fresh = [PagedTokenToKVPoolAllocator(D_ROWS, 1, torch.float16, "cpu", None, False) for _ in legs.d]
    for d, a in zip(legs.d, fresh):
        TPL.arm_on_allocator(a, TPL.PlacementSpec.from_json(PLACEMENT))
        assert torch.equal(d.rows_of.free_pages, a.free_pages) and d.rows_of.drawn is None and d.states_of.drawn is None
        assert d.taker.why and (where == "clear" and d.r in on or not any(bool(t.any()) for t in (d.store.states.temporal, *d.store.states.conv)))
    assert legs.ask("a") == [None] * 3 and [d.taker.count["arena"] for d in legs.d] == [211] * 3
    assert sum("come out of the host's RAM" in r.getMessage() for r in caplog.records) == 3


def test_every_rank_says_at_its_first_sleep_whether_it_is_ready(tmp_path, monkeypatch, caplog):
    """The first sleep of either group is before the server is ready: what stands in the way is seen there, all of it in one line, and not at the first change that needs it."""
    caplog.set_level("INFO")
    legs = Legs(tmp_path, monkeypatch, ONE)
    kv = ["kv_cache"]

    def said():
        got = sorted(r.getMessage() for r in caplog.records if "ready for the direct way" in r.getMessage().lower())
        caplog.clear()
        return got
    words = [DL.given(wu, kv) for wu in legs.q]
    for wu in legs.p:
        del wu.scheduler._direct_giver                                  # nothing has been read yet
        assert DL.given(wu, kv) is None
    assert said() == [f"PDFLIP-DIRECT rank {r} of group {g} is ready for the direct way" for r in range(3) for g in "DP"] and all(w["rank"] == r for r, w in enumerate(words))
    assert [DL.given(wu, kv) for wu in legs.q] == words and not said()                       # once
    DL._LOOKED.clear()
    wu = legs.q[1]
    wu._pdflip_bar1.recv.pop("p0")
    monkeypatch.setattr(DH.RowOrder, "of", lambda _rows: (_ for _ in ()).throw(DH.Refused("no owner vector")))
    phys = wu.scheduler.req_to_token_pool.mamba_pool._intermediate_conv_window_phys
    phys.append(phys[0][:, 1:])                                          # bytes shared in part
    assert DL.given(wu, kv) is None
    line, = said()
    assert "rank 1 of group D is NOT READY" in line and "no direct lane ['p0']" in line and "whose rows they are: no owner vector" in line and "the pool's memory: one memory is named twice" in line
    monkeypatch.setenv("FLLIPER_PDFLIP_DIRECT_HANDOVER", "0")
    DL._LOOKED.clear()
    assert DL.given(legs.q[0], kv) is None and not said()                # a model without this way


DEAD, ORDINARY = "CUDA error: an illegal memory access was encountered", "CUDA error: invalid argument"


@pytest.fixture
def context():
    from flliper.srt.distributed.device_communicators import barlink_abort_gate as gate

    gate.clear_poison_record()
    yield gate.poison_record
    gate.clear_poison_record()


@pytest.mark.parametrize("error", [DEAD, ORDINARY], ids=["the context is gone", "an ordinary error"])
@pytest.mark.parametrize("where, said", [
    ("a copy on a lane", "bar1_lanes, lane p"), ("a wait on a lane", "bar1_lanes, lane p"), ("a sample of a lane", "bar1_lanes, a sample of lane p"),
    ("the check of a sample", "bar1_lanes, the tag of lane p"),
    ("the last wait of a lane", "bar1_lanes, the last wait of lane p"), ("a lane's state", " -> rank 1"),
    ("the parcel on the card", ", the parcel on this card"), ("collect", " collect"), ("pack", " stage 1 pack"), ("take", " rank 1 take"), ("the places", " rank 1, the places"),
    ("settle", " rank 1 settle")])
def test_only_an_error_that_kills_the_context_costs_more_than_the_direct_way(tmp_path, monkeypatch, context, where, said, error):
    """Every handler of the direct way goes on behind an error. A rank whose CUDA context is gone has noted it there, by the place, and votes against its leg."""
    legs, hit = Legs(tmp_path, monkeypatch, THREE), []

    def broken(*_a, **_k):
        hit.append(1)
        raise RuntimeError(error)

    def on(ops, name, caller):
        real = getattr(ops, name)
        monkeypatch.setattr(ops, name, lambda *a, **k: broken() if not hit and sys._getframe(1).f_code.co_name == caller else real(*a, **k))
    if where == "a copy on a lane":
        on(legs.ops, "memcpy_async", "guarded")
    elif where == "a wait on a lane":
        on(legs.ops, "synchronize", "timed_sync")
    elif where == "a sample of a lane":
        on(legs.ops, "synchronize", "_read_dev")
    elif where == "the check of a sample":
        monkeypatch.setattr(b1, "integrity_verify", lambda *a, _real=b1.integrity_verify: broken() if not hit else _real(*a))
    elif where == "the last wait of a lane":
        on(legs.ops, "synchronize", "_run_bar1_tag")
    elif where == "a lane's state":
        monkeypatch.setattr(legs.q[1]._pdflip_bar1, "lane_mode", broken)
    elif where == "the parcel on the card":
        on(legs.ops, "ipc_open_handle", "_own")
    elif where == "collect":
        monkeypatch.setattr(DH.Store, "of", broken)
        DL.want(NS(), ["a"])
        DL.collect(NS(tree_cache=None))
    elif where == "pack":
        monkeypatch.setattr(legs.givers[1], "pack", broken)
    elif where == "settle":
        monkeypatch.setattr(legs.d[1].rows_of, "put_last", broken)
    elif where == "take":
        monkeypatch.setattr(DL._Places, "plan", lambda places, _real=DL._Places.plan: broken() if places.taker.rank == 1 else _real(places))
    else:
        real = DH.Taker.find
        monkeypatch.setattr(DH.Taker, "find", lambda t, *a: broken() if t.rank == 1 else real(t, *a))
    if where != "collect":
        monkeypatch.setattr(DL, "BUDGET_S", 0.5)
        legs.run()
    first, votes, wu = context(), [], legs.q[1]
    assert hit
    has(wu, _pdflip_group_fence_impl=lambda _what, **kw: votes.append((kw["ok"], kw["failure"])) or {"ms": 1})
    if error is ORDINARY:
        assert first is None and wu._pdflip_group_fence("resume") == {"ms": 1} and votes == [(True, "")]
        return
    assert said in first["source"] and first["error"] == DEAD
    with pytest.raises(RuntimeError, match="the CUDA context of this rank is gone, first seen at .*illegal memory access"):
        wu._pdflip_group_fence("resume")
    assert [ok for ok, _why in votes] == [False] and first["source"] in votes[0][1] and wu.pdflip_fence_raised, "it votes, once, and the leg's end does not ask again"


@pytest.mark.parametrize("error", [DEAD, ORDINARY], ids=["the context is gone", "an ordinary error"])
@pytest.mark.parametrize("leg", ["release", "resume"])
def test_a_rank_whose_context_is_gone_begins_no_other_change(context, leg, error):
    """By no way, the one over the host's RAM neither: at the head of both legs, before anything is touched. The group hears it."""
    from flliper.srt.distributed.device_communicators.barlink_abort_gate import note_poison

    note_poison("lane p0", RuntimeError(error))
    asked, heard = [], []
    wu = updater(_pdflip_leg_replay=lambda op, _req: asked.append(op) or "answered", _pdflip_leg_failed=lambda _what, exc: heard.append(str(exc)))
    begin = lambda: getattr(wu, f"{leg}_memory_occupation")(NS(epoch="18.2", tags=["weights_0"]))      # noqa: E731
    if error is ORDINARY:
        assert begin() == "answered" and asked == [leg] and not heard
        return
    with pytest.raises(RuntimeError, match="the CUDA context of this rank is gone, first seen at lane p0"):
        begin()
    assert not asked and len(heard) == 1
    wu._pdflip_raise_pending_seam_refusal(join=False)                    # the idle loop is not where a change begins


def test_a_pool_that_is_unmapped_again_has_nothing_to_offer(tmp_path, monkeypatch):
    legs = Legs(tmp_path, monkeypatch, ONE)
    legs.run()
    DL.unmapped(legs.q[0])
    assert legs.d[0].taker.offer("a", 211, 211, "/x") is None and "unmapped" in legs.d[0].taker.why
    DL.unmapped(NS(scheduler=None))


def test_the_packing_is_tried_out_before_anyone_needs_it(tmp_path, monkeypatch, caplog):
    """At the first sleep of each stage of group P, once a process, with nothing of any conversation; the pool, the slots and the change behind it know nothing of it."""
    caplog.set_level("INFO")
    monkeypatch.setattr(DL, "_TRIED", {})
    legs = Legs(tmp_path, monkeypatch, THREE)
    held = lambda g: [t.contiguous().view(torch.uint8).clone() for t in (*g.store.k, *g.store.v, g.store.states.temporal, *g.store.states.conv)]  # noqa: E731
    real, made, was = [wu.scheduler._direct_giver for wu in legs.p], [], [held(g) for g in legs.givers]
    malloc = Ops.raw_malloc
    monkeypatch.setattr(Ops, "raw_malloc", lambda self, device, n: made.append(malloc(self, device, n)) or made[-1])
    for wu in legs.p:
        del wu.scheduler._direct_giver
        for _ in range(2):
            DL.pack(wu, NS(epoch=None, direct=None))
        assert DL._of(wu.scheduler, "_direct_giver") is None
    said = [r.getMessage() for r in caplog.records if "tried out" in r.getMessage()]
    assert len(said) == 3 and all(f"stage {s}: the packing was tried out, 64 rows and a state in" in x for s, x in enumerate(said))
    assert len(made) == 9 and not [p for p in made if p in Ops.raw] and not any(o.mod == 32 for o in DH._OWNERS)
    for g, before in zip(legs.givers, was):
        assert all(torch.equal(a, b) for a, b in zip(before, held(g)))
    for wu, g in zip(legs.p, real):
        wu.scheduler._direct_giver = g
    legs.run()
    legs.check("c", legs.ask("c"))
    for wu in legs.q:                                                    # group D packs nothing, and neither does a stage without the way
        DL._try_out(wu)
    monkeypatch.setattr(DL, "_TRIED", {})
    monkeypatch.setattr(legs.givers[0].store, "layout", {"L": 1, "t_ext": [(0, 8)], "c_ext": [[(8, 8)]]})
    caplog.clear()
    DL._try_out(legs.p[0])                                               # what fails there is said, and stops nothing
    assert [r.levelname for r in caplog.records if "the packing was tried out and fails" in r.getMessage()] == ["ERROR"]
    monkeypatch.setenv("FLLIPER_PDFLIP_DIRECT_HANDOVER", "0")
    DL._try_out(legs.p[1])
    assert list(DL._TRIED) == [0] and DL._TRIED[0]


def test_steps_without_a_change_do_nothing():
    wu = NS(scheduler=NS(), _pdflip_group_name=lambda: "P")
    req = NS(epoch="1.2", direct=None)
    DL.pack(wu, req)
    DL.pool_gone(wu)
    DL.give(wu, req, None)
    DL.given_all(wu)
    DL.take(wu, req)
    DL.spare(wu.scheduler)
    DL.agreed(wu)
    DL.left(wu)
    assert DL.submitted(wu) == [] and DL.given(wu, ["kv_cache"]) is None and DL.missing(wu) is None and DL.arrived(wu) == "" and DL.settle(wu) == (0, set())
    for sched in (None, NS()):
        assert DL.missing(NS(scheduler=sched)) is None and DL.arrived(NS(scheduler=sched)) == "" and DL.given(NS(scheduler=sched), ["w0"]) is None


# ---------------------------------------------------------------------------------------------------------------------------------------------------
# the pieces of the server it leans on
# ---------------------------------------------------------------------------------------------------------------------------------------------------
_CLASSES = {}


def _names(cls):
    """What an object of this class has: its class' names, and whatever its own methods set on it."""
    import ast
    import sys

    out = set(dir(cls)) | set(getattr(cls, "__dataclass_fields__", ()))
    for c in cls.__mro__:
        if c.__module__.startswith("flliper") and c.__name__ == c.__qualname__:
            path = sys.modules[c.__module__].__file__
            if path not in _CLASSES:
                _CLASSES[path] = {n.name: n for n in ast.parse(Path(path).read_text(encoding="utf-8")).body if isinstance(n, ast.ClassDef)}
            for n in ast.walk(_CLASSES[path][c.__name__]):
                if isinstance(n, ast.Attribute) and isinstance(n.ctx, ast.Store) and isinstance(n.value, ast.Name) and n.value.id == "self":
                    out.add(n.attr)
    return out


def _asked(module):
    """(line, of whom, what) of every attribute in the module's source and of every one that is asked for by its name; ``of whom`` is the last name before it."""
    import ast
    import inspect

    def whose(x):
        if isinstance(x, ast.Call) and len(x.args) > 1 and isinstance(x.args[1], ast.Constant):
            return x.args[1].value                                      # getattr(getattr(a, "b", None), "c", None)
        return x.id if isinstance(x, ast.Name) else getattr(x, "attr", None)
    for n in ast.walk(ast.parse(inspect.getsource(module))):
        if isinstance(n, ast.Attribute):
            yield n.lineno, whose(n.value), n.attr
        elif isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in ("getattr", "_of") and isinstance(n.args[1], ast.Constant):
            yield n.lineno, whose(n.args[0]), n.args[1].value


def test_everything_the_direct_way_asks_of_the_server_is_there():
    """Whatever it reads, sets or calls on an object of the server exists in the class this object has in the 27B's two groups. A stand-in cannot say that."""
    from flliper.srt.distributed.parallel_state_wrapper import ParallelState
    from flliper.srt.managers.scheduler import Scheduler
    from flliper.srt.managers.scheduler_components.weight_updater import SchedulerWeightUpdaterManager
    from flliper.srt.managers.tp_worker import TpModelWorker
    from flliper.srt.mem_cache.hybrid_cache.hybrid_cache_controller import HybridCacheController
    from flliper.srt.mem_cache.memory_pool import HybridLinearKVPool, HybridReqToTokenPool, MambaPool, MHATokenToKVPool
    from flliper.srt.mem_cache.pool_host.arena_mamba_pool import ArenaMambaPoolHost
    from flliper.srt.mem_cache.pool_host.arena_pool import ArenaMHAHostPool
    from flliper.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
    from flliper.srt.model_executor.model_runner import ModelRunner
    from flliper.srt.pdflip.weight_exchange_transport import CudartDeviceOps
    from flliper.srt.speculative.dflash_worker_v2 import DFlashWorkerV2

    real = {"wu": [SchedulerWeightUpdaterManager], "tree_cache": [UnifiedRadixCache], "cache_controller": [HybridCacheController], "mamba_pool": [MambaPool],
            "req_to_token_pool": [HybridReqToTokenPool], "lanes": [b1.Bar1Lanes], "ops": [CudartDeviceOps]}
    real.update(sched=[Scheduler], scheduler=[Scheduler], tree=[UnifiedRadixCache], _pdflip_bar1=[b1.Bar1Lanes])
    real.update({name: [PagedTokenToKVPoolAllocator, TokenToKVPoolAllocator] for name in ("rows_of", "allocator")})
    real.update(states_of=[MambaSlotAllocator], tp_worker=[TpModelWorker], draft_worker=[DFlashWorkerV2], model_runner=[ModelRunner], draft_model_runner=[ModelRunner], ps=[ParallelState],
                pool=[HybridLinearKVPool], inner=[MHATokenToKVPool], host=[ArenaMambaPoolHost], states=[MambaPool.State], ram_kv=[ArenaMHAHostPool], ram_states=[ArenaMambaPoolHost])
    names, asked, missing = {}, set(), []
    for module in (DH, DL):
        for line, of, what in _asked(module):
            for cls in real.get(of, ()):
                asked.add((of, what))
                own_mark = what.startswith("_direct_") and "__slots__" not in vars(cls)
                if not own_mark and what not in names.setdefault(cls, _names(cls)):
                    missing.append(f"{module.__name__}:{line} {of}.{what} is not in {cls.__name__}")
    assert not missing, missing
    assert set(real) - {of for of, _what in asked} == set(), "a name that nobody asks any more"
    assert {("draft_worker", "draft_model_runner"), ("draft_model_runner", "token_to_kv_pool"), ("host", "_layout"), ("ps", "pp_rank"),
            ("mamba_pool", "_intermediate_conv_window_phys"), ("pool", "full_attention_layer_id_mapping")} <= asked


def _token(n):
    return TokenToKVPoolAllocator(n, torch.float16, "cpu", None, False)


def _paged(n, page=1):
    return PagedTokenToKVPoolAllocator(n, page, torch.float16, "cpu", None, False)


@pytest.mark.parametrize("make", [_token, _paged])
def test_the_allocators_note_what_they_give_out(make):
    a = make(40)
    assert a.drawn is None
    first = a.alloc(4)
    assert a.drawn is None and first.tolist() == [1, 2, 3, 4]
    a.put_last(torch.tensor([9, 7]))
    assert a.free_pages.tolist()[-2:] == [9, 7] and sorted(a.free_pages.tolist()) == list(range(5, 41))
    a.alloc(3)
    assert a.drawn.nonzero().reshape(-1).tolist() == [5, 6, 8]
    a.free(first)
    assert set(first.tolist()) <= set(a.free_pages.tolist())
    assert a.withdraw(torch.tensor([7])).tolist() == [7] and 7 not in a.free_pages.tolist() and bool(a.drawn[7]) and not bool(a.drawn[9])
    a.clear()
    assert a.drawn is None and a.free_pages.tolist() == list(range(1, 41)), "a table of rows that are all free again is nobody's"
    s = MambaSlotAllocator(6, "cpu")
    s.watch()
    s.alloc(2)
    assert s.drawn.nonzero().reshape(-1).tolist() == [1, 2]


def test_the_pool_of_states_is_cleared_around_the_spared_slots(monkeypatch):
    from flliper.srt.mem_cache.memory_pool import MambaPool

    pool = object.__new__(MambaPool)
    pool.device, pool.replayssm_write_pos = "cpu", torch.ones(9)
    pool.mamba_cache = NS(conv=[torch.ones(3, 9, 4)], temporal=torch.ones(3, 9, 5))
    pool.spare_slots = [7, 3, 4]
    pool.reset_state()
    for t in (pool.mamba_cache.conv[0], pool.mamba_cache.temporal):
        assert t.sum(dim=(0, 2)).nonzero().reshape(-1).tolist() == [3, 4, 7]
    assert not bool(pool.replayssm_write_pos.any()) and pool.spare_slots is None
    pool.reset_state()                                                  # once
    assert not bool(pool.mamba_cache.conv[0].any()) and not bool(pool.mamba_cache.temporal.any())


def test_a_flush_that_is_asked_twice_keeps_what_was_noted():
    freed = []
    giver = NS(items=[NS(rid="a")], left=[("b", 0, "not noted")], free=lambda: freed.append(1))
    sched = NS(_direct_giver=giver)
    DL.want(sched, ["a", "b"])
    assert sched._direct_giver is giver and DL._WANTED is None and not freed
    DL.want(sched, ["c"])
    assert not hasattr(sched, "_direct_giver") and DL._WANTED == ["c"] and freed == [1]
    tree = NS(_direct_noted={"x": 1})
    DL._WANTED = None
    states = NS(spare_slots=None)
    sched = NS(tree_cache=tree, req_to_token_pool=NS(mamba_pool=states))
    DL.collect(sched)                                                   # a flush that is no change forgets the notes
    assert not hasattr(tree, "_direct_noted") and states.spare_slots is None
    sched._direct_giver = NS(items=[1], slots=[4, 2])
    DL.collect(sched)                                                   # the sleep's own flush behind the change's
    assert states.spare_slots == [4, 2]


def test_nothing_is_packed_when_the_group_has_computed_since():
    freed = []
    giver = NS(ran=5, stage=1, why="", free=lambda: freed.append(1), pack=lambda *_a: pytest.fail("packed"))
    DL.pack(NS(scheduler=NS(_direct_giver=giver, forward_ct=6)), NS(direct={"takers": [1]}))
    assert "computed since" in giver.why and freed == [1]


def test_every_door_of_the_paged_allocator_notes_what_it_gives_out(monkeypatch):
    from flliper.srt.mem_cache.allocator import paged

    class Kernel:
        def __getitem__(self, _dim):
            return lambda *_a: None
    monkeypatch.setattr(paged, "alloc_extend_kernel", Kernel())
    monkeypatch.setattr(paged, "alloc_decode_kernel", Kernel())
    monkeypatch.setattr(paged, "get_num_new_pages", lambda **_k: 1)
    one, two = torch.tensor([1]), torch.tensor([2])
    doors = {"alloc": lambda a: a.alloc(2), "alloc_extend": lambda a: a.alloc_extend(one, one, one + 2, one + 2, one, 2, num_new_pages=2),
             "alloc_decode": lambda a: a.alloc_decode(two, two, one), "alloc_owner_matched_classes": lambda a: a.alloc_owner_matched_classes(4, [(0, 1), (1, 4)], [1, 2])}
    for name, take in doors.items():
        a = _paged(40)
        a.put_last(torch.tensor([1, 5]))
        before = set(a.free_pages.tolist())
        assert take(a) is not None, name
        gone = before - set(a.free_pages.tolist())
        assert gone and set(a.drawn.nonzero().reshape(-1).tolist()) == gone and (name.endswith("classes") or not gone & {1, 5}), name
        a.clear()
        assert a.drawn is None and int(a.free_pages.numel()) == 40


def test_rows_are_taken_by_name_only_where_a_page_is_a_row():
    a = _paged(40, 4)
    for ask in (a.put_last, a.withdraw):
        with pytest.raises(ValueError, match="a page is one row"):
            ask(torch.tensor([3]))
    assert int(a.free_pages.numel()) == 10 and a.drawn is None


def test_a_load_without_a_copy(monkeypatch, tmp_path, caplog):
    """The rows and the slot leave their lists, the operation is empty, and the node is acknowledged as after any load; the request's own state is copied from
    the node's on the card, each layer before it is said to be there; a load beside it is copied from the host."""
    import contextlib

    from flliper.srt.mem_cache.hybrid_cache import hybrid_cache_controller as hcc

    log = []

    class Producer:
        start_event = finish_event = NS(record=lambda: None, wait=lambda _s: None)

        def complete(self, i):
            log.append(("layer", i))
            own.append(torch.equal(cache.temporal[i, 2], cache.temporal[i, 6]) and torch.equal(cache.conv[0][i, 2], cache.conv[0][i, 6]))
    own, recorded = [], []
    kv = NS(older_than_mine=lambda rows, all_of_them: log.append(("older", rows.tolist(), all_of_them)))
    cache = NS(temporal=torch.arange(60).view(2, 10, 3).clone(), conv=[torch.arange(80).view(2, 10, 4).clone()])
    stream = NS(wait_stream=lambda _s: None)
    monkeypatch.setattr(hcc, "device_module", NS(stream=lambda s: contextlib.nullcontext(s)))
    monkeypatch.setattr(hcc, "consume_gate", lambda *_a, **_k: True)
    ctl = hcc.HybridCacheController.__new__(hcc.HybridCacheController)
    vars(ctl).update(load_queue=[], ack_load_queue=[], load_stream=stream, io_backend="direct", device="cpu", load_fence_stream=None, mem_pool_device=NS(),
                     layer_done_counter=NS(events={0: Producer()}, update_producer=lambda: 0),
                     mem_pool_host=NS(transfer_layer_domain=2, load_to_device_per_layer=lambda _p, h, _d, i, _b, pool_transfers=None: log.append(("copy", i, h.tolist())),
                                      entry_map={"mamba": NS(local_layer=lambda i: i, device_pool=NS(mamba_cache=cache), host_pool="the states' pool"), "kv": NS(host_pool=kv)}),
                     draft_tier_armed=lambda _x: False, _dcp_kv_transfer_pairs=lambda h, d: (h, d),
                     _record_transfer_indices_on_stream=lambda _s, _h, _d, ts=None: recorded.extend(ts or ()),
                     move_hybrid_indices=lambda op: (op.host_indices, op.device_indices, op.pool_transfers))
    state = [NS(name="mamba", host_indices=torch.tensor([5]), device_indices=at) for at in (None, torch.tensor([2]))]
    monkeypatch.setenv("FLLIPER_PDFLIP_SWITCH_FILE", str(tmp_path / "s.json"))
    offer = NS(rid="a", claim=lambda: (torch.tensor([8, 9, 4]), torch.tensor([6])), older=torch.tensor([False, True, True]), compare=lambda h, d, *more: log.append((h.tolist(), d.tolist(), *more)))
    assert ctl.take_over(offer, torch.tensor([1, 2, 3]), 77, state).tolist() == [8, 9, 4] and state[0].device_indices.tolist() == [6]
    assert ctl.start_loading() == 0 and log == [("layer", 0), ("layer", 1)] and ctl.ack_load_queue[0].node_ids == [77]
    assert own == [True, True] and [id(x) for x in recorded] == [id(state[1]), id(state[0])]
    log.clear()
    cache.temporal[:, 6] += 1
    ctl.take_over(offer, torch.tensor([1, 2, 3]), 78, state)
    ctl.load_queue.append(hcc.CacheOperation(torch.tensor([7]), torch.tensor([3]), 79))
    ctl.start_loading()
    assert [x for x in log if x[0] == "copy"] == [("copy", 0, [7]), ("copy", 1, [7])] and ctl.ack_load_queue[1].node_ids == [78, 79]
    assert own == [True] * 4
    log.clear()
    (tmp_path / "s.json").write_text('{"FLLIPER_PDFLIP_DIRECT_CHECK": "1"}')      # what came against what the RAM has: nothing is loaded, and what the RAM has from earlier is known for the next change
    ctl.take_over(offer, torch.tensor([1, 2, 3]), 80, state)
    assert log == [([1, 2, 3], [8, 9, 4], kv, "the states' pool", 5), ("older", [2, 3], True)] and int(ctl.load_queue[-1].host_indices.numel()) == 0
    offer.older = torch.zeros(3, dtype=torch.bool)
    ctl.take_over(offer, torch.tensor([1, 2, 3]), 80, state)
    assert len(log) == 3 and log[2] == log[0]
    offer.compare = lambda *_a: 1 / 0
    assert ctl.take_over(offer, torch.tensor([1, 2, 3]), 81, state).tolist() == [8, 9, 4] and ctl.load_queue[-1].node_ids == [81]
    assert "CHECK ERROR: a could not be compared" in caplog.records[-1].getMessage()


# ---------------------------------------------------------------------------------------------------------------------------------------------------
# the front
# ---------------------------------------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def front(monkeypatch, tmp_path):
    from flliper.srt.pdflip import front as F

    monkeypatch.setenv("FLLIPER_PDFLIP_SWITCH_FILE", str(tmp_path / "switches.json"))
    monkeypatch.setenv("FLLIPER_PDFLIP_DIRECT_HANDOVER", "1")
    monkeypatch.setenv("FLLIPER_PDFLIP_WAKE_READS_FROM", "0")               # (a word of its own to group D, test_the_front_says_to_every_rank_when_...)
    monkeypatch.setattr(F, "_nvml_free", lambda: [])
    f = F.Front(prefill="http://p", decode="http://d", awake="D", tag="t", store_dir="/tmp", prefill_sid=0, decode_sid=0, dc_reserve={}, w_s=45.0,
                weight_chunks=2, flip_min_work_tokens=1, measured_record="", commit="c")
    f.sent, f.stops = [], []
    f.resolve_x_live = lambda: None
    f.do_stop = lambda name, detail: f.stops.append((name, detail))
    f.say = [{"rank": r, "weights": {"weights_0": 5}} for r in range(3)]                      # the first stage's card has room for one of the two
    f.have = [{"stage": s, "items": [{"rid": "a"}, {"rid": "b"}], "crc": 1, "cell": 2, "bytes": 10 ** 6, "why": "", "free": 700, "line": 100, "gives": {}, "stays": {},
               "want": [400, 800 - 300 * s]} for s in range(3)]

    async def rpc(g, path, body, _timeout):
        f.sent.append((g.name, path, dict(body or {})))
        if path == "/flush_cache":
            return 200, "{}"
        out = {"per_tag": {t: [1, 1.0] for t in (body or {}).get("tags", ())}, "critical_path": ""}
        if path == "/release_memory_occupation" and F.KV_TAG in body["tags"]:
            out["direct"] = f.say if g.name == "D" else f.have
        return 200, json.dumps(out)
    f.rpc = rpc
    return f


def _change(f, prompts=()):
    """D -> P, and with these prompts read P -> D; -> what the second change sent."""
    import asyncio

    async def run():
        await f.flip("D", "P")
        for rid in prompts:
            f._ready_for_d.append(NS(rid=rid, fut=None, est_prompt=10, leg1_prompt_tokens=10, leg1_done=True, t_arrive=0.0))
        f.sent.clear()
        await f.flip("P", "D")
    asyncio.run(run())
    assert f.stops == []
    flush = [b for g, p, b in f.sent if p == "/flush_cache"][-1]
    kv = [b for g, p, b in f.sent if p == "/release_memory_occupation" and "kv_cache" in b["tags"]][-1]
    legs = [b for g, p, b in f.sent if p in ("/release_memory_occupation", "/resume_memory_occupation") and any(t.startswith("weights") for t in b["tags"])]
    assert len(legs) == 2
    return flush, kv, legs


def test_the_front_names_the_prompts_and_hands_the_same_sheet_to_both_legs(front, caplog):
    with caplog.at_level("INFO"):
        flush, kv, legs = _change(front, ["a", "b"])
    said = [r.getMessage() for r in caplog.records if r.getMessage().startswith("PDFLIP-DIRECT")]
    assert "1 of 2 conversations go from card to card, 3 MB packed" in said[0] and "ERROR" not in "".join(said)
    assert "1 conversations have no room on the cards beside the others and come out of L2 or L3: card 0 lacks 1 MiB for their places" in said[1] and front.counters["direct_no_room"] == 1
    assert flush == {"pdflip_flip_quiesce": True, "pdflip_handover": ["a", "b"]}
    assert kv["direct"] == {"takers": front.say}
    sheet = {"givers": [{**x, "walk": g["walk"]} for x, g in zip(front.have, legs[0]["direct"]["sheet"]["givers"])], "takers": front.say, "n": 1, "behind": [-1] * 3,
             "lacks": "card 0 lacks 1 MiB for their places"}
    # 200 are over beside the parcels and the places at the beginning, or 195 where the first piece finds its 5 there as well: that much may be taken early on this card
    assert all(700 + 10 ** 6 - 100 - 400 - g["walk"] in (195, 200) for g in sheet["givers"])
    assert legs[0]["direct"] == {"sheet": sheet} and legs[1]["direct"] == {"sheet": sheet, "went_on": ["a", "b"], "no_room": ["b"]}


@pytest.mark.parametrize("who", ["the file", "its own value"])
@pytest.mark.parametrize("direct", [True, False])
def test_the_front_says_to_every_rank_when_the_parked_requests_are_read(front, monkeypatch, tmp_path, who, direct):
    """A collective is in each of these reads, so no rank asks the file itself; with the direct way and without it."""
    monkeypatch.setenv("FLLIPER_PDFLIP_DIRECT_HANDOVER", str(int(direct)))
    monkeypatch.delenv("FLLIPER_PDFLIP_WAKE_READS_FROM")
    got = _change(front, ["a"])[2][1]["direct"]
    assert got["reads_from"] == 3 and bool(got.get("sheet")) == direct
    for n in (2, 0):
        if who == "the file":
            (tmp_path / "switches.json").write_text(json.dumps({"FLLIPER_PDFLIP_WAKE_READS_FROM": n}))
        else:
            monkeypatch.setenv("FLLIPER_PDFLIP_WAKE_READS_FROM", str(n))
        assert (_change(front, ["a"])[2][1].get("direct") or {}).get("reads_from", 0) == n
    (tmp_path / "switches.json").write_text('{"FLLIPER_PDFLIP_WAKE_READS_FROM": "later"}')          # no number: its own value
    monkeypatch.delenv("FLLIPER_PDFLIP_WAKE_READS_FROM", raising=False)
    assert _change(front, ["a"])[2][1]["direct"]["reads_from"] == 3


@pytest.mark.parametrize("on", [True, False])
def test_the_front_tells_group_p_what_group_d_gives_up_beside_it(front, monkeypatch, on):
    import asyncio

    monkeypatch.setenv("FLLIPER_PDFLIP_DIRECT_HANDOVER", str(int(on)))
    front.say = [{"rank": 0, "weights": {"weights_0": 5}}, {"rank": 1}, {"rank": 2, "weights": {"weights": 7}}]
    asyncio.run(front.flip("D", "P"))
    (wake,) = [b for g, p, b in front.sent if p == "/resume_memory_occupation" and any(t.startswith("weights") for t in b["tags"])]
    assert wake.get("direct") == ({"beside": [{"weights_0": 5}, {}, {"weights": 7}], "went_on": []} if on else None)


@pytest.mark.parametrize("case", ["the file says no", "its own value says no", "D has not said it", "one rank of D has not", "the weights stay"])
def test_a_change_without_the_direct_way_is_the_one_from_before(front, monkeypatch, tmp_path, case, caplog):
    if case == "the file says no":
        (tmp_path / "switches.json").write_text('{"FLLIPER_PDFLIP_DIRECT_HANDOVER": "0"}')
    elif case == "its own value says no":
        monkeypatch.setenv("FLLIPER_PDFLIP_DIRECT_HANDOVER", "0")
    elif case == "D has not said it":
        front.say = None
    elif case == "one rank of D has not":
        front.say = [{"rank": 0}, None, {"rank": 2}]
    else:
        assert front._handover_rids() is None
        front._direct_takers = front.say
        assert front._handover_rids() == []
        front.weights_resident = True
        assert front._handover_rids() is None
        return
    flush, kv, legs = _change(front, ["a"])
    assert flush == {"pdflip_flip_quiesce": True} and "direct" not in kv and "direct" not in legs[0]
    said = [r.getMessage() for r in caplog.records if r.levelname == "ERROR" and "group D has not said how it owns its rows" in r.getMessage()]
    assert [x.partition("rows ")[2].partition(":")[0] for x in said] == {"D has not said it": ["(no rank)"], "one rank of D has not": ["(rank 1)"]}.get(case, [])
    # with a D that has said how it owns its rows, it counts what comes out of RAM all the same
    assert legs[1].get("direct") == ({"sheet": None, "went_on": ["a", "b"], "no_room": []} if case.endswith("says no") else None)
    assert any("off: what group P has read goes over the host's RAM" in r.getMessage() for r in caplog.records) == case.endswith("says no")


@pytest.mark.parametrize("case", ["it is off", "the weights stay"])
def test_where_nothing_goes_directly_nobody_misses_the_word_of_group_d(front, monkeypatch, case, caplog):
    import asyncio

    front.say = None
    if case == "it is off":
        monkeypatch.setenv("FLLIPER_PDFLIP_DIRECT_HANDOVER", "0")
    else:
        front.weights_resident, front.weights_tags = True, []
    asyncio.run(front.flip("D", "P"))
    assert front.stops == [] and front._direct_takers is None and "has not said how it owns its rows" not in caplog.text


def test_the_stages_have_nothing_in_common_and_the_change_goes_on(front, caplog):
    front.have = [dict(x, crc=i) for i, x in enumerate(front.have)]
    _flush, kv, legs = _change(front, ["a"])
    assert "direct" in kv and "direct" not in legs[0]
    assert legs[1]["direct"] == {"sheet": None, "went_on": ["a", "b"], "no_room": []}
    assert any(r.levelname == "ERROR" and "2 conversations that lay on the cards go over the host's RAM: the stages" in r.getMessage() for r in caplog.records)
    assert front.counters["direct_failed"] == 2 and not front.counters["direct_no_room"]


@pytest.mark.parametrize("case", ["more than its pool", "all but a hundredth of it", "less than its pool", "more than its states", "fewer than its states", "nobody read it", "it has no key"])
def test_what_group_p_has_read_and_no_longer_holds_is_said_and_counted(front, caplog, case):
    """By right where its cards could not hold all of it at once; else something stood in the way, and that is a fault."""
    gone = {"nobody read it": "not noted", "it has no key": "its last page has no key"}.get(case, S.STATE_GONE if "states" in case else S.ROWS_GONE)
    rows = {"more than its pool": 349, "all but a hundredth of it": 352, "less than its pool": 353}.get(case, 10 ** 6)
    front.have = [dict(x, items=[{**x["items"][0], "path": [[0, 40], [60, 100]]}], want=[400], left=[["c", 200, gone], ["b", 50, gone], ["z", 0, "not noted"]] if gone != "not noted" else [["c", 0, gone]],
                       pool=rows + s, slots=2 if case == "more than its states" else 3) for s, x in enumerate(front.have)]
    _change(front, ["a", "b", "c"])
    said = [(r.levelname, r.getMessage()) for r in caplog.records if "do not lie whole on group P's cards" in r.getMessage()]
    if case == "nobody read it":
        assert not said and not front.counters["direct_displaced"]
        return
    by_right = case in ("more than its pool", "all but a hundredth of it", "more than its states")
    assert [x[0] for x in said] == ["WARNING" if by_right else "ERROR"] and ("PDFLIP-DIRECT ERROR epoch=" in said[0][1]) == (not by_right)
    assert ("2 conversations with 250 tokens, read in this phase, do not lie whole on group P's cards any more and come out of L2 or L3: 350 tokens in 3 conversations go on, and group P's cards hold"
            f" {rows} tokens and {2 if case == 'more than its states' else 3} states at once (c: {gone}; b: {gone})") in said[0][1]
    assert (front.counters["direct_displaced"], front.counters["direct_displaced_tokens"]) == (2, 250)


@pytest.mark.parametrize("way", ["to D", "to P"])
def test_the_front_counts_in_the_order_in_which_the_pieces_go(front, monkeypatch, way):
    import asyncio

    from flliper.srt.pdflip import front as F

    asked, order = [], ["weights_1", "weights", "weights_0"]
    monkeypatch.setattr(F, "sheet_of", lambda _g, _t, order: asked.append(("to D", order)) or (None, "x"))
    monkeypatch.setattr(F, "back_sheet_of", lambda _g, _t, order, _beside: asked.append(("to P", order)) or (None, "x"))
    monkeypatch.setattr(F, "timed_pause_order", lambda pause_order, why, *_a: ([t for t in order if t in pause_order] + [t for t in pause_order if t not in order], why))
    monkeypatch.setenv("FLLIPER_PDFLIP_DIRECT_BACK", "1")
    front.have = [{**x, "needs": {"rank": s}} for s, x in enumerate(front.have)]
    front.say = [{**x, "gives": {"stage": s}} for s, x in enumerate(front.say)]
    _change(front, ["a"])
    if way == "to P":
        front.sent.clear()
        asyncio.run(front.flip("D", "P"))
    legs = [b["tags"] for _g, p, b in front.sent if p == "/release_memory_occupation" and any(t.startswith("weights") for t in b["tags"])]
    counted = [o for w, o in asked if w == way]
    assert counted and counted[-1] == [t for t in legs[-1] if t.startswith("weights")] and counted[-1] != sorted(counted[-1]), (asked, legs)


def test_a_change_with_nothing_on_the_cards_is_no_error(front, caplog):
    front.have = [dict(x, items=[], fit=0, left=[["a", 0, "not noted"]]) for x in front.have]
    _f, _kv, legs = _change(front, ["a"])
    assert not [r for r in caplog.records if r.levelname == "ERROR" and "DIRECT" in r.getMessage()]
    assert legs[1]["direct"]["went_on"] == []


def test_without_room_all_of_them_are_named_so(front):
    front.have = [dict(x, free=0) for x in front.have]
    _f, _kv, legs = _change(front, ["a"])
    assert "direct" not in legs[0] and legs[1]["direct"] == {"sheet": None, "went_on": ["a", "b"], "no_room": ["a", "b"]}


# ---------------------------------------------------------------------------------------------------------------------------------------------------
# the count for the guard of the ways between the cards
# ---------------------------------------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def told(monkeypatch):
    from flliper.srt import formhp_way_guard as G

    got = []
    monkeypatch.setattr(G, "change", lambda what, ram, room, rank=None: got.append((what, ram, room, rank)))
    return got


def _count(went_on, no_room=(), rank=2):
    from flliper.srt.pdflip.direct_count import Count

    return Count(rank, went_on, no_room, 100, 7000, lambda rows: (None, rows[rows % 2 == 0]))


def test_a_change_with_nothing_over_ram_says_zero_of_each_kind(told):
    c = _count(["a", "b"])
    c.weights_over()
    assert told == [("weights", 0, 0, 2)]
    c.asked("a", None, 0)
    c.asked("somebody else", torch.arange(9), 1)
    assert len(told) == 1
    c.asked("b", None, 0)
    assert told[1:] == [("kv", 0, 0, 2), ("states", 0, 0, 2)]
    c.over()
    c.weights_over()
    assert len(told) == 3, "said once a change"
    told.clear()
    _count([])
    assert told == [("kv", 0, 0, 2), ("states", 0, 0, 2)]


def test_what_came_over_ram_is_an_error_only_where_there_was_room(told):
    c = _count(["a", "b"], ["b"])
    c.asked("b", torch.arange(10), 1)
    c.asked("a", torch.arange(4), 1)
    assert told == [("kv", 200, 200, 2), ("states", 7000, 7000, 2)]
    told.clear()
    c = _count(["b"], ["b"])
    c.asked("b", torch.arange(10), 1)
    c.add("weights", 50, 40)
    c.weights_over()
    assert told == [("kv", 500, 0, 2), ("states", 7000, 0, 2), ("weights", 50, 0, 2)]
    told.clear()
    c = _count(["b"])
    c.add("weights", 50, 40)
    c.add("weights", 60, 60)
    c.weights_over()
    c.over()                                                            # nobody asked for "b": nothing came out of RAM for it
    assert told == [("weights", 60, 60, 2), ("kv", 0, 0, 2), ("states", 0, 0, 2)]


def test_a_guard_that_fails_ends_nothing(monkeypatch, caplog):
    from flliper.srt import formhp_way_guard as G

    monkeypatch.setattr(G, "change", lambda *_a: 1 / 0)
    _count(["a"]).weights_over()
    assert "could not be told" in caplog.records[-1].getMessage()


def test_the_guard_takes_what_the_count_tells(monkeypatch):
    from flliper.srt import formhp_way_guard as G

    seen, real = [], G.change
    monkeypatch.setattr(G, "change", lambda *a: seen.append(real(*a)))
    c = _count(["a"])
    c.asked("a", torch.arange(4), 1)
    c.add("weights", 50, 40)
    c.weights_over()
    assert [(w.purpose, w.way == G.RAM) for w in seen] == [("kv", True), ("states", True), ("weights", False)]


def test_the_server_calls_the_count_at_every_change():
    """Not only where a change brings something directly: the wake leg of group D opens the count before its first piece and says the weights behind the last, both
    transports of a lane tell it what went through host memory, and a load of the tree says where the rows came from."""
    import ast
    import inspect

    from flliper.srt.managers.scheduler_components import weight_updater
    from flliper.srt.mem_cache import unified_radix_cache

    def calls(module):
        out = {}
        for n in ast.walk(ast.parse(inspect.getsource(module))):
            if isinstance(n, ast.Call):
                out.setdefault(ast.unparse(n.func), []).append(n)
        return out
    got = calls(weight_updater)
    (count,), (take,), (over,) = got["_direct_w.count"], got["_direct_w.take"], got["_direct_e.weights_over"]
    assert count.lineno < take.lineno < over.lineno
    for transport in ("b1.run_bar1_units", "bx.run_sequential_units"):
        assert any(k.arg == "over_ram" for call in got[transport] for k in call.keywords), transport
    assert len(calls(unified_radix_cache)["_count.asked"]) == 1


def test_the_count_through_the_updaters_steps(tmp_path, monkeypatch, told):
    legs = Legs(tmp_path, monkeypatch, THREE)
    wu = legs.q[1]
    DL.count(wu, NS(direct={"sheet": None}))
    DL.over_ram(wu, "weights", 5)
    DL.weights_over(wu)
    assert not told and not hasattr(wu.scheduler, "_direct_count")
    DL.count(wu, NS(direct={"sheet": None, "went_on": ["a", "b"], "no_room": []}))
    DL.over_ram(wu, "weights", 5)
    DL.weights_over(wu)
    assert told == [("weights", 5, 5, 1)] and wu.scheduler.tree_cache._direct_count is wu.scheduler._direct_count
    rows = torch.arange(1, 33)
    wu.scheduler.tree_cache._direct_count.asked("a", rows, 1)
    DL.given(wu, ["kv_cache"])                                          # D sleeps again
    own = (BLOB.temporal_bytes + BLOB.conv_bytes) // 4
    assert told[1:] == [("kv", 10 * 12 * CELL, 10 * 12 * CELL, 1), ("states", own, own, 1)] and not hasattr(wu.scheduler, "_direct_count")


def test_what_comes_over_ram_in_a_change_to_group_p_is_told_too(tmp_path, monkeypatch, told):
    """No conversation comes with it, so of these the guard hears 0 at once; of the weights when the last piece is there."""
    legs = Legs(tmp_path, monkeypatch, THREE)
    wu = legs.p[2]
    wu.scheduler.tree_cache = NS(cache_controller=NS(_dcp_owned_device_rows=None))
    DL.count(wu, NS(direct={"beside": [{}, {}, {}], "went_on": []}))
    assert told == [("kv", 0, 0, 2), ("states", 0, 0, 2)]
    DL.over_ram(wu, "weights", 7)
    DL.weights_over(wu)
    assert told[2:] == [("weights", 7, 7, 2)]
    DL.count(wu, NS(direct={"beside": [{}, {}, {}], "went_on": []}))
    DL.weights_over(wu)
    assert told[-1] == ("weights", 0, 0, 2)


def test_who_goes_on_in_the_decode_group(front):
    front._direct_takers = front.say
    front.groups["D"].outstanding.update({"held": 0.0, "parked": 0.0})
    front._d_parked = {"parked": 0.0}
    front._d_seats_live = [NS(rid="on its way", tokens=5), NS(rid="held", tokens=5)]
    done = NS(done=lambda: True)
    front._ready_for_d.extend([NS(rid="waits", fut=None), NS(rid="gone", fut=done)])
    assert front._handover_rids() == ["held", "on its way", "waits"]


def test_the_requests_carry_it_from_http_to_the_ranks(tmp_path, monkeypatch):
    from pydantic import TypeAdapter

    from flliper.srt.managers import io_struct as I

    rig = Rig(tmp_path, monkeypatch, THREE)
    wire, _ = rig.agree()
    for cls in (I.ReleaseMemoryOccupationReqInput, I.ResumeMemoryOccupationReqInput):
        for direct in ({"sheet": wire}, {"takers": rig.takers}, None):
            body = json.loads(json.dumps({"tags": ["kv_cache"], "epoch": "1.2", **({} if direct is None else {"direct": direct})}))
            req = I._msgpack_decoder.decode(I._msgpack_encoder.encode(TypeAdapter(cls).validate_python(body)))
            assert type(req) is cls and req.direct == body.get("direct") and req.tags == ["kv_cache"]
    out = I._msgpack_decoder.decode(I._msgpack_encoder.encode(I.ReleaseMemoryOccupationReqOutput(direct=[rig.takers[0], None])))
    assert out.direct[1] is None and DH.RowOrder.from_wire(out.direct[0]["order"]) == DH.RowOrder.of(rig.d[0].rows_of)
    flush = I._msgpack_decoder.decode(I._msgpack_encoder.encode(I.FlushCacheReqInput(pdflip_flip_quiesce=True, pdflip_handover=["a"])))
    assert flush.pdflip_handover == ["a"] and I.FlushCacheReqInput().pdflip_handover is None


def test_the_flush_of_a_change_names_them_on_every_rank():
    import asyncio

    from flliper.srt.entrypoints import http_server as H
    from flliper.srt.managers.io_struct import FlushCacheReqInput
    from flliper.srt.managers.scheduler_components.flush_wrapper import SchedulerFlushWrapper

    class Request:
        method = "POST"

        def __init__(self, body):
            self.body = body

        async def json(self):
            return self.body
    assert asyncio.run(H._handover_of(Request({"pdflip_handover": ["a", 2]}))) == ["a", "2"]
    assert asyncio.run(H._handover_of(Request({}))) is None and asyncio.run(H._handover_of(Request({"pdflip_handover": "a"}))) is None
    seen = []
    w = object.__new__(SchedulerFlushWrapper)
    vars(w).update(_dormant_refusal=lambda: None, _pending=None, _flush_cache=lambda **k: seen.append(k) or True)
    w._handle(FlushCacheReqInput(pdflip_flip_quiesce=True, pdflip_handover=["a"]))
    w._handle(FlushCacheReqInput(pdflip_flip_quiesce=True))
    w._handle(FlushCacheReqInput(pdflip_handover=["a"]))
    assert seen == [{"tp_group_verdict": True, "pdflip_flip_quiesce": True, "pdflip_handover": ["a"]},
                    {"tp_group_verdict": True, "pdflip_flip_quiesce": True}, {"tp_group_verdict": True}]
    seen.clear()                                                        # the later stages of P flush on the first one's word
    w._ipc_channels = NS(send_to_tokenizer=NS(send_output=lambda *_a: None))
    w.apply_pp0_verdict(FlushCacheReqInput(pdflip_flip_quiesce=True, pdflip_handover=["a"]), True)
    w.apply_pp0_verdict(FlushCacheReqInput(pdflip_flip_quiesce=True), True)
    w.apply_pp0_verdict(FlushCacheReqInput(pdflip_flip_quiesce=True, pdflip_handover=["b"]), False)
    assert seen == [{"tp_group_verdict": True, "pdflip_handover": ["a"]}, {"tp_group_verdict": True}]


def test_the_answers_way_back(monkeypatch):
    from flliper.srt.managers import tokenizer_control_mixin as M
    from flliper.srt.pdflip.front import direct_from_body

    said = [{"rank": 0}, None]
    out = M._merge_memory_occupation_reports([NS(per_tag={"kv_cache": [1, 2.0]}, critical_path="", anchors_lost=None, direct=said)])
    assert out["direct"] == said and direct_from_body(json.dumps(out)) == said
    assert M._merge_memory_occupation_reports([NS(per_tag=None, critical_path=None, anchors_lost=None, direct=said)])["direct"] == said
    assert M._merge_memory_occupation_reports([NS(per_tag=None, critical_path=None, anchors_lost=None, direct=None)]) is None
    assert direct_from_body("") is None and direct_from_body("{}") is None and direct_from_body('{"direct": []}') is None
