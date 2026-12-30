# SPDX-License-Identifier: Apache-2.0
"""The direct way on the pools of the 27B: the server's own classes make them, in its sizes, and torch's allocator is reckoned beside them, which decides what of them lies together in one allocation.

The other tests of the direct way give every table an allocation of its own. On the cards some have none: the convolutions' inputs of the two stages of group P that hold few layers lie in one block with
the table of the requests' tokens. Whether the reckoning is right is measured: the bytes and the allocations of the pool's tag were read on the cards (PDFLIP-PAUSE-SUB, PDFLIP-DC-BREAKDOWN)."""
from __future__ import annotations

import contextlib
import os
import sys
from types import SimpleNamespace as NS

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402
import torch  # noqa: E402
from torch.overrides import TorchFunctionMode  # noqa: E402

from flliper.srt.configs.mamba_utils import Mamba2CacheParams, Mamba2StateDType, Mamba2StateShape  # noqa: E402
from flliper.srt.mem_cache import memory_pool as MP  # noqa: E402
from flliper.srt.mem_cache.hicache_migrate import conv_extents, qwen3_5_mamba_spec, temporal_extents  # noqa: E402
from flliper.srt.pdflip import d_seat_vram, d_token_placement  # noqa: E402
from flliper.srt.pdflip import direct_handover as DH  # noqa: E402
from flliper.srt.pdflip import direct_legs as DL  # noqa: E402
from flliper.srt.pdflip.l15_shadow import kv_buffers_of  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=40, suite="base-a-test-cpu")

MIB = 1 << 20
CONTEXT = 262144
SPEC = qwen3_5_mamba_spec(dict(linear_num_value_heads=48, linear_value_head_dim=128, linear_key_head_dim=128, linear_num_key_heads=16, linear_conv_kernel_dim=4), num_linear_layers=48, units=16,
                          temporal_itemsize=2, conv_itemsize=2)
#: group P's stages: their full-attention layers, their layers of the states, the rows of the drafter's pool; group D's ranks: their share of the states' heads in quarters, their rows, the K/V heads
#: of the drafter. And what was read on the cards: MiB and allocations of the pool's tag
P = [dict(full=[*range(3, 44, 4)], gdn=(0, 33), draft=0, mib=7820, allocs=25), dict(full=[47, 51], gdn=(33, 42), draft=0, mib=1542, allocs=6),
     dict(full=[55, 59, 63], gdn=(42, 48), draft=16384, mib=2202, allocs=18)]
D = [dict(quarters=2, rows=273906, heads=4, mib=10314, allocs=50), dict(quarters=1, rows=228255, heads=2, mib=8050, allocs=43), dict(quarters=1, rows=228255, heads=2, mib=8050, allocs=43)]


class Card(TorchFunctionMode):
    """Every tensor a pool makes on the card for the pool's tag, and where torch's caching allocator puts it (c10/cuda/CUDACachingAllocator.cpp): up to 1 MiB into blocks of 2, below 10 MiB into blocks of
    20, what is larger into an allocation of its own, and all of them into what is left of an earlier one if it fits. :meth:`info` is what the memory saver says (``tms_alloc_info``): of the first byte of
    an allocation its size, of anything else nothing."""

    def __init__(self):
        super().__init__()
        self.alloc, self.rest, self.keep, self.depth, self.asleep = {}, {True: [], False: []}, [], 0, False
        self.beside: dict = {}                   # {table: the allocation it lies in}, by the first byte of each

    @contextlib.contextmanager
    def region(self, _tag, **_more):
        self.depth += 1
        try:
            yield
        finally:
            self.depth -= 1

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        born = func in (torch.zeros, torch.empty, torch.ones, torch.full, torch.arange) and str(kwargs.get("device")) == "cpu" or func is torch.zeros_like
        if not (born and self.depth):
            return func(*args, **kwargs)
        t = torch.empty(kwargs.pop("size") if "size" in kwargs else args[0] if len(args) == 1 else args, **kwargs) if func is torch.zeros else \
            torch.empty(args[0].shape, dtype=args[0].dtype) if func is torch.zeros_like else func(*args, **kwargs)       # (nobody reads them, and 40 GB of zeros would be written)
        self.put(t)
        return t

    def put(self, t):
        n = max(512, -(-t.numel() * t.element_size() // 512) * 512)
        small = n <= MIB
        fits = [r for r in self.rest[small] if r[0] >= n]
        if fits:
            self.rest[small].remove(min(fits))
            left, block = min(fits)
            over = left - n
        else:
            block, size = t.data_ptr(), 2 * MIB if small else 20 * MIB if n < 10 * MIB else -(-n // (2 * MIB)) * 2 * MIB
            self.alloc[block], over = size, size - n
        if over >= 512 if small else over > MIB:
            self.rest[small].append((over, block))
        self.keep.append(t)
        self.beside[t.data_ptr()] = block

    def info(self, ptr):
        size = self.alloc.get(int(ptr))
        return None if size is None else NS(size=size, mapped=0 if self.asleep else size, planned=size, active=not self.asleep)

    def set_spans(self, _ptr, _spans, *, now):
        return 0


def _pools(monkeypatch, group, of):
    """The pools of one process as the server makes them, on a card that is only reckoned. -> (card, scheduler)"""
    card = Card()
    monkeypatch.setattr(MP, "TorchMemorySaverAdapter", NS(create=lambda enable=False, **_k: card))
    monkeypatch.setattr(MP, "_is_cpu", False)
    lo, hi = of.get("gdn", (0, 48))
    share = of.get("quarters", 4)
    shape = Mamba2StateShape(conv=[(2560 * share, 3)], temporal=(12 * share, 128, 128), intermediate_size=2560 * share, conv_dim=2560 * share, ssm_state_size=128, num_heads=12 * share, head_dim=128, state_size=128,
                             conv_kernel=4, num_k_heads_per_tp=4 * share)
    layers = [x for x in range(64) if x % 4 != 3][lo:hi]
    full = of.get("full") or [x for x in range(64) if x % 4 == 3]
    n = 2 if group == "P" else 6
    with card:
        states = MP.HybridReqToTokenPool(size=n, mamba_size=24 if group == "P" else 38, mamba_spec_state_size=n, max_context_len=CONTEXT + 4, device="cpu", enable_memory_saver=True, mamba_layer_ids=layers,
                                         cache_params=Mamba2CacheParams(shape=shape, layers=layers, dtype=Mamba2StateDType(conv=torch.bfloat16, temporal=torch.bfloat16)), enable_mamba_extra_buffer=group == "D",
                                         enable_overlap_schedule=group == "D", **({} if group == "P" else dict(speculative_num_draft_tokens=8, enable_linear_replayssm_spec=True, linear_replayssm_cache_len=16)))
        kw = dict(dtype=torch.float8_e4m3fn, page_size=1, device="cpu", enable_memory_saver=True)
        kv = MP.HybridLinearKVPool(size=of.get("rows", 302616), head_num=8, head_dim=128, full_attention_layer_ids=full, mamba_pool=states.mamba_pool, **kw)
        drafter = of.get("draft", 24673)
        if drafter:                              # the drafter has a table of the requests' tokens of its own (speculative/dflash_worker_v2.py)
            card.own = MP.ReqToTokenPool(size=n, max_context_len=CONTEXT + 4, device="cpu", enable_memory_saver=True)
        draft = MP.MHATokenToKVPool(size=drafter, head_num=of.get("heads", 8), head_dim=128, layer_num=5, start_layer=0, end_layer=5, enable_alt_stream=False, **kw) if drafter else None
    ratios, rank = ([1], 0) if group == "P" else ([2, 1, 1], D.index(of))
    t, c = temporal_extents(SPEC, ratios, rank)[lo:hi], conv_extents(SPEC, ratios, rank)[3 * lo: 3 * hi]
    layout = {"L": hi - lo, "t_ext": t, "c_ext": [c[3 * i: 3 * i + 3] for i in range(hi - lo)]}
    stage = (P if group == "P" else D).index(of)
    sched = NS(tp_worker=NS(model_runner=NS(token_to_kv_pool=kv)), draft_worker=NS(draft_model_runner=NS(token_to_kv_pool=draft)), req_to_token_pool=states, forward_ct=0, ps=NS(pp_rank=stage, tp_rank=stage),
               tree_cache=NS(cache_controller=NS(mem_pool_host=None, mamba_pool_host=NS(_layout=layout))), token_to_kv_pool_allocator=NS(size=of.get("rows", 302616), page_size=1, _owner_placement=None))
    return card, sched


class Host:
    """The calls of a card on memory of the host, as far as the packing makes them."""

    def __init__(self):
        self.raw = {}

    def raw_malloc(self, _device, n):
        t = torch.empty(int(n), dtype=torch.uint8)
        self.raw[t.data_ptr()] = t
        return t.data_ptr()

    def raw_free(self, ptr):
        del self.raw[ptr]

    def __getattr__(self, _name):
        return lambda *_a, **_k: 0


@pytest.fixture
def process(monkeypatch):
    def make(group, of):
        card, sched = _pools(monkeypatch, group, of)
        rank = (P if group == "P" else D).index(of)
        monkeypatch.setattr(d_seat_vram, "tms", lambda: card)
        monkeypatch.setattr(d_seat_vram, "granule_for", lambda _device: 2 * MIB)
        monkeypatch.setattr(d_token_placement, "installed_prefix", lambda: (0, 6, 11, 16))
        for name, new in (("_TRIED", type(DL._TRIED)()), ("_LOOKED", set())):
            monkeypatch.setattr(DL, name, new)
        for switch in (DH.SWITCH, DL.DB.SWITCH):                               # (what the 27B's profile sets)
            monkeypatch.setenv(switch, "1")
        ops = Host()
        wu = NS(scheduler=sched, _pdflip_rank=lambda: rank, _pdflip_group_name=lambda: group, _pdflip_bar1=NS(window_for=lambda _lane, _side: object()), _pdflip_xchg_device_ops=lambda: ops,
                _pdflip_tag_bytes=lambda _tag: sum(card.alloc.values()), _pdflip_free_bytes=lambda: 8 << 30, _pdflip_corridor_floor_bytes=lambda: 0, _pdflip_card_uuid=lambda: f"card {rank}",
                _pdflip_credit_reader=lambda epoch: (None, None))
        return NS(card=card, sched=sched, wu=wu, ops=ops)
    return make


EVERY = [("P", of) for of in P] + [("D", of) for of in D]
NAMES = [f"{g}{(P if g == 'P' else D).index(of)}" for g, of in EVERY]


@pytest.mark.parametrize("group, of", EVERY, ids=NAMES)
def test_the_reckoning_is_what_the_cards_have(process, group, of):
    card = process(group, of).card
    assert (sum(card.alloc.values()) // MIB, len(card.alloc)) == (of["mib"], of["allocs"]), sorted(n // MIB for n in card.alloc.values())


@pytest.mark.parametrize("group, of", EVERY, ids=NAMES)
def test_the_direct_way_takes_these_pools(process, group, of, caplog):
    """What a process looks at when its group goes to sleep for the first time, and the packing that is tried out there: nothing is missing, in either group, on any card."""
    caplog.set_level("INFO")
    x = process(group, of)
    DL._try_out(x.wu)
    x.card.asleep = True
    DL._ready(x.wu, group)
    said = [r.getMessage() for r in caplog.records if "PDFLIP-DIRECT" in r.getMessage()]
    assert not [z for z in said if "ERROR" in z] and any("the packing was tried out, 64 rows and a state" in z for z in said) and f"of group {group} is ready for the direct way" in said[-1], said
    assert not x.ops.raw, "nothing of it stays"
    assert ("; 13 MiB of its tables lie in a block with others" in said[-1], "; 8 MiB of its tables lie in a block" in said[-1]) == (group == "P" and P.index(of) == 1, group == "P" and P.index(of) == 2)


@pytest.mark.parametrize("group, of", EVERY, ids=NAMES)
def test_nobody_lies_behind_a_table_that_is_cut(process, group, of):
    """Torch gives away what is left of an allocation where it is more than 1 MiB, and an allocation passes for a table's own where less than 2 MiB are left: whoever lay there would have no page behind
    it for a moment. On the 5090 the convolutions' inputs of both groups leave as much, and the drafter's tables."""
    x = process(group, of)
    x.card.asleep = True
    pages = DL._pages(x.sched, DH.Store.of(x.sched))
    known = {ptr for ptr, *_ in (*pages.tables, *pages.states)} | set(pages.others)
    for ptr in (*(p for p, *_ in (*pages.tables, *pages.states)), *pages.large()):
        assert {t for t, block in x.card.beside.items() if block == ptr} <= ({ptr} if ptr not in pages.others else known), "a table that nobody knows of"
    left = {t.data_ptr(): x.card.alloc[t.data_ptr()] - t.numel() * t.element_size() for t in x.card.keep if t.data_ptr() in known and t.data_ptr() in x.card.alloc}
    assert any(MIB < n < 2 * MIB for n in left.values()) == (of is not P[1]), "(there are such everywhere but on one card, so this is worth a look)"


@pytest.mark.parametrize("stage", [1, 2])
def test_what_shares_a_block_is_mapped_whole_and_never_cut(process, stage):
    """The small stages of group P: the block with the convolutions' inputs counts as what is small, and no plan touches it, nor the table that lies in front."""
    x = process("P", P[stage])
    x.card.asleep = True
    store = DH.Store.of(x.sched)
    pages, conv, asked = DL._pages(x.sched, store), store.states.conv[0], x.sched.req_to_token_pool.req_to_token
    n = conv.numel() * conv.element_size()
    assert x.card.info(conv.data_ptr()) is None and x.card.info(asked.data_ptr()).size == 20 * MIB and pages.shared == [(conv.data_ptr(), conv.data_ptr() + n)]
    cut = []
    x.card.set_spans = lambda ptr, spans, now: cut.append(ptr) or 0
    whole = x.wu._pdflip_tag_bytes("kv_cache")
    need = pages.plan(1000, 3)
    assert cut and not {asked.data_ptr(), conv.data_ptr()} & {*cut, *pages.first}
    temporal = store.states.temporal
    own = sum(x.card.alloc[t.data_ptr()] for t in (*store.k, *store.v, temporal)) + sum(x.card.alloc[p] for p in pages.large())
    assert pages.small(whole) == whole - own + 2 * MIB * len(pages.large()) and pages.small(whole) >= 20 * MIB
    assert pages.state_bytes(3) == sum(b - a for a, b in pages.of_slots(x.card.alloc[temporal.data_ptr()], temporal.shape[0], temporal.shape[1], temporal[0, 0].numel() * 2, 22, 25)) <= need
    first, span = conv.data_ptr() + 1024, min(8192, n // 4)
    if first // pages.g != (first + span - 1) // pages.g:                                          # (plain memory: a page of the driver's may end anywhere in it, and both places are to lie on one)
        first = -(-first // pages.g) * pages.g
    piece = NS(param_name="conv", nbytes=128, dst_ptr=first, dpitch=0, rows=1, run_bytes=128)
    x.card.asleep = False
    x.card.info = lambda ptr, info=x.card.info: None if (i := info(ptr)) is None else NS(**{**vars(i), "mapped": sum(b - a for a, b in pages.first.get(ptr, [(0, i.size)]))})
    beside, looked = NS(**{**vars(piece), "dst_ptr": first + span - 128}), []
    assert pages.behind([piece, beside], lambda at: looked.append(at) or (0, 2, 0)) == 1 == len(looked), "they go where nothing was planned, and the driver is asked, once for the page of both"
    with pytest.raises(DH.Refused, match="the driver knows no page"):
        pages.behind([piece], lambda _at: (0, 0, 0))
    piece.dst_ptr = conv.data_ptr() + n - 64
    with pytest.raises(DH.Refused, match="do not lie inside what was planned"):
        pages.behind([piece], lambda _at: (0, 2, 0))


def test_a_block_of_the_drafters_tables_alone_is_left_out_of_the_first_step(process):
    """On two cards of group D three of the drafter's tables fill a block; the last two of the ten have one that is not full, and nobody knows what else is there. The first lie behind its table of the
    requests' tokens."""
    x = process("D", D[1])
    x.card.asleep = True
    store = DH.Store.of(x.sched)
    pages, draft = DL._pages(x.sched, store), kv_buffers_of(x.sched.draft_worker.draft_model_runner.token_to_kv_pool)
    base = [i for i, t in enumerate(draft) if x.card.info(t.data_ptr()) is not None]
    assert base == [2, 5, 8] and [i for i, t in enumerate(draft) if t.data_ptr() in pages.large()] == [2, 5]
    assert len(pages.large()) == 3 + 2, "the lists of updates, their low parts and the windows have allocations of their own"
    assert pages.shared == []


@pytest.mark.parametrize("how", ["it lies behind another one", "another one lies behind it"])
def test_a_large_table_that_shares_its_allocation_is_not_cut_either(process, how):
    x = process("P", P[1])
    x.card.asleep = True
    store = DH.Store.of(x.sched)
    ptr, whole = store.k[0].data_ptr(), x.wu._pdflip_tag_bytes("kv_cache")
    before = DL._pages(x.sched, store).small(whole)
    size = x.card.alloc.pop(ptr)
    if how == "another one lies behind it":
        x.card.alloc[ptr] = size + 2 * MIB
    pages = DL._pages(x.sched, store)
    pages.plan(1000, 1)
    assert (ptr, ptr + 302617 * 1024) in pages.shared and ptr not in pages.first and pages.small(whole) == before + size, "all of it counts as what the first step maps whatever comes"
    assert DL._lacks(x.wu, "P", []) == ["1 of its 4 K/V tables have no allocation of their own and can only be mapped whole"], "no card has room for that, and that is a fault, not a conversation too many"


@pytest.mark.parametrize("at", [0, 9, 48])
def test_a_stage_without_a_state_takes_the_rows_of_its_layers_and_no_more(process, at):
    """Wherever among the layers of the states it would begin, behind the last one as well."""
    x = process("D", D[1])
    store = DH.Store.of(x.sched)
    some = torch.arange(1, 5)
    giver = DL.DB.Giver(1, [DH.Item("nobody", 4, "", [(0, 4)])], some, [0], [], store, torch.full((4,), 1, dtype=torch.uint8), some, x.ops)
    everything = {"layers": store.layers[:-1], "gdn": [0, 48], "ext": store.extents(), "cell": store.cell, "granule": 0}
    giver.pack([everything, {**everything, "layers": store.layers[-1:], "gdn": [at, at], "ext": []}], lambda _need: 1 << 30, lambda _tables: None)
    states = 48 * sum(n for _off, n in store.extents()[0])
    assert {r: sum(p["bytes"] for p in ps) for r, ps in giver.parcels.items()} == {0: 30 * 4 * store.cell + states, 1: 2 * 4 * store.cell}
    giver.free()


def test_a_packing_that_fails_is_part_of_the_answer(process, monkeypatch, caplog):
    x = process("D", D[1])
    monkeypatch.setattr(DL.DB.Giver, "pack", lambda *_a, **_k: 1 / 0)
    DL._try_out(x.wu)
    x.card.asleep = True
    DL._ready(x.wu, "D")
    (tried, ready) = [r for r in caplog.records if "PDFLIP-DIRECT ERROR" in r.getMessage()]
    assert "the packing was tried out and fails: ZeroDivisionError" in tried.getMessage() and ready.levelname == "ERROR"
    assert "rank 1 of group D is ready for the direct way and has not tried out its packing: ZeroDivisionError: division by zero" in ready.getMessage()
