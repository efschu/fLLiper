"""Every place that takes rows or slots out of a free list says so (allocator/base.py note_drawn).

A row can be free and yet hold something: what came from another card for a conversation that has not asked for it yet (pdflip/direct_handover.py). It is
offered to that conversation only while nobody ever had it. A place that shortens a free list and keeps quiet would let somebody else's bytes pass for the
conversation's, and no sum would show it. So this knows every assignment to a free list in the package; a new one has to be put here, with what it does."""
from __future__ import annotations

import ast
import os
from pathlib import Path
from types import SimpleNamespace as NS

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest
import torch

from flliper.srt.mem_cache.allocator import base as B
from flliper.srt.mem_cache.allocator.mamba import MambaSlotAllocator
from flliper.srt.mem_cache.allocator.paged import PagedTokenToKVPoolAllocator
from flliper.srt.mem_cache.allocator.token import TokenToKVPoolAllocator

SRT = Path(B.__file__).resolve().parents[2]
LISTS = ("free_pages", "free_slots")
A = "mem_cache/allocator/"
#: places that take something out: each calls note_drawn
TAKES = {
    A + "base.py": {"BaseTokenToKVPoolAllocator.withdraw"},
    A + "token.py": {"TokenToKVPoolAllocator.alloc"},
    A + "paged.py": {"PagedTokenToKVPoolAllocator." + door for door in ("alloc", "alloc_extend", "alloc_decode", "alloc_owner_matched_classes")},
    A + "mamba.py": {"MambaSlotAllocator._do_alloc", "MambaSlotAllocator._split_phase_withheld", "MambaSlotAllocator.set_zone_limit", "MambaSlotAllocator.zone_commit",
                     "MambaSlotAllocator.claim_free_slots"},
    A + "free_trail.py": {"take_out"},
    "managers/kv_backing_relief.py": {"KvRowCap._apply", "KvRowCap._apply_freed", "KvRowCap._take_above_cap"},
    "pdflip/d_kv_compact.py": {"_take_pages"},
    "pdflip/dual_d_compact.py": {"_reserve"},
    "pdflip/l15_retain.py": {"reserve_slots", "reserve_mamba_slots"},
    "pdflip/vision_rank_stage.py": {"reserve_tail_pages"},
    "formhp_kv_index_vmm.py": {"TopCap._drop_above"},
    "formhp_keys_rest.py": {"KeysRest._take"},
    "mem_cache/host_lists.py": {"HostPages._take"},
}
#: places that take nothing out that could still hold something
LEAVES = {
    A + "token.py": {"TokenToKVPoolAllocator.clear": "a new list; the table goes with the old one", "TokenToKVPoolAllocator.free": "gives back"},
    A + "paged.py": {"PagedTokenToKVPoolAllocator.clear": "a new list; the table goes with the old one", "PagedTokenToKVPoolAllocator._release_pages": "gives back",
                     "PagedTokenToKVPoolAllocator._in_few_pieces": "another order", "PagedTokenToKVPoolAllocator.compact_free_lists": "numbers that name no page"},
    A + "base.py": {"BaseTokenToKVPoolAllocator.__init__": "no list yet", "BaseTokenToKVPoolAllocator.put_last": "another order, and the table is made here", "BaseTokenToKVPoolAllocator._apply_owner_bias": "another order",
                    "BaseTokenToKVPoolAllocator._apply_owner_placement": "another order", "BaseTokenToKVPoolAllocator._place_on_the_host": "another order", "BaseTokenToKVPoolAllocator._merge_and_sort_free_unbiased": "gives back, another order",
                    "BaseTokenToKVPoolAllocator._pdflip_low_first_tick": "another order", "BaseTokenToKVPoolAllocator.grow_size": "gives more; the table of the old size goes",
                    "BaseTokenToKVPoolAllocator.restore_state": "gives back what was taken since; the table keeps it"},
    A + "mamba.py": {"MambaSlotAllocator._order_free": "another order", "MambaSlotAllocator.free": "gives back", "MambaSlotAllocator.set_phase_limit": "gives back",
                     "MambaSlotAllocator._zone_reapply": "behind a clear, the table is gone", "MambaSlotAllocator._purge_free_oor": "numbers that name no slot",
                     "MambaSlotAllocator.clear": "a new list; the table goes with the old one"},
    A + "free_trail.py": {"dedup": "a number that stood there twice stays once"},
    "managers/kv_backing_relief.py": {"KvRowCap._drop_withheld_from_free_lists": "what the cap holds already", "KvRowCap._settle_free_lists": "what the cap holds already",
                                      "KvRowCap.release": "gives back"},
    "pdflip/d_kv_compact.py": {"_give_back": "gives back", "execute_moves": "gives back what a refused move had taken"},
    "pdflip/direct_legs.py": {"settle": "the list as the clear has left it, and the table goes"},
    "pdflip/dual_d_compact.py": {"run": "gives back what a refused move had taken"},
    "pdflip/vision_rank_stage.py": {"return_tail_pages": "gives back"},
    "formhp_kv_index_vmm.py": {"TopCap._append": "gives back", "TopCap._on_clear": "behind a clear, the table is gone"},
    "formhp_keys_rest.py": {"KeysRest._put_back": "gives back"},
}
#: lists of something else, and allocators that nobody hands filled rows: they have no table
OTHER = {
    A + "swa.py": "two pools behind one name", A + "hisparse.py": "two pools behind one name",
    "mem_cache/multi_ended_allocator.py": "one buffer for all pools", "mem_cache/pool_host/base.py": "host memory", "mem_cache/memory_pool_host.py": "host memory",
    "mem_cache/memory_pool.py": "rows of requests", "disaggregation/decode.py": "rows of requests", "disaggregation/utils.py": "slots of messages",
    "layers/moe/formhp_formstore.py": "experts", "mem_cache/storage/hf3fs/mini_3fs_metadata_server.py": "pages of a file",
}


def _targets(node):
    if isinstance(node, ast.Assign):
        out = node.targets
    elif isinstance(node, (ast.AugAssign, ast.AnnAssign)):
        out = [node.target]
    else:
        return
    for t in out:
        for x in (t.elts if isinstance(t, (ast.Tuple, ast.List)) else [t]):
            if isinstance(x, ast.Attribute) and x.attr in LISTS:
                yield x.attr
            elif isinstance(x, ast.Subscript) and isinstance(x.value, ast.Attribute) and x.value.attr in LISTS:
                yield x.value.attr


def doors(text: str):
    """{the function a free list is set in: its source}."""
    tree, out = ast.parse(text), {}

    def walk(node, name, fn):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                walk(child, [*name, child.name], fn if isinstance(child, ast.ClassDef) else (".".join([*name, child.name]), child))
                continue
            key, where = fn or ("", node)
            named = isinstance(child, ast.Call) and getattr(child.func, "id", "") == "setattr" and len(child.args) > 1
            if named and not isinstance(child.args[1], ast.Constant):                # a name in a variable: one of the function's own words
                named = any(isinstance(x, ast.Constant) and x.value in LISTS for x in ast.walk(where))
            elif named:
                named = child.args[1].value in LISTS
            if named or any(True for _ in _targets(child)):
                out[key] = ast.get_source_segment(text, where) or ""
            walk(child, name, fn)
    walk(tree, [], None)
    return out


def _package():
    found = {}
    for p in sorted(SRT.rglob("*.py")):
        text = p.read_text(encoding="utf-8")
        if any(x in text for x in LISTS):
            got = doors(text)
            if got:
                found[p.relative_to(SRT).as_posix()] = got
    return found


def test_every_place_that_sets_a_free_list_is_known_and_the_takers_say_it():
    found = _package()
    known = {f: TAKES.get(f, set()) | set(LEAVES.get(f, {})) for f in {*TAKES, *LEAVES}}
    new = {f: sorted(set(d) - known.get(f, set())) for f, d in found.items() if f not in OTHER and set(d) - known.get(f, set())}
    assert not new, f"these set a free list and are not known here: what they take out has to be noted (allocator/base.py note_drawn): {new}"
    gone = {f: sorted(k - set(found.get(f, {}))) for f, k in known.items() if k - set(found.get(f, {}))}
    assert not gone, f"these do not set one any more: {gone}"
    quiet = [f"{f}: {fn}" for f, fns in TAKES.items() for fn in fns if "note_drawn(" not in found[f][fn]]
    assert not quiet, f"these take rows out and say nothing: {quiet}"
    assert not set(OTHER) - set(found)


def test_the_search_sees_every_form_of_an_assignment():
    text = """
class C:
    def a(self):
        self.free_pages = 1
    def b(self):
        x.free_slots, _ = 1, 2
    def c(self):
        if 1:
            for _ in ():
                self.free_pages += 1
    def d(self):
        setattr(x, "free_pages", 1)
    def e(self):
        self.free_pages[0] = 1
    def f(self):
        return self.free_pages
    def i(self):
        for name in ("free_pages", "release_pages"):
            setattr(x, name, 1)
    def j(self):
        setattr(x, name, 1)
def g():
    def h():
        y.free_slots = 1
"""
    assert sorted(doors(text)) == ["C.a", "C.b", "C.c", "C.d", "C.e", "C.i", "g.h"]


# ---- the doors one by one ------------------------------------------------------------------------------------------------------------------------
MAKE = []


@pytest.fixture(params=["rows", "pages of one row"], autouse=True)
def _allocator(request):
    """Both allocators a group can have its rows from."""
    MAKE[:] = [lambda n: TokenToKVPoolAllocator(n, torch.float16, "cpu", None, False) if request.param == "rows" else
               PagedTokenToKVPoolAllocator(n, 1, torch.float16, "cpu", None, False)]


def _rows(n=40):
    a = MAKE[0](n)
    a.put_last(torch.tensor([n - 1, n]))
    return a


def _drawn(a):
    return a.drawn.nonzero().reshape(-1).tolist()


def test_rows_reserved_for_a_hold_or_a_picture_are_noted():
    from flliper.srt.pdflip.l15_retain import reserve_slots
    from flliper.srt.pdflip.vision_rank_stage import reserve_tail_pages, return_tail_pages

    a = _rows()
    reserve_slots(a, [3, 40])
    assert _drawn(a) == [3, 40]
    a = _rows()
    res = reserve_tail_pages(a, 4)
    assert _drawn(a) == [37, 38, 39, 40]
    return_tail_pages(a, res)
    assert _drawn(a) == [37, 38, 39, 40] and 40 in a.free_pages.tolist(), "back on the list, and somebody had it"


def test_rows_that_lose_their_pages_are_noted():
    from flliper.srt.formhp_kv_index_vmm import TopCap

    a = _rows()
    TopCap._drop_above(NS(alloc=a), 5)
    assert _drawn(a) == [36, 37, 38, 39, 40]


def test_rows_above_a_cap_and_rows_a_move_takes_are_noted():
    from flliper.srt.managers.kv_backing_relief import KvRowCap
    from flliper.srt.mem_cache.allocator.free_trail import take_out
    from flliper.srt.pdflip.d_kv_compact import _take_pages
    from flliper.srt.pdflip.dual_d_compact import _reserve

    a = _rows()
    cap = KvRowCap(a)
    cap.engage(37)
    assert _drawn(a) == [38, 39, 40]
    cap.release()
    assert _drawn(a) == [38, 39, 40] and 40 in a.free_pages.tolist()
    a = _rows()
    KvRowCap(a).engage(30)
    a.drawn.zero_()
    a.free(torch.tensor([31]))                                          # given back above the cap: withheld at once
    assert _drawn(a) == [31] and 31 not in a.free_pages.tolist()
    for take in (lambda a: _take_pages(a, [5, 40]), lambda a: _reserve(a, torch.tensor([5, 40])), lambda a: take_out(a, torch.tensor([5, 40]))):
        a = _rows()
        take(a)
        assert _drawn(a) == [5, 40] and 5 not in a.free_pages.tolist()


def test_a_pool_that_grows_gives_up_its_table():
    a = _rows()
    a.grow_size(60)
    assert a.drawn is None and int(a.alloc(50).numel()) == 50


def test_slots_are_noted_at_every_door():
    from flliper.srt.pdflip.l15_retain import reserve_mamba_slots

    def slots():
        s = MambaSlotAllocator(12, "cpu")
        s.watch()
        return s
    s = slots()
    reserve_mamba_slots(s, [2, 11])
    assert _drawn(s) == [2, 11]
    s = slots()
    assert s.claim_free_slots(torch.tensor([12])) and _drawn(s) == [12]
    s = slots()
    assert s.set_phase_limit(9) and _drawn(s) == [10, 11, 12]
    assert s.set_phase_limit(None) and _drawn(s) == [10, 11, 12] and 12 in s.free_slots.tolist()
    s = slots()
    assert s.set_zone_limit(4, 8) and _drawn(s) == [5, 6, 7, 8]


def test_without_a_table_nothing_is_asked():
    B.note_drawn(NS(), torch.tensor([1]))
    B.note_drawn(NS(drawn=None), torch.tensor([1]))
    a = TokenToKVPoolAllocator(8, torch.float16, "cpu", None, False)
    a.alloc(3)
    assert a.drawn is None
    with pytest.raises(IndexError):
        B.note_drawn(NS(drawn=torch.zeros(4, dtype=torch.bool)), torch.tensor([9]))
