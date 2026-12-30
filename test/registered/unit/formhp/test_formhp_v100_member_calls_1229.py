# SPDX-License-Identifier: Apache-2.0
"""What a V100 that is a rank of the world asks of its library, for every form it can be handed: the words of its start (``formhp_onecat_tier.build_onecat_experts``) and the calls of its rounds (``OneCatTierExperts``).
RED before for GGUF, int4 and NVFP4 grouped: they had only run as cards of their own process, their constructors did not know ``prefill_ladder``, and a call of more than 16 rows had no method to go to."""

from __future__ import annotations

import importlib
import inspect
import os
from types import SimpleNamespace as NS

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest
import test_formhp_v100_formats_1107 as FT
import torch

from flliper.srt import formhp_peer_pfgraph as PFG
from flliper.srt.layers.moe import formhp_onecat_tier as OT
from flliper.srt.layers.moe import formhp_v100_experts as X
from flliper.srt.layers.moe import formhp_v100_forms as F
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

QT, H, I, E, K = FT.QT, 256, 256, 6, 2
HELD = {0: [1, 3, 4], 1: [0, 2, 5]}
QUIET = lambda s: None  # noqa: E731
#: (format, form) -> (module, class) of all that ``make_experts`` hands out
LIBRARIES = {("nvfp4", "fast"): ("", "V100Experts"), ("nvfp4", "grouped"): ("", "V100ExpertsGrouped"), ("exl3", "raw"): ("_exl3", "V100ExpertsExl3"), ("gguf", "raw"): ("_gguf", "V100ExpertsGguf"),
             ("int4", "raw"): ("_int4", "V100ExpertsInt4"), ("mxfp4", "grouped"): ("_tm", "V100ExpertsTm"), ("fp8", "grouped"): ("_tm", "V100ExpertsTm")}


def _class(key):
    mod, name = LIBRARIES[key]
    return getattr(importlib.import_module("flliper.srt.layers.moe.formhp_v100_experts" + mod), name)


@pytest.mark.parametrize("key", list(LIBRARIES), ids="-".join)
def test_every_library_takes_the_words_of_a_members_start_and_has_its_calls(monkeypatch, key):
    cls, mod = _class(key), importlib.import_module("flliper.srt.layers.moe.formhp_v100_experts" + LIBRARIES[key][0])
    took = {}

    def stand_in(*a, **kw):
        inspect.signature(cls.__init__).bind(None, *a, **kw)                    # (as Python would: a word it does not know is a TypeError)
        took.update(kw)
        return NS()

    monkeypatch.setattr(mod, cls.__name__, stand_in)
    sel = NS(format=key[0], form=key[1], on_line=lambda *a, **k: str(key))
    lib = OT.build_onecat_experts("/c", {0: [1, 2]}, "cuda:0", spare={0: 5}, spare_booked={0: 1}, decode_ladder=[4, 1, 2], prefill_ladder=[64, 128], prefill_graph=False, log=QUIET,
                                  make=lambda *a, **k: X.make_experts(*a, selection=sel, **k))
    assert took["spare"] == {0: 5} and took["spare_booked"] == {0: 1}
    assert took.get("prefill_ladder", getattr(lib, "prefill_ladder", None)) == (64, 128) and sorted(took.get("decode_ladder") or lib.decode_ladder) == [1, 2, 4]
    for name in ("decode_into", "work_for", "_prefill", "partial", "holds"):
        assert callable(getattr(cls, name, None)), name


def _gguf(tmp_path):
    types = [(QT.Q4_K, QT.Q4_K, QT.Q6_K), (QT.Q8_0, QT.Q8_0, QT.Q8_0)]
    d, bank = FT._mk_dir(tmp_path, types, H, I, E, K)
    return d, FT.GgmlOpsRef(), {l: FT._mats(bank, l, types, range(E)) for l in range(2)}


def _int4(tmp_path):
    d = str(tmp_path / "ck")
    truth = FT._int4_checkpoint(d, H, I, E, K, 2, 32, True, torch.Generator().manual_seed(7))
    return d, FT.Wna16RefOps(), {l: {e: tuple(FT._deq_int4(truth[(l, e, p)], True) for p in ("gate_proj", "up_proj", "down_proj")) for e in range(E)} for l in range(2)}


@pytest.mark.parametrize("make", [_gguf, _int4], ids=["gguf", "int4"])
def test_a_members_rounds_and_prompts_are_right(tmp_path, monkeypatch, make):
    """By the rows of its own arena, as the host asks it: a decode round's rows take the recorded body up to the ladder's top, a prompt's the other way."""
    d, ops, mats = make(tmp_path)
    lib = OT.build_onecat_experts(d, HELD, FT.CPU, spare={0: 9, 1: 9}, spare_booked={0: 2, 1: 0}, decode_ladder=[1, 2, 4], prefill_ladder=[8, 16], log=QUIET,
                                  make=lambda *a, **k: X.make_experts(*a, ops=ops, prefill_slab_tokens=16, **k))
    assert (lib.decode_ladder, lib.prefill_ladder, lib.plan["slots"]) == ((1, 2, 4), (8, 16), 5 + 3)
    tier, went = OT.OneCatTierExperts(lib), []
    assert tier.decode_max_tokens == 4
    for name in ("decode_into", "partial"):
        monkeypatch.setattr(lib, name, lambda *a, _f=getattr(lib, name), _n=name: went.append(_n) or _f(*a))
    gen = torch.Generator().manual_seed(3)
    for l, ex in HELD.items():
        for T in (1, 4, 5, 16, 35, 70):
            h, w = (torch.randn(T, H, generator=gen) * 0.5).bfloat16(), torch.softmax(torch.randn(T, K, generator=gen), 1)
            slots = torch.stack([torch.randperm(len(ex) + 2, generator=gen)[:K] for _ in range(T)]).to(torch.int32)
            slots = torch.where(slots < len(ex), slots, -1)                       # (-1: his expert lies on another card)
            ids = torch.where(slots >= 0, torch.tensor(ex, dtype=torch.int32)[slots.clamp(min=0).long()], -1)
            want = FT.ref_moe(h.float(), ids, w, set(ex), mats[l], H)
            went.clear()
            got = tier(l, h, slots, w)
            assert went == ["decode_into" if T <= 4 else "partial"] and got.shape == (T, H) and FT.rel(got, want) < 5e-3, (l, T, went)
    with pytest.raises(IndexError):
        tier._id_table[0][lib.cap[0]]                                             # (the table the rounds read is as long as the arena has rows)


def test_an_arena_whose_rows_have_their_memory_from_the_beginning_makes_the_paid_ones(tmp_path):
    d, ops, _ = _gguf(tmp_path)
    x = X.make_experts(d, HELD, FT.CPU, ops=ops, spare={0: 100, 1: 100}, spare_booked={0: 2, 1: 0}, log=QUIET)
    assert x.cap == {0: 5, 1: 3} and [int(x.w2[l].shape[0]) for l in x.layers] == [5, 3]
    assert X.make_experts(d, HELD, FT.CPU, ops=ops, spare=1, log=QUIET).cap == {0: 4, 1: 4}


@pytest.mark.parametrize("key", list(LIBRARIES), ids="-".join)
def test_what_cannot_be_recorded_says_so_before_room_is_made_for_it(key):
    """GGUF sorts a prompt's lanes on the host, int4 asks the card expert by expert: a recording of either would fail in the middle."""
    why = getattr(_class(key), "pieces_off", "")
    assert bool(why) == (key[0] in ("gguf", "int4"))
    g = NS(partial_slot_bytes=8, prefill_partial_bytes=8)
    me = NS(ex=NS(exchange_mode="put", pull=False), rt=NS(experts=NS(lib=NS(pieces_off=why))), g=g)
    assert PFG.PeerPfPieces._static_reason(me) == (why or None)
    assert PFG.PeerPfPieces._static_reason(NS(ex=me.ex, rt=NS(experts=NS()), g=g)) is None                       # (a 3080's experts have no library)
    assert F.MemberCalls.pieces_off == ""
