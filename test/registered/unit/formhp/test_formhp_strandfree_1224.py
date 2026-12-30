# SPDX-License-Identifier: Apache-2.0
"""FORMHP-WEIGHTS-POOL and the ledger (CPU only): two places where the main card's VRAM was lost to the experts or missing in the book.

1. The weights of a server without a memory saver loaded into a private pool whose free blocks never go back: 852 MiB on the 422B, 516 of them in 19 empty segments. Without the pool the plan books none of it,
   from the first start on -- the figure an earlier start measured stays in the store for a build that has the pool.
2. 3 416 MiB of lent expert rows on a pass post of 2 574 -- the 842 beyond it counted as lying in torch's cached blocks: used 533 MiB above the book."""
import contextlib
import os
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402
import torch  # noqa: E402

from test_formhp_passpost_1219 import _led, _quiet_env  # noqa: E402,F401
from test_formhp_vramledger_1029 import _store, roomy_card  # noqa: E402,F401
from flliper.srt import formhp_lend_rows as LR  # noqa: E402
from flliper.srt import formhp_vram_ledger as vl  # noqa: E402
from flliper.srt.constants import GPU_MEMORY_TYPE_WEIGHTS  # noqa: E402
from flliper.srt.managers import pdflip_memory_saver as ms  # noqa: E402
from flliper.srt.utils.torch_memory_saver_adapter import TorchMemorySaverAdapter  # noqa: E402

MIB = 1 << 20


# ------------------------------------------------------------------------------------------------------------------------------- 1. the weights' pool
@pytest.fixture
def pools(monkeypatch):
    log = []

    class Pool:
        id = 7

    @contextlib.contextmanager
    def use(pool):
        log.append("pool")
        yield

    monkeypatch.setattr(torch.cuda, "MemPool", Pool, raising=False)
    monkeypatch.setattr(torch.cuda, "use_mem_pool", use, raising=False)
    monkeypatch.setattr(ms, "_TAG_MEM_POOLS", {})
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: log.append("empty"))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda *a: 900 * MIB)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda *a: 400 * MIB)
    monkeypatch.setenv("FLLIPER_FORMHP", "1")
    monkeypatch.delenv("FLLIPER_FORMHP_WEIGHTS_OWN_POOL", raising=False)
    monkeypatch.delenv(ms.WEIGHTS_RESIDENT_ENV, raising=False)
    return log


def _load(adapter, log):
    with ms.weights_region(adapter, GPU_MEMORY_TYPE_WEIGHTS, enable_cpu_backup=False) as tag:
        assert tag == GPU_MEMORY_TYPE_WEIGHTS and ms.current_weights_region_tag() == tag      # the census still reads the name
        log.append("load")
    return log


def test_without_a_memory_saver_the_weights_need_no_pool_of_their_own(pools):
    """The adapter a server without ``--enable-memory-saver`` really gets. MUTANT: ["pool", "load"], and what the load left free stays for the run."""
    assert _load(TorchMemorySaverAdapter.create(False), pools) == ["load", "empty"]
    assert ms._TAG_MEM_POOLS == {} and ms.tag_pool_occupancy(GPU_MEMORY_TYPE_WEIGHTS) is None  # nothing for the ledger to book


@pytest.mark.parametrize("why", ["saver", "switch", "no_form_b", "silent"])
def test_everybody_else_keeps_it(pools, monkeypatch, why):
    ad = types.SimpleNamespace(region=lambda tag, enable_cpu_backup=False: contextlib.nullcontext())
    if why != "silent":                                             # (an adapter that does not say whether it is on)
        ad.enabled = why == "saver"
    if why == "switch":
        monkeypatch.setenv("FLLIPER_FORMHP_WEIGHTS_OWN_POOL", "1")
    if why == "no_form_b":
        monkeypatch.delenv("FLLIPER_FORMHP")
    assert _load(ad, pools) == ["pool", "load"]


def _planned(path):
    card = vl.plan_ledger(key="k", totals_mib=(32607,), user_reserve_mib=(0,), roles=("host",), path=path).cards[0]
    return card.side_mib.get(vl.TAGPOOL_ITEM), sum(card.side_mib.values())


@pytest.mark.parametrize("saver,switch,books", [(False, None, False), (False, "1", True), (True, None, True)], ids=["no pool", "own pool", "the Qwen's saver"])
def test_the_plan_books_an_earlier_starts_pool_only_where_this_one_has_it(pools, _store, monkeypatch, saver, switch, books):  # noqa: F811
    """What the pools held is measured at every start and handed to the next plan. A start without pools measures nothing, so the figure stood in the store for good: the plan went on booking 652 MiB that were
    there, and no expert got them. MUTANT: the figure read whatever the server's arguments say."""
    from flliper.srt import runtime_context as rc

    monkeypatch.setattr(rc, "get_server_args", lambda: types.SimpleNamespace(enable_memory_saver=saver))
    if switch is not None:
        monkeypatch.setenv(ms.WEIGHTS_OWN_POOL_ENV, switch)
    vl.update_card("k", 0, lambda e: e.update(tagpool_inactive_mib=651.4, outside_beyond_mib=40.0))
    post, side = _planned(_store)
    assert post == (652 if books else None)
    monkeypatch.setattr(vl, "_weights_have_no_pool", lambda: False)
    whole = _planned(_store)[1]
    assert whole - side == (0 if books else 652) and vl.card_entry("k", 0)["tagpool_inactive_mib"] == 651.4      # an older build finds its figure


def test_nobodys_arguments_leave_the_post_as_it_was_measured(pools, _store, monkeypatch):  # noqa: F811
    from flliper.srt import runtime_context as rc

    def none():
        raise ValueError("no server arguments here")

    monkeypatch.setattr(rc, "get_server_args", none)
    vl.update_card("k", 0, lambda e: e.update(tagpool_inactive_mib=651.4))
    assert _planned(_store)[0] == 652


# ------------------------------------------------------------------------------------------------------------------------------- 2. the book
def _full_loan(roomy_card):  # noqa: F811
    led = _led(28456 - 1044, post=2574)
    led.book("allocator cache", 1044, "serve")
    return led


def test_lent_expert_rows_beyond_the_pass_post_are_booked(roomy_card):  # noqa: F811
    assert vl.LEND_ROWS_SCOPE == LR.LEDGER_NAME
    led = _full_loan(roomy_card)
    base = led.booked_mib()
    led.hold(vl.LEND_ROWS_SCOPE, 2278.0, lent=True)
    assert led.booked_mib() == pytest.approx(base)                   # inside the pass post, as before
    led.hold(vl.LEND_ROWS_SCOPE, 3416.0, lent=True)
    assert led.booked_mib() == pytest.approx(base + 3416 - 2574)     # MUTANT: base -- the allocator cache's 1 044 "covered" pages of the driver's


def test_a_prompts_pass_and_the_rows_beside_it_are_booked_whole_while_the_card_has_room(roomy_card):  # noqa: F811
    """A pass takes new memory, the allocator's empty blocks stay where they are. MUTANTS: they are said to have the pass's 426 beyond the post (k26, on a card with 1 577 MiB left) -- and with the rows paid by the
    post first, the 285 more it is pushed out by as well: 711 MiB on the card that no book names."""
    led = _full_loan(roomy_card)
    base = led.booked_mib()
    led.hold("prefill chunk (FORMHP-CHUNK-FIT need)", 3000.0, lent=True)
    assert led.booked_mib() == pytest.approx(base + 3000 - 2574)
    led.hold(vl.LEND_ROWS_SCOPE, 285.0, lent=True)
    assert led.booked_mib() == pytest.approx(base + 3000 + 285 - 2574)


def test_only_on_a_full_card_a_pass_stands_in_the_cache_post(roomy_card):  # noqa: F811
    led = _full_loan(roomy_card)
    base, total = led.booked_mib(), led.nvml_total_mib
    room = total - base
    led.hold(vl.LEND_ROWS_SCOPE, 285.0, lent=True)
    for beyond in (room - 1, room, room + 1, room + 1044):               # (as much as torch can hand back: the card is full, and not over)
        led.hold("prefill chunk (FORMHP-CHUNK-FIT need)", 2574.0 - 285 + beyond, lent=True)
        assert led.booked_mib() == pytest.approx(min(total, base + beyond))
    led.hold("prefill chunk (FORMHP-CHUNK-FIT need)", 2574.0 - 285 + room + 1044 + 50, lent=True)
    assert led.booked_mib() == pytest.approx(total + 50)


def test_the_measured_cache_rest_is_not_hidden_behind_lent_rows(roomy_card, monkeypatch):  # noqa: F811
    from flliper.srt.planner import graph_pool_ledger as gpl

    monkeypatch.setattr(gpl, "last_graph_private_free_bytes", lambda: 1148 * MIB)
    led = _full_loan(roomy_card)
    s = types.SimpleNamespace(reserved=(17596 + 1148 + 3000) * MIB, allocated=17596 * MIB)
    led.hold(vl.LEND_ROWS_SCOPE, 3416.0, lent=True)
    led._cache_rest_t = -1e18
    led._refresh_cache_rest(s, 1e6)
    assert led.cache_rest_mib == pytest.approx(3000 - 1044)          # MUTANT: 0, "rest=0 MiB" in every line
