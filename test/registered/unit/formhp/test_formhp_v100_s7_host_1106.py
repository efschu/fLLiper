# SPDX-License-Identifier: Apache-2.0
"""formhp-v100-1106 S7 (host side): the V100 tiers 4 / 5 take swaps -- CPU only, plain pytest.

* a seat in ``CascadeSwapDriver.external_seats`` (an external V100) WITHOUT a lane (``mailbox.vlanes``: switch off / fell back) gets every half
  of a move in the host-RAM mailbox (``job.down`` / ``job.up``), a 3080 seat keeps BAR1; WITH a lane (formhp-v100-directlane-1107) its host halves
  ride the lane (``job.bdown`` / ``job.bup``) like a 3080's -- the build's lane rule (``half_lane``);
* the link rates weigh the plan (``plan_lfu_layer`` with ``peer_bw``): of two partner experts equally hot, the one on the slow-link
  card (the x4 V100) is promoted first; equal / absent rates leave the plan exactly as before;
* ``external_swap_seats`` / ``swap_link_rates`` (construction) and the handshake's 'swap' section from the host's mailbox
  (``formhp_v100_host.swap_section`` -> ``formhp_v100_peer.validate_swap`` accepts it); ``open_swap_mailbox(n_seats, keep_file)``.
"""
from __future__ import annotations

import dataclasses
import importlib.util
import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import pytest
import torch

from flliper.srt import formhp_construct as fc
from flliper.srt import formhp_topology as topo
from flliper.srt.formhp_placement import TIER_CPU, TIER_HOST, TIER_PEER1, TIER_PEER2
from flliper.srt.layers.moe import formhp_swap_cascade as sc
from flliper.srt.layers.moe import formhp_v100_host as vh
from flliper.srt.layers.moe.expert_heat_migration import STATIC_CLASS, tier_class_table
from flliper.srt.layers.quantization import nvfp4_expert_layouts as nl

T4, T5 = 4, 5
PEERS4 = (TIER_PEER1, TIER_PEER2, T4, T5)
SEATS4 = {TIER_PEER1: 0, TIER_PEER2: 1, T4: 2, T5: 3}
MOE = os.path.join(os.path.dirname(os.path.abspath(sc.__file__)))


def _peer_mod():
    spec = importlib.util.spec_from_file_location("formhp_v100_peer_s7h", os.path.join(MOE, "formhp_v100_peer.py"))
    m = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = m
    spec.loader.exec_module(m)
    return m


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_PLACE_COST_ON", "0")
    monkeypatch.delenv("FLLIPER_FORMHP_SWAP_PEER_MARGIN", raising=False)
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_MAIL_OVERFLOW", "1")


# -------------------------------------------------------------------------------------------------------------------- lanes
class _Bar:
    slots = 8
    direct = False


class _Mailbox:
    slots = 8
    bar = _Bar()


class _Lane:
    slots = 8
    disabled = ""


def _build(external, lanes=()):
    d = sc.CascadeSwapDriver.__new__(sc.CascadeSwapDriver)
    d.seat_of_tier = dict(SEATS4)
    d.mailbox = _Mailbox()
    d.mailbox.vlanes = {s: _Lane() for s in lanes}
    d.holder = None
    d.executor = type("_Ex", (), {"tables": None})()
    if external is not None:
        d.external_seats = frozenset(external)
    job = sc._Job(id=1, programs=[], planned={}, link=0, deferred=0)
    job.ring = True  # the given net moves as they are
    # layer 0: host slot 0 <-> tier 5 slot 0 (x4 V100, seat 3), host slot 1 <-> tier 1 slot 0 (3080, seat 0)
    job.moves = [(0, 10, TIER_HOST, 0, T5, 0), (0, 11, T5, 0, TIER_HOST, 0),
                 (0, 12, TIER_HOST, 1, TIER_PEER1, 0), (0, 13, TIER_PEER1, 0, TIER_HOST, 1)]
    d._build_items(job)
    return job


def test_an_external_seat_without_a_lane_moves_through_the_mailbox_and_a_3080_keeps_bar1():
    job = _build({3})
    assert {(it[0], it[3]) for it in job.down} == {(3, 10)} and {(it[0], it[3]) for it in job.up} == {(3, 11)}
    assert {(it[0], it[3]) for it in job.bdown} == {(0, 12)} and {(it[0], it[3]) for it in job.bup} == {(0, 13)}


def test_an_external_seat_with_a_lane_takes_the_lane_like_a_3080():
    job = _build({3}, lanes={3})
    assert not job.down and not job.up
    assert {(it[0], it[3]) for it in job.bdown} == {(3, 10), (0, 12)} and {(it[0], it[3]) for it in job.bup} == {(3, 11), (0, 13)}


def test_without_external_seats_every_host_half_takes_bar1_as_before():
    for mo in (None, ()):
        job = _build(mo)
        assert not job.down and not job.up
        assert {it[3] for it in job.bdown} == {10, 12} and {it[3] for it in job.bup} == {11, 13}


# -------------------------------------------------------------------------------------------------------------------- planner
def _plan(heat, tiers, rates):
    tc = tier_class_table(4)
    ms = {t: v / max(rates.values()) for t, v in rates.items()} if rates else None  # = formhp_construct's peer_margin_scale
    return sc.plan_lfu_layer(np.asarray(heat, np.float64), tiers, sc.CascadeSettings(), tier_class=tc, peer_tiers=PEERS4,
                             peer_bw=rates, step="host", margin_scale=ms)


def _row():
    # host 0-3, tier1 4-7, tier2 8-11, tier4 12-15, tier5 16-19, cpu 20-23
    return [TIER_HOST] * 4 + [TIER_PEER1] * 4 + [TIER_PEER2] * 4 + [T4] * 4 + [T5] * 4 + [TIER_CPU] * 4


def _heat():
    h = [1.0, 40, 40, 40] + [25.0, 2, 2, 2] + [2.0] * 4 + [2.0] * 4 + [25.0, 2, 2, 2] + [0.0] * 4
    return h


def test_the_slow_link_partners_hot_expert_goes_up_first():
    rates = {TIER_PEER1: 20.0, TIER_PEER2: 20.0, T4: 11.1, T5: 3.3}
    got = _plan(_heat(), _row(), rates)
    assert got and got[0].promote == 16 and got[0].promote_from == T5, got  # the x4 V100's expert before the 3080's (4)


def test_equal_or_absent_rates_leave_the_plan_as_before():
    rng = np.random.default_rng(1106)
    for _ in range(20):
        heat = rng.gamma(0.6, 8.0, 24)
        base = _plan(heat, _row(), None)
        for bw in ({}, {t: 7.0 for t in PEERS4}):
            got = _plan(heat, _row(), bw)
            assert [repr(x) for x in got] == [repr(x) for x in base]
    first = _plan(_heat(), _row(), None)
    assert first and first[0].promote == 4  # without rates: the tie breaks by id (the 3080's expert)


# -------------------------------------------------------------------------------------------------------------------- construction
def _cards():
    return (topo.PeerCard(name="3080a", link_gbs=20.0), topo.PeerCard(name="3080b", link_gbs=20.0),
            topo.PeerCard(name="v100a", kernel=topo.KERNEL_SM70_NVFP4_FP16, act_dtype="fp16", link_gbs=11.1),
            topo.PeerCard(name="v100b", kernel=topo.KERNEL_SM70_NVFP4_FP16, act_dtype="fp16", link_gbs=3.3, prefill=False))


def test_external_swap_seats_and_link_rates():
    cards = _cards()
    # the x4 (prefill=False) stays static: an expert swapped into its tier would have no prefill route (mirror / copy are boot-time)
    assert fc.swap_static_seats(cards) == (3,)
    assert fc.external_swap_seats(cards) == frozenset({2})
    assert fc.swap_link_rates(cards) == {TIER_PEER1: 20.0, TIER_PEER2: 20.0, T4: 11.1}
    assert tier_class_table(4, fc.swap_static_seats(cards)) == (0, 1, 1, 2, 1, STATIC_CLASS)
    both = cards[:3] + (dataclasses.replace(cards[3], prefill=True),)  # once the x4 takes prefill rows: both swap
    assert fc.external_swap_seats(both) == frozenset({2, 3}) and fc.swap_static_seats(both) == ()
    assert fc.swap_link_rates(both)[T5] == 3.3
    static = cards[:2] + tuple(dataclasses.replace(c, swaps=False) for c in cards[2:])
    assert fc.external_swap_seats(static) == frozenset() and fc.swap_static_seats(static) == (2, 3)
    ref = topo.reference_cards(2)  # the v2 pair: nothing static, no rates -> the planner as before
    assert fc.swap_static_seats(ref) == () and fc.swap_link_rates(ref) == {} and fc.external_swap_seats(ref) == frozenset()
    assert fc.swap_link_rates(cards[:2]) == {}  # equal rates



def test_the_swap_lock_follows_prefill_zero_and_a_compact_x4_swaps():
    """formhp-pfcompact-1106: the lock is "a seat without prefill rows", not "a V100": the x4 at prefill=1 with COMPACT prefill rows
    computes its own experts in prefill windows -> it swaps (mailbox seat, its link rate in the planner) and stays a cold seat; a
    decode-only card of any kernel is static."""
    cards = _cards()
    x4c = dataclasses.replace(cards[3], prefill=True, pull=False, prefill_rows="compact")
    comp = cards[:3] + (x4c,)
    assert fc.swap_static_seats(comp) == () and fc.external_swap_seats(comp) == frozenset({2, 3})
    assert fc.swap_link_rates(comp)[T5] == 3.3
    assert topo.cold_seats(comp) == (3,) and topo.prefill_seats(comp) == (0, 1, 2, 3) and topo.prefill_mirrors(comp) == {}
    deaf3080 = (dataclasses.replace(cards[0], prefill=False),) + cards[1:3] + (x4c,)
    assert fc.swap_static_seats(deaf3080) == (0,)  # any decode-only card, not only an sm70 one
    assert tier_class_table(4, fc.swap_static_seats(comp)) == tier_class_table(4, ())


def _codec():
    z = lambda *s, dt=torch.uint8: torch.zeros(*s, dtype=dt)  # noqa: E731
    blk = nl.MarlinExpertBlock(z(1, 160, 2560, dt=torch.int32), z(1, 40, 5120, dt=torch.int32),
                               z(1, 160, 1280).view(torch.float8_e4m3fn), z(1, 40, 2560).view(torch.float8_e4m3fn),
                               z(1, 1, dt=torch.bfloat16), z(1, 1, dt=torch.bfloat16))
    return sc.MarlinPayloadCodec.from_block(blk)


class _RV:
    rank = 0

    def gather(self, x):
        return [x]

    def barrier(self):
        pass


@pytest.mark.parametrize("keep", [True, False])
def test_open_swap_mailbox_seats_and_kept_file(tmp_path, keep):
    codec = _codec()
    mb, why = sc.open_swap_mailbox(_RV(), codec, 2, directory=str(tmp_path), use_cuda=False, n_seats=4, keep_file=keep)
    assert mb is not None and why == "", why
    assert mb.n_seats == 4 and mb.tensor.numel() == sc.SwapMailbox.bytes_needed(codec, 2, 4)
    assert os.path.exists(mb.path) is keep
    mb2, _ = sc.open_swap_mailbox(_RV(), codec, 2, directory=str(tmp_path), use_cuda=False)  # the v2 call: 2 seats, unlinked
    assert mb2.n_seats == 2 and not os.path.exists(mb2.path)


def test_the_handshake_swap_section_is_what_the_v100_peer_validates(tmp_path):
    codec = _codec()
    mb, _ = sc.open_swap_mailbox(_RV(), codec, 3, directory=str(tmp_path), use_cuda=False, n_seats=4, keep_file=True)
    P = _peer_mod()
    for seat in (2, 3):
        sw = vh.swap_section(mb, seat)
        assert P.validate_swap(sw) == sw
        assert sw["seat"] == seat and sw["path"] == mb.path and sw["payload_bytes"] == codec.nbytes and sw["spare_per_layer"] == 0
    assert vh.swap_section(mb, 2, spare_per_layer=2)["spare_per_layer"] == 2
    with pytest.raises(vh.V100JoinError, match="seats"):
        vh.swap_section(mb, 4)
    mb.path = ""
    with pytest.raises(vh.V100JoinError, match="file path"):
        vh.swap_section(mb, 2)
