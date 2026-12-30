# SPDX-License-Identifier: Apache-2.0
"""formhp-pf2b-world-1121: the PF2b card tables are derived from the launch's description of the Form, for any number of cards.

(10.-16.11.).
Before: ``RANKS`` (formhp_pf2b_program), ``CARDS5`` / ``V100_CARDS`` / ``CUDA_CARDS`` / ``HOST_CARD`` / ``OWNERS`` (formhp_pf2b_stages) and
``END2_V100_RANKS`` (formhp_v100_peer) were five literals. Pinned here: the pure reader for X in {2, 3, 5, 6}, the fall-back to the five-card world, and -- in a
fresh interpreter per world, because the tables are module constants -- that the importing modules derive the same world. This is the FOUNDATION only: tables
keyed by card name with measured seeds (rates, V100 stage seeds) and call sites that spell a name are listed in the hand-over, not changed here.
"""
import os
import subprocess
import sys

import pytest

from flliper.srt import formhp_pf2b_program as P

RIG = ("name=3080a,link=20.45,prefill=1;name=3080b,link=20.45,prefill=1;name=v100a,kernel=sm70_nvfp4_fp16,dtype=fp16,link=11.1,prefill=1,pull=0,lane_d=0,swaps=1,"
       "vram=16144,bdf=0000:14:00.0;name=v100b,kernel=sm70_nvfp4_fp16,dtype=fp16,link=3.3,prefill=1,rows=compact,pull=0,lane_d=0,swaps=1,vram=16144,bdf=0000:11:00.0")
WORLDS = {
    2: ("name=3080a,prefill=1", (("5090", False), ("3080a", False))),
    3: ("name=3080a,prefill=1;name=3080b,prefill=1", (("5090", False), ("3080a", False), ("3080b", False))),
    5: (RIG, (("5090", False), ("3080a", False), ("3080b", False), ("v100a", True), ("v100b", True))),
    6: (RIG + ";name=v100c,kernel=sm70_nvfp4_fp16,prefill=1", (("5090", False), ("3080a", False), ("3080b", False), ("v100a", True), ("v100b", True), ("v100c", True))),
}


@pytest.mark.parametrize("x", sorted(WORLDS))
def test_the_reader_names_x_cards_in_rank_order_and_marks_the_external_ones(x):
    text, want = WORLDS[x]
    assert P.world_from_env({P.WORLD_PEERS_ENV: text}) == want


def test_the_rig_description_is_the_five_cards_the_tables_were_written_for():
    assert P.world_from_env({P.WORLD_PEERS_ENV: RIG}) == P.WORLD_DEFAULT


def test_no_description_an_unnamed_seat_or_a_double_name_answer_the_default_world():
    assert P.world_from_env({}) == P.WORLD_DEFAULT
    assert P.world_from_env({P.WORLD_PEERS_ENV: "link=20.45,prefill=1;name=3080b,prefill=1"}) == P.WORLD_DEFAULT      # seat 1 has no name: no table by seat
    assert P.world_from_env({P.WORLD_PEERS_ENV: "name=3080a,prefill=1;name=3080a,prefill=1"}) == P.WORLD_DEFAULT      # two cards, one name: ranks would collide
    assert P.world_from_env({P.WORLD_PEERS_ENV: "name=5090,prefill=1"}) == P.WORLD_DEFAULT                            # a partner named like the host


def test_the_host_card_can_be_named():
    w = P.world_from_env({P.WORLD_PEERS_ENV: "name=4090a,prefill=1", P.WORLD_HOST_ENV: "5090ti"})
    assert w == (("5090ti", False), ("4090a", False))


_PROBE = ("import json;"
          "from flliper.srt import formhp_pf2b_program as P, formhp_pf2b_stages as S, formhp_pf2b_order as O, formhp_pf2b_exec as EX, formhp_pf2b_qsa as Q, formhp_pf2b_stagesvc as SV;"
          "from flliper.srt.layers.moe import formhp_v100_peer as V;"
          "print('WORLD ' + json.dumps({'ranks': P.RANKS, 'order_ranks': dict(O.RANKS), 'cards': list(S.CARDS5), 'v100': sorted(S.V100_CARDS), 'cuda': sorted(S.CUDA_CARDS),"
          " 'host': S.HOST_CARD, 'owners': list(S.OWNERS), 'default_order': list(S.DEFAULT_ORDER), 'end2': list(V.END2_V100_RANKS),"
          " 'swap': list(S.SWAP_CARDS), 'ex_swap': list(EX.SWAP_CARDS), 'ex_v100': list(EX.V100_CARDS), 'q_v100': list(Q.V100_CARDS), 'external': list(P.EXTERNAL_CARDS),"
          " 'partners': list(P.PARTNER_CARDS), 'svc_cards': [SV._card_of_rank(r) for r in range(len(P.WORLD) + 1)], 'ex_card_of_rank': [EX.card_of_rank(r) for r in range(len(P.WORLD))]}))")


def _derived(text):
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env.pop(P.WORLD_HOST_ENV, None)
    if text is None:
        env.pop(P.WORLD_PEERS_ENV, None)
    else:
        env[P.WORLD_PEERS_ENV] = text
    out = subprocess.run([sys.executable, "-c", _PROBE], env=env, capture_output=True, text=True, timeout=240)
    line = next((ln for ln in out.stdout.splitlines() if ln.startswith("WORLD ")), None)
    assert line is not None, (out.returncode, out.stderr[-1500:])
    import json

    return json.loads(line[6:])


@pytest.mark.parametrize("x", sorted(WORLDS))
def test_every_table_of_a_fresh_process_is_derived_from_the_same_world(x):
    text, want = WORLDS[x]
    d = _derived(text)
    names = [n for n, _e in want]
    ext = sorted(n for n, e in want if e)
    assert d["cards"] == names and d["owners"] == names and d["default_order"] == names and d["host"] == names[0]
    assert d["ranks"] == {n: i for i, n in enumerate(names)} == d["order_ranks"]
    assert d["v100"] == ext and d["cuda"] == sorted(n for n, e in want if not e)
    assert d["end2"] == sorted(names.index(n) for n in ext)          # the V100 boards' ranks: none in a world without one (was a KeyError at import)
    # the call-site tables (were the 3080 pair / the V100 pair by name in formhp_pf2b_stages, _exec, _qsa and _stagesvc): rank order, derived
    ext_ranked = [n for n, e in want if e]
    partners = [n for n, e in want[1:] if not e]
    assert d["external"] == ext_ranked == d["ex_v100"] == d["q_v100"]
    assert d["partners"] == partners == d["swap"] == d["ex_swap"]
    assert d["svc_cards"] == names + [f"rank{len(names)}"] and d["ex_card_of_rank"] == names


def test_a_process_without_a_description_has_todays_five_card_tables():
    d = _derived(None)
    assert d["cards"] == ["5090", "3080a", "3080b", "v100a", "v100b"] and d["ranks"] == {"5090": 0, "3080a": 1, "3080b": 2, "v100a": 3, "v100b": 4}
    assert d["v100"] == ["v100a", "v100b"] and d["cuda"] == ["3080a", "3080b", "5090"] and d["end2"] == [3, 4]


def test_is_external_reads_the_world_not_the_spelling_of_a_name():
    assert P.is_external("v100a") and P.is_external("v100b") and not P.is_external("3080a") and not P.is_external("5090")
    assert not P.is_external("v100z")                                # a name the world does not describe is no external card, however it is spelled
