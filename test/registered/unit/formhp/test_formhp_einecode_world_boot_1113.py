# SPDX-License-Identifier: Apache-2.0
"""formhp-einecode boot setup of the V100 world members (13.11.2026, main's point 1): ``entrypoints/foreign_world_boot.py`` derives the world numbers; nothing is guessed.

Pinned: the plan for host ordinals 0,1,2 + V100 ranks 3/4 (virtual ordinals, roles, the attention ratio on the host only, the specs in mode scheduler that ``foreign_rank.parse_specs`` accepts and
resolves to ``scheduler`` mode, DREI_V100_PEERS empty, EXTERNAL_PEERS 0); refusals by name (gap, duplicate card, bad notation, host ordinal that is virtual, nothing left after the corridor);
the ``--extra-d`` extension (roles replaced, user reserve extended, the Form A moe words dropped like nf-nvfp4-b.env:267, a colliding flag refused); the V100 seats and budgets from the running profile's FLLIPER_FORMHP_PEER_CARDS; the virtual base equals ``foreign_rank_cards.FOREIGN_ORDINAL_BASE``; the CLI.
Mutant: a V100 rank placed on a real-looking ordinal.
"""
from __future__ import annotations

import os
import subprocess
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from flliper.srt.entrypoints import foreign_rank as fr  # noqa: E402
from flliper.srt.entrypoints import foreign_rank_cards as fc  # noqa: E402
from flliper.srt.entrypoints import foreign_world_boot as wb  # noqa: E402

FOREIGN = [(3, "0000:14:00.0"), (4, "0000:11:00.0")]


def test_the_plan_of_the_five_rank_world():
    p = wb.plan([0, 1, 2], FOREIGN, totals_mib=[16384, 16384])
    assert p.tp_size == 5 and p.rank_gpu_id == (0, 1, 2, 1003, 1004)
    assert p.rank_role == ("host", "worker", "worker", "worker", "worker") and p.rank_tp_ratio == (1, 0, 0, 0, 0)
    assert p.gpu_memory_mib_tail == (16384 - 1024, 16384 - 1024)
    assert p.extra_d_words() == ["--tp-size", "5", "--rank-gpu-id", "0,1,2,1003,1004", "--rank-role", "host,worker,worker,worker,worker", "--rank-tp-ratio", "1,0,0,0,0"]
    env = p.env()
    assert env["DREI_V100_PEERS"] == "" and env["FLLIPER_FORMHP_EXTERNAL_PEERS"] == "0"


def test_the_specs_are_accepted_by_the_launcher_and_resolve_to_scheduler_mode():
    p = wb.plan([0, 1, 2], FOREIGN)
    specs = fr.parse_specs(p.env()["FLLIPER_FOREIGN_RANKS"])
    assert sorted(specs) == [3, 4] and specs[3].bdf == "0000:14:00.0" and specs[3].python == "/opt/flliper/v100/bin/python"
    assert fr.resolve_mode(specs[3], p.tp_size) == "scheduler" and fr.resolve_mode(specs[4], p.tp_size) == "scheduler"
    assert fr.resolve_mode(specs[3], 3) == "scheduler", "an explicit mode wins even against a world of 3"


def test_the_virtual_base_is_the_one_the_cards_module_uses():
    assert wb.VIRTUAL_ORDINAL_BASE == fc.FOREIGN_ORDINAL_BASE and fc.virtual_ordinal(3) == wb.plan([0, 1, 2], FOREIGN).rank_gpu_id[3]


@pytest.mark.parametrize("host,foreign,match", [
    ([0, 1, 2], [(4, "0000:14:00.0")], "continue the world directly"),
    ([0, 1, 2], [(2, "0000:14:00.0")], "continue the world directly"),
    ([0, 1, 2], [(3, "0000:14:00.0"), (4, "0000:14:00.0")], "named twice"),
    ([0, 1000, 2], [(3, "0000:14:00.0")], "real CUDA ordinal"),
    ([], [(0, "0000:14:00.0")], "at least one"),
])
def test_refusals_are_named(host, foreign, match):
    with pytest.raises(wb.WorldBootError, match=match):
        wb.plan(host, foreign)


def test_nothing_left_after_the_corridor_is_named():
    with pytest.raises(wb.WorldBootError, match="leaves nothing"):
        wb.plan([0, 1, 2], FOREIGN, totals_mib=[1024, 16384])
    with pytest.raises(wb.WorldBootError, match="totals for"):
        wb.plan([0, 1, 2], FOREIGN, totals_mib=[16384])


@pytest.mark.parametrize("text", ["3", "x@0000:14:00.0", "3@14:00.0", "3@0000:14:00.9", ""])
def test_the_foreign_notation_is_strict(text):
    with pytest.raises(wb.WorldBootError):
        wb.parse_foreign(text)
    assert wb.parse_foreign("3@0000:14:00.0 4@0000:11:00.0") == [(3, "0000:14:00.0"), (4, "0000:11:00.0")]


PEER_CARDS = ("name=3080a,link=20.45,prefill=1;name=3080b,link=20.45,prefill=1;name=v100a,kernel=sm70_nvfp4_fp16,dtype=fp16,link=11.1,prefill=1,pull=0,lane_d=0,swaps=1,vram=15000,bdf=0000:14:00.0;"
              "name=v100b,kernel=sm70_nvfp4_fp16,dtype=fp16,link=3.3,prefill=1,rows=compact,pull=0,lane_d=0,swaps=1,vram=15000,bdf=0000:11:00.0")   # gapA.sh:25 (the running profile)


def test_the_v100_seats_come_from_the_peer_cards_of_the_running_profile():
    foreign, vram = wb.foreign_from_peer_cards(3, PEER_CARDS)
    assert foreign == [(3, "0000:14:00.0"), (4, "0000:11:00.0")] and vram == [15000, 15000], "seat s = world rank s + 1: v100a rank 3 (bdf 14:00.0), v100b rank 4 (11:00.0)"
    p = wb.plan([0, 1, 2], foreign, budgets_mib=vram)
    assert p.gpu_memory_mib_tail == (15000, 15000), "the profile's own vram=, not a derived number"
    # the unchanged string still parses for the world of 5: four partner seats, as before two TP peers + two external peers
    from flliper.srt import formhp_topology as ft

    cards = ft.parse_peer_cards(PEER_CARDS, 4)
    assert [c.name for c in cards] == ["3080a", "3080b", "v100a", "v100b"] and cards[2].vram_mib == 15000 and cards[2].bdf == "0000:14:00.0"
    assert ft.external_cards(4, {"FLLIPER_FORMHP_EXTERNAL_PEERS": "0", "FLLIPER_FORMHP_PEER_CARDS": PEER_CARDS}) == (), "no external partners in a world that contains the V100"


@pytest.mark.parametrize("text,match", [("name=3080a,link=1,prefill=1", "no seat of the peer cards names a bdf"),
                                        ("name=a,prefill=1;name=b,prefill=1;name=v,prefill=1,bdf=0000:14:00.0", "no vram"),
                                        ("name=v,prefill=1,vram=1,bdf=0000:14:00.0", "first 3 ranks are host ranks")])
def test_peer_cards_refusals_are_named(text, match):
    with pytest.raises(wb.WorldBootError, match=match):
        wb.foreign_from_peer_cards(3, text)


D_BODY = ("--max-running-requests 32 --rank-role host,worker,worker --rank-tp-ratio 1,0,0 --rank-user-reserve-mib 0,0,0 --rank-moe-ratio 183,137,168 "
          "--rank-moe-resident-fraction 0.5,0.5,0.5 --speculative-draft-placement solo")


def test_extra_d_is_brought_to_the_world_roles_replaced_reserve_extended_form_a_words_dropped():
    p = wb.plan([0, 1, 2], FOREIGN)
    text, notes = wb.extend_extra_d(D_BODY, p)
    words = text.split()
    assert "--rank-role host,worker,worker,worker,worker" in text and "--rank-tp-ratio 1,0,0,0,0" in text and "--rank-user-reserve-mib 0,0,0,0,0" in text
    assert "--rank-moe-ratio" not in text and "--rank-moe-resident-fraction" not in text and len(notes) == 2 and all("Form B" in n for n in notes)
    assert "--tp-size" not in words and "--rank-gpu-id" not in words, "the launcher extends its own --tp-size / --rank-gpu-id / --rank-gpu-memory-mib (launcher._world_member_rank_gpu_id, argv_d)"
    assert "--max-running-requests 32" in text and text.count("--rank-role") == 1


def test_extra_d_without_roles_gets_them_appended_and_a_wrong_length_or_collision_is_named():
    p = wb.plan([0, 1, 2], FOREIGN)
    text, _ = wb.extend_extra_d("--max-running-requests 32", p)
    assert text == "--max-running-requests 32 --rank-role host,worker,worker,worker,worker --rank-tp-ratio 1,0,0,0,0"
    with pytest.raises(wb.WorldBootError, match="neither the host world's 3 nor the world's 5"):
        wb.extend_extra_d("--rank-role host,worker", p)
    with pytest.raises(wb.WorldBootError, match="already carries --tp-size"):
        wb.extend_extra_d("--tp-size 3", p)


def test_mutant_a_v100_rank_on_a_real_looking_ordinal_would_be_a_host_card():
    p = wb.plan([0, 1, 2], FOREIGN)
    assert all(g >= wb.VIRTUAL_ORDINAL_BASE for g in p.rank_gpu_id[3:]) and all(g < wb.VIRTUAL_ORDINAL_BASE for g in p.rank_gpu_id[:3])


def test_the_cli_prints_the_environment_and_the_words():
    py = os.path.join(os.path.abspath(os.path.join(HERE, "..", "..", "..", "..")), "python", "flliper", "srt", "entrypoints", "foreign_world_boot.py")
    r = subprocess.run([sys.executable, "-I", py, "--host-ordinals", "0,1,2", "--foreign", "3@0000:14:00.0,4@0000:11:00.0", "--totals-mib", "16384,16384"], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    assert "DREI_V100_PEERS=''" in r.stdout and "FLLIPER_FORMHP_EXTERNAL_PEERS=0" in r.stdout and "RANK_GPU_MEMORY_MIB_TAIL=15360,15360" in r.stdout
    pc = subprocess.run([sys.executable, "-I", py, "--host-ordinals", "0,1,2", "--peer-cards", PEER_CARDS], capture_output=True, text=True, timeout=60)
    assert pc.returncode == 0 and "RANK_GPU_MEMORY_MIB_TAIL=15000,15000" in pc.stdout, pc.stderr
    bad = subprocess.run([sys.executable, "-I", py, "--host-ordinals", "0,1,2", "--foreign", "5@0000:14:00.0"], capture_output=True, text=True, timeout=60)
    assert bad.returncode == 2 and "continue the world" in bad.stderr


def test_the_launcher_extends_the_profiles_vectors_by_one_value_per_member_no_profile_edit():
    text, notes = wb.extend_vectors(D_BODY, 2)
    assert "--rank-role host,worker,worker,worker,worker" in text and "--rank-tp-ratio 1,0,0,0,0" in text and "--rank-user-reserve-mib 0,0,0,0,0" in text
    assert "--rank-moe-ratio" not in text and "--rank-moe-resident-fraction" not in text and "--max-running-requests 32" in text and "--speculative-draft-placement solo" in text
    assert len(notes) == 5
    assert wb.extend_vectors("--max-running-requests 32", 2)[0] == "--max-running-requests 32", "a profile without those vectors is untouched"


def test_the_launcher_hook_is_gated_by_the_members_and_runs_inside_the_formhp_block():
    src = open(os.path.join(os.path.dirname(wb.__file__), "..", "pdflip", "launcher.py")).read()
    a = src.index("_n_members = _ft_m.world_member_count()")
    assert "if _n_members and ns.extra_d:" in src[a:a + 200] and "_fwb.extend_vectors(str(ns.extra_d), _n_members)" in src[a:a + 600]
    assert src.rindex("if getattr(ns, \"formhp\", False) and not ns.teardown:", 0, a) > src.rindex("def main(", 0, a), "inside main's --formhp block, after apply_formhp"
