# SPDX-License-Identifier: Apache-2.0
"""formhp-vramhaus-1108 V100 HOUSEHOLD.

Pinned (CPU only): the peer's board word 7 layout == the host's reader; the host mirror (armed at the first published word, card = board rank = PF2b's
RANKS v100a 3 / v100b 4); a stale heartbeat counts no free; the switch; a PF2b stage ask on a V100 is granted from its free, refused by name beyond it (a
V100 lends no rows); the join registers every SERVING seat; the heartbeat publishes nothing inside a graph capture; each partner card folds its own line.
One file, plain pytest, never -n.
"""

from __future__ import annotations

import importlib.util
import os
import sys
import time
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

from flliper.srt import feature_effect_lines as fel  # noqa: E402
from flliper.srt import formhp_detach as d  # noqa: E402
from flliper.srt import formhp_vram_haus as vh  # noqa: E402
from flliper.srt.layers.moe import formhp_control as fc  # noqa: E402
from flliper.srt.layers.moe import formhp_v100_host as vhost  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

MOE = os.path.dirname(os.path.abspath(fc.__file__))


def _peer_mod():
    spec = importlib.util.spec_from_file_location("formhp_v100_peer_vramhaus", os.path.join(MOE, "formhp_v100_peer.py"))
    m = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = m
    spec.loader.exec_module(m)
    return m


P = _peer_mod()


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMHAUS", "1")
    monkeypatch.delenv("FLLIPER_FORMHP_VRAMHAUS_V100", raising=False)
    vh.reset_for_tests()
    P._VRAM_STATE.update(capturing=0, stage_mib=0, seq=0, posts=0, skipped_capture=0, fails=0)
    yield
    vh.reset_for_tests()


class _Src:
    """The host's view of a V100 slot: (word 7, heartbeat ns)."""

    def __init__(self):
        self.word = 0
        self.beat = time.monotonic_ns()

    def __call__(self):
        return self.word, self.beat


# ---------------------------------------------------------------------------------------------------------------------------------------------
# 1. the word
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_peer_word_layout_is_the_hosts():
    assert P.VRAM_WORD == 7 and P.VRAM_TAG == vh.V100_VRAM_TAG
    w = P.pack_vram(9123, 512, 3000, 7)
    assert vh.unpack_v100_word(w) == {"free": 9123, "swap": 512, "stage": 3000, "seq": 7}
    assert vh.unpack_v100_word(0) is None and vh.unpack_v100_word(w & ~(0xFF << 56)) is None
    assert vh.unpack_v100_word(P.pack_vram(70000, -5, 1, 300))["free"] == 0xFFFF   # clamped, never a torn neighbour field


def test_peer_board_writes_word_7_of_its_slot_and_the_host_board_reads_it(tmp_path):
    hb = d.DetachBoard(str(tmp_path / "b.board"), 5, create=True)
    pb = P.Board(hb.path, 5, 3)
    P.set_stage_mib(2048)
    pb.publish_vram(9000, 512, P._VRAM_STATE["stage_mib"])
    got = vh.unpack_v100_word(int(hb._u64[hb._w(3, 7)]))
    assert got["free"] == 9000 and got["swap"] == 512 and got["stage"] == 2048
    assert int(hb._u64[hb._w(4, 7)]) == 0, "only its own slot"


def test_no_vram_reading_inside_a_graph_capture():
    with P.capture_guard():
        assert P._VRAM_STATE["capturing"] == 1
    assert P._VRAM_STATE["capturing"] == 0
    src = open(os.path.join(MOE, "formhp_v100_peer.py")).read()
    assert "with capture_guard(), torch.cuda.graph(" in src, "the round graphs' capture holds the guard"
    i = src.index("def start_heartbeat")
    assert 'if _VRAM_STATE["capturing"]:' in src[i:i + 1600], "the heartbeat skips the reading while a capture runs"


def test_peer_stays_import_free():
    """S5a / einecode S2 replace the 'imports no flliper' pin of 1109 (the peer is a member of the tree on purpose, lean hull v100_rank.py): the exact set of
    flliper modules it may import (ONE list, test_formhp_nocpu_1108.PEER_TREE_MODULES), and nothing heavy."""
    import ast

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import test_formhp_nocpu_1108 as nc

    tree = ast.parse(open(os.path.join(MOE, "formhp_v100_peer.py")).read())
    got = nc.peer_tree_modules(os.path.join(MOE, "formhp_v100_peer.py"))
    assert got == nc.PEER_TREE_MODULES, (sorted(set(got) - set(nc.PEER_TREE_MODULES)), sorted(set(nc.PEER_TREE_MODULES) - set(got)))
    mods = [a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names] + [n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)]
    assert not [m for m in mods if m.split(".")[0] in ("transformers", "sglang", "sgl_kernel", "flashinfer", "msgspec", "vllm")], mods


# ---------------------------------------------------------------------------------------------------------------------------------------------
# 2. the host mirror
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_v100_household_is_armed_at_the_first_published_word():
    src = _Src()
    vh.register_v100(3, src, total_mib=16384.0, label="seat 2 bdf 0000:14:00.0", plan_mib=5200.0)
    assert vh.get(3) is None, "before SERVING the peer published nothing"
    src.word = P.pack_vram(9000, 512, 0, 1)
    h = vh.get(3)
    assert h is not None and h.snapshot.card == 3 and h.snapshot.total_mib == 16384.0
    assert h.snapshot.free_mib == 9000.0 and not h.snapshot.lend_ok
    src.word = P.pack_vram(6000, 512, 3000, 2)
    assert vh.get(3).snapshot.free_mib == 6000.0 and vh.get(3).v100["stage"] == 3000
    assert vh.v100_cards() == (3,)


def test_a_stale_heartbeat_counts_no_free():
    src = _Src()
    vh.register_v100(4, src, total_mib=16384.0)
    src.word = P.pack_vram(9000, 512, 0, 1)
    h = vh.get(4)
    t_free = h.snapshot.free_t
    src.word = P.pack_vram(100, 512, 0, 2)
    src.beat = time.monotonic_ns() - int(5e9)            # the peer stopped beating 5 s ago
    h2 = vh.get(4)
    assert h2.snapshot.free_mib == 9000.0 and h2.snapshot.free_t == t_free and h2.v100["fresh"] == 0


def test_switch_off_no_v100_household(monkeypatch):
    src = _Src()
    src.word = P.pack_vram(9000, 512, 0, 1)
    vh.register_v100(3, src, total_mib=16384.0)
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMHAUS_V100", "0")
    assert vh.get(3) is None and not P.vram_on()


def test_pf2b_stage_is_granted_from_the_v100_free_and_refused_by_name_beyond_it(monkeypatch):
    from flliper.srt import formhp_peer_vramask as _nv      # 8c7dd31adf: formhp_v100_nvml became formhp_peer_vramask (the same ask_reading seam)

    src = _Src()
    src.word = P.pack_vram(9000, 512, 0, 1)
    vh.register_v100(3, src, total_mib=16384.0, bdf="0000:14:00.0")
    # roomoom-1110: the planning event's vramask reading is the live figure (the board word is a reported value, no live reading)
    monkeypatch.setattr(_nv, "ask_reading", lambda bdf, alive=None: {"free": 9000.0, "total": 16384.0, "age_ms": 3.0, "t_ns": 1, "t_recv_ns": 2})
    h = vh._v100_refresh(3, ask=True)
    ok = h.pass_start(vh.Ask("pf2b-stage", 5000.0, min_mib=5000.0, need_src="priced", rows=8192, may_lend=True))
    assert ok.ok and ok.room_delta_mib == 0.0
    h.pass_end(False, room_mib=0.0)
    no = h.pass_start(vh.Ask("pf2b-stage", 12000.0, min_mib=12000.0, need_src="priced", rows=16384, may_lend=True))
    assert not no.ok and "Peer-Leihweg fehlt" in no.reason


# ---------------------------------------------------------------------------------------------------------------------------------------------
# 3. wiring
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_the_join_registers_every_serving_seat_by_its_board_rank(tmp_path):
    hb = d.DetachBoard(str(tmp_path / "j.board"), 5, create=True)
    joined = [vhost.JoinedPeer(rank=3, seat=2, tier=4, bdf="0000:14:00.0", reply={"vram": {"total_mib": 16144, "plan_mib": 5200}}, route=None),
              vhost.JoinedPeer(rank=4, seat=3, tier=5, bdf="0000:15:00.0", reply={"vram": {"total_mib": 16144, "plan_mib": 5100}}, route=None)]
    assert vhost.register_v100_households(hb, joined) == 2 and vh.v100_cards() == (3, 4)
    P.Board(hb.path, 5, 4).publish_vram(7777, 256, 0)
    P.Board(hb.path, 5, 4).beat()
    h = vh.get(4)
    assert h is not None and h.snapshot.free_mib == 7777.0 and h.snapshot.total_mib == 16144.0
    assert vh.get(3) is None, "rank 3 has not published yet"
    src = open(vhost.__file__).read()
    i = src.index("    def complete(self)")
    assert "register_v100_households(self.board, self.joined)" in src[i:i + 2000]


def test_each_partner_card_folds_its_own_effect_line(monkeypatch):
    seen = []
    monkeypatch.setattr(fel, "vram_haushalt_card", lambda card, e: seen.append((card, e)))
    monkeypatch.setattr(fel, "vram_haushalt", lambda e: seen.append((0, e)))
    src = _Src()
    src.word = P.pack_vram(9000, 512, 2048, 1)
    vh.register_v100(3, src, total_mib=16384.0)
    assert vh.partner_effect_tick() == 1
    card, e = seen[-1]
    assert card == 3 and e["free_mib"] == 9000.0 and e["stage_mib"] == 2048.0 and e["swap_mib"] == 512.0 and e["fresh"] == 1.0
    assert vh.partner_effect_tick() == 0, "rate-limited per card (EFFECT_PERIOD_S)"


def test_ledger_ticks_the_partner_households():
    src = open(os.path.join(os.path.dirname(vh.__file__), "formhp_vram_ledger.py")).read()
    i = src.index("def _haus_note")
    assert "vh.partner_effect_tick(now)" in src[i:i + 2500]
