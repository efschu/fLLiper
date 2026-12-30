# SPDX-License-Identifier: Apache-2.0
"""LA12B5i4: an OOM is a BOOKING ERROR of the memory distributor, never a reason to raise or lower a reserve.

  * the reserve lowering is gone (FLLIPER_FORMHP_VRAMLEDGER_LOWER default off), a V100 world member never gets an automatic remainder / OOM step / seed (only the user's reserve),
    a member's OOM does not raise anything (it names the unbooked allocation);
  * the member's graph pools (decode ladder 16 MiB per rung, prefill pieces 250 MiB) and its PF2b stage MiB are plan posts of its card (plan_ledger side items -> card_extra_terms);
  * the member's own vram_plan books the same figures (MEMBER_BOOK), stage and pools in total / outside;
  * the boot-capture refusal text names a booking error, not an OOM step.
CPU only, plain pytest, never -n.
"""

from __future__ import annotations

import json
import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402

from flliper.srt import formhp_plan as fp  # noqa: E402
from flliper.srt import formhp_vram_ledger as vl  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

TOTALS = (32607, 20480, 20480, 16384, 16384)
ROLES = ("host", "peer", "peer", "peer", "peer")
KEY = "k/32607-20480-20480-16384-16384MiB/8seats"
MIB = 1 << 20


@pytest.fixture(autouse=True)
def _env(monkeypatch, tmp_path):
    monkeypatch.setenv("FLLIPER_FOREIGN_RANKS", json.dumps([{"tp_rank": 3}, {"tp_rank": 4}]))
    for k in ("FLLIPER_FORMHP_VRAMLEDGER_LOWER", "FLLIPER_FORMHP_VRAMLEDGER_AUTO_RESERVE_V100", "FLLIPER_FORMHP_V100_STAGE_MIB", "FLLIPER_FORMHP_PF2B_STAGESVC",
              "FLLIPER_FORMHP_PEER_PFGRAPH"):
        monkeypatch.delenv(k, raising=False)
    return tmp_path


def _plan(rungs=64, **kw):
    return vl.plan_ledger(key=KEY, totals_mib=TOTALS, user_reserve_mib=(0,) * 5, roles=ROLES, path=None, boot="b", names=("5090", "3080a", "3080b", "v100a", "v100b"),
                          peer_ladder_rungs=rungs, **kw)


# ---------------------------------------------------------------------------------------------------------------- (2) graph pools booked
def test_member_graph_posts_are_booked_per_rung_and_pieces():
    posts = fp.v100_rank_graph_extra_mib(64)
    assert posts[fp.V100_RANK_DECODE_ITEM] == 64 * (16 - 4)        # 768 MiB beyond the 4 MiB peer seed -> 64 x 16 = 1024 >= the measured 976
    assert posts[fp.V100_RANK_PIECES_ITEM] == 250 - fp.peer_pf_pieces_seed_mib()             # pieces: 250 total (measured 236 + 12 static) less what the peer post counts for a 3080's
    total_graph = 64 * fp.PEER_LADDER_GRAPH_SEED_MIB + posts[fp.V100_RANK_DECODE_ITEM]
    assert total_graph >= 976                                      # the measured ladder is covered


def test_pieces_post_vanishes_with_pfgraph_off(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_PEER_PFGRAPH", "0")
    assert fp.V100_RANK_PIECES_ITEM not in fp.v100_rank_graph_extra_mib(64)


def test_member_cards_carry_the_posts_host_and_3080_do_not():
    pl = _plan()
    for c in (3, 4):
        side = pl.card(c).side_mib
        assert side[fp.V100_RANK_DECODE_ITEM] == 768 and side[fp.V100_RANK_PIECES_ITEM] == 250 - fp.peer_pf_pieces_seed_mib()
        assert fp.V100_STAGE_ITEM in side
        assert fp.V100_RANK_DECODE_ITEM in pl.card(c).extra_terms_gib()
    for c in (1, 2):
        assert fp.V100_RANK_DECODE_ITEM not in pl.card(c).side_mib and fp.V100_STAGE_ITEM not in pl.card(c).side_mib


# ---------------------------------------------------------------------------------------------------------------- (3) stage booked
def test_stage_mib_is_booked_from_the_measured_seed_per_card_name():
    assert fp.v100_stage_mib("v100a") == 1381 and fp.v100_stage_mib("v100b") == 1024
    assert fp.v100_stage_mib("3080a") == 0 and fp.v100_stage_mib(None) == 0     # no measured seed / no name: books none (named by the boot-capture check)
    pl = _plan()
    assert pl.card(3).side_mib[fp.V100_STAGE_ITEM] == 1381 and pl.card(4).side_mib[fp.V100_STAGE_ITEM] == 1024
    # measured needs of the boot-capture check (planned + pool 160 + pinned 83): v100a 1326 / 1345, v100b 1006 / 1012 (boots f9997aa5f6 / 40bc0d7071)
    assert 1381 >= 1345 and 1024 >= 1012


def test_stage_follows_the_card_name_when_the_list_is_reordered():
    pl = vl.plan_ledger(key=KEY, totals_mib=TOTALS, user_reserve_mib=(0,) * 5, roles=ROLES, path=None, boot="b", names=("5090", "3080a", "3080b", "v100b", "v100a"), peer_ladder_rungs=64)
    assert pl.card(3).side_mib[fp.V100_STAGE_ITEM] == 1024 and pl.card(4).side_mib[fp.V100_STAGE_ITEM] == 1381
    nameless = vl.plan_ledger(key=KEY, totals_mib=TOTALS, user_reserve_mib=(0,) * 5, roles=ROLES, path=None, boot="b", names=None, peer_ladder_rungs=64)
    assert fp.V100_STAGE_ITEM not in nameless.card(3).side_mib


def test_stage_env_overrides_and_service_off_books_none(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_V100_STAGE_MIB", "v100a:1500")
    assert fp.v100_stage_mib("v100a") == 1500 and fp.v100_stage_mib("v100b") == 1024
    monkeypatch.setenv("FLLIPER_FORMHP_PF2B_STAGESVC", "0")
    assert fp.v100_stage_mib("v100a") == 0 and fp.V100_STAGE_ITEM not in fp.v100_member_posts_mib("v100a", 64)


def test_the_three_member_posts_become_real_in_the_capture_phase_not_load():
    """review A3: side terms book through _TERM_PHASE; the entries of the card must carry phase 'capture' (the self-test of phase load must not see them)."""
    from types import SimpleNamespace as NS

    terms = {k: v / 1024.0 for k, v in fp.v100_member_posts_mib("v100a", 64).items()}
    terms["ledger remainder"] = 0.0
    bp = NS(plan=NS(card_terms=({}, {}, {}, terms), posts=None))
    ents = {e.name: e for e in vl.entries_for_card(bp, 3)}
    for name in (fp.V100_RANK_DECODE_ITEM, fp.V100_RANK_PIECES_ITEM, fp.V100_STAGE_ITEM):
        assert ents[name].phase == "capture", (name, ents[name].phase)
    assert ents[fp.V100_STAGE_ITEM].mib == pytest.approx(1381.0)


def test_member_vram_plan_books_stage_and_pools():
    from flliper.srt.layers.moe import formhp_v100_experts as X

    asg = {0: list(range(8)), 1: list(range(8))}
    base = X.vram_plan(asg, decode_ladder=list(range(1, 65)))
    booked = X.vram_plan(asg, decode_ladder=list(range(1, 65)), graph_decode_mib_per_rung=16.0, graph_prefill_pool_mib=238.0, stage_bytes=1381 * MIB)
    assert booked["stage"] == 1381 * MIB and base["stage"] == 0
    assert booked["graph_decode"] == 64 * 16 * MIB
    assert booked["graph_prefill"] == 238 * MIB
    assert booked["total"] - base["total"] == (booked["graph_decode"] - base["graph_decode"]) + (booked["graph_prefill"] - base["graph_prefill"]) + 1381 * MIB
    assert booked["outside"] - base["outside"] == booked["total"] - base["total"]


def test_member_book_setter_filters_keys():
    from flliper.srt.layers.moe import formhp_v100_experts as X

    X.set_member_book({"graph_decode_mib_per_rung": 16.0, "evil": 1})
    try:
        assert X.MEMBER_BOOK == {"graph_decode_mib_per_rung": 16.0}
    finally:
        X.set_member_book(None)
    assert X.MEMBER_BOOK == {}


# ---------------------------------------------------------------------------------------------------------------- (1) no lowering, no automatic reserve for members
def _ent(**kw):
    e = {"oom_step_mib": 256, "remainder_mib": 256, "boots": []}
    e.update(kw)
    return e


def test_member_never_gets_automatic_step_or_remainder():
    step, note = vl.oom_step_for_plan(_ent(), "b", card=3, totals_mib=TOTALS, name="v100a")
    assert step == 0 and note == vl.NO_AUTO_NOTE
    rem, rnote = vl.remainder_for_plan(_ent(), "peer", 3, TOTALS, "b")
    assert rem == 0 and rnote == vl.NO_AUTO_NOTE


def test_seed_table_is_empty_and_the_old_v100_seed_does_not_match():
    assert vl.SEED_EXT_OOM_STEP_MIB == {}
    step, _ = vl.oom_step_for_plan({}, "b", card=1, totals_mib=(32607, 16144), name="v100a")
    assert step == 0


def test_lowering_is_off_by_default_and_switchable(monkeypatch):
    assert vl.lowering_on() is False
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMLEDGER_LOWER", "1")
    assert vl.lowering_on() is True


def test_stored_step_is_ignored_by_default_and_kept_unlowered_with_the_auto_switch(monkeypatch):
    ent = _ent(oom_step_mib=512)
    assert vl.oom_step_for_plan(ent, "b", card=0, totals_mib=TOTALS, name="5090")[0] == 0           # LA12B5i5: no automatic reserve on any card
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMLEDGER_AUTO", "1")                                        # the old machinery, lowering still off by default
    assert vl.oom_step_for_plan(ent, "b", card=0, totals_mib=TOTALS, name="5090")[0] == 512


def _member_ledger(tmp_path, card=3):
    path = str(tmp_path / "store.json")
    bk = vl.CardBooking(card=card, role="peer", total_mib=TOTALS[card], user_reserve_mib=0, oom_step_mib=0, oom_note="", remainder_mib=0, remainder_note="")
    return vl.CardLedger(card=card, role="peer", rank=card, nvml_total_mib=TOTALS[card], booking=bk, key=KEY, boot="b1", mem=object(), path=path, async_io=False, async_eval=False,
                         totals_mib=TOTALS), path


def test_member_oom_raises_nothing_and_names_the_unbooked_allocation(tmp_path):
    led, path = _member_ledger(tmp_path)
    line = led.on_oom(None, 100 * MIB, 15000 * MIB, 5 * MIB)
    assert "NOT raised" in line and "find it, book it" in line and "tried 100 MiB" in line and led.oom is True
    assert not os.path.exists(path) and led._step is None


def test_member_near_oom_death_writes_no_step(tmp_path, monkeypatch):
    led, path = _member_ledger(tmp_path, 4)
    monkeypatch.setitem(vl._CARD, "ledger", led)
    line = vl.near_oom_death(4, 161.0, "member 4 died")
    assert "NOT raised" in line and "find it, book it" in line and not os.path.exists(path)


# (the BOOT-CAPTURE refusal text test is not carried: BASIS17O has no boot_capture_vram_check -- that check is the PF5L3b feature)


class _Ledger:
    def __init__(self):
        self.entries = {}

    def book(self, name, mib, phase="serve", source=""):
        self.entries[name] = (mib, phase)

    def release(self, name):
        self.entries.pop(name, None)


def _pieces(led):
    from types import SimpleNamespace as NS

    from flliper.srt import formhp_peer_pfgraph as PG

    pp = object.__new__(PG.PeerPfPieces)
    pp._ledger = led
    pp.pfg = NS(static_mib=12.0, pool_mib=236.0)
    pp.emit = lambda line: None
    return PG, pp


def test_pieces_measurement_replaces_the_seed_and_releases_the_member_extra_post():
    led = _Ledger()
    led.book(fp.PEER_PF_PIECES_ITEM, 60.0, "capture")
    led.book(fp.V100_RANK_PIECES_ITEM, 190.0, "capture")
    led.book(fp.V100_RANK_DECODE_ITEM, 768.0, "capture")
    PG, pp = _pieces(led)
    pp._book()
    assert led.entries[fp.PEER_PF_PIECES_ITEM][0] == 248.0                 # the measurement carries the whole cost ...
    assert fp.V100_RANK_PIECES_ITEM not in led.entries                      # ... the member's extra post is gone (counted once)
    assert fp.V100_RANK_DECODE_ITEM in led.entries                          # the decode ladder post is not touched


def test_pieces_measurement_on_a_3080_ledger_without_the_extra_is_a_noop_release():
    led = _Ledger()
    led.book(fp.PEER_PF_PIECES_ITEM, 60.0, "capture")
    PG, pp = _pieces(led)
    pp._book()
    assert led.entries == {fp.PEER_PF_PIECES_ITEM: (248.0, "capture")}


def test_a_v100_member_plans_with_the_usable_cuda_total_not_nvml(monkeypatch):
    """review A1: NVML says 16384, the process can allocate 16144; the distributor must plan the second number for a world member (and keep NVML for a normal rank)."""
    from types import SimpleNamespace as NS

    import flliper.srt.formhp_construct as FC

    monkeypatch.setattr(FC.torch.cuda, "get_device_properties", lambda i: NS(uuid="GPU-x", total_memory=16144 * MIB), raising=False)
    monkeypatch.setattr(FC.torch.cuda, "mem_get_info", lambda dev=None: (1000 * MIB, 16144 * MIB), raising=False)
    nv = NS(nvmlInit=lambda: None, nvmlDeviceGetHandleByUUID=lambda u: object(), nvmlDeviceGetMemoryInfo=lambda h: NS(total=16384 * MIB))
    monkeypatch.setitem(sys.modules, "pynvml", nv)
    assert FC._card_total_mib(NS(tp_rank=3, gpu_id=0)) == 16144           # member (FLLIPER_FOREIGN_RANKS names rank 3)
    assert FC._card_total_mib(NS(tp_rank=1, gpu_id=0)) == 16384           # a normal rank keeps the NVML total


def test_member_bill_line_reports_forecast_minus_measured(monkeypatch):
    from types import SimpleNamespace as NS

    import flliper.srt.formhp_construct as FC

    plan = dict(total=14000 * MIB, stage=1381 * MIB, graph_prefill=238 * MIB, graph_decode=1024 * MIB)
    monkeypatch.setitem(FC._ONECAT, "lib", NS(plan=plan))
    monkeypatch.setattr(FC.torch.cuda, "current_device", lambda: 0, raising=False)
    monkeypatch.setattr(FC.torch.cuda, "mem_get_info", lambda dev=None: (1500 * MIB, 16384 * MIB), raising=False)
    peer = NS(exchange=NS(rank=3), graph=NS(pf=None))
    line = FC.v100_member_bill_line(peer, "peer")
    # plan now = 14000 - 1381 - 238 = 12381; forecast = 16384 - 12381 = 4003; measured 1500 -> +2503 (an OVER forecast: the plan left more than was free = deficit)
    assert "V100-VRAM-BILL rank 3" in line and "forecast - measured = +2503" in line and "DEFICIT" in line
    monkeypatch.setattr(FC.torch.cuda, "mem_get_info", lambda dev=None: (4100 * MIB, 16384 * MIB), raising=False)
    assert "forecast - measured = -97" in FC.v100_member_bill_line(peer, "peer") and "OK" in FC.v100_member_bill_line(peer, "peer")


def test_member_bill_forecast_starts_from_the_free_at_the_members_init(monkeypatch):
    """review A4: torch's own bytes at the init are out of free_at_init already; the forecast must not carry them as a shift."""
    from types import SimpleNamespace as NS

    import flliper.srt.formhp_construct as FC

    plan = dict(total=14000 * MIB, stage=1381 * MIB, graph_prefill=238 * MIB, graph_decode=1024 * MIB, arena=9000 * MIB, resident=600 * MIB,
                free_at_init=15000 * MIB, torch_at_init=158 * MIB)
    monkeypatch.setitem(FC._ONECAT, "lib", NS(plan=plan))
    monkeypatch.setitem(FC._ONECAT, "main_posts_mib", 4800.0)
    monkeypatch.setattr(FC.torch.cuda, "current_device", lambda: 0, raising=False)
    peer = NS(exchange=NS(rank=3), graph=NS(pf=None))
    # planned now = 14000 - 1381 - 238 = 12381 ; forecast = 15000 - (12381 - 600) = 3219 ; measured 3200 -> +19 DEFICIT ; measured 3300 -> -81 OK
    monkeypatch.setattr(FC.torch.cuda, "mem_get_info", lambda dev=None: (3200 * MIB, 16144 * MIB), raising=False)
    line = FC.v100_member_bill_line(peer, "peer")
    assert "forecast 3219 MiB" in line and "forecast - measured = +19" in line and "DEFICIT" in line and "torch 158 MiB already out of it" in line
    assert "main plan books 4800 MiB" in line and "non-arena bill 4400 MiB" in line and "main - member = +400" in line
    monkeypatch.setattr(FC.torch.cuda, "mem_get_info", lambda dev=None: (3300 * MIB, 16144 * MIB), raising=False)
    assert "forecast - measured = -81" in FC.v100_member_bill_line(peer, "peer")


# ---------------------------------------------------------------------------------------------------------------- mutants (each danger direction named)
import importlib.util  # noqa: E402
import pathlib  # noqa: E402

SRT = pathlib.Path(fp.__file__).parent
_N = [0]


def _mutant(path, old, new):
    src = path.read_text()
    assert src.count(old) == 1, (path.name, old)
    _N[0] += 1
    name = f"_mutant_la12i4_{_N[0]}"
    spec = importlib.util.spec_from_loader(name, loader=None)
    m = importlib.util.module_from_spec(spec)
    m.__file__ = str(path)
    sys.modules[name] = m
    exec(compile(src.replace(old, new), str(path), "exec"), m.__dict__)
    return m


def test_mutant_stage_dropped_from_the_member_total_is_caught():
    X_path = SRT / "layers/moe/formhp_v100_experts.py"
    mut = _mutant(X_path, "+ graphs + resident + post_init + stage)", "+ graphs + resident + post_init)")
    asg = {0: list(range(8))}
    with pytest.raises(AssertionError):
        a = mut.vram_plan(asg, decode_ladder=[1, 2], stage_bytes=1381 * MIB)
        b = mut.vram_plan(asg, decode_ladder=[1, 2])
        assert a["total"] - b["total"] == 1381 * MIB


def test_mutant_stage_seed_zero_is_caught():
    mut = _mutant(SRT / "formhp_plan.py", 'V100_STAGE_SEED_MIB_BY_NAME = {"v100a": 1381, "v100b": 1024}', "V100_STAGE_SEED_MIB_BY_NAME = {}")
    with pytest.raises(AssertionError):
        assert mut.v100_stage_mib("v100a") == 1381


def test_mutant_lowering_default_on_is_caught():
    src = (SRT / "formhp_vram_ledger.py").read_text()
    assert '_env("FLLIPER_FORMHP_VRAMLEDGER_LOWER", "0")' in src
    mut = _mutant(SRT / "formhp_vram_ledger.py", '_env("FLLIPER_FORMHP_VRAMLEDGER_LOWER", "0")', '_env("FLLIPER_FORMHP_VRAMLEDGER_LOWER", "1")')
    with pytest.raises(AssertionError):
        assert mut.lowering_on() is False


def test_mutant_pieces_extra_not_released_is_caught():
    mut = _mutant(SRT / "formhp_peer_pfgraph.py", "                led.release(_v100_extra)\n", "                pass\n")
    led = _Ledger()
    led.book(fp.V100_RANK_PIECES_ITEM, 190.0, "capture")
    from types import SimpleNamespace as NS

    pp = object.__new__(mut.PeerPfPieces)
    pp._ledger, pp.pfg, pp.emit = led, NS(static_mib=12.0, pool_mib=236.0), (lambda line: None)
    pp._book()
    assert fp.V100_RANK_PIECES_ITEM in led.entries          # the mutant keeps the extra: the behaviour test above (it must be gone) would fail on it


def test_mutant_phase_in_the_wrong_table_is_caught():
    mut = _mutant(SRT / "formhp_vram_ledger.py", '    "V100 member: PF2b stage (planned + graph pool + pinned windows)": "capture",\n}', "}")
    from types import SimpleNamespace as NS

    terms = {fp.V100_STAGE_ITEM: 1.3}
    ents = {e.name: e for e in mut.entries_for_card(NS(plan=NS(card_terms=({}, {}, {}, terms), posts=None)), 3)}
    assert ents[fp.V100_STAGE_ITEM].phase == "load"          # the mutant books the stage at 'load' -- the phase test above pins 'capture'


def test_mutant_stage_bound_to_the_rank_is_caught():
    mut = _mutant(SRT / "formhp_plan.py", '    return max(0, int(table.get(str(name), 0)))', '    return max(0, int(table.get("v100a", 0)))')
    assert mut.v100_stage_mib("v100b") == 1381 != fp.v100_stage_mib("v100b")
