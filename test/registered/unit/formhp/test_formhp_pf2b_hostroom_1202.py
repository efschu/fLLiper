# SPDX-License-Identifier: Apache-2.0
"""formhp-pf2b-hostroom-1202 (474): the planner's room of the host card comes from the card, not from a fixed number.

``HOST_ROOM_MIB = 11959`` was 85 % of an arena of 14 069 MiB. Device 02.12. (Z1E95 b0af01828f): "FORMHP-KVELASTIC ON: ... slots_per_layer=134
(arena 14790.0 MiB mapped" and "room ceiling 12572 MiB" -- 613 MiB the planner did not count; on another host card the number is simply wrong.

Sources, in this order: the household's reading of card 0 where the planning call is an event of the running server (it carries offers); the figure of
THIS process' boot plan (every rank process computes the same -- what the boot's nominal episode is planned with); the start value. Danger directions,
a mutant each: the live reading in the boot's nominal plan (ranks would disagree about the boot's cut), a rule that drifts from the run-time one, a room
larger than the arena lends. CPU only. Fremdprojekte: none -- the run-time rule (formhp_chunk_fit.room_ceiling_bytes) is repeated as arithmetic and
pinned against it."""
import inspect
import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from flliper.srt import formhp_chunk_fit as CF  # noqa: E402
from flliper.srt import formhp_construct as FC  # noqa: E402
from flliper.srt import formhp_pf2b_book as PB  # noqa: E402
from flliper.srt import formhp_pf2b_bootspec as BS  # noqa: E402
from flliper.srt import formhp_pf2b_stages as S  # noqa: E402

MIB = 1 << 20
L, E = 48, 512
ROW_B = 2411725                        # ~2.3 MiB an expert row: 134 rows x 48 layers = 14 793 MiB
ROOM_ENVS = ("FLLIPER_FORMHP_ROOM_ADAPTIVE_CAP", "FLLIPER_FORMHP_ROOM_LEND_PCT", "FLLIPER_FORMHP_ROOM_KEEP_SLOTS")


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.delenv(S.HOST_ROOM_ENV, raising=False)
    for k in ROOM_ENVS:
        monkeypatch.delenv(k, raising=False)
    S.reset_for_tests()
    yield
    S.reset_for_tests()


def boot_of(rows_host=134, row_b=ROW_B, host_tier=None):
    host = int(FC.TIER_OF_ROLE["host"]) if host_tier is None else int(host_tier)
    T = np.full((L, E), 3, dtype=np.int64)
    T[:, :rows_host] = host
    geo = types.SimpleNamespace(expert_layer_bytes=int(row_b), uniform_bytes=True)
    return types.SimpleNamespace(tables=types.SimpleNamespace(tier_of=T), inputs=types.SimpleNamespace(geometry=geo))


def with_boot(monkeypatch, boot):
    monkeypatch.setattr(FC, "get_process_boot", lambda: None if boot is None else (boot, "host"))


def haus(ceiling_mib):
    return lambda card: types.SimpleNamespace(snapshot=types.SimpleNamespace(room_ceiling_mib=float(ceiling_mib))) if int(card) == 0 else None


# ---- the rule is the run-time rule ---------------------------------------------------------------------------------------------------------------------------
class _Arena:
    slots_boot = 134

    def mapped(self, k):
        return int(k) * L * ROW_B


@pytest.mark.parametrize("envs", [{}, {"FLLIPER_FORMHP_ROOM_LEND_PCT": "60"}, {"FLLIPER_FORMHP_ROOM_KEEP_SLOTS": "40"}, {"FLLIPER_FORMHP_ROOM_ADAPTIVE_CAP": "0"},
                                  {"FLLIPER_FORMHP_ROOM_LEND_PCT": "100", "FLLIPER_FORMHP_ROOM_KEEP_SLOTS": "8"}])
def test_474_the_planners_rule_is_chunk_fits_rule(monkeypatch, envs):
    for k, v in envs.items():
        monkeypatch.setenv(k, v)
    ex = types.SimpleNamespace(arena=_Arena())
    want = int(CF.room_ceiling_bytes(ex))
    got = int(S.room_ceiling_rule(ex.arena.mapped(ex.arena.slots_boot), ex.arena.mapped))
    assert got == want and got > 0, (envs, got, want)


def test_474_the_device_arena_gives_the_device_ceiling():
    assert round(S.room_ceiling_rule(int(14790.0 * MIB), lambda k: int(k * 14790.0 * MIB / 134)) / MIB) == 12572     # "room ceiling 12572 MiB"


# ---- the boot plan's figure -----------------------------------------------------------------------------------------------------------------------------------
def test_474_the_boot_plan_gives_the_host_room_and_says_how(monkeypatch):
    with_boot(monkeypatch, boot_of(134))
    mib, how = BS.host_room_from_boot()
    arena = 134 * L * ROW_B / MIB
    assert abs(mib - 0.85 * arena) < 1.0 and "134 row(s) a layer x 48 layers" in how and f"{arena:.0f} MiB of expert arena" in how
    with_boot(monkeypatch, boot_of(100))
    assert abs(BS.host_room_from_boot()[0] - 0.85 * 100 * L * ROW_B / MIB) < 1.0                 # another card: another room
    with_boot(monkeypatch, None)
    assert BS.host_room_from_boot() is None
    with_boot(monkeypatch, boot_of(0))
    assert BS.host_room_from_boot() is None                                                      # a plan that deals the host no row: no figure


def test_474_uneven_layers_keep_at_most_what_a_layer_has(monkeypatch):
    b = boot_of(134)
    b.tables.tier_of[0, :] = 3
    b.tables.tier_of[0, :4] = int(FC.TIER_OF_ROLE["host"])                                        # one layer with 4 rows: 8 slots cannot be kept of it
    with_boot(monkeypatch, b)
    monkeypatch.setenv("FLLIPER_FORMHP_ROOM_LEND_PCT", "100")
    mib, how = BS.host_room_from_boot()
    mapped = (47 * 134 + 4) * ROW_B
    assert round(mib * MIB) == mapped - (47 * 8 + 4) * ROW_B and "4-134 row(s)" in how


# ---- the order of the sources --------------------------------------------------------------------------------------------------------------------------------
def test_474_without_a_boot_plan_and_a_household_the_start_value_stands(monkeypatch):
    with_boot(monkeypatch, None)
    assert S.host_room_mib() == (S.HOST_ROOM_MIB, "start value") == (11959.0, "start value")
    assert S._HOST_ROOM["tried"] is True                                                         # not asked again at every vram() call


def test_474_the_boot_plan_is_the_figure_of_a_call_without_offers(monkeypatch):
    with_boot(monkeypatch, boot_of(134))
    monkeypatch.setattr(PB, "host_room", lambda haus_get=None: 9999.0)                           # a household is there -- and is not asked
    v, src = S.host_room_mib()
    assert src == "boot plan" and abs(v - 0.85 * 134 * L * ROW_B / MIB) < 1.0


def check_the_nominal_plan_never_reads_the_household(monkeypatch):
    """The boot's nominal episode: every rank process plans it for itself and must get the same cut -- a live reading of ONE process has no place in it."""
    with_boot(monkeypatch, boot_of(134))
    asked = []
    monkeypatch.setattr(PB, "host_room", lambda haus_get=None: asked.append(1) or 9999.0)
    seen = []
    monkeypatch.setattr(S, "_plan", lambda *a, **k: seen.append(S.host_room_mib()) or types.SimpleNamespace())
    S.plan([2048] * 4, 1048576, rs=S.rates(v100_free={c: (8192.0, "boot-nominal", 0) for c in S.V100_CARDS}, live=False), requests=1)
    assert asked == [] and seen[0][1] == "boot plan", (asked, seen)


def test_474_the_boots_nominal_plan_takes_the_boot_figure(monkeypatch):
    check_the_nominal_plan_never_reads_the_household(monkeypatch)


def test_mutant_474_a_live_reading_in_the_nominal_plan_is_red(monkeypatch):
    monkeypatch.setattr(S, "_host_room_live", lambda: 9999.0)
    real = S.host_room_mib
    monkeypatch.setattr(S, "host_room_mib", lambda: (S._host_room_live(), "household"))          # "the newest number is the best number"
    with pytest.raises(AssertionError):
        check_the_nominal_plan_never_reads_the_household(monkeypatch)
    assert real is not None


def test_474_a_planning_event_of_the_running_server_takes_the_households_reading(monkeypatch):
    with_boot(monkeypatch, boot_of(134))
    monkeypatch.setattr(PB, "host_room", lambda haus_get=None: 12572.0)
    seen = []
    monkeypatch.setattr(S, "_plan", lambda *a, **k: seen.append(S.host_room_mib()) or types.SimpleNamespace())
    off = {"3080a": S.Offer("3080a", 500.0, 5694.0, True, True, "household")}
    S.plan([2048] * 4, 0, offers=off)
    assert seen == [(12572.0, "household")]
    assert S.host_room_mib()[1] == "boot plan"                                                   # the call's context is gone with the call
    monkeypatch.setattr(PB, "host_room", lambda haus_get=None: None)                             # the household has no reading yet: the boot plan's
    S.plan([2048] * 4, 0, offers=off)
    assert seen[-1][1] == "boot plan"


def test_474_the_households_reading_is_card_zeros_room_ceiling():
    assert PB.host_room(haus(12572.0)) == 12572.0
    assert PB.host_room(haus(0.0)) is None                                                       # not measured yet
    assert PB.host_room(lambda card: None) is None
    assert PB.host_room(lambda card: (_ for _ in ()).throw(RuntimeError("boom"))) is None        # never raises


def test_474_the_switch_off_is_the_number_of_before(monkeypatch):
    monkeypatch.setenv(S.HOST_ROOM_ENV, "0")
    with_boot(monkeypatch, boot_of(134))
    assert S.host_room_mib() == (11959.0, "start value (switch off)")


# ---- the planner's two places read it ------------------------------------------------------------------------------------------------------------------------
def test_474_vram_and_weight_budget_read_the_function_not_the_number():
    for fn in (S.vram, S.weight_budget):
        src = inspect.getsource(fn)
        assert "host_room_mib()[0]" in src and "HOST_ROOM_MIB -" not in src, fn.__name__


def check_the_hosts_limit_follows_the_room(monkeypatch, room):
    monkeypatch.setattr(S, "host_room_mib", lambda: (float(room), "test"))
    fam = list(S.families())
    stages = [S.Stage("5090", 0, 32, 8), S.Stage("3080a", 32, 40, 2), S.Stage("3080b", 40, 48, 2)]
    _need, limit, _swap, _ok = S.vram(stages, 2048, 524288, 1, fam, S.rates(v100_free={c: None for c in S.V100_CARDS}, live=False), 3)
    return float(limit[S.HOST_CARD])


def test_474_the_host_limit_grows_by_what_the_room_grows(monkeypatch):
    a = check_the_hosts_limit_follows_the_room(monkeypatch, 11959.0)
    b = check_the_hosts_limit_follows_the_room(monkeypatch, 12572.0)
    assert abs((b - a) - 613.0) < 1e-6, (a, b)


def test_474_the_households_figure_is_said_once_not_at_every_ask(monkeypatch, caplog):
    import logging

    caplog.set_level(logging.INFO, logger=S.__name__)
    with_boot(monkeypatch, boot_of(134))
    monkeypatch.setattr(PB, "host_room", lambda haus_get=None: 12572.0)
    monkeypatch.setattr(S, "_plan", lambda *a, **k: [S.host_room_mib() for _ in range(50)] and types.SimpleNamespace())
    off = {"3080a": S.Offer("3080a", 500.0, 5694.0, True, True, "household")}
    S.plan([2048] * 4, 0, offers=off)
    S.plan([2048] * 4, 0, offers=off)
    said = [r.getMessage() for r in caplog.records if "from the household of the host card" in r.getMessage()]
    assert len(said) == 1 and "host room 12572 MiB" in said[0] and "the boot plan says 125" in said[0] and "11959" in said[0]
