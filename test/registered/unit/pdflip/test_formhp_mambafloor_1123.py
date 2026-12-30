"""formhp-mambafloor-1123: a development boot names the mamba arena's
floor (FLLIPER_PDFLIP_MAMBA_ARENA_FLOOR_SLOTS); unset = the computed floor, a smaller count is raised to it as before."""
from types import SimpleNamespace

from flliper.srt.pdflip import launcher as LA


def _ns():
    return SimpleNamespace(extra_d="--max-running-requests 8", d_bs=None, d_only=True, env_d="", env_p="")


def test_without_the_switch_a_count_under_the_computed_floor_is_raised(monkeypatch):
    monkeypatch.delenv(LA.MAMBA_ARENA_FLOOR_ENV, raising=False)
    monkeypatch.delenv(LA.MAMBA_ARENA_ENV, raising=False)
    assert LA.mamba_arena_floor_override() == 0
    f, dev, bs, _src = LA.mamba_arena_group_floor("--max-running-requests 8", None)
    assert (f, bs) == (dev + 8 + 1, 8) and f == 59
    e = {LA.MAMBA_ARENA_ENV: "16"}
    line = LA.mamba_arena_slots_into_groups(_ns(), [e])
    assert "RAISED" in line and e[LA.MAMBA_ARENA_ENV] == "59"


def test_a_named_floor_keeps_the_smaller_arena_and_says_what_it_costs(monkeypatch):
    monkeypatch.delenv(LA.MAMBA_ARENA_ENV, raising=False)
    monkeypatch.setenv(LA.MAMBA_ARENA_FLOOR_ENV, "16")
    assert LA.mamba_arena_floor_override() == 16
    e = {LA.MAMBA_ARENA_ENV: "16"}
    line = LA.mamba_arena_slots_into_groups(_ns(), [e])
    assert "FLOOR ok" in line and e[LA.MAMBA_ARENA_ENV] == "16"
    assert "floor 59 -> 16 NAMED by FLLIPER_PDFLIP_MAMBA_ARENA_FLOOR_SLOTS" in line and "prefill again" in line
    e = {LA.MAMBA_ARENA_ENV: "8"}                                     # under the named floor: raised to the NAMED floor, never to the computed one
    line = LA.mamba_arena_slots_into_groups(_ns(), [e])
    assert "RAISED" in line and e[LA.MAMBA_ARENA_ENV] == "16"
    monkeypatch.setenv(LA.MAMBA_ARENA_FLOOR_ENV, "x")                 # not a number: the computed floor
    assert LA.mamba_arena_floor_override() == 0
    monkeypatch.setenv(LA.MAMBA_ARENA_FLOOR_ENV, "0")
    e = {LA.MAMBA_ARENA_ENV: "16"}
    assert "RAISED" in LA.mamba_arena_slots_into_groups(_ns(), [e]) and e[LA.MAMBA_ARENA_ENV] == "59"
