# SPDX-License-Identifier: Apache-2.0
"""formhp-bootsurplus-1125 (235): no surplus goes to the experts before the boot's verdict.

WIEDERKEHREND (task 31): Z1D35 (0dee0ce281) " FORMHP-BOOTWINDOW OPEN", " ev=surplus_to_experts quelle=room_landed ...
k_cap=134->137 gemappt=378 MiB", "... k_cap=137->143 gemappt=756 MiB", "VRAMLEDGER OOM rank=0 ... tried 62 MiB
with 41 MiB free" and "CXXWARM BOOT FAIL ... by=recording failed" -- the surplus event mapped expert rows into the bytes the warm
phases' recordings asked for eleven seconds later."""

import inspect
import types

import pytest

from flliper.srt import formhp_boot_window as BW
from flliper.srt import formhp_vram_haus as VH

MIB = 1 << 20


class FakeCeiling:
    """The KV elastic's ceiling interface: what ``_grow_experts`` reads and calls (as test_formhp_surplus_f2_1109)."""

    def __init__(self, level_mib=126.6, k_cap=134, k_max=160):
        self.arena = types.SimpleNamespace(k_cap=k_cap, k_max=k_max, slots_boot=k_cap)
        self.transient = 0
        self._lv = level_mib
        self.grown = []

    def ceiling_room_mib(self):
        return (self.arena.k_max - self.arena.k_cap) * self._lv

    def level_mib(self):
        return self._lv

    def mapup_busy(self):
        return None

    def kv_top_unmapped_bytes(self):
        return 0

    def grow_ceiling(self, mib):
        self.grown.append(float(mib))
        n = min(int(mib // self._lv), self.arena.k_max - self.arena.k_cap)
        if n <= 0:
            return 0.0, "under one level"
        self.arena.k_cap += n
        return n * self._lv, f"ceiling +{n}"

    def shrink_ceiling(self, mib):
        return 0.0, "nothing"


def probe(avail):
    return lambda: {"avail_mib": float(avail), "line_mib": 0.0, "prefill_waits": False, "note": "test"}


@pytest.fixture
def boss(monkeypatch, tmp_path):
    monkeypatch.delenv("FLLIPER_FORMHP_SURPLUS_EXPERTS", raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_PF2B_REST", raising=False)
    monkeypatch.delenv(VH.BOOT_SURPLUS_ENV, raising=False)
    monkeypatch.delenv(BW.ENV, raising=False)
    monkeypatch.setenv(BW.ENV_DIR, str(tmp_path))
    BW.reset_for_tests()
    from flliper.srt import formhp_chunk_fit as _CF

    del _CF._ACTIVE_FIT[:]
    VH.reset_for_tests()
    VH._LOG.keep_lines = 300
    VH._LOG.lines.clear()
    b = VH.BOSS
    b.surplus_probe = None
    h = VH.arm(0, 32607.0)
    h.measure(free_mib=900.0, src={"frei": "test"})
    yield b
    BW.close("test end")
    BW.reset_for_tests()
    del _CF._ACTIVE_FIT[:]
    VH.reset_for_tests()


def _log():
    return "\n".join(VH._LOG.lines)


def test_235_no_marker_no_hold(boss):
    assert VH.boot_holds_surplus() is False


def test_235_while_the_host_boots_the_surplus_stays_free_and_is_remembered(boss):
    assert BW.open_host("host detached, warm phases ahead")
    BW.reset_for_tests()                                    # the 0.25 s cache: read the marker now
    assert VH.boot_holds_surplus() is True
    ex = boss.surplus_exec = FakeCeiling()
    boss.surplus_probe = probe(1777.0)                      # Z1D35: "frei=1777 ... surplus=464 k_cap=134->137 gemappt=378 MiB"
    out = boss.surplus_event("room_landed", why="prefill room back")
    assert out["grown"] == 0.0 and ex.grown == [] and ex.arena.k_cap == 134
    text = _log()
    assert "ev=surplus_to_experts quelle=room_landed" in text and "entscheidung=nicht gewachsen" in text and "der Boot läuft noch" in text
    assert getattr(ex, "_surplus_due", None) == "room_landed"      # handed over once the blocker is gone


def test_235_after_the_verdict_the_next_event_grows(boss):
    assert BW.open_host("host detached, warm phases ahead")
    BW.reset_for_tests()
    ex = boss.surplus_exec = FakeCeiling()
    boss.surplus_probe = probe(1777.0)
    assert boss.surplus_event("room_landed")["grown"] == 0.0
    assert BW.close("boot verdict") is True                 # FORMHP-CXXWARM BOOT OK / FAIL
    BW.reset_for_tests()
    assert VH.boot_holds_surplus() is False
    out = boss.surplus_event("pass_end", why="prefill-done")
    assert out["grown"] > 0.0 and ex.arena.k_cap > 134
    assert "entscheidung=gewachsen" in _log()


def test_235_switch_off_grows_during_the_boot_as_before(boss, monkeypatch):
    monkeypatch.setenv(VH.BOOT_SURPLUS_ENV, "0")
    assert BW.open_host("host detached, warm phases ahead")
    BW.reset_for_tests()
    assert VH.boot_holds_surplus() is False
    ex = boss.surplus_exec = FakeCeiling()
    boss.surplus_probe = probe(1777.0)
    assert boss.surplus_event("room_landed")["grown"] > 0.0 and ex.arena.k_cap > 134


def test_235_only_the_plain_surplus_event_waits_never_a_pf2b_rows_booking():
    src = inspect.getsource(VH.Hauptverteiler._grow_experts) if hasattr(VH, "Hauptverteiler") else inspect.getsource(VH)
    i = src.index("boot_holds_surplus()")
    line = src[src.rindex("\n", 0, i): src.index("\n", i)]
    assert "cap_mib is None and pf2b_episode is None" in line
    assert i < src.index("run_owns_batch()", i - 2000 if i > 2000 else 0) or i < src.index("ex.run_owns_batch()")
