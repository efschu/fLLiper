# SPDX-License-Identifier: Apache-2.0
"""(386) formhp-image-phase-1129, step 3b: the hands of the image phase and the room's new entry (CPU).

Pinned:
  * ``ChunkFit.lend_extern``: the Hauptverteiler is asked with THIS event's readings and the consumer's need (an ``Ask`` named after the
    consumer, all-or-nothing), the arena executes its target (never more than the ceiling, never a shrink), the ledger / the household's ROOM
    owner are told what LANDED; the card before the lend is kept for the hand-back; a refusing arena, a missing household and an unreadable
    card lend nothing and say so; no prefill bookkeeping is touched (no ROOM-PAIR, no tier-cost feed);
  * ``RealHands``: the plan's sources from live readings (room ceiling - lent; the dense census split by host mirror); the dense release takes
    the mirrored block and whole layers of the rest, the highest first, with slack, into the spill file -- and NO layer without a host mirror
    when there is no spill file (never a second host mirror); the booking keeps the image part's residue once a model was loaded; the need is
    the DRIVER's view; the room goes back through the scheduler's hand-back tick; the exchange hands are the PF2b place swap's guard;
  * ``available``: what is missing, by name."""
from __future__ import annotations

import types

import pytest

from flliper.srt import formhp_chunk_fit as CF
from flliper.srt import formhp_image_hands as IH
from flliper.srt import formhp_image_phase as IP

try:
    from flliper.test.ci.ci_register import register_cpu_ci

    register_cpu_ci(est_time=10, suite="base-a-test-cpu")
except Exception:  # noqa: BLE001
    pass

MIB = 1 << 20
SLOT = 64 * MIB


# ------------------------------------------------------------------------------------------------------------------------- lend_extern
class _Arena:
    slots_boot = 200

    def mapped(self, k):
        return int(k) * SLOT

    def freed(self, k):
        return self.mapped(self.slots_boot) - self.mapped(k)


class _Ex:
    def __init__(self, transient=0, refuse=None):
        self.transient, self.k, self.arena, self.refuse, self.calls, self.room_owed = int(transient), 150, _Arena(), refuse, [], True

    room_plain = False
    plain_seen = None

    def set_transient(self, n):
        self.calls.append(int(n))
        self.plain_seen = self.room_plain
        if self.refuse is not None:
            raise self.refuse
        self.transient = int(n)


class _Haus:
    def __init__(self, target_mib):
        self.target, self.measured, self.asks = float(target_mib), [], []

    def measure(self, **kw):
        self.measured.append(kw)
        return True

    def pass_start(self, ask):
        self.asks.append(ask)
        return types.SimpleNamespace(ok=True, room_target_mib=self.target, reason="fits")


@pytest.fixture
def world(monkeypatch):
    from flliper.srt import formhp_kv_elastic as KE
    from flliper.srt import formhp_vram_haus as VH
    from flliper.srt import formhp_vram_mapper as VM

    w = types.SimpleNamespace(ex=_Ex(), hh=_Haus(12578.0), free=1119.0, ledger=[], ceiling=12578 * MIB)
    monkeypatch.setattr(KE, "installed", lambda: w.ex)
    monkeypatch.setattr(VH, "enabled", lambda: True)
    monkeypatch.setattr(VH, "get", lambda card=0: w.hh)
    monkeypatch.setattr(VM, "frei", lambda card=0, why="": w.free)
    monkeypatch.setattr(CF, "room_ceiling_bytes", lambda ex: w.ceiling)
    monkeypatch.setattr(CF, "extern_room_ceiling_bytes", lambda ex: w.ceiling)        # (391) its own tests give the two ceilings apart
    monkeypatch.setattr(CF, "_ledger_room", lambda held: w.ledger.append(int(held)))
    monkeypatch.setattr(CF, "_owed_alloc", lambda what, owed: w.ledger.append((what, owed)))
    w.fit = object.__new__(CF.ChunkFit)
    w.fit._lend_avail0 = None
    w.fit._grow_ct = "untouched"
    return w


def test_the_household_decides_the_room_and_the_arena_executes(world):
    held, note = CF.ChunkFit.lend_extern(world.fit, "image-phase", 17576 * MIB)
    assert held == 12578 * MIB and world.ex.calls == [12578 * MIB] and "vramhaus: fits" in note
    ask, = world.hh.asks
    assert (ask.consumer, ask.need_mib, ask.min_mib, ask.rows, ask.need_src) == ("image-phase", 17576.0, 0.0, 0, "measured"), \
        "(388) min 0: the consumer has other sources beside the room -- device Z1E24: 'min 17576 MiB does not fit (covers 12505)' lent NOTHING"
    assert world.ex.plain_seen is True and world.ex.room_plain is False, \
        "(388) the lend is PLAIN for this consumer (it allocates from the driver), and the flag is gone after the call"
    m, = world.hh.measured
    assert m["free_mib"] == 1119.0 and m["live_free_mib"] == 1119.0 and m["pool_free_mib"] == 0.0 and m["room_ceiling_mib"] == 12578.0
    assert m["slot_mib"] == 64.0 and m["hard_floor_mib"] >= 400.0 and m["owners"][CF_VH().ROOM] == 0.0 and m["owners"][CF_VH().EXPERTS] == 150 * 64.0
    assert world.ledger[-1] == 12578 * MIB and ("lend", 0) in world.ledger, "the ledger and the household are told what LANDED"
    assert world.fit._lend_avail0 == 1119 * MIB, "the card before the lend: what the hand-back restores"
    assert world.fit._grow_ct == "untouched" and world.ex.room_owed is False and world.fit.extern_lends == 1


def CF_VH():
    from flliper.srt import formhp_vram_haus as VH

    return VH


def test_never_more_than_the_ceiling_and_never_a_shrink(world):
    world.hh.target = 20000.0
    assert CF.ChunkFit.lend_extern(world.fit, "image-phase", 30000 * MIB)[0] == 12578 * MIB, "the ceiling cuts the household's target"
    world.ex.calls.clear()
    world.hh.target = 3000.0                                    # the household would size the standing room smaller
    held, _note = CF.ChunkFit.lend_extern(world.fit, "image-phase", 2000 * MIB)
    assert held == 12578 * MIB and world.ex.calls == [], "this entry only lends; the give-back is the hand-back tick's"
    assert world.fit._lend_avail0 == 1119 * MIB, "the baseline of the FIRST lend stays"


def test_389_an_arena_that_lands_a_part_is_asked_again_while_it_gives(world):
    """Device Z1E25: the household granted 12553 MiB, the arena landed 4226 in its one call. The same ask again, while each call lands
    at least one slot more; a call that adds nothing ends the walk (no spinning)."""
    landings = [4226 * MIB, 9000 * MIB, 12578 * MIB]

    def partial(n, _l=landings):
        world.ex.calls.append(int(n))
        world.ex.plain_seen = world.ex.room_plain
        world.ex.transient = min(int(n), _l.pop(0)) if _l else world.ex.transient

    world.ex.set_transient = partial
    held, note = CF.ChunkFit.lend_extern(world.fit, "image-phase", 17576 * MIB)
    assert held == 12578 * MIB and world.ex.calls == [12578 * MIB] * 3 and "landed in 3 calls: 4226 -> 9000 -> 12578 MiB" in note
    assert world.ex.room_plain is False
    # an arena that stops giving: two calls (the second adds nothing), then the walk ends with what stands
    world.ex.transient, world.ex.calls[:] = 0, []
    stuck = [4226 * MIB]

    def stops(n, _l=stuck):
        world.ex.calls.append(int(n))
        world.ex.transient = _l[0]

    world.ex.set_transient = stops
    held, note = CF.ChunkFit.lend_extern(world.fit, "image-phase", 17576 * MIB)
    assert held == 4226 * MIB and len(world.ex.calls) == 2 and CF.EXTERN_LEND_TRIES >= 3


def test_391_the_grow_converts_the_victims_itself_because_the_server_is_paused(world):
    """Device Z1E27: "landed in 3 calls: 8726 -> 10858 -> 12088 MiB", then "ElasticRefused: KV-AHEAD: 124 of 225 victim(s) have no
    CPU copy yet (at most 48 are copied on the scheduler thread)" -- 125 MiB short of the first real image. The arena's own priced wait
    (room_quiet + room_wait, what a prefill's grow gets when converting is the cheaper side) is set for this consumer's asks: always paid,
    and taken back after them."""
    seen = []

    def arena(n):
        world.ex.calls.append(int(n))
        seen.append((world.ex.room_quiet, world.ex.room_wait(124, 225, ready_bytes=0), world.ex.room_ctx, world.ex.room_plain))
        world.ex.transient = int(n)

    world.ex.room_quiet, world.ex.room_wait, world.ex.room_ctx = False, None, ("stale",)
    world.ex.set_transient = arena
    held, note = CF.ChunkFit.lend_extern(world.fit, "image-phase", 17576 * MIB)
    assert held == 12578 * MIB and len(seen) == 1
    quiet, (ok, why), ctx, plain = seen[0]
    assert quiet is True and ok is True and ctx is None and plain is True
    assert "the server is paused for image-phase: 124 of 225 victim(s) are converted by the grow" in why
    assert (world.ex.room_quiet, world.ex.room_wait, world.ex.room_ctx, world.ex.room_plain) == (False, None, None, False), "for these asks only"
    # ... also when the arena refuses
    world.ex.transient = 0
    world.ex.set_transient = lambda n: (_ for _ in ()).throw(RuntimeError("map-up busy"))
    held, note = CF.ChunkFit.lend_extern(world.fit, "image-phase", 17576 * MIB)
    assert held == 0 and "map-up busy" in note
    assert (world.ex.room_quiet, world.ex.room_wait, world.ex.room_ctx, world.ex.room_plain) == (False, None, None, False)


class _Arena391(_Arena):
    slots_boot = 20                               # 20 slots of 64 MiB = 1280 MiB of rows


def test_391_a_paused_server_may_lend_every_row_the_arena_can_free(monkeypatch):
    """Device Z1E27 (2048 x 2048 "SHORT by 1772 MiB"): 2.6 GiB of expert rows stand above a pass's ceiling for seats that do not
    decode during the phase. The paused server's ceiling: what the lowest slot count frees less what the arena pays before any room,
    confirmed by the arithmetic the lend itself runs (k_at); the pass ceiling stays the floor and the switch's answer."""
    payable = [20 * SLOT]

    class _ExK(_Ex):
        tokens, gdn = 74944, None

        def __init__(self):
            super().__init__()
            self.arena = _Arena391()
            self.asked = []

        def need_bytes(self):
            return SLOT + SLOT // 2                # KV stage + anchors + the seats' hold: one and a half slots

        def k_at(self, tokens, gdn_tokens, x):
            self.asked.append(int(x))
            return 1 if int(x) <= payable[0] else None

    ex = _ExK()
    monkeypatch.setattr(CF, "room_ceiling_bytes", lambda e: 16 * SLOT)          # a pass: 85 % / kept slots
    top = 19 * SLOT - (SLOT + SLOT // 2)                                        # freed(1) = 19 slots, less the need: 17.5 slots
    assert CF.extern_room_ceiling_bytes(ex) == top and ex.asked == [top]
    payable[0] = 17 * SLOT                                                      # the arithmetic says no at 17.5: one slot less
    del ex.asked[:]
    assert CF.extern_room_ceiling_bytes(ex) == top - SLOT and ex.asked == [top, top - SLOT]
    monkeypatch.setenv(CF.EXTERN_FULL_ARENA_ENV, "0")
    assert CF.extern_room_ceiling_bytes(ex) == 16 * SLOT, "the switch: the pass ceiling"
    monkeypatch.delenv(CF.EXTERN_FULL_ARENA_ENV)
    payable[0] = 4 * SLOT                                                       # nothing above the pass ceiling is payable
    assert CF.extern_room_ceiling_bytes(ex) == 16 * SLOT, "never below the pass ceiling"
    assert CF.extern_room_ceiling_bytes(types.SimpleNamespace(arena=None)) == 16 * SLOT, "an arena that cannot say: the pass ceiling"


def test_391_only_an_ask_for_the_full_arena_goes_above_a_passs_ceiling(world, monkeypatch):
    monkeypatch.setattr(CF, "extern_room_ceiling_bytes", lambda ex: 15000 * MIB)
    world.hh.target = 15000.0
    held, _note = CF.ChunkFit.lend_extern(world.fit, "image-phase", 19562 * MIB)
    assert held == 12578 * MIB and world.hh.measured[-1]["room_ceiling_mib"] == 12578.0, "an ordinary ask: a pass's ceiling"
    held, _note = CF.ChunkFit.lend_extern(world.fit, "image-phase", 19562 * MIB, full_arena=True)
    assert held == 15000 * MIB and world.hh.measured[-1]["room_ceiling_mib"] == 15000.0 and world.ex.calls == [12578 * MIB, 15000 * MIB]


def test_391_a_room_above_the_pass_ceiling_that_the_arena_refuses_falls_back_to_the_pass_ceiling(world, monkeypatch):
    monkeypatch.setattr(CF, "extern_room_ceiling_bytes", lambda ex: 15000 * MIB)
    world.hh.target = 15000.0

    def picky(n):
        world.ex.calls.append(int(n))
        world.ex.plain_seen = world.ex.room_plain
        if int(n) > 12578 * MIB:
            raise RuntimeError("no host slot count frees 15000 MiB beside the KV stage")
        world.ex.transient = int(n)

    world.ex.set_transient = picky
    held, note = CF.ChunkFit.lend_extern(world.fit, "image-phase", 19562 * MIB, full_arena=True)
    assert held == 12578 * MIB and world.ex.calls == [15000 * MIB, 12578 * MIB]
    assert "the arena refused 15000 MiB" in note and "the pass ceiling 12578 MiB landed instead" in note and world.ex.room_plain is False
    m = world.hh.measured[-1]
    assert m["room_ceiling_mib"] == 15000.0, "the household is asked with this consumer's ceiling"


def test_a_refusing_arena_lends_nothing_and_says_so(world):
    world.ex.refuse = RuntimeError("map-up busy")
    held, note = CF.ChunkFit.lend_extern(world.fit, "image-phase", 17576 * MIB)
    assert held == 0 and "the arena refused 12578 MiB: RuntimeError: map-up busy" in note and world.ledger[-1] == 0
    assert world.ex.room_plain is False, "the plain flag never outlives the call, also when the arena raises"


def test_388_the_arena_holds_no_alias_cells_for_a_plain_lend():
    """The one condition in the grow path (formhp_kv_elastic): an alias budget only for a room lend that is NOT plain."""
    import os

    from flliper.srt import formhp_kv_elastic as KE

    src = open(os.path.join(os.path.dirname(KE.__file__), "formhp_kv_elastic.py"), encoding="utf-8").read()
    assert 'roomalias_on() and str(why).startswith("room") and not self.__dict__.get("room_plain"):' in src


def test_no_household_and_an_unreadable_card_lend_nothing(world, monkeypatch):
    from flliper.srt import formhp_vram_haus as VH

    world.free = None
    held, note = CF.ChunkFit.lend_extern(world.fit, "image-phase", 17576 * MIB)
    assert held == 0 and "unreadable is never 'fits'" in note and world.ex.calls == [] and world.hh.asks == []
    monkeypatch.setattr(VH, "get", lambda card=0: None)
    held, note = CF.ChunkFit.lend_extern(world.fit, "image-phase", 17576 * MIB)
    assert held == 0 and "no VRAM household armed" in note and world.ex.calls == []


# ------------------------------------------------------------------------------------------------------------------------- the real hands
class _T:
    def __init__(self, mib):
        self.n = int(mib * MIB)

    def numel(self):
        return self.n

    def element_size(self):
        return 1


class _DF:
    def __init__(self):
        self.calls, self.reloads = [], 0

    def release(self, sel, episode, spill=None):
        self.calls.append((sorted(sel), int(episode), spill))
        return types.SimpleNamespace(released_mib=sum(t.numel() for t in sel.values()) / MIB - 1.0)

    def reload(self):
        self.reloads += 1


def _rh(monkeypatch, *, spill=object(), layers=28, df=None):
    rh = IH.RealHands(sched=types.SimpleNamespace())
    df = df or _DF()
    ex = _Ex()
    parts = {"ex": ex, "hh": object(), "fit": types.SimpleNamespace(lend_extern=lambda c, n, full_arena=False: (min(n, (15000 if full_arena else 12578) * MIB), "ok")), "df": df,
             "drv": types.SimpleNamespace(_bufswap=None), "model": object()}
    monkeypatch.setattr(IH, "_parts", lambda sched: parts)
    mirrored = {f"layers.{l}.x/w": _T(130.0) for l in range(28, 48)}                    # 20 stage layers: 2600 MiB with a host mirror
    rest = {l: {f"layers.{l}.attn/w": _T(100.0), f"layers.{l}.norm/w": _T(33.0)} for l in range(layers)}   # 133 MiB a layer
    allt = dict(mirrored)
    for ts in rest.values():
        allt.update(ts)
    monkeypatch.setattr(rh, "_dense_census", lambda: (allt, mirrored, rest))
    monkeypatch.setattr(rh, "_spill_file", lambda: spill)
    monkeypatch.setattr(CF, "room_ceiling_bytes", lambda e: 12578 * MIB)
    monkeypatch.setattr(CF, "extern_room_ceiling_bytes", lambda e: 12578 * MIB)
    return rh, df, parts


def test_the_sources_are_live_readings(monkeypatch):
    rh, _df, parts = _rh(monkeypatch)
    by = {s.name: s for s in rh.sources()}
    # the dense figures are what the DRIVER is expected to get: the measured share of the nominal bytes (device Z1E26: 0.952 / 0.958; start 0.94)
    assert by["experts-room"].mib == 12578.0 and by["dense-mirrored"].mib == pytest.approx(2600.0 * 0.94)
    assert by["dense-rest"].mib == pytest.approx(28 * 133.0 * 0.94) and by["dense-rest"].unit_mib == pytest.approx(133.0 * 0.94) and by["dense-rest"].built
    p = IP.plan_release(17576.0, 1119.0, rh.sources())
    assert p.ok, "the day's numbers fit on paper with the live sources"
    parts["ex"].transient = 2578 * MIB                           # a part of the room is lent already
    assert {s.name: s.mib for s in rh.sources()}["experts-room"] == 10000.0
    assert not IP.plan_release(17576.0, 1119.0, rh.sources()).ok, "... and with 2578 MiB of the room already lent they do not (533 MiB short)"


def test_391_the_rows_above_a_passs_ceiling_are_the_last_source(monkeypatch):
    rh, _df, parts = _rh(monkeypatch)
    monkeypatch.setattr(CF, "extern_room_ceiling_bytes", lambda e: 15000 * MIB)
    by = {s.name: s for s in rh.sources()}
    assert by["experts-room"].mib == 12578.0 and by["experts-rest"].mib == 2422.0 and by["experts-rest"].built and by["experts-rest"].rank == 1
    p = IP.plan_release(19562.0, 497.0, rh.sources())
    assert p.ok and [s.name for s in p.steps][-1] == "experts-rest", "2048 x 2048 fits with them, and they are planned last"
    assert "experts-rest" not in [s.name for s in IP.plan_release(17576.0, 1119.0, rh.sources()).steps], "1024 x 1024 does not touch them"
    parts["ex"].transient = 13578 * MIB                          # the room stands above the pass ceiling already: only what is left counts
    by = {s.name: s.mib for s in rh.sources()}
    assert by["experts-room"] == 0.0 and by["experts-rest"] == 1422.0
    assert rh.room_ask(19562.0, True) == 15000.0 and rh.room_ask(19562.0) == 12578.0


def test_the_dense_release_takes_the_block_and_whole_layers_from_the_top_with_slack(monkeypatch):
    rh, df, _p = _rh(monkeypatch)
    got = rh.dense_release(True, 1679.0)                         # 1024 x 1024: 1679 MiB of the rest are missing
    keys, episode, spill = df.calls[-1]
    rest_layers = sorted({int(k.split(".")[1]) for k in keys if int(k.split(".")[1]) < 28})
    # 1679 + 64 = 1743 MiB at the driver -> 14 layers of 125 real MiB (133 x 0.94; 13 would be 1625)
    assert rest_layers == list(range(14, 28)), "whole layers, the highest first -- one fixed order, so the file is written once"
    assert sum(1 for k in keys if int(k.split(".")[1]) >= 28) == 20 and episode == -1 and spill is not None
    assert got == pytest.approx(2600.0 + 14 * 133.0 - 1.0)
    rh.dense_release(True, 0.0)
    assert all(int(k.split(".")[1]) >= 28 for k in df.calls[-1][0]) and df.calls[-1][2] is None and df.calls[-1][1] == -2, "the block alone: no file"
    rh.dense_release(False, 99999.0)
    assert len(df.calls[-1][0]) == 28 * 2, "never more than there is"
    rh.dense_reload()
    assert df.reloads == 1


def test_390_the_plan_counts_what_the_driver_got_not_the_nominal_bytes(monkeypatch):
    """Device Z1E26: need 17976 MiB, 17915 free after the release -- the plan had counted the block's 2641 nominal MiB, the driver got
    2530. The share follows the LOWEST a release of this boot measured (DenseFree's PHYS figure), never above the start."""
    rh, df, _p = _rh(monkeypatch)
    assert rh.real_ratio == IH.REAL_RATIO == 0.94

    class _PhysDF(_DF):
        last_phys = None

        def release(self, sel, episode, spill=None):
            rep = super().release(sel, episode, spill)
            nominal = sum(t.numel() for t in sel.values()) / MIB
            self.last_phys = {"driver_mib": nominal * self.share}
            return rep

    pdf = _PhysDF()
    pdf.share = 0.90
    _p["df"] = pdf
    rh.dense_release(True, 0.0)
    assert rh.real_ratio == pytest.approx(0.90), "a release that gave less: the plan counts with it from now on"
    assert {s.name: s.mib for s in rh.sources()}["dense-mirrored"] == pytest.approx(2600.0 * 0.90)
    pdf.share = 0.99
    rh.dense_release(True, 0.0)
    assert rh.real_ratio == pytest.approx(0.90), "never back up: the lowest share measured"
    pdf.share = 0.10
    rh.dense_release(True, 0.0)
    assert rh.real_ratio == 0.5, "bounded below (a release that gave nearly nothing is the PHYS warning's matter, not the plan's)"


def test_metal_without_a_spill_file_no_layer_without_a_mirror_leaves_the_card(monkeypatch):
    """DANGER DIRECTION: no file (a read-only form cache) must not become a second page-locked host mirror of 3.7 GiB on a host without it."""
    rh, df, _p = _rh(monkeypatch, spill=None)
    got = rh.dense_release(True, 1679.0)
    keys, _ep, spill = df.calls[-1]
    assert spill is None and all(int(k.split(".")[1]) >= 28 for k in keys), "only tensors that HAVE a host mirror were released"
    assert got == pytest.approx(2599.0)
    assert rh.dense_release(False, 500.0) == 0.0 and len(df.calls) == 1, "nothing to release: DenseFree is not called"


def test_387_the_spill_file_is_made_in_the_first_place_that_takes_it(monkeypatch, tmp_path):
    """Device Z1E23: the form cache's directory is bound read-only into the container -- the server's writable store on the NVMe takes the file."""
    from flliper.srt import formhp_dense_spill as SP
    from flliper.srt.environ import envs

    ro, rw = tmp_path / "formcache", tmp_path / "cpu-store"
    ro.mkdir()
    rw.mkdir()
    rh = IH.RealHands(sched=types.SimpleNamespace())
    monkeypatch.setattr(IH, "_parts", lambda sched: {"drv": types.SimpleNamespace(form_marlin=types.SimpleNamespace(path=str(ro / "marlin-v1.bin")))})
    monkeypatch.delenv(SP.DIR_ENV, raising=False)
    monkeypatch.setattr(envs.FLLIPER_FORMHP_CPU_STORE_DIR, "get", lambda: str(rw))
    assert rh._spill_dirs() == [str(rw), str(ro)], "the writable store before the form cache's own directory"
    real = SP.SpillFile

    def picky(d=None, **kw):
        if str(d) == str(rw):
            raise OSError(30, "Read-only file system")
        return real(d, **kw)

    monkeypatch.setattr(SP, "SpillFile", picky)
    sp = rh._spill_file()
    assert sp is not None and sp.path.startswith(str(ro)) and rh._spill_file() is sp, "the next place took it; made once"
    sp.close()
    rh2 = IH.RealHands(sched=types.SimpleNamespace())
    monkeypatch.setattr(SP, "SpillFile", lambda d=None, **kw: (_ for _ in ()).throw(OSError(30, "Read-only file system")))
    assert rh2._spill_file() is None and "Read-only file system" in rh2.spill_why and rh2._spill_file() is None, "named once, not tried at every phase"
    monkeypatch.setenv(SP.DIR_ENV, "/somewhere/else")
    assert rh2._spill_dirs()[0] == "/somewhere/else", "the switch goes first"


def test_387_the_release_is_summed_before_and_after_and_a_changed_byte_is_named(monkeypatch, caplog):
    import logging

    import torch

    a, b = torch.arange(1000, dtype=torch.float32), torch.arange(77, dtype=torch.int8)        # 4000 bytes / 77 bytes (not a multiple of 8)
    assert IH.checksum(a) == IH.checksum(a.clone()) and IH.checksum(b, chunk_bytes=16) == IH.checksum(b.clone())
    c = a.clone()
    c[500] += 1.0
    assert IH.checksum(c) != IH.checksum(a)

    class _DF2:
        resident = True

        def __init__(self):
            self.flip = False

        def release(self, sel, episode, spill=None):
            return types.SimpleNamespace(released_mib=1.0)

        def reload(self):
            if self.flip:
                a[3] = 99.0                                   # "came back wrong"
            return types.SimpleNamespace(source="host=0/peer=0/file=2")

    df = _DF2()
    rh = IH.RealHands(sched=types.SimpleNamespace())
    monkeypatch.setattr(IH, "_parts", lambda sched: {"df": df, "model": object(), "ex": None, "drv": None})
    monkeypatch.setattr(rh, "_dense_census", lambda: ({"x/a": a, "x/b": b}, {"x/a": a, "x/b": b}, {}))
    with caplog.at_level(logging.INFO):
        rh.dense_release(True, 0.0)
        rh.dense_reload()
    assert "VERIFY phase=1 tensors=2 differ=0 source=host=0/peer=0/file=2" in caplog.text
    df.flip = True
    caplog.clear()
    with caplog.at_level(logging.INFO):
        rh.dense_release(True, 0.0)
        rh.dense_reload()
    assert "VERIFY phase=2 tensors=2 differ=1" in caplog.text and "FIRST x/a" in caplog.text
    assert any(r.levelno == logging.ERROR for r in caplog.records), "a tensor that came back different is an ERROR line"
    monkeypatch.setenv(IH.VERIFY_ENV, "0")
    caplog.clear()
    with caplog.at_level(logging.INFO):
        rh.dense_release(True, 0.0)
        rh.dense_reload()
    assert "VERIFY" not in caplog.text


def test_the_booking_keeps_the_image_parts_residue_once_a_model_was_loaded(monkeypatch):
    from flliper.srt import formhp_vram_ledger as VL

    held = []
    monkeypatch.setattr(VL, "hold", lambda name, mib, **kw: held.append((name, float(mib))))
    rh, _df, _p = _rh(monkeypatch)
    rh.book(6000.0)
    rh.book(0.0)
    assert held == [("image part", 6000.0), ("image part", 0.0)], "a dry phase leaves nothing booked"

    class _M:
        loaded = False

        def need_mib(self, w, h):
            return {"total_mib": 16551, "driver_load_peak_mib": 16892, "driver_run_peak_mib": 17576 if w * h <= 1024 * 1024 else 19562,
                    "driver_residue_after_unload_mib": 384}

        def load(self):
            self.loaded = True
            return {"seconds": 10.4}

        def unload(self):
            self.loaded = False

    rh.image_model = _M()
    rh.first_image_done = True                     # the warm figures ((394): the first image of a process has its own test)
    assert rh.model_need_mib(1024, 1024) == 17576.0 and rh.model_need_mib(2048, 2048) == 19562.0, "the DRIVER's view, the larger of load and run"
    rh.book(17576.0)
    rh.model_load()
    assert rh.model_load() is None, "already loaded: not again"
    rh.model_unload()
    rh.book(0.0)
    assert held[-2:] == [("image part", 17576.0), ("image part", 384.0)], "384 MiB stay in the process after unload(): booked as a standing item"
    rh.image_model = types.SimpleNamespace(need_mib=lambda w, h: {"total_mib": 16551})
    assert rh.model_need_mib(1024, 1024) == 16551.0, "a model without the driver fields: its torch view"


def test_394_the_first_image_of_a_process_is_planned_with_more_than_the_warm_need(monkeypatch):
    """Device Z1E29 30.11.: the card stood at 32109 MiB used (498 MiB free) in one sample of the first image of the boot, at 31317-31789
    in the later ones. The image part's session names 800 MiB until it has measured it; its own field wins when it carries one."""
    rh, _df, _p = _rh(monkeypatch)
    need = {"driver_load_peak_mib": 16892, "driver_run_peak_mib": 17576, "driver_residue_after_unload_mib": 384}

    class _M:
        loaded = True

        def need_mib(self, w, h):
            return dict(need)

        def generate(self, prompt, **kw):
            return {"image": b"PNG"}

    rh.image_model = _M()
    assert rh.first_image_done is False and rh.model_need_mib(1024, 1024) == 17576.0 + 800.0
    monkeypatch.setenv(IH.FIRST_EXTRA_ENV, "0")
    assert rh.model_need_mib(1024, 1024) == 17576.0, "the switch: the warm figures"
    monkeypatch.setenv(IH.FIRST_EXTRA_ENV, "nonsense")
    assert rh.model_need_mib(1024, 1024) == 17576.0 + 800.0
    monkeypatch.delenv(IH.FIRST_EXTRA_ENV)
    need["driver_first_run_extra_mib"] = 512
    assert rh.model_need_mib(1024, 1024) == 17576.0 + 512.0, "the image part's own figure wins"
    rh.model_generate("a fox", 1024, 1024)
    assert rh.first_image_done is True and rh.model_need_mib(1024, 1024) == 17576.0, "from the second image on: the warm figures"
    # a generate that fails leaves the first image still to come
    rh2, _df2, _p2 = _rh(monkeypatch)

    class _Bad(_M):
        def generate(self, prompt, **kw):
            raise RuntimeError("kernel build failed")

    rh2.image_model = _Bad()
    with pytest.raises(RuntimeError):
        rh2.model_generate("a fox", 1024, 1024)
    assert rh2.first_image_done is False
    # with the day's card (Z1E29: "against free 1047: gives experts-room 11009 + dense-rest 6044") the first 1024 image still fits:
    # the rows above a pass's ceiling pay the extra, the warm image does not touch them
    monkeypatch.setattr(CF, "extern_room_ceiling_bytes", lambda e: 15360 * MIB)
    _p2["ex"].transient = 1569 * MIB                     # the room that stands lent: 12578 - 1569 = 11009 MiB left to a pass's ceiling (the parts of the last _rh)
    assert {x.name: x.mib for x in rh.sources()}["experts-room"] == 11009.0
    p = IP.plan_release(17576.0 + 800.0, 1047.0, rh.sources())
    assert p.ok and [x.name for x in p.steps][-1] == "experts-rest" and 0.0 < p.mib_of("experts-rest") < 1000.0
    warm = IP.plan_release(17576.0, 1047.0, rh.sources())
    assert warm.ok and "experts-rest" not in [x.name for x in warm.steps]


def test_392_the_ledger_is_told_which_dense_weights_are_off_the_card_and_reads_the_image_models_peak_in_time(monkeypatch):
    """Device Z1E28 30.11.: "OVERBOOKED card=0 role=host: booked 35990 MiB > NVML total 32607 MiB by 3383 MiB (a hold of 'image part' made
    it so; open scopes={'chunk room lent (held)': 12571, 'image part': 17576})" -- booked on top of 4546 MiB of dense weights that had left the card;
    "NEAR-OOM ... CUDA free at the peak -3763 MiB ... used=36370 ... delta=+17573 open scopes={chunk room lent (held) 12572, image part
    384}" -- the image model's peak charged at the free VRAM read after everything was back. Both are the booking's errors, not the card's."""
    from flliper.srt import formhp_vram_ledger as VL

    ev = []
    monkeypatch.setattr(VL, "hold", lambda name, mib, **kw: ev.append(("hold", name, round(float(mib)), bool(kw.get("lent")))))
    monkeypatch.setattr(VL, "close_window", lambda why: ev.append(("close", why)))
    rh, df, _p = _rh(monkeypatch)
    df.last_phys = {"driver_mib": 4546.0}
    df.resident = False
    rh.dense_release(False, 4533.0)
    assert ev == [("hold", IH.LEDGER_DENSE_OUT, 4546, True)], "what the DRIVER got, as a lent scope of the room's kind"
    assert IH.LEDGER_DENSE_OUT.startswith(VL.ROOM_SCOPE_PREFIX), "the ledger takes scopes of this prefix off the entries' use"

    class _M:
        loaded = True

        def unload(self):
            ev.append(("unload",))
            self.loaded = False

    rh.image_model, rh.loaded_once, rh.residue_mib = _M(), True, 384.0
    del ev[:]
    rh.model_unload()            # the back steps in the executor's order: model, book, dense
    rh.book(0.0)
    rh.dense_reload()            # ... which fails to bring them home: the scope stands (they ARE still off the card)
    assert ev == [("unload",), ("close", "image model unloaded"), ("hold", "image part", 384, False)], \
        "the peak is read after the unload and BEFORE the image part's booking drops"
    df.resident = True
    rh.dense_reload()
    assert ev[-1] == ("hold", IH.LEDGER_DENSE_OUT, 0, True), "home again: the entries' use is whole"


def test_392_the_real_ledger_books_the_phase_inside_the_card():
    """The ledger's own arithmetic (booked = entries - room + uses) with the phase's three scopes and the numbers of Z1E28."""
    from flliper.srt import formhp_vram_ledger as VL

    class _Led(VL.CardLedger):
        def __init__(self):                       # the scope arithmetic only: no card, no store
            import threading

            self._lock = threading.RLock()
            self.entries, self.scopes, self.lent, self.opportunistic = {}, {}, set(), set()
            self.nvml_total_mib, self.card, self._said = 32607, 0, {}

        def _scope_avail_mib(self, name):
            return 18103.0                        # the card after the release

    led = _Led()
    led.entries = {"plan": types.SimpleNamespace(mib=30986.0, phase="serve")}
    led.hold("chunk room lent (held)", 12571.0, lent=True)
    led.hold(IH.LEDGER_DENSE_OUT, 4546.0, lent=True)
    led.hold(IH.LEDGER_NAME, 17576.0)
    assert led.booked_mib("serve") == pytest.approx(30986.0 - 12571.0 - 4546.0 + 17576.0) and led.booked_mib("serve") <= 32607.0
    led.hold(IH.LEDGER_DENSE_OUT, 0.0, lent=True)
    assert IH.LEDGER_DENSE_OUT not in led.scopes and led.booked_mib("serve") == pytest.approx(35991.0), "without it: the line of 02:55:03Z"


def test_390_the_image_parts_packages_and_environment_touch_nothing_of_the_text_server(monkeypatch, tmp_path):
    """The extra packages go to the END of the search path (nothing of the image is shadowed); the image part's kernel cache directory and
    the offline switch exist for the duration of its calls only."""
    import os
    import sys

    extra = tmp_path / "bild-extra"
    extra.mkdir()
    monkeypatch.setenv(IH.EXTRA_SITE_ENV, str(extra))
    before = list(sys.path)
    try:
        assert IH.add_extra_site() == str(extra) and sys.path[-1] == str(extra) and sys.path[:len(before)] == before
        assert IH.add_extra_site() == str(extra) and sys.path.count(str(extra)) == 1, "once"
    finally:
        while str(extra) in sys.path:
            sys.path.remove(str(extra))
    monkeypatch.setenv(IH.EXTRA_SITE_ENV, str(tmp_path / "missing"))
    assert IH.add_extra_site() == ""
    monkeypatch.setenv("TRITON_CACHE_DIR", "/root/.triton")
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.setenv(IH.IMAGE_TRITON_ENV, str(tmp_path / "bild-cache" / "triton"))
    (tmp_path / "bild-cache").mkdir()
    with IH.image_env():
        assert os.environ["TRITON_CACHE_DIR"] == str(tmp_path / "bild-cache" / "triton") and os.path.isdir(os.environ["TRITON_CACHE_DIR"])
        assert os.environ["HF_HUB_OFFLINE"] == "1"
    assert os.environ["TRITON_CACHE_DIR"] == "/root/.triton" and "HF_HUB_OFFLINE" not in os.environ, "restored: the text server's environment"
    monkeypatch.delenv(IH.IMAGE_TRITON_ENV)
    with IH.image_env():
        assert os.environ["TRITON_CACHE_DIR"] == "/root/.triton", "no directory configured: the server's own stays"


def test_the_image_part_switched_off_is_a_named_refusal(monkeypatch):
    rh, _df, _p = _rh(monkeypatch)
    monkeypatch.setenv(IH.MODEL_ENV, "0")
    with pytest.raises(RuntimeError, match="switched off in this server"):
        rh.model_need_mib(1024, 1024)
    assert rh.model_unload() is None


def test_the_room_and_the_exchange_go_through_the_servers_own_ways(monkeypatch):
    from flliper.srt import formhp_pf2b_swapbuild as SB
    from flliper.srt import formhp_scheduler_hooks as SH

    rh, _df, parts = _rh(monkeypatch)
    assert rh.room_ask(17576.0) == 12578.0
    ticks = []
    monkeypatch.setattr(SH, "handback_tick", lambda sched, ex: ticks.append((sched, ex)) or "give-back")
    rh.room_back()
    assert ticks == [], "nothing lent: no tick"
    parts["ex"].transient = 12578 * MIB
    rh.room_back()
    assert ticks == [(rh.sched, parts["ex"])], "the give-back is the scheduler's own hand-back tick"
    holds = []
    monkeypatch.setattr(SB, "bufswap_hold", lambda drv: holds.append(drv) or (None if len(holds) > 1 else "1 group in flight"))
    rh.exchange_hold(True)
    assert rh.exchange_idle() is True and holds == [parts["drv"], parts["drv"]]
    released = []
    parts["drv"]._bufswap = types.SimpleNamespace(hold_for_pf2b=lambda on, why="": released.append((on, why)))
    rh.exchange_hold(False)
    assert released == [(False, "image phase over")]


def test_available_names_what_is_missing(monkeypatch):
    base = {"ex": object(), "hh": object(), "fit": types.SimpleNamespace(lend_extern=lambda c, n: (0, "")), "df": None, "drv": None, "model": None}
    for miss, why in (("ex", "no KVELASTIC executor"), ("hh", "no VRAM household armed"), ("fit", "no chunk fit with lend_extern")):
        p = dict(base)
        p[miss] = None
        monkeypatch.setattr(IH, "_parts", lambda sched, p=p: p)
        ok, got = IH.available(object())
        assert ok is False and why in got
    monkeypatch.setattr(IH, "_parts", lambda sched: base)
    assert IH.available(object()) == (True, "")
    s = types.SimpleNamespace()
    assert IH.build(s) is not None and isinstance(s._image_phase_hands, IH.RealHands)


# ------------------------------------------------------------------------------------------------------------------------- the image part in the server
def _cuda_platform_fns():
    """The two functions of multimodal_gen/runtime/platforms/cuda.py that read CUDA_VISIBLE_DEVICES, taken out of the source (the module
    itself needs the image part's packages, which this test environment does not have)."""
    import ast
    import os

    import flliper

    path = os.path.join(os.path.dirname(flliper.__file__), "multimodal_gen", "runtime", "platforms", "cuda.py")
    tree = ast.parse(open(path, encoding="utf-8").read())
    want = {"device_id_to_physical_device_id", "_physical_index_of_uuid"}
    mod = ast.Module(body=[n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in want], type_ignores=[])
    assert {n.name for n in mod.body} == want

    class _Nvml:
        depth = 0
        uuids = [b"GPU-6a000006-0000-4000-8000-000000000006", "GPU-3a000004-0000-4000-8000-000000000004", "GPU-5a000005-0000-4000-8000-000000000005"]

        def nvmlInit(self):
            self.depth += 1

        def nvmlShutdown(self):
            self.depth -= 1

        def nvmlDeviceGetCount(self):
            return len(self.uuids)

        def nvmlDeviceGetHandleByIndex(self, i):
            return i

        def nvmlDeviceGetUUID(self, h):
            return self.uuids[h]

    ns = {"os": os, "pynvml": _Nvml()}
    exec(compile(mod, path, "exec"), ns)
    return ns


def test_391_metal_a_card_named_by_its_uuid_is_found(monkeypatch):
    """Device Z1E27 30.11., the first image model load inside the text server: "ValueError: invalid literal for int() with base 10:
    'GPU-3a000004-0000-4000-8000-000000000004'" -- the server's containers name their card by UUID in CUDA_VISIBLE_DEVICES."""
    ns = _cuda_platform_fns()
    f = ns["device_id_to_physical_device_id"]
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-3a000004-0000-4000-8000-000000000004")
    assert f(0) == 1 and ns["pynvml"].depth == 0, "the 5090 is NVML device 1 here; NVML's init is given back"
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,0")
    assert (f(0), f(1)) == (2, 0), "indices as before"
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-6a000006,GPU-5a000005")
    assert (f(0), f(1)) == (0, 2), "a unique prefix, as CUDA takes it"
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-nobody")
    with pytest.raises(RuntimeError, match="0 NVML device"):
        f(0)
    assert ns["pynvml"].depth == 0
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-")
    with pytest.raises(RuntimeError, match="3 NVML device"):
        f(0)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES")
    assert f(3) == 3


# -- (399) the way back's last step: the room's hand-back is driven to its end ---------------------------------------------------------------------


def _settle_world(monkeypatch, *, open_hb=True, closes=True, side_live=0, gate_res=None):
    """RealHands over an executor double with an open hand-back; the gate double runs the room step once and closes the record (or not)."""
    from flliper.srt import formhp_scheduler_hooks as SH

    rh, _df, parts = _rh(monkeypatch)
    ex = parts["ex"]
    ex.transient = 12573 * MIB
    ex._handback = {"lent_pending": 4750} if open_hb else None
    seen = {"ticks": 0, "gate": 0, "side": side_live}

    def tick(sched, e):
        seen["ticks"] += 1
        assert sched is rh.sched and e is ex
        return "give-back"

    def gate(*, room_step=None, budget_ms=None):
        seen["gate"] += 1
        room_step()
        if closes:
            ex._handback, ex.transient = None, 0
        return gate_res if gate_res is not None else {"why": "closed", "stage": "fill-land", "ms": 2692.6, "rounds": 7}

    def side():
        if seen["side"] > 0:
            seen["side"] -= 1
            return True
        return False

    ex.handback_gate = gate
    monkeypatch.setattr(SH, "handback_tick", tick)
    monkeypatch.setattr(SH, "side_read_live", side)
    return rh, ex, seen


def test_399_the_open_hand_back_is_driven_to_its_end_by_the_executors_own_gate(monkeypatch, caplog):
    rh, ex, seen = _settle_world(monkeypatch)
    with caplog.at_level("INFO"):
        out = rh.room_settle()
    assert seen == {"ticks": 1, "gate": 1, "side": 0}, "the decode's gate, with the hand-back tick as its room step -- nothing else"
    assert out["closed"] is True and out["why"] == "closed" and out["stage"] == "fill-land" and out["rounds"] == 7
    assert ex._handback is None
    line = [r.getMessage() for r in caplog.records if "experts back" in r.getMessage()]
    assert len(line) == 1 and "CLOSED" in line[0] and "every displaced expert on the card again" in line[0]


def test_399_a_give_back_that_room_back_could_not_start_is_started_here(monkeypatch):
    rh, ex, seen = _settle_world(monkeypatch, open_hb=False)

    from flliper.srt import formhp_scheduler_hooks as SH

    def tick(sched, e):
        seen["ticks"] += 1
        e._handback = {"lent_pending": 4750}        # the tick opens the record
        return "give-back"

    monkeypatch.setattr(SH, "handback_tick", tick)
    out = rh.room_settle()
    assert seen["ticks"] == 2 and seen["gate"] == 1 and out["closed"] is True       # the start tick + the gate's room step


def test_399_nothing_lent_nothing_driven(monkeypatch):
    rh, ex, seen = _settle_world(monkeypatch, open_hb=False)
    ex.transient = 0
    out = rh.room_settle()
    assert seen["ticks"] == 0 and seen["gate"] == 0 and out == {"closed": True, "ms": out["ms"], "why": "nothing open", "stage": "-", "rounds": 0}


def test_399_a_return_that_does_not_close_is_named_and_never_fails_the_way_back(monkeypatch, caplog):
    rh, ex, seen = _settle_world(monkeypatch, closes=False, gate_res={"why": "timeout", "stage": "fill-copy", "ms": 30000.0, "rounds": 3})
    with caplog.at_level("WARNING"):
        out = rh.room_settle()                       # no exception: the phase ends, the decode's gate and the ticks are the net
    assert out["closed"] is False and out["why"] == "timeout" and out["stage"] == "fill-copy"
    warn = [r.getMessage() for r in caplog.records if r.levelname == "WARNING" and "experts back" in r.getMessage()]
    assert len(warn) == 1 and "STILL OPEN" in warn[0] and "timeout" in warn[0]


def test_399_a_gate_that_was_served_already_is_reported_not_repeated(monkeypatch):
    rh, ex, seen = _settle_world(monkeypatch, closes=False)
    ex.handback_gate = lambda **kw: None            # the executor's gate runs once per hand-back record
    out = rh.room_settle()
    assert out["closed"] is False and out["why"] == "the gate did not take it"


def test_399_a_live_side_read_is_waited_for_then_the_return_is_driven(monkeypatch):
    rh, ex, seen = _settle_world(monkeypatch, side_live=3)
    out = rh.room_settle()
    assert seen["gate"] == 1 and out["closed"] is True


def test_399_a_side_read_that_stays_live_leaves_the_return_to_the_ticks(monkeypatch):
    rh, ex, seen = _settle_world(monkeypatch, side_live=10 ** 9)
    monkeypatch.setattr(IH, "SETTLE_SIDE_WAIT_MS", 20.0)
    out = rh.room_settle()
    assert seen["gate"] == 0 and seen["ticks"] == 0 and out["closed"] is False and "side read" in out["why"]


def test_399_the_switch_defaults_on_and_off_is_the_way_back_of_before(monkeypatch):
    rh, ex, seen = _settle_world(monkeypatch)
    monkeypatch.delenv(IH.SETTLE_ENV, raising=False)
    assert IH.settle_on() is True
    monkeypatch.setenv(IH.SETTLE_ENV, "0")
    out = rh.room_settle()
    assert seen["gate"] == 0 and seen["ticks"] == 0 and "switched off" in out["why"] and ex._handback is not None


def test_399_the_real_hands_carry_the_settle_step(monkeypatch):
    rh, _ex, _seen = _settle_world(monkeypatch)
    h = rh.hands()
    assert h.room_settle == rh.room_settle and h.room_back == rh.room_back


# -- (401) editing: the hands' three model calls ----------------------------------------------------------------------------------------------------


class _EditModel:
    def __init__(self):
        self.calls, self.loaded = [], True

    def need_mib(self, width=1024, height=1024, **kw):
        self.calls.append(("need", width, height, dict(kw)))
        return {"driver_load_peak_mib": 16000.0, "driver_run_peak_mib": 17576.0 + 662.0 * kw.get("reference_images", 0), "driver_first_run_extra_mib": 0.0}

    def generate(self, prompt, **kw):
        self.calls.append(("gen", prompt, dict(kw)))
        return {"image": b"PNG", "format": "png"}

    @staticmethod
    def output_size(images):
        return (1376, 768) if images else (1024, 1024)


def test_401_the_need_carries_the_reference_images_only_when_there_are_any(monkeypatch):
    rh, _df, _p = _rh(monkeypatch)
    m = _EditModel()
    monkeypatch.setattr(rh, "_model", lambda: m)
    assert rh.model_need_mib(1024, 1024) == 17576.0 and m.calls[-1] == ("need", 1024, 1024, {}), "text to image: the call of before"
    assert rh.model_need_mib(1376, 768, 1) == 17576.0 + 662.0 and m.calls[-1] == ("need", 1376, 768, {"reference_images": 1})
    assert rh.model_need_mib(1024, 1024, 0) == 17576.0 and m.calls[-1] == ("need", 1024, 1024, {})


def test_401_generate_without_a_size_lets_the_image_part_follow_its_reference(monkeypatch):
    rh, _df, _p = _rh(monkeypatch)
    m = _EditModel()
    monkeypatch.setattr(rh, "_model", lambda: m)
    rh.model_generate("blue", 1376, 768, images=[b"I"], size_from_reference=True)
    assert m.calls[-1] == ("gen", "blue", {"images": [b"I"]}), "no width / height: the output follows the reference image"
    rh.model_generate("blue", 1024, 1024, images=[b"I"])
    assert m.calls[-1] == ("gen", "blue", {"width": 1024, "height": 1024, "images": [b"I"]})
    rh.model_generate("cat", 1024, 1024, seed=3)
    assert m.calls[-1] == ("gen", "cat", {"width": 1024, "height": 1024, "seed": 3}) and rh.first_image_done is True


def test_401_the_size_of_an_edit_is_the_image_parts_own_rule(monkeypatch):
    rh, _df, _p = _rh(monkeypatch)
    monkeypatch.setattr(rh, "_model", lambda: _EditModel())
    assert rh.model_output_size([b"I"]) == (1376, 768)
    assert rh.hands().model_output_size == rh.model_output_size



def test_405_the_image_parts_trace_lands_in_the_servers_log(monkeypatch, caplog):
    """(405) The image part returns one line of facts per pipeline stage ('trace'); the hands put it in the server's log, where two
    processes are compared when the same request gives different images. An image part without a trace: no line, no failure."""
    rh, _df, _p = _rh(monkeypatch)

    class _Traced(_EditModel):
        def generate(self, prompt, **kw):
            super().generate(prompt, **kw)
            return {"image": b"PNG", "format": "png", "seed": 7, "trace": ["A: size=1024x1024", "B: latents=[(1, 2) m=+0.1]"]}

    m = _Traced()
    monkeypatch.setattr(rh, "_model", lambda: m)
    with caplog.at_level("INFO"):
        out = rh.model_generate("blue", 1024, 1024, images=[b"I"], seed=7)
    assert out["image"] == b"PNG" and m.calls[-1] == ("gen", "blue", {"width": 1024, "height": 1024, "images": [b"I"], "seed": 7})
    line = [r.getMessage() for r in caplog.records if " TRACE " in r.getMessage()]
    assert len(line) == 1 and "refs=1 seed=7 | A: size=1024x1024 | B: latents=" in line[0], line
    caplog.clear()
    monkeypatch.setattr(rh, "_model", lambda: _EditModel())
    with caplog.at_level("INFO"):
        rh.model_generate("cat", 1024, 1024)
    assert not [r for r in caplog.records if " TRACE " in r.getMessage()]
