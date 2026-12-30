# SPDX-License-Identifier: Apache-2.0
"""formhp-pf2b-keptlate-1201 (451): the regions kept for a FAILED episode are freed once every rank wrote the STOP of a later episode.

Z1E79 (1d8fd938d7) 01.12.: two failed stage passes (a test's failures) left on every 3080 two kept regions of 101.3 MiB "for the
rest of the boot"; the 3080a had 443 MiB free instead of 645 and today's path of the next request ran 1824 passes of 64 rows in 900 s
("peer1 binds 64 rows (free 443 + trimmable 134 - HARD line ... = 177 MiB; measured price 264 + 0.0391 MiB/row ...; BELOW ONE PAGE")."""

import types

import pytest

from flliper.srt import formhp_pf2b_end2 as E2
from flliper.srt import formhp_pf2b_exec as EX
from flliper.srt import formhp_pf2b_stagesvc as SV
from flliper.srt import formhp_vram_haus as VH


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.delenv(E2.KEPT_LATE_ENV, raising=False)


class Page:
    """The verdict and death words of five ranks: {rank: (stop episode, failed episode)}."""

    def __init__(self, words, dead=(), world=5, reserved=()):
        self.words, self.deads, self.world, self.res = dict(words), set(dead), int(world), set(reserved)

    def verdict_raw(self, r):
        st, fa = self.words[int(r)]
        return (E2.ep(fa) << E2.FAILED_SHIFT) | E2.ep(st) | ((1 << 30) if int(r) in self.res else 0)

    def dead(self, r):
        return 1 if int(r) in self.deads else 0


class Own:
    def __init__(self, mib=101.3):
        self.nbytes, self.closed, self.offsets = int(mib * (1 << 20)), 0, {0: 0, 2: 0, 3: 0, 4: 0}

    def close(self):
        self.closed += 1


def test_451_the_figures_of_the_measured_case():
    assert round(645 - 2 * 101.3) == 442                       # "free 443": two kept regions on the 3080a
    assert 443 + 134 - 400 == 177 and 177 < 264                # below the measured price of ONE page: 64-row passes
    assert 544 + 134 - 400 < 264 + 0.0391 * 2048               # ONE kept region already narrows every pass (358 rows instead of 16 384)
    assert 645 + 134 - 400 > 264 + 0.0391 * 2048               # none: the whole chunk


def test_451_a_later_stop_of_every_rank_is_the_proof():
    after = {0: (3, 0), 1: (3, 0), 2: (3, 0), 3: (3, 0), 4: (3, 2)}        # rank 4 FAILED episode 2 and wrote the STOP of episode 3
    assert E2.late_proven(Page(after), range(5), 2) is True
    assert E2.late_proven(Page({**after, 4: (0, 2)}), range(5), 2) is False       # the failed rank has stopped nothing since
    assert E2.late_proven(Page({**after, 1: (2, 0)}), range(5), 2) is False       # a STOP of the SAME episode is no later proof
    assert E2.late_proven(Page({**after, 4: (3, 5)}), range(5), 2) is True        # it failed again LATER: episode 2 stays proven by its STOP 3
    assert E2.late_proven(Page(after), range(5), 3) is False                             # nothing later than episode 3 yet


def test_451_a_dead_rank_a_reserved_bit_no_rank_and_an_unreadable_page_prove_nothing():
    after = {r: (3, 0) for r in range(5)}
    assert E2.late_proven(Page(after, dead=[3]), range(5), 2) is False
    assert E2.late_proven(Page(after, reserved=[1]), range(5), 2) is False
    assert E2.late_proven(Page(after), [], 2) is False
    assert E2.late_proven(types.SimpleNamespace(dead=lambda r: 0), range(5), 2) is False          # no verdict words: not proven, no raise


def _svc(kept):
    return types.SimpleNamespace(card="3080a", rank=1, kept_regions=list(kept))


def test_451_an_owner_frees_what_is_proven_and_keeps_the_rest(monkeypatch, caplog):
    o2, o4 = Own(), Own()
    svc = _svc([(2, o2), (4, o4)])
    pg = Page({0: (5, 0), 1: (5, 0), 2: (5, 0), 3: (5, 4), 4: (3, 2)})         # rank 4 stopped 3 (> 2); rank 3 failed 4 and stopped 5 (> 4)
    monkeypatch.setattr(E2, "page", lambda: pg)
    with caplog.at_level("WARNING"):
        assert SV.WorkerStageService._end2_release_kept(svc, 5) == 1
    assert o2.closed == 1 and o4.closed == 0 and svc.kept_regions == [(4, o4)]   # rank 4 has no STOP later than episode 4 yet
    assert "KEPT-RELEASED card=3080a rank=1 episode=2 at_episode=5 mib=101.3" in caplog.text
    pg.words[4] = (5, 2)
    assert SV.WorkerStageService._end2_release_kept(svc, 6) == 1 and o4.closed == 1 and svc.kept_regions == []
    assert SV.WorkerStageService._end2_release_kept(svc, 7) == 0


def test_451_the_switch_no_page_and_the_running_episode_keep_everything(monkeypatch):
    pg = Page({r: (9, 0) for r in range(5)})
    o2 = Own()
    svc = _svc([(2, o2)])
    monkeypatch.setattr(E2, "page", lambda: None)
    assert SV.WorkerStageService._end2_release_kept(svc, 5) == 0
    monkeypatch.setattr(E2, "page", lambda: pg)
    assert SV.WorkerStageService._end2_release_kept(svc, 2) == 0 and o2.closed == 0      # asked at the close of the failed episode itself
    monkeypatch.setenv(E2.KEPT_LATE_ENV, "0")
    assert SV.WorkerStageService._end2_release_kept(svc, 5) == 0 and o2.closed == 0 and svc.kept_regions == [(2, o2)]
    monkeypatch.delenv(E2.KEPT_LATE_ENV)
    broken = types.SimpleNamespace(card="3080a", rank=1, kept_regions=[(2, types.SimpleNamespace(nbytes=1, close=lambda: 1 / 0))])
    assert SV.WorkerStageService._end2_release_kept(broken, 5) == 1                      # free_own names its errors, never raises


def _hold(monkeypatch, failed, reset):
    said, asked = [], []
    monkeypatch.setattr(E2, "note_stop", lambda e, *a, **k: said.append(("stop", int(e))) or True)
    monkeypatch.setattr(E2, "note_freed", lambda e, *a, **k: said.append(("freed", int(e))))
    svc = types.SimpleNamespace(card="v100b", rank=4, _end2_failed=dict(failed), _end2_reset=lambda e: asked.append(int(e)) or reset)
    return svc, said, asked


def test_451_a_rank_with_a_failed_episode_behind_it_proves_itself_before_a_stop_it_holds_nothing_of(monkeypatch, caplog):
    svc, said, asked = _hold(monkeypatch, {2: "stage pass failed"}, "LEND refused: episode 2 of this rank still has unfinished work")
    with caplog.at_level("WARNING"):
        SV.WorkerStageService._end2_hold_nothing(svc, 3, "break")
    assert asked == [3] and said == [] and "no STOP for an episode this rank holds nothing of" in caplog.text
    svc, said, asked = _hold(monkeypatch, {2: "stage pass failed"}, None)                # proven clean: the STOP of before
    SV.WorkerStageService._end2_hold_nothing(svc, 3, "break")
    assert asked == [3] and said == [("stop", 3), ("freed", 3)]
    svc, said, asked = _hold(monkeypatch, {}, "never asked")                             # nothing failed: nothing asked
    SV.WorkerStageService._end2_hold_nothing(svc, 3, "break")
    assert asked == [] and said == [("stop", 3), ("freed", 3)]
    svc, said, asked = _hold(monkeypatch, {3: "this very episode"}, "never asked")       # the failed episode itself: its own close decides
    SV.WorkerStageService._end2_hold_nothing(svc, 3, "abort")
    assert asked == []
    monkeypatch.setenv(E2.KEPT_LATE_ENV, "0")
    svc, said, asked = _hold(monkeypatch, {2: "x"}, "refused")
    SV.WorkerStageService._end2_hold_nothing(svc, 3, "break")
    assert asked == [] and said == [("stop", 3), ("freed", 3)]                           # the switch: as before


class Boss:
    def __init__(self, items):
        self.items, self.calls = list(items), []

    def kept_regions(self):
        return list(self.items)

    def release_kept_episode(self, episode, why=""):
        self.calls.append(int(episode))
        gone = [k for k in self.items if k.episode == int(episode) and not k.releasable]
        self.items = [k for k in self.items if k not in gone]
        return {k.card: k.mib for k in gone}


def test_451_the_host_frees_its_region_and_the_accounts_items(monkeypatch, caplog):
    h2, h4 = Own(259.7), Own(259.7)
    K = VH.KeptRegion
    boss = Boss([K(2, 0, 259.7, "", h2, 0.0), K(2, 1, 101.3, "", None, 0.0), K(2, 2, 101.3, "", None, 0.0), K(4, 0, 259.7, "", h4, 0.0),
                 K(4, 3, 9657.0, "v100 stage", None, 0.0, True)])
    monkeypatch.setattr(VH, "BOSS", boss)
    monkeypatch.setattr(EX, "_RETIRED", [{"episode": 2, "rank": 0, "own": h2, "maps": {}, "events": []},
                                         {"episode": 4, "rank": 0, "own": h4, "maps": {}, "events": []}])
    pg = Page({0: (5, 0), 1: (5, 0), 2: (5, 0), 3: (3, 4), 4: (5, 2)})         # rank 3 stopped 3, FAILED episode 4 and has stopped nothing later
    monkeypatch.setattr(E2, "page", lambda: pg)
    with caplog.at_level("WARNING"):
        assert EX.release_kept_late(5) == 1                                   # episode 2: every rank stopped a later one; episode 4: not rank 3
    assert h2.closed == 1 and h4.closed == 0 and boss.calls == [2]
    assert "KEPT-RELEASED card=5090 rank=0 episode=2 at_episode=5 mib=259.7 account={0: 260, 1: 101, 2: 101}" in caplog.text
    assert EX.release_kept_late(4) == 0                                       # asked at the close of episode 4 itself: nothing
    pg.words[3] = (5, 4)
    assert EX.release_kept_late(6) == 1
    assert h2.closed == 1 and h4.closed == 1 and boss.calls == [2, 4]
    assert [k for k in boss.items] == [K(4, 3, 9657.0, "v100 stage", None, 0.0, True)]   # a V100's kept STAGE goes at its ERROR-RESET, not here
    assert all(ent["own"] is None for ent in EX._RETIRED)
    assert EX.release_kept_late(7) == 0


def test_451_the_account_lets_the_episodes_items_go_and_keeps_a_v100s_stage():
    K = VH.KeptRegion
    lines = []
    acc = types.SimpleNamespace(_kept_regions=[K(2, 0, 259.7, "", object(), 0.0), K(2, 1, 101.3, "", None, 0.0), K(4, 1, 101.3, "", None, 0.0),
                                               K(2, 4, 2262.0, "v100 stage", None, 0.0, True)],
                                _count=lambda name: lines.append(name), brief=lambda: {}, _boss_line=lambda *a: lines.append(a[0]))
    assert VH.Hauptverteiler.release_kept_episode(acc, 2, why="proven") == {0: 259.7, 1: 101.3}
    assert [(k.episode, k.card) for k in acc._kept_regions] == [(4, 1), (2, 4)]
    assert lines == ["regions_kept_released", "regions_kept_released"]
    assert VH.Hauptverteiler.release_kept_episode(acc, 2) == {} and VH.Hauptverteiler.release_kept_episode(acc, 9) == {}
