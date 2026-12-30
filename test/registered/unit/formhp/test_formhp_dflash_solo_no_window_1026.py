"""spec_flags keeps the DFLASH compact window next to solo placement (review 26.10., BUG-2): the worker allows solo x
compact under FLLIPER_DFLASH_SOLO_COMPACT / FLLIPER_FORMHP, and dropping the window turned the solo x compact x
window-pool arm of a Form A boot into the full mirror draft pool."""

from flliper.srt.pdflip import launcher


def _flags(monkeypatch, placement):
    monkeypatch.setattr(launcher, "spec_form_is_dflash", lambda: True)
    monkeypatch.setattr(launcher, "dflash_placement", lambda: placement)
    return launcher.spec_flags(producer=False)


def test_solo_keeps_the_window_flag(monkeypatch):
    f = _flags(monkeypatch, "solo")
    assert "--speculative-draft-placement" in f and "solo" in f
    assert "--speculative-draft-window-size" in f


def test_split_keeps_the_window_flag(monkeypatch):
    f = _flags(monkeypatch, "split")
    assert "--speculative-draft-window-size" in f
    assert "--speculative-draft-placement" not in f
