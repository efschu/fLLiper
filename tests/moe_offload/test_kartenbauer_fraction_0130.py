"""The card builder read the residency fraction from the wrong source.

`--pp-cut-expert-device-fraction` is a LAUNCHER flag and never appears in
`--extra-p`. The expression was always empty, the card fell back to its
default residency 188: slots = 512-188 = 324, in EVERY boot
(measured fnFL2w60 at FR 0.367 and fnFL2w62 at FR 0.367,0.75,0.95 --
both slots=324, shared_resident=92), while the PP cut correctly saw the
same fractions.
"""
import inspect
import types

from flliper.srt.pdflip import launcher as L


def test_launcher_flag_is_read():
    assert L._split_fraction_text("0.367,0.75,0.95") == [0.367, 0.75, 0.95]
    assert L._split_fraction_text(" 0.5 ; 0.6 ") == [0.5, 0.6]


def test_empty_value_gives_empty_list():
    for leer in ("", None, "   ", "abc", "0.5,xx"):
        assert L._split_fraction_text(leer) == [], repr(leer)


def test_map_builder_does_not_ask_namespace_extra_p():
    src = inspect.getsource(L)
    i = src.index("_fr_p = ")
    window = src[i:i + 400]
    code = "\n".join(z for z in window.split("\n")
                     if not z.lstrip().startswith("#"))
    assert "pp_cut_expert_device_fraction" in code
    assert '_argv_vector(getattr(ns, "extra_p", ""),\n                             "--pp-cut-expert-device-fraction")' not in code, (
        "the card builder searches the launcher flag in extra_p again -- "
        "it never stands there, that was the w60/w62 root"
    )


def test_same_source_as_pp_cut():
    """The PP cut reads ns.pp_cut_expert_device_fraction. The card builder
    must take the same source, otherwise the two drift apart --
    the class that has already cost four boots today."""
    src = inspect.getsource(L)
    assert src.count('getattr(ns, "pp_cut_expert_device_fraction"') >= 2
