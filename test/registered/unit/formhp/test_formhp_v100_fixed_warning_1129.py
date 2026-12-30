"""formhp-v100fixedwarn-1129: fixed PF2b stage layers on a V100 are named at the boot with what they cost the decode.

Every boot of 26.-29.11. with FLLIPER_FORMHP_PF2B_FIXED_CUT=v100b:28-29,v100a:37-40 gave
v100a stage_mib 5703 (1650 without) and v100b 2651 (1300), v100b 175-195 free expert homes (2240), and 1.6-9.7 % of the decode lookups on the CPU
(0.09 % without the cut). No line said so."""
from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from flliper.srt import formhp_plan as fp  # noqa: E402


def test_no_fixed_layers_no_line(monkeypatch):
    monkeypatch.setattr(fp, "v100_fixed_layers", lambda name: 0)
    assert fp.v100_fixed_boot_warning("v100b") is None
    assert fp.v100_fixed_boot_warning(None) is None


def test_the_metal_cut_is_named_with_its_mib_and_the_homes_it_costs(monkeypatch):
    """v100a holds 3 layers (37-40), v100b 1 (28-29): 4053 / 1351 MiB = the difference of the stage posts of the metal (5703 - 1650, 2651 - 1300)."""
    monkeypatch.setattr(fp, "v100_fixed_layers", lambda name: {"v100a": 3, "v100b": 1}.get(name, 0))
    a, b = fp.v100_fixed_boot_warning("v100a"), fp.v100_fixed_boot_warning("v100b")
    assert a.startswith("FORMHP-V100-BOOK WARNING card=v100a: the PF2b stage holds 3 layer(s) WHOLE")
    assert " = 4053 MiB of its stage post " in a and 5703 - 1650 == 4053
    assert " = 1351 MiB of its stage post " in b and 2651 - 1300 == 1351
    # 512 experts a layer: the homes the card loses are the layers' own experts, to the rounding of the record size
    assert "about 1537 decode expert homes" in a or "about 1536 decode expert homes" in a, a
    assert "about 512 decode expert homes" in b, b
    assert "CPU tier in DECODE" in a and "FORMHP-TIER-HITS cpu=" in a


def test_the_stage_post_carries_the_fixed_layers_and_the_line_says_exactly_that_share(monkeypatch):
    """The warning's MiB is the part of ``v100_stage_mib`` the cut adds -- the two never drift apart."""
    monkeypatch.setenv("FLLIPER_FORMHP_PF2B_STAGESVC", "1")
    monkeypatch.setenv(fp.V100_STAGE_ENV, "v100a:1650,v100b:1300")
    monkeypatch.setattr(fp, "v100_fixed_layers", lambda name: 0)
    base = {n: fp.v100_stage_mib(n) for n in ("v100a", "v100b")}
    assert base == {"v100a": 1650, "v100b": 1300}
    monkeypatch.setattr(fp, "v100_fixed_layers", lambda name: {"v100a": 3, "v100b": 1}.get(name, 0))
    cut = {n: fp.v100_stage_mib(n) for n in ("v100a", "v100b")}
    assert cut == {"v100a": 5703, "v100b": 2651}
    for n in ("v100a", "v100b"):
        assert f" = {cut[n] - base[n]} MiB of its stage post " in fp.v100_fixed_boot_warning(n)


def test_construct_prints_it_as_a_warning():
    import inspect

    from flliper.srt import formhp_construct as fc

    src = inspect.getsource(fc)
    i = src.index("v100_fixed_boot_warning(_cname)")
    assert "logger.warning(\"%s\", _fixw)" in src[i:i + 200]
