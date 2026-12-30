"""formhp-nohicache-1123: the profile switch NF_FORMB_NO_HICACHE
-- Form B boots without the host tier (KV-L2, Mamba-L2) and without the store (L3) through the launcher's
own switch --pdflip-disable-hicache. Default: nothing added. (The profile's whole argv cannot be evaluated off the rig -- the seat ladder needs the
image tree; test_formhp_launch_wp10's snapshot class is red here for that reason -- so the fragment itself is run.)"""
import os
import subprocess

import test_formhp_launch_wp10 as W

FRAG = 'if [ "${NF_FORMB_NO_HICACHE:-0}" = 1 ]; then\n  _fb_args+=(--pdflip-disable-hicache)\nfi\n'


def _run(**env):
    e = {k: v for k, v in os.environ.items() if k != "NF_FORMB_NO_HICACHE"}
    e.update(env)
    out = subprocess.run(["bash", "-c", "_fb_args=(a); " + FRAG + 'printf "%s " "${_fb_args[@]}"'], env=e, capture_output=True, text=True, check=True)
    return out.stdout.split()


def test_the_switch_is_stated_before_the_profile_hands_its_args_over_and_adds_only_the_flag():
    src = open(W.PROFILE).read()
    assert src.count(FRAG) == 1
    assert src.index(FRAG) < src.index('PROFILE_ARGS=("${_fb_args[@]}")')
    assert _run() == ["a"] and _run(NF_FORMB_NO_HICACHE="0") == ["a"]                 # default: the argv of before
    assert _run(NF_FORMB_NO_HICACHE="1") == ["a", "--pdflip-disable-hicache"]
    assert subprocess.run(["bash", "-n", W.PROFILE]).returncode == 0


def test_the_launcher_knows_the_flag():
    from flliper.srt.pdflip import launcher as LA

    src = open(LA.__file__).read()
    assert '"--pdflip-disable-hicache", action="store_true"' in src
    assert "PDFLIP HICACHE-DISABLED: on" in src
