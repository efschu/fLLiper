# SPDX-License-Identifier: Apache-2.0
"""Every start profile in the tree asks for the one pot the conversations of all models share (FLLIPER_L3_POT_GB, formhp_l3d_pot).

Why every one: the stores of all models lie in one folder. A start that knows of no pot goes by the launcher's own total of 280 GB (pdflip/l3_root_cap), and what makes room for it then are the stores of the
others, whole ones. One profile without the line is enough for that.

And every one says how far it has come (PROFILE_STATUS): the entrypoint takes an empty word for "accepted" and starts the profile without FLLIPER_ALLOW_EXPERIMENTAL=1.

A profile is read as the entrypoint reads it: sourced by bash, with its ``profile_form_env`` called (profile_json.dump_env). So one that sources another has that one's line, and one whose function returns
before it, or writes the function anew, has not. New profiles are found by themselves."""

import re
from pathlib import Path

import pytest

from flliper.srt import formhp_l3d_pot as POT
from flliper.srt.name_compat import canonical_env_name
from flliper.srt.pdflip import profile_json as PJ
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

ROOT = Path(__file__).resolve().parents[4]
#: where profiles lie: those of the images, those for this or that machine, and the ones the flat files are made from
FOLDERS = ("docker", "tools/profiles")
ENTRY = ROOT / "docker" / "pdflip-release" / "entrypoint.sh"
HINT = "end its profile_form_env, before any `return`, with the line of docker/flliper/profiles_release/nf.env: _form FLLIPER_L3_POT_GB 280"


def profile(path):
    """What the entrypoint reads from this file; None = it starts nothing: it has no name, or no arguments for the launcher."""
    read = PJ.dump_env(str(path))
    return read if read["vars"].get("PROFILE_NAME") and read["arrays"].get("PROFILE_ARGS") else None


def asked(path):
    """What a start with this profile sets the pot to (None: nothing), or "no profile"."""
    read = profile(path)
    if read is None:
        return "no profile"
    env = {canonical_env_name(k): v for k, v in [*read["exports"], *read["form"]]}
    return env.get(POT.ENV_GB)


def files():
    return sorted(p for d in FOLDERS for p in (ROOT / d).rglob("*.env"))


@pytest.mark.skipif(not files(), reason="a copy of the tree without docker/ and tools/")
def test_every_profile_shares_the_pot():
    said = {str(p.relative_to(ROOT)): asked(p) for p in files()}
    profiles = {p: v for p, v in said.items() if v != "no profile"}
    assert len(profiles) >= 60 and {"docker/flliper/profiles_release/nf.env", "docker/flliper/profiles_release/27b.env", "docker/profiles_release/nf-gguf-d.env"} <= set(profiles), sorted(said)      # (they are found at all)
    missing = sorted(p for p, v in profiles.items() if v is None)
    assert not missing, f"started with one of these the server does not share the pot, and its start may remove the conversations of other models: {missing}. {HINT}"
    assert set(profiles.values()) == {"280"}, {p: v for p, v in profiles.items() if v != "280"}


@pytest.mark.skipif(not files() or not ENTRY.exists(), reason="a copy of the tree without docker/ and tools/")
def test_every_profile_says_how_far_it_has_come():
    known = set(re.findall(r"^  ([a-z]+)\)", ENTRY.read_text(encoding="utf-8").split('case "$_pstat" in', 1)[1].split("esac", 1)[0], re.M))
    assert {"abgenommen", "experimentell", "hochrechnung"} <= known, known                # (the entrypoint's words are found at all)
    said = {str(p.relative_to(ROOT)): r["vars"].get("PROFILE_STATUS") for p in files() if (r := profile(p)) is not None}
    silent = sorted(p for p, v in said.items() if not v)
    assert not silent, f"an empty PROFILE_STATUS counts as accepted, and these start without anybody having allowed it: {silent}. Say one of {sorted(known)}"
    assert set(said.values()) <= known, {p: v for p, v in said.items() if v not in known}


def test_the_start_scripts_share_the_same_one():
    common = ROOT / "scripts" / "serve" / "common.sh"
    if not common.exists():
        pytest.skip("a copy of the tree without scripts/")
    assert re.findall(r"FLLIPER_L3_POT_GB=\"\$\{POT_GB:-(\d+)\}\"", common.read_text(encoding="utf-8")) == ["280"]


@pytest.mark.parametrize("what", ["the line is missing", "a return stands in front of it", "the function is written anew"])
def test_one_without_it_is_found(tmp_path, what):
    """(The check itself: each way a profile can come to be without the pot.)"""
    line = "  _form FLLIPER_L3_POT_GB 280\n"
    body = {"the line is missing": "", "a return stands in front of it": "  return 0\n" + line, "the function is written anew": line}[what]
    text = f'PROFILE_NAME=some\nPROFILE_ARGS=(--model /m)\nprofile_form_env() {{\n  _form FLLIPER_NAN_GUARD 1\n{body}}}\n'
    if what == "the function is written anew":
        text += "profile_form_env() {\n  _form FLLIPER_NAN_GUARD 1\n}\n"
    (tmp_path / "some.env").write_text(text)
    assert asked(tmp_path / "some.env") is None
    (tmp_path / "good.env").write_text(f'source "$(dirname "${{BASH_SOURCE[0]}}")/base.env"\nPROFILE_NAME=good\n')
    (tmp_path / "base.env").write_text(f"PROFILE_NAME=base\nPROFILE_ARGS=(--model /m)\nprofile_form_env() {{\n  _form SGLANG_L3_POT_GB 280\n}}\n")      # (from the profile it sources, and in the old spelling)
    assert asked(tmp_path / "good.env") == "280"
    (tmp_path / "part.env").write_text(f"profile_form_env() {{\n{line}}}\n")
    assert asked(tmp_path / "part.env") == "no profile"
