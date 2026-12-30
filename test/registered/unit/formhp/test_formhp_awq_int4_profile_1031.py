"""formhp-awqint4-boot-1031 -- the two int4 Form B profiles read the way the entrypoint reads them (pure shell, no model, no GPU).

nf-awq-b  cyankiwi AWQ  (routed experts int4 asym g32, everything else BF16 as shipped -- the profile's header said "dense int4 g32 via
          compressed-tensors" and its guard refused the dense measurement arms on that wrong premise)
nf-int4-b Minachist AutoRound (experts int4 sym g128, dense int6 g64, HC / head / embed / PLE int8)

Shares the sourcing driver with test_formhp_gguf_profile_1031.
"""

from __future__ import annotations

import os
import pathlib
import re
import subprocess

import pytest
from test_formhp_gguf_profile_1031 import PROF, _after, _parsed, _source

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

MC = "/models"
AWQ = f"{MC}/Qwen3.8-Flash-Next-AWQ-INT4-cyankiwi"
I4 = f"{MC}/Qwen3.8-Flash-Next-INT4-Mixed-AutoRound-Minachist-abl-wxp"
GEN = pathlib.Path("/srv/flliper/work/rotation/gen/mk_create_args_formb.sh")
EP = pathlib.Path(__file__).resolve().parents[4] / "docker" / "pdflip-release" / "entrypoint.sh"


@pytest.fixture(scope="module")
def awq():
    return _parsed("nf-awq-b")


@pytest.fixture(scope="module")
def i4():
    return _parsed("nf-int4-b")


def _once(forms, key):
    return [f for f in forms if f.startswith(key + "=")]


def test_formats_match_what_the_entrypoint_detects(awq, i4):
    assert (awq["NAME"], awq["FORMAT"]) == ("nf-awq-b", "int4")
    assert (i4["NAME"], i4["FORMAT"]) == ("nf-int4-b", "int4-mixed")
    # preflight_model compares PROFILE_FORMAT with detect_format of the mounted model: same heredoc, the real directories (LXC path)
    lxc = "/models"
    for fmt, d in ((awq["FORMAT"], "Qwen3.8-Flash-Next-AWQ-INT4-cyankiwi"),
                   (i4["FORMAT"], "Qwen3.8-Flash-Next-INT4-Mixed-AutoRound-Minachist-abl-wxp")):
        if not os.path.isfile(f"{lxc}/{d}/config.json"):
            continue
        p = subprocess.run(["bash", "-c", 'PY=python3; source <(sed -n "/^detect_format() {/,/^}/p" "$1"); detect_format "$2"', "x",
                            str(EP), f"{lxc}/{d}"], capture_output=True, text=True, timeout=60)
        assert p.stdout.strip() == fmt, (d, p.stdout, p.stderr)


def test_models_and_required_paths(awq, i4):
    assert awq["MODEL"] == AWQ and _after(awq["ARG"], "--model") == AWQ
    assert f"{AWQ}/config.json" in awq["REQ"] and not any("Minachist" in a for a in awq["ARG"] + awq["REQ"])
    assert i4["MODEL"] == I4 and _after(i4["ARG"], "--model") == I4
    assert "/models/Qwen3.8-Flash-Next-DFlash2-incoai/model.safetensors" in awq["REQ"]


def test_expert_format_awq_auto_int4_pinned_and_hc_mixer_flag_once(awq, i4):
    assert _once(awq["FORM"], "FLLIPER_FORMHP_EXPERT_FORMAT") == ["FLLIPER_FORMHP_EXPERT_FORMAT=auto"]  # the asym entry is detected
    assert _once(i4["FORM"], "FLLIPER_FORMHP_EXPERT_FORMAT") == ["FLLIPER_FORMHP_EXPERT_FORMAT=int4g128"]  # a wrong model is refused by name
    # HC_MIXER_INT8=1: kept int8 on Minachist (int8 g64 low-rank mixers in the checkpoint); inert on AWQ (BF16 mixers, unquantized method)
    assert _once(awq["FORM"], "FLLIPER_HC_MIXER_INT8") == ["FLLIPER_HC_MIXER_INT8=1"]
    assert _once(i4["FORM"], "FLLIPER_HC_MIXER_INT8") == ["FLLIPER_HC_MIXER_INT8=1"]
    assert not any(f.startswith("FLLIPER_FORMHP_GGUF") for f in awq["FORM"] + i4["FORM"])


def test_dense_head_drafter_vision_defaults_are_the_checkpoints_own(awq, i4):
    for prof in (awq, i4):
        assert _after(prof["ARG"], "--formhp-dense-quant") == "bf16"   # = "as shipped" (AWQ: BF16; Minachist: the CT int6 / int8 set)
        assert _after(prof["ARG"], "--formhp-head-quant") == "bf16"
        assert _after(prof["ARG"], "--formhp-shared-hc-quant") == "bf16"
        assert _after(prof["ARG"], "--formhp-drafter") == "dflash2"
        assert _after(prof["ARG"], "--pdflip-vision") == "transient"  # both ship a BF16 tower: the lease
        assert "--speculative-algorithm DFLASH" in _after(prof["ARG"], "--extra-d")


def test_ple_stays_on_disk_for_the_bf16_table_of_awq_and_nf_int4_b_names_its_rewrite(awq, i4):
    """the PLE table of both checkpoints is BF16, 95 GiB: ``pinned`` would hold it in shmem. nf-awq-b undoes nf-int4-b's rewrite
    itself (as nf-gguf-b); nf-int4-b keeps the rewrite line, which the boot script's hotfix neutralises (next test)."""
    for g in ("--extra-p", "--extra-d"):
        assert "--ple-offload-backend checkpoint" in _after(awq["ARG"], g) and "--ple-offload-backend pinned" not in _after(awq["ARG"], g)
    assert "--ple-offload-backend pinned" in _after(i4["ARG"], "--extra-d")


@pytest.mark.skipif(not GEN.exists(), reason="boot script generator not on this host")
def test_the_boot_scripts_pinned_hotfix_still_neutralises_the_chain(tmp_path):
    """mk_create_args_formb.sh seds nf-int4-b's rewrite line out (FORMB_PROFILE=int4 / awq / gguf stage it) and refuses when the
    word is left: this tree's nf-int4-b must still match that sed."""
    text = GEN.read_text()
    m = re.search(r"^sed -i '(s\|\^.*?\|)' \$G/formb/profiles/\$PINNED_REWRITE_IN\.env$", text, re.M)
    assert m, "the generator's PINNED_REWRITE_IN sed line is gone (re-derive this test)"
    staged = tmp_path / "nf-int4-b.env"
    staged.write_text((PROF / "nf-int4-b.env").read_text())
    subprocess.run(["sed", "-i", m.group(1), str(staged)], check=True)
    assert "ple-offload-backend pinned" not in staged.read_text()
    # the staged chain (nf-awq-b -> nf-int4-b -> nf-nvfp4-d) sources and still says checkpoint
    for f in ("nf-awq-b", "nf-nvfp4-d"):
        (tmp_path / f"{f}.env").write_text((PROF / f"{f}.env").read_text())
    p = subprocess.run(["bash", "-c", 'source "$1"; for a in "${PROFILE_ARGS[@]}"; do printf "%s\\n" "$a"; done', "x",
                        str(tmp_path / "nf-awq-b.env")], capture_output=True, text=True, timeout=60)
    assert p.returncode == 0, p.stderr
    assert "--ple-offload-backend checkpoint" in p.stdout and "--ple-offload-backend pinned" not in p.stdout


@pytest.mark.parametrize("prof,env", [
    ("nf-awq-b", {"NF_FORMB_DENSE_QUANT": "fp8"}),
    ("nf-awq-b", {"NF_FORMB_DENSE_QUANT": "int8g32", "NF_FORMB_HEAD_QUANT": "bf16"}),
    ("nf-awq-b", {"NF_FORMB_DRAFTER": "mtp"}),
    ("nf-awq-b", {"NF_FORMB_VISION": "off"}),
    ("nf-int4-b", {"NF_FORMB_DRAFTER": "mtp"}),
])
def test_measurement_arms_and_mtp_still_source(prof, env):
    """the dense measurement arms are NOT refused for the BF16-dense AWQ checkpoint any more (the old guard claimed an int4 dense set)."""
    p = _source(prof, **env)
    assert p.returncode == 0, p.stderr


def test_awq_mtp_means_the_checkpoints_own_bf16_head():
    """FINDING 31.10.: PROFILE_DRAFT stayed nf-int4-b's Minachist directory under NF_FORMB_DRAFTER=mtp (the preflight checked a draft
    that is not the checkpoint's own)."""
    out = subprocess.run(["bash", "-c", '_form() { :; }; say() { :; }; HTSGLANG_TAG=t; NF_FORMB_DRAFTER=mtp; source "$1" || exit 7; '
                         'printf "DRAFT=%s\\n" "$PROFILE_DRAFT"', "x", str(PROF / "nf-awq-b.env")], capture_output=True, text=True,
                         timeout=60)
    assert out.returncode == 0, out.stderr
    assert f"DRAFT={AWQ}" in out.stdout


def test_awq_profile_header_no_longer_claims_an_int4_dense_set():
    text = (PROF / "nf-awq-b.env").read_text()
    assert "Dense = the checkpoint's own int4 g32" not in text
    assert "BF16" in text and "ignore" in text
