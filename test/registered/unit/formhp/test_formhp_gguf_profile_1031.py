"""formhp-gguf-boot-1031 -- the GGUF Form B profile (tools/profiles/profconv/nf-gguf-b.env) read the way the entrypoint reads it.

The profile is a chain (nf-gguf-b -> nf-int4-b -> nf-nvfp4-d); before this file it carried four values the first metal boot would
have died on, each inherited from a file written for another checkpoint:

* PROFILE_FORMAT=nvfp4-modelopt (nf-nvfp4-d): the entrypoint's preflight_model compares it with detect_format(PROFILE_MODEL) ->
  "erwartet Format 'nvfp4-modelopt', gemountet ist 'gguf'" (nf-int4-b: 'int4-mixed', same refusal);
* FLLIPER_HC_MIXER_INT8=1 (nf-int4-b's form env): gguf_qwen4exp.build_name_map refuses a GGUF boot with it;
* --ple-offload-backend pinned (nf-int4-b rewrites checkpoint -> pinned): the GGUF PLE table (IQ4_NL) attaches only under the
  checkpoint backend (qwen4_exp load_qwen4_exp_ple_gguf_table refuses pinned);
* --pdflip-vision transient (the lease): the GGUF folder has no vision tower to lease.

Pure shell: the profile is sourced in bash with the entrypoint's ``_form`` replaced by a printer; no model, no GPU.
"""

from __future__ import annotations

import os
import pathlib
import subprocess

import pytest

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

PROF = pathlib.Path(__file__).resolve().parents[4] / "tools" / "profiles" / "profconv"

_DRIVER = r"""
_form() { printf 'FORM %s=%s\n' "$1" "$2"; }
say() { :; }
HTSGLANG_TAG=t
source "$1" || exit 7
printf 'FORMAT=%s\n' "${PROFILE_FORMAT:-}"
printf 'NAME=%s\n' "$PROFILE_NAME"
printf 'MODEL=%s\n' "$PROFILE_MODEL"
for r in "${PROFILE_REQUIRED_PATHS[@]}"; do printf 'REQ=%s\n' "$r"; done
for a in "${PROFILE_ARGS[@]}"; do printf 'ARG=%s\n' "$a"; done
profile_form_env
"""


def _source(name: str, **env):
    e = {k: v for k, v in os.environ.items() if not k.startswith("NF_FORMB_")}
    e.update(env)
    p = subprocess.run(["bash", "-c", _DRIVER, "drv", str(PROF / f"{name}.env")], capture_output=True, text=True, env=e,
                       timeout=60)
    return p


def _parsed(name: str, **env):
    p = _source(name, **env)
    assert p.returncode == 0, p.stderr
    out = {"ARG": [], "REQ": [], "FORM": []}
    for line in p.stdout.splitlines():
        k, _, v = line.partition("=") if not line.startswith("FORM ") else ("FORM", "", line[5:])
        if k in ("ARG", "REQ", "FORM"):
            out[k].append(v)
        else:
            out[k] = v
    return out


def _after(args, flag):
    return args[args.index(flag) + 1]


@pytest.fixture(scope="module")
def gguf():
    return _parsed("nf-gguf-b")


def test_format_is_gguf_not_the_inherited_nvfp4(gguf):
    assert gguf["NAME"] == "nf-gguf-b"
    assert gguf["FORMAT"] == "gguf"
    assert _parsed("nf-int4-b")["FORMAT"] == "int4-mixed"
    assert _parsed("nf-nvfp4-b")["FORMAT"] == "nvfp4-modelopt"  # the NVFP4 line keeps its value


def test_model_is_the_sibling_metadata_file_and_all_parts_are_required(gguf):
    sib = "/models/Qwen3.8-Flash-Next-GGUF-unsloth-sibling"
    assert gguf["MODEL"] == f"{sib}/Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00003.gguf"
    assert _after(gguf["ARG"], "--model") == gguf["MODEL"]
    for part in (1, 2, 3):
        assert f"{sib}/Qwen3.8-Flash-Next-UD-IQ4_XS-0000{part}-of-00003.gguf" in gguf["REQ"]
    assert f"{sib}/config.json" in gguf["REQ"]
    assert not any("Minachist" in a for a in gguf["ARG"] + gguf["REQ"])


def test_ple_backend_is_checkpoint_in_both_groups(gguf):
    for g in ("--extra-p", "--extra-d"):
        body = _after(gguf["ARG"], g)
        assert "--ple-offload-backend checkpoint" in body, (g, body)
        assert "--ple-offload-backend pinned" not in body
    # the NVFP4 chain still carries its own rewrite (the boot script's hotfix neutralises it there)
    assert "--ple-offload-backend pinned" in _after(_parsed("nf-int4-b")["ARG"], "--extra-d")


def test_hc_mixer_int8_off_once_and_expert_format_gguf(gguf):
    forms = gguf["FORM"]
    hc = [f for f in forms if f.startswith("FLLIPER_HC_MIXER_INT8=")]
    assert hc == ["FLLIPER_HC_MIXER_INT8=0"]
    assert [f for f in forms if f.startswith("FLLIPER_FORMHP_EXPERT_FORMAT=")] == ["FLLIPER_FORMHP_EXPERT_FORMAT=gguf"]
    assert "FLLIPER_FORMHP_GGUF=1" in forms and "FLLIPER_FORMHP_GGUF_ARITH=llama" in forms
    assert not any(f.startswith("FLLIPER_MM_IMAGE_MAX_PIXELS=") for f in forms)  # vision off: no pixel ceiling
    assert "FLLIPER_HC_MIXER_INT8=1" in _parsed("nf-int4-b")["FORM"]


def test_vision_off_and_dense_kept_as_shipped(gguf):
    assert _after(gguf["ARG"], "--pdflip-vision") == "off"
    assert _after(gguf["ARG"], "--formhp-dense-quant") == "bf16"
    assert _after(gguf["ARG"], "--formhp-head-quant") == "bf16"
    assert _after(gguf["ARG"], "--formhp-drafter") == "dflash2"


@pytest.mark.parametrize("env,word", [
    ({"NF_FORMB_VISION": "lease"}, "no vision tower"),
    ({"NF_FORMB_VISION": "resident"}, "no vision tower"),
    ({"NF_FORMB_DRAFTER": "mtp"}, "no MTP head"),
    ({"NF_FORMB_DENSE_QUANT": "fp8"}, "requantise"),
    ({"NF_FORMB_HEAD_QUANT": "int8g32"}, "as shipped"),
])
def test_switches_this_checkpoint_cannot_serve_are_refused_by_name(env, word):
    p = _source("nf-gguf-b", **env)
    assert p.returncode != 0
    assert word in p.stderr, p.stderr
