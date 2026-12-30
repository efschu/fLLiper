# SPDX-License-Identifier: Apache-2.0
"""formhp-kvdtype-1105: the int8 KV cell is switched by the SERVER ARG ``--kv-cache-dtype int8_g64``.
server_args, the ON line, the planner posts / VRAM ledger, the L3 / HiCache identity, the MTP draft ring and the
FEATURE-EFFECT kv_int8 line follow this one value; ``FLLIPER_FORMHP_KV_INT8`` is only an alias that SETS the arg (a contradiction stops the boot by name).

The two danger directions (each has a test here, and a mutant that turns it red):
* the arg is ignored (int8_g64 passed, the fp8 cell built / the identity says fp8);
* the env switches the cell without the arg (server_args shows fp8_e4m3, the pool is int8 -- the 230cp state of 05.11.).

CPU only (CUDA_VISIBLE_DEVICES=); no kernel runs here."""

from __future__ import annotations

import os
import types
from pathlib import Path

import pytest

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

ROOT = Path(__file__).resolve().parents[4] / "python" / "flliper" / "srt"
TOOLS = Path(__file__).resolve().parents[4] / "tools" / "profiles" / "profconv"


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for k in ("FLLIPER_FORMHP", "FLLIPER_FORMHP_KV_INT8", "FLLIPER_FORMHP_KV_FORMAT"):
        monkeypatch.setenv(k, "")  # recorded first, so the teardown also removes what envs.<X>.set() wrote straight into os.environ
        monkeypatch.delenv(k)
    from flliper.srt import formhp_kvint8 as ki

    ki._reset_for_tests()
    yield
    ki._reset_for_tests()


def test_int8_g64_is_a_choice_of_the_server_arg():
    src = (ROOT / "server_args.py").read_text()
    i = src.index("    kv_cache_dtype: A[")
    block = src[i : src.index('] = "auto"', i)]
    assert '"int8_g64"' in block and '"fp8_e4m3"' in block
    from flliper.srt import formhp_kvint8 as ki
    from flliper.srt.pdflip import kv_int8_switch as sw

    assert ki.KV_DTYPE == sw.KV_DTYPE_INT8 == "int8_g64" and ki.BASE_KV_DTYPE == "fp8_e4m3"


def test_the_alias_rule():
    from flliper.srt import formhp_kvint8 as ki

    r = ki.reconcile_kv_format
    # unset: the arg alone
    assert r("fp8_e4m3", None) == ("fp8_e4m3", "") and r("int8_g64", None) == ("int8_g64", "") and r("auto", None) == ("auto", "")
    # ON: sets an unset arg (visibly), agrees with int8_g64, contradicts any other explicit dtype
    v, note = r("auto", "1")
    assert v == "int8_g64" and "alias" in note and "sets --kv-cache-dtype int8_g64" in note
    assert r(None, "true") [0] == "int8_g64" and r("int8_g64", "yes") == ("int8_g64", "")
    for other in ("fp8_e4m3", "bf16", "fp8_e5m2"):
        with pytest.raises(ValueError, match=rf"FLLIPER_FORMHP_KV_INT8=1 asks for the int8 KV cell but --kv-cache-dtype is '{other}'"):
            r(other, "1")
    # OFF: the old Notaus spelling with an fp8 arg is fine; against int8_g64 it is a contradiction
    assert r("fp8_e4m3", "0") == ("fp8_e4m3", "") and r("auto", "no") == ("auto", "")
    with pytest.raises(ValueError, match=r"FLLIPER_FORMHP_KV_INT8=0 contradicts --kv-cache-dtype int8_g64"):
        r("int8_g64", "0")
    # an unreadable alias never guesses
    for bad in ("garbage", "", "on", " 1"):
        with pytest.raises(ValueError, match="not a boolean spelling"):
            r("auto", bad)


class _FakeArgs:
    """The attributes ``ServerArgs._handle_kv_int8_format`` touches, with ``override`` recording its provenance."""

    def __init__(self, kv):
        self.kv_cache_dtype = kv
        self.overrides = []

    def override(self, source, **fields):
        self.overrides.append((source, dict(fields)))
        for k, v in fields.items():
            setattr(self, k, v)


def _handle(fake):
    from flliper.srt.server_args import ServerArgs

    ServerArgs._handle_kv_int8_format(fake)


def test_server_args_resolves_binds_and_publishes_the_one_value(monkeypatch):
    from flliper.srt import formhp_kvint8 as ki
    from flliper.srt.environ import envs

    monkeypatch.setenv("FLLIPER_FORMHP", "1")
    # the arg alone
    f = _FakeArgs("int8_g64")
    _handle(f)
    assert f.kv_cache_dtype == "int8_g64" and not f.overrides
    assert ki.args_kv_dtype() == "int8_g64" and envs.FLLIPER_FORMHP_KV_FORMAT.get() == "int8_g64" and ki.wanted()
    # another dtype: the fp8 cell, published as such
    ki._reset_for_tests()
    f = _FakeArgs("fp8_e4m3")
    _handle(f)
    assert envs.FLLIPER_FORMHP_KV_FORMAT.get() == "fp8_e4m3" and not ki.wanted()
    # the alias SETS an unset arg -- visibly in server_args, through the audited override path
    ki._reset_for_tests()
    monkeypatch.setenv("FLLIPER_FORMHP_KV_INT8", "1")
    f = _FakeArgs("auto")
    _handle(f)
    assert f.kv_cache_dtype == "int8_g64" and f.overrides == [("formhp_kvint8.alias", {"kv_cache_dtype": "int8_g64"})]
    assert envs.FLLIPER_FORMHP_KV_FORMAT.get() == "int8_g64" and ki.wanted()
    # the alias against an explicit fp8 arg: the boot stops by name (the 230cp state can no longer arise)
    with pytest.raises(ValueError, match="asks for the int8 KV cell but --kv-cache-dtype is 'fp8_e4m3'"):
        _handle(_FakeArgs("fp8_e4m3"))
    monkeypatch.setenv("FLLIPER_FORMHP_KV_INT8", "0")
    with pytest.raises(ValueError, match="contradicts --kv-cache-dtype int8_g64"):
        _handle(_FakeArgs("int8_g64"))
    # int8_g64 without --formhp: stopped, never ignored
    monkeypatch.delenv("FLLIPER_FORMHP_KV_INT8")
    monkeypatch.setenv("FLLIPER_FORMHP", "0")
    with pytest.raises(ValueError, match=r"int8_g64 is the Form B host's int8 KV cell and needs --formhp"):
        _handle(_FakeArgs("int8_g64"))
    # wired into __post_init__
    src = (ROOT / "server_args.py").read_text()
    post = src[src.index("    def __post_init__(self):") :]
    assert "self._handle_kv_int8_format()" in post[: post.index("self._handle_missing_default_values()")]


def test_the_env_without_the_arg_switches_nothing(monkeypatch):
    """Danger direction 2: FLLIPER_FORMHP_KV_INT8=1 (or its old default ON) without --kv-cache-dtype int8_g64 builds no int8 cell, tags no identity, plans no
    int8 posts and installs no int8 ring."""
    from flliper.srt import formhp_kvint8 as ki
    from flliper.srt.formhp_model_geometry import SEED
    from flliper.srt.speculative import formhp_mtp_ring as mr

    monkeypatch.setenv("FLLIPER_FORMHP", "1")
    monkeypatch.setenv("FLLIPER_FORMHP_KV_INT8", "1")
    monkeypatch.setenv("FLLIPER_FORMHP_MTP_RING", "1")
    assert not ki.switch_on() and not ki.wanted() and ki.pool_plan(2, 256) is None
    assert ki.kv_format_tag(None) == "" and ki.kv_format_tag(types.SimpleNamespace(kv_cache_dtype="fp8_e4m3")) == ""
    assert SEED.kv_cell_bytes(streamed=False) == 13056 and not mr.ring_wanted()
    # the runtime never reads the alias: it appears only in the ServerArgs handler, the launcher's reconcile call and the torch-free rule
    for path in ROOT.rglob("*.py"):
        if "/test" in str(path):
            continue
        txt = path.read_text(errors="ignore")
        if "FLLIPER_FORMHP_KV_INT8.get()" in txt:
            pytest.fail(f"{path} reads the alias env at runtime")


def test_the_arg_drives_pool_plan_planner_identity_and_ring(monkeypatch):
    """Danger direction 1: --kv-cache-dtype int8_g64 (resolved and published) reaches every consumer."""
    from flliper.srt import formhp_kvint8 as ki
    from flliper.srt.formhp_model_geometry import SEED
    from flliper.srt.mem_cache import hicache_storage as hs
    from flliper.srt.speculative import formhp_mtp_ring as mr
    from flliper.srt.layers.attention.qsa import config as qc
    from flliper.srt import rank_role

    monkeypatch.setenv("FLLIPER_FORMHP", "1")
    monkeypatch.setenv("FLLIPER_FORMHP_MTP_RING", "1")
    monkeypatch.setattr(qc, "parse_qsa_profile", lambda hf: object())
    monkeypatch.setattr(rank_role, "this_rank_is_form_a_worker", lambda: False)
    ki.bind_args(types.SimpleNamespace(kv_cache_dtype="int8_g64"))
    plan = ki.pool_plan(2, 256)
    assert plan is not None and plan.head_dim == 528 and plan.head_num == 1
    assert SEED.kv_cell_bytes(streamed=False) == 13440 and SEED.kv_int8_pack_scratch_bytes() > 0  # the planner's cell and the booked xqa scratch
    assert mr.ring_wanted() and mr.geometry(2).row_bytes == 528  # the draft ring rows hang on the same value
    sa = types.SimpleNamespace(kv_cache_dtype="int8_g64", get_model_config=lambda: types.SimpleNamespace(hf_config=object()))
    ki._TAGGED["tag"] = None
    assert hs.kv_identity_dtype(sa) == "fp8_e4m3+int8g64"
    line = ki.on_line(plan.geometry, attn_layers=12)
    assert line.startswith("FORMHP-KVINT8 ON (--kv-cache-dtype int8_g64)") and "--kv-cache-dtype fp8_e4m3 = the fp8 cell as before" in line
    res = {"rel_int8": 0.01, "rel_fp8": 0.04, "ratio": 0.25, "rows": 96, "n_q": 8, "window": 96}
    assert "kv_cache_dtype=int8_g64" in ki.effect_line(res)
    # the server args object wins over a stale binding: a caller that holds the args reads THEM
    ki._TAGGED["tag"] = None
    assert hs.kv_identity_dtype(types.SimpleNamespace(kv_cache_dtype="fp8_e4m3")) == "fp8_e4m3"


def test_model_runner_resolves_int8_g64_to_the_base_dtype_and_checks_it():
    from flliper.srt import formhp_kvint8 as ki

    assert ki.base_kv_dtype("int8_g64") == "fp8_e4m3" and ki.base_kv_dtype("bf16") == "bf16" and ki.base_kv_dtype(None) == "auto"
    src = (ROOT / "model_executor" / "model_runner.py").read_text()
    i = src.index("_formhp_kvint8_fmt.bind_args(self.server_args)")
    chain = src[i : i + 1500]
    assert chain.index("check_arg_applies(") < chain.index("kv_spec = _formhp_kvint8_fmt.base_kv_dtype(kv_spec)") < chain.index('if kv_spec == "auto":')
    assert '_base_kv_dtype(self.server_args.kv_cache_dtype) == "fp8_e4m3"' in src  # the fp8 KV-scale load keeps working for int8_g64's base pools


def test_launcher_counts_int8_g64_as_one_byte():
    from flliper.srt.pdflip import launcher as L

    ns = types.SimpleNamespace(extra_d="--page-size 64 --kv-cache-dtype int8_g64", profile="")
    assert L.d_kv_dtype_bytes(ns) == 1
    assert L.d_kv_dtype_bytes(types.SimpleNamespace(extra_d="--kv-cache-dtype bf16", profile="")) == 2


def test_the_nf_form_b_profiles_pass_int8_g64_by_default():
    if not TOOLS.is_dir():
        pytest.skip("tools/profiles is not part of this test tree (the CPU runner mirrors python/ and test/ only)")
    for name in ("nf-nvfp4-b.env", "nf-int4-b.env"):
        txt = (TOOLS / name).read_text()
        assert 'NF_FORMB_KV_DTYPE="${NF_FORMB_KV_DTYPE:-int8_g64}"' in txt, name
        assert '_fb_a=${_fb_a//"--kv-cache-dtype fp8_e4m3 "/"--kv-cache-dtype $NF_FORMB_KV_DTYPE "}' in txt, name
        assert 'case "$NF_FORMB_KV_DTYPE" in int8_g64|fp8_e4m3)' in txt, name
