# SPDX-License-Identifier: Apache-2.0
"""formhp-kvint8 (review 36 F1): the launcher's L3 DIRECTORY identity and the rank's L3 identity agree on the int8 KV cell.

The rank side (``hicache_storage.compute_model_identity_hash`` and ``L3_FORMAT.json``) carries ``kv_cache_dtype`` + ``formhp_kvint8.kv_format_tag`` (``+int8g64``
while the rank builds the int8 cell). Before this fix the launcher identity (``launcher.l3_persist_identity``) had no such field: the first int8 boot opened the
SAME persistent directory the fp8 boots wrote and died on W165 ``PdFlipL3IdentityMismatch`` (and so did switching it off again). The field ``kv_cell`` now
enters the launcher identity only while the cell is built, the H88-D ``moe_act`` pattern, via the torch-free mirror ``pdflip.kv_int8_switch``.

CPU only (CUDA_VISIBLE_DEVICES=); no kernel runs here."""

from __future__ import annotations

import json
import os
import types

import pytest

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

QSA_TEXT = {"indexer_n_heads": 8, "indexer_kv_heads": 1, "indexer_head_dim": 128, "indexer_budget": 2048, "indexer_compress_ratio": 4}
CONFIGS = {
    "qsa_vl": {"model_type": "qwen3_vl", "text_config": dict(QSA_TEXT, hidden_size=2560)},
    "qsa_flat": dict(QSA_TEXT, model_type="qwen_text"),
    "dense": {"model_type": "qwen3", "text_config": {"hidden_size": 2560}},
    "malformed_kv_heads": {"text_config": dict(QSA_TEXT, indexer_kv_heads=2)},
    "malformed_budget": {"text_config": dict(QSA_TEXT, indexer_budget=2050)},
    "malformed_topk": {"text_config": dict(QSA_TEXT, indexer_budget=1024)},
    "missing_field": {"text_config": {k: v for k, v in QSA_TEXT.items() if k != "indexer_head_dim"}},
}
FORMHP = ["off", "flag", "env1", "env0"]


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for k in ("FLLIPER_FORMHP", "FLLIPER_FORMHP_KV_INT8", "FLLIPER_FORMHP_KV_FORMAT", "FLLIPER_MOE_ACT_INT8"):
        monkeypatch.delenv(k, raising=False)
    from flliper.srt import formhp_kvint8 as ki

    ki._reset_for_tests()
    yield
    ki._reset_for_tests()


def _model_dir(tmp_path, cfg, name):
    d = tmp_path / name
    d.mkdir()
    (d / "config.json").write_text(json.dumps(cfg))
    (d / "model-00001.safetensors").write_bytes(b"\0" * 16)
    return str(d)


def _hf(cfg):
    """The hf_config object the rank sees (attribute access over the same dict)."""
    def ns(d):
        return types.SimpleNamespace(**{k: (ns(v) if isinstance(v, dict) else v) for k, v in d.items()})

    return ns(cfg)


def test_the_spellings_are_the_runtime_envbool():
    from flliper.srt.environ import EnvBool
    from flliper.srt.pdflip import kv_int8_switch as sw

    for default in (True, False):
        eb = EnvBool(default)
        for v in ["true", "True", "TRUE", "1", "yes", "Yes", "y", "Y", "false", "False", "0", "no", "No", "n", "N", "", " 1", "1 ", "on", "off", "2", "garbage"]:
            try:
                want = eb.parse(v)
            except ValueError:
                want = default  # EnvField.get: an unparsable value falls back to the default
            assert sw.env_bool(v, default) is want, (v, default)
        assert sw.env_bool(None, default) is default
    assert sw.ENV_TRUE == ("true", "1", "yes", "y") and sw.ENV_FALSE == ("false", "0", "no", "n")


def test_the_qsa_mirror_is_parse_qsa_profile_over_the_matrix():
    from flliper.srt.layers.attention.qsa.config import parse_qsa_profile
    from flliper.srt.pdflip import kv_int8_switch as sw

    for name, cfg in CONFIGS.items():
        try:
            rank = parse_qsa_profile(_hf(cfg)) is not None
        except Exception:  # noqa: BLE001 -- rank_applies treats any error as "not int8"
            rank = False
        assert sw.has_qsa_profile(cfg) is rank, name
    assert sw.has_qsa_profile(None) is False and sw.has_qsa_profile({}) is False and sw.has_qsa_profile([]) is False


def test_the_identity_value_is_the_rank_tag(monkeypatch):
    from flliper.srt import formhp_kvint8 as ki
    from flliper.srt.pdflip import kv_int8_switch as sw

    assert sw.IDENTITY_VALUE == "int8g64"
    monkeypatch.setenv("FLLIPER_FORMHP", "1")
    monkeypatch.setenv("FLLIPER_FORMHP_KV_FORMAT", "int8_g64")  # formhp-kvdtype-1105: the published --kv-cache-dtype
    ki._reset_for_tests()
    ki.mark_built(True)
    assert ki.kv_format_tag(None) == "+" + sw.IDENTITY_VALUE


KV_ARG = ["line", "fp8_e4m3", "int8_g64"]  # "line": no EXTRA override = the launcher's constant fp8_e4m3, which the rank receives
ALIAS = ["unset", "1", "0", "garbage"]


def _rank_side(cfg, kv_arg, alias, formhp_env_on):
    """The rank's path: ServerArgs reconciles the alias and stops int8_g64 without --formhp, the ModelRunner stops it on a non-QSA checkpoint, then the identity
    tag. Returns the tag, or 'REFUSED'."""
    from flliper.srt import formhp_kvint8 as ki

    kv = "fp8_e4m3" if kv_arg == "line" else kv_arg
    try:
        kv, _ = ki.reconcile_kv_format(kv, None if alias == "unset" else alias)
        if kv == ki.KV_DTYPE and not formhp_env_on:
            raise ValueError("int8_g64 needs --formhp")
        sa = types.SimpleNamespace(kv_cache_dtype=kv, get_model_config=lambda: types.SimpleNamespace(hf_config=_hf(cfg)))
        ki.check_arg_applies(sa, _hf(cfg), False)
    except ValueError:
        return "REFUSED"
    ki._reset_for_tests()
    return ki.kv_format_tag(sa)


@pytest.mark.parametrize("cfg_name", list(CONFIGS))
@pytest.mark.parametrize("fh", FORMHP)
def test_launcher_and_rank_identity_agree_over_the_whole_switch_matrix(tmp_path, monkeypatch, cfg_name, fh):
    """formhp-kvdtype-1105: for every (formhp, --kv-cache-dtype of the group, FLLIPER_FORMHP_KV_INT8 alias spelling, checkpoint) the launcher field ``kv_cell``
    is present exactly when the rank's tag says ``+int8g64`` -- or BOTH sides stop by name (a contradiction, int8_g64 without --formhp or without QSA): the two
    identities cannot drift apart (the W165 of the first int8 boot), and the arg is never ignored on one side only."""
    from flliper.srt import formhp_kvint8 as ki
    from flliper.srt.pdflip import launcher as L

    cfg = CONFIGS[cfg_name]
    model = _model_dir(tmp_path, cfg, cfg_name)
    for kv_arg in KV_ARG:
        for alias in ALIAS:
            env = {}
            if alias != "unset":
                env["FLLIPER_FORMHP_KV_INT8"] = alias
            if fh == "env1":
                env["FLLIPER_FORMHP"] = "1"
            elif fh == "env0":
                env["FLLIPER_FORMHP"] = "0"
            formhp_env_on = fh in ("flag", "env1")  # formhp_launch exports FLLIPER_FORMHP=1 for the --formhp flag
            monkeypatch.setenv("FLLIPER_FORMHP", "1" if formhp_env_on else "0")
            rank = _rank_side(cfg, kv_arg, alias, formhp_env_on)
            extra_d = "" if kv_arg == "line" else f"--page-size 64 --kv-cache-dtype {kv_arg}"
            try:
                ident = L.l3_persist_identity(model, "", "", extra_d=extra_d, env=env, d_only=True, formhp=True if fh == "flag" else None)
                launcher = "int8" if ident.get("kv_cell") == "int8g64" else ""
                assert ident.get("kv_cache_dtype") == "fp8_e4m3", ident  # int8_g64 enters as its base dtype; the cell is the kv_cell field
            except SystemExit:
                launcher = "REFUSED"
            want = {"REFUSED": "REFUSED", "+int8g64": "int8", "": ""}[rank]
            assert launcher == want, (cfg_name, fh, kv_arg, alias, launcher, rank)
            ki._reset_for_tests()


def test_a_non_int8_identity_is_byte_identical_to_the_running_stores(tmp_path):
    """Rule (b) of H88-D: with the cell off (or a non-QSA / non-formhp boot) nothing is added -- the dict, its digest and so the directory are the old ones."""
    from flliper.srt.pdflip import launcher as L

    qsa = _model_dir(tmp_path, CONFIGS["qsa_vl"], "q")
    base = L.l3_persist_identity(qsa, "nf", "x", env={}, d_only=True)  # no --formhp: the 27B-style boot
    off = L.l3_persist_identity(qsa, "nf", "x", env={"FLLIPER_FORMHP_KV_INT8": "0"}, d_only=True, formhp=True)
    fp8 = L.l3_persist_identity(qsa, "nf", "x", extra_d="--kv-cache-dtype fp8_e4m3", env={}, d_only=True, formhp=True)
    dense = L.l3_persist_identity(_model_dir(tmp_path, CONFIGS["dense"], "d"), "nf", "x", env={}, d_only=True, formhp=True)
    for ident in (base, off, fp8, dense):
        assert "kv_cell" not in ident
    assert base == off == fp8 and L.l3_persist_dir_name(base) == L.l3_persist_dir_name(off)  # the same dict, so the same directory as before this change
    assert base["generation"] == L.L3_PERSIST_GENERATION  # generation is NOT raised for the int8 cell


def test_the_int8_boot_gets_its_own_directory_and_keeps_the_env_era_one(tmp_path):
    """--kv-cache-dtype int8_g64 gives the identity the env-switched int8 boots had (base dtype fp8_e4m3 + kv_cell): their store stays theirs; fp8 is another."""
    from flliper.srt.pdflip import launcher as L

    qsa = _model_dir(tmp_path, CONFIGS["qsa_vl"], "q")
    fp8 = L.l3_persist_identity(qsa, "nf", "x", env={}, d_only=True, formhp=True)
    i8 = L.l3_persist_identity(qsa, "nf", "x", extra_p="--kv-cache-dtype int8_g64", extra_d="--kv-cache-dtype int8_g64", env={}, d_only=True, formhp=True)
    assert i8["kv_cell"] == "int8g64" and "kv_cell" not in fp8
    assert L.l3_persist_dir_name(i8) != L.l3_persist_dir_name(fp8)  # a switch change never opens the other format's store (no W165 at the first int8 boot)
    assert {k: v for k, v in i8.items() if k != "kv_cell"} == fp8  # the ONLY difference is the field (kv_cache_dtype stays fp8_e4m3)
    env_era = dict(fp8, kv_cell="int8g64")  # what the env-switched boots (FLLIPER_FORMHP_KV_INT8 default ON, --kv-cache-dtype fp8_e4m3) carried
    assert L.l3_persist_dir_name(i8) == L.l3_persist_dir_name(env_era)


def test_the_alias_in_the_group_env_decides_over_the_process_env(tmp_path):
    """The alias env is read like every group switch (group env over process env) -- and only checked against the arg: a contradiction stops, an agreeing
    alias changes nothing, the arg decides the cell."""
    from flliper.srt.pdflip import launcher as L

    qsa = _model_dir(tmp_path, CONFIGS["qsa_vl"], "q")
    i8 = "--kv-cache-dtype int8_g64"
    # the process env contradicts the arg, the group env (applied last by the runtime) agrees: no refusal, the arg's cell
    assert L.l3_persist_identity(qsa, "nf", "x", extra_d=i8, env={"FLLIPER_FORMHP_KV_INT8": "0"}, env_d="FLLIPER_FORMHP_KV_INT8=1", d_only=True,
                                 formhp=True).get("kv_cell") == "int8g64"
    assert "kv_cell" not in L.l3_persist_identity(qsa, "nf", "x", env={"FLLIPER_FORMHP_KV_INT8": "1"}, env_d="FLLIPER_FORMHP_KV_INT8=0", d_only=True,
                                                  formhp=True)
    # the group env contradicts the arg: stopped by name
    with pytest.raises(SystemExit, match=r"int8 KV cell: REFUSED -- FLLIPER_FORMHP_KV_INT8=1 asks for the int8 KV cell but --kv-cache-dtype is 'fp8_e4m3'"):
        L.l3_persist_identity(qsa, "nf", "x", env={}, env_d="FLLIPER_FORMHP_KV_INT8=1", d_only=True, formhp=True)
    with pytest.raises(SystemExit, match=r"FLLIPER_FORMHP_KV_INT8=0 contradicts --kv-cache-dtype int8_g64"):
        L.l3_persist_identity(qsa, "nf", "x", extra_d=i8, env={}, env_d="FLLIPER_FORMHP_KV_INT8=0", d_only=True, formhp=True)


def test_an_asymmetric_kv_dtype_is_refused_by_name(tmp_path):
    from flliper.srt.pdflip import launcher as L

    qsa = _model_dir(tmp_path, CONFIGS["qsa_vl"], "q")
    with pytest.raises(SystemExit, match=r"int8 KV cell \(--kv-cache-dtype int8_g64\): REFUSED.*only.*BOTH --extra-p/--extra-d"):
        L.l3_persist_identity(qsa, "nf", "x", extra_d="--kv-cache-dtype int8_g64", env={}, d_only=False, formhp=True)
    # d_only (Form B: one group, no P): only D counts
    assert L.l3_persist_identity(qsa, "nf", "x", extra_d="--kv-cache-dtype int8_g64", env={}, d_only=True, formhp=True)["kv_cell"] == "int8g64"


def test_int8_g64_without_formhp_or_qsa_is_refused_by_name_on_both_sides(tmp_path, monkeypatch):
    """The arg is never silently ignored: int8_g64 on a boot without --formhp, or on a non-QSA checkpoint, stops the launcher and the rank by name."""
    from flliper.srt import formhp_kvint8 as ki
    from flliper.srt.pdflip import launcher as L

    qsa = _model_dir(tmp_path, CONFIGS["qsa_vl"], "q")
    dense = _model_dir(tmp_path, CONFIGS["dense"], "d")
    with pytest.raises(SystemExit, match=r"int8_g64 is the Form B host's int8 cell and needs --formhp"):
        L.l3_persist_identity(qsa, "nf", "x", extra_d="--kv-cache-dtype int8_g64", env={}, d_only=True)
    with pytest.raises(SystemExit, match=r"no QSA profile"):
        L.l3_persist_identity(dense, "nf", "x", extra_d="--kv-cache-dtype int8_g64", env={}, d_only=True, formhp=True)
    sa = types.SimpleNamespace(kv_cache_dtype="int8_g64")
    monkeypatch.setenv("FLLIPER_FORMHP", "0")
    with pytest.raises(ValueError, match=r"needs --formhp"):
        ki.check_arg_applies(sa, _hf(CONFIGS["qsa_vl"]), False)
    monkeypatch.setenv("FLLIPER_FORMHP", "1")
    with pytest.raises(ValueError, match=r"no QSA profile"):
        ki.check_arg_applies(sa, _hf(CONFIGS["dense"]), False)
    assert ki.check_arg_applies(sa, _hf(CONFIGS["qsa_vl"]), False) is True
    assert ki.check_arg_applies(sa, _hf(CONFIGS["dense"]), True) is False  # a draft runner keeps the base fp8 pools
    assert ki.check_arg_applies(types.SimpleNamespace(kv_cache_dtype="fp8_e4m3"), _hf(CONFIGS["dense"]), False) is False


def test_both_launcher_call_sites_pass_the_formhp_flag():
    import inspect

    from flliper.srt.pdflip import launcher as L

    src = inspect.getsource(L)
    assert src.count('formhp=True if getattr(ns, "formhp", False) else None') == 2
    assert "l3_kv_cell_resolve(_l3_model_config(ns.model)" in src  # the refusal for every boot, also without a persistent L3
    # formhp-kvdtype-1105: the boot-wide refusal reads the groups' --kv-cache-dtype (their EXTRA strings)
    assert 'extra_p=getattr(ns, "extra_p", "") or "", extra_d=getattr(ns, "extra_d", "") or "")' in src
