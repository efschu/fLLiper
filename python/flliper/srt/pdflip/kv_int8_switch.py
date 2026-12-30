"""formhp-kvint8 (review 36 F1): the torch-free mirror of ``formhp_kvint8.rank_applies`` for the LAUNCHER's L3 identity.

The rank part of the L3 identity (``hicache_storage.compute_model_identity_hash`` and ``L3_FORMAT.json``) carries ``kv_cache_dtype`` + ``formhp_kvint8.kv_format_tag``
(``+int8g64`` while this rank builds the int8 cell). The launcher's directory identity (``launcher.l3_persist_identity``) did not know it: the first int8 boot opened
the SAME persistent L3 directory the fp8 boots wrote (the launcher identity is unchanged) and died on W165 ``PdFlipL3IdentityMismatch``; a switch change
(FLLIPER_FORMHP_KV_INT8=0 back) died the same way. The field ``kv_cell`` now enters the launcher identity ONLY while the int8 cell is built -- the H88-D
``moe_act`` pattern: with the switch off the identity dict is byte-identical to the one the running fp8 stores carry (nothing renamed, swept or invalidated).

stdlib-only on purpose (the launcher must stay torch-free). It mirrors the RUNTIME reading, spelling by spelling:

* ``FLLIPER_FORMHP_KV_INT8`` -> ``environ.EnvBool(True)``: unset = ON; ``true/1/yes/y`` ON, ``false/0/no/n`` OFF (any case, no strip); anything else falls back
  to the default (ON) with a warning at runtime, so it is ON here too.
* ``FLLIPER_FORMHP`` -> ``environ.EnvBool(False)``: unset = OFF, same spelling. The launcher's ``--formhp`` flag sets it for the group (formhp_launch), so the flag
  counts as ON.
* the QSA profile of the checkpoint: ``qsa.config.parse_qsa_profile`` (``text_config.indexer_n_heads`` present and a VALID compressed profile; a malformed one is
  not a QSA model for ``rank_applies``, which treats any error as "not int8").

The dangerous direction of any divergence is "runtime int8, identity fp8": int8 pages in the store of the fp8 identity, and nothing would notice. A test pins
this module against the runtime predicate over the whole matrix.
"""
from __future__ import annotations

from typing import Any, Mapping, Optional, Tuple

KV_INT8_ENV = "FLLIPER_FORMHP_KV_INT8"
FORMHP_ENV = "FLLIPER_FORMHP"
#: the value of the launcher field ``kv_cell`` and (with a leading '+') the tag ``formhp_kvint8.kv_format_tag`` appends to the rank's kv_cache_dtype
IDENTITY_VALUE = "int8g64"
#: byte for byte the true / false sets of ``flliper.srt.environ.EnvBool.parse`` (a test pins them together)
ENV_TRUE = ("true", "1", "yes", "y")
ENV_FALSE = ("false", "0", "no", "n")


def env_bool(value: Any, default: bool) -> bool:
    """``EnvBool.get`` on one value: absent -> ``default``; a valid spelling -> its value; an unparsable one -> ``default``."""
    if value is None:
        return bool(default)
    if isinstance(value, bool):
        return value
    v = str(value).lower()
    if v in ENV_TRUE:
        return True
    if v in ENV_FALSE:
        return False
    return bool(default)


_COMPRESSED_FIELDS = ("indexer_n_heads", "indexer_kv_heads", "indexer_head_dim", "indexer_budget", "indexer_compress_ratio")
_COMPRESSED_BLOCK_TOPK = (512, 2048)


def has_qsa_profile(cfg: Optional[Mapping[str, Any]]) -> bool:
    """``parse_qsa_profile(config) is not None`` on a config.json dict; every malformed profile is False (``rank_applies`` catches the ValueError)."""
    if not isinstance(cfg, Mapping):
        return False
    text = cfg.get("text_config")
    text = text if isinstance(text, Mapping) else cfg
    if text.get("indexer_n_heads") is None:
        return False
    try:
        vals = {name: int(text[name]) for name in _COMPRESSED_FIELDS}
    except (KeyError, TypeError, ValueError):
        return False
    if any(v <= 0 for v in vals.values()):
        return False
    if vals["indexer_kv_heads"] != 1:
        return False
    ratio, budget = vals["indexer_compress_ratio"], vals["indexer_budget"]
    if ratio < 2 or budget % ratio != 0 or budget // ratio not in _COMPRESSED_BLOCK_TOPK:
        return False
    return True


#: formhp-kvdtype-1105: the --kv-cache-dtype choice of the int8 cell
KV_DTYPE_INT8 = "int8_g64"
#: the dtype every OTHER KV consumer keeps under int8_g64 (the indexer keys, draft pools, the fp8 xqa paths, KV scales) -- and the dtype part of the L3 /
#: HiCache identity, so a store written by the int8 cell keeps the identity it had when the cell came from the env (fp8_e4m3 + kv_cell / +int8g64)
BASE_KV_DTYPE = "fp8_e4m3"


def base_kv_dtype(kv_cache_dtype: Any) -> str:
    """``--kv-cache-dtype`` as every consumer other than the QSA int8 cell reads it: int8_g64 -> fp8_e4m3, anything else unchanged."""
    v = str(kv_cache_dtype or "auto")
    return BASE_KV_DTYPE if v == KV_DTYPE_INT8 else v


def reconcile_kv_format(kv_cache_dtype: Any, kv_int8_env: Any) -> Tuple[str, str]:
    """THE alias rule of ``FLLIPER_FORMHP_KV_INT8`` (ServerArgs and the launcher both use it): ``(the --kv-cache-dtype to use, a note for the log)``.

    * env unset: the arg alone decides (unchanged);
    * env ON (``true/1/yes/y``) and the arg unset (``auto``): the alias SETS the arg to int8_g64 -- visibly, the note says so;
    * env ON against an explicit other dtype, or env OFF (``false/0/no/n``) against int8_g64: a contradiction -- ValueError by name, never a silent pick;
    * env OFF and the arg not int8_g64: the arg (the old Notaus spelling stays valid);
    * any other env spelling: ValueError (an alias that cannot be read must not guess)."""
    kv = str(kv_cache_dtype or "auto")
    if kv_int8_env is None:
        return kv, ""
    raw = str(kv_int8_env).lower()
    if raw not in ENV_TRUE and raw not in ENV_FALSE:
        raise ValueError(f"{KV_INT8_ENV}={kv_int8_env!r} is not a boolean spelling ({'/'.join(ENV_TRUE)} or {'/'.join(ENV_FALSE)}); the int8 KV cell is "
                         f"chosen by --kv-cache-dtype {KV_DTYPE_INT8} -- drop the env")
    if raw in ENV_TRUE:
        if kv == KV_DTYPE_INT8:
            return kv, ""
        if kv == "auto":
            return KV_DTYPE_INT8, f"{KV_INT8_ENV}=1 (alias) sets --kv-cache-dtype {KV_DTYPE_INT8} (it was unset)"
        raise ValueError(f"{KV_INT8_ENV}=1 asks for the int8 KV cell but --kv-cache-dtype is {kv!r}: the arg is the switch -- pass "
                         f"--kv-cache-dtype {KV_DTYPE_INT8}, or drop the env")
    if kv == KV_DTYPE_INT8:
        raise ValueError(f"{KV_INT8_ENV}=0 contradicts --kv-cache-dtype {KV_DTYPE_INT8}: the arg is the switch -- pass "
                         f"--kv-cache-dtype {BASE_KV_DTYPE} for the fp8 cell, or drop the env")
    return kv, ""


def int8_cell_active(cfg: Optional[Mapping[str, Any]], formhp: Any, kv_cache_dtype: Any, formhp_env: Any) -> bool:
    """Does a rank of this group build the int8 cell? ``kv_cache_dtype``: the group's effective --kv-cache-dtype (already reconciled with the alias);
    ``formhp``: the launcher's ``--formhp`` (True) or None; ``formhp_env``: the group's FLLIPER_FORMHP. ON iff the arg is int8_g64 -- and then it MUST be
    a QSA checkpoint under --formhp: the arg is never ignored, the boot stops by name instead (ValueError). A Form A worker (no attention) is a rank-level
    case the group identity cannot see; it opens no L3 store of its own."""
    if str(kv_cache_dtype or "auto") != KV_DTYPE_INT8:
        return False
    if not (formhp is True or env_bool(formhp_env, False)):
        raise ValueError(f"--kv-cache-dtype {KV_DTYPE_INT8} is the Form B host's int8 cell and needs --formhp (FLLIPER_FORMHP); without it pass "
                         f"--kv-cache-dtype {BASE_KV_DTYPE}")
    if not has_qsa_profile(cfg):
        raise ValueError(f"--kv-cache-dtype {KV_DTYPE_INT8} is the int8 cell of the QSA layers; this checkpoint has no QSA profile -- pass "
                         f"--kv-cache-dtype {BASE_KV_DTYPE}")
    return True
