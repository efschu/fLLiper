# SPDX-License-Identifier: Apache-2.0
"""formhp-determ-removed-1107: the no-split-K path of Marlin MoE is gone from our code, with its switch.

Removed: FLLIPER_FORMHP_DETERMINISTIC (environ), apply_deterministic_mode and its
launcher call, AND every read / evaluation of FLLIPER_MARLIN_NO_K_SPLIT / SGLANG_MARLIN_NO_K_SPLIT (marlin_switches, the CUDA host code, the kernel
argument and its stripe rounding, the census / log fragment, name_compat). Marlin MoE always runs with split-K; nothing in our code reads or sets either
variable. CPU only, no torch."""

from __future__ import annotations

import importlib.util
import os

_REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
_PY = os.path.join(_REPO, "python", "flliper")
_P = os.path.join(_PY, "jit_kernel", "marlin_switches.py")
_spec = importlib.util.spec_from_file_location("marlin_switches_removed_t", _P)
ms = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ms)

_FORBIDDEN = ("NO_K_SPLIT", "no_k_split", "FORMHP_DETERMINISTIC", "apply_deterministic_mode", "_apply_deterministic_once", "marlin_slice_census")
_EXT = (".py", ".cu", ".cuh", ".h", ".cpp", ".sh", ".env", ".yml", ".yaml", ".md")


def _scan(roots):
    hits = []
    for root in roots:
        for dp, dn, fn in os.walk(root):
            dn[:] = [d for d in dn if d not in ("__pycache__", ".git", "node_modules", "multimodal_gen", "3rdparty")]
            for f in fn:
                if not f.endswith(_EXT):
                    continue
                path = os.path.join(dp, f)
                try:
                    txt = open(path, encoding="utf-8", errors="ignore").read()
                except OSError:
                    continue
                for w in _FORBIDDEN:
                    if w in txt:
                        hits.append((os.path.relpath(path, _REPO), w))
    return hits


def test_no_place_in_our_code_reads_or_sets_the_split_k_switch_or_the_determ_switch():
    roots = [os.path.join(_REPO, d) for d in ("python", "docker", "devtools", "scripts", "tools") if os.path.isdir(os.path.join(_REPO, d))]
    assert _scan(roots) == []


def test_the_switch_module_has_no_split_k_api_and_the_census_no_such_keys():
    for name in ("ENV_NO_K_SPLIT", "ENV_NO_K_SPLIT_LEGACY", "no_k_split_on", "parse_gate", "ENV_DETERMINISTIC", "deterministic_on",
                 "deterministic_env_plan", "apply_deterministic_mode", "determ_cost_table", "marlin_slice_census"):
        assert not hasattr(ms, name), name
    c = ms.switch_census(170, {}, smem_optin=ms.EXPECTED_SMEM_OPTIN, device_cap=(12, 0))
    assert not [k for k in c if "split" in k or "determ" in k]
    line = ms.format_switch_log("12.0", c)
    assert "[nan-49c] marlin switches" in line and "split" not in line and "determ" not in line


def test_the_environment_is_not_touched(monkeypatch):
    """The old launcher call wrote both NO_K_SPLIT spellings = '1' into os.environ before the first launch. Census and log do not write at all."""
    for k in ("FLLIPER_MARLIN_NO_K_SPLIT", "SGLANG_MARLIN_NO_K_SPLIT"):
        monkeypatch.delenv(k, raising=False)
    ms.switch_census(170, smem_optin=ms.EXPECTED_SMEM_OPTIN, device_cap=(12, 0))
    ms.format_switch_log("12.0", ms.switch_census(170, smem_optin=ms.EXPECTED_SMEM_OPTIN, device_cap=(12, 0)))
    assert "FLLIPER_MARLIN_NO_K_SPLIT" not in os.environ and "SGLANG_MARLIN_NO_K_SPLIT" not in os.environ


def test_environ_registry_has_no_determ_entry():
    src = open(os.path.join(_PY, "srt", "environ.py"), encoding="utf-8").read()
    assert "FLLIPER_FORMHP_DETERMINISTIC" not in src
