# SPDX-License-Identifier: Apache-2.0
"""S5a step 4b: torch_memory_saver for the V100 stage graphs lives in ITS OWN directory (DREI_V100_TMS_DIR, default
/opt/flliper/v100/tms: the python package + the cu12 preload hook built from the SAME patched csrc as the 3080s'), the rig venv stays untouched.

  (1) the repo scripts take it: v100_init.sh passes FLLIPER_V100_TMS_DIR / FLLIPER_V100_TMS_SO through the peer's ``env -i`` (only when the directory has the package and
      a cu12 hook; else a named line, no variable); nvv_c.sh sets LD_PRELOAD on the FINAL command only (never on unshare / mount); v100_rank.py appends the directory
      to sys.path (``python -I`` ignores PYTHONPATH) after the venv and the tree;
  (2) the capability: ``offload_adapter`` needs the hook on LD_PRELOAD AND the package importable -- the shared adapter file is loaded by path in the lean hull;
      without the hook the reason is named and boot_capture reports "no vmm offload";
  (3) build_tms_preload.sh builds the cu12 variant from the same sources (``--cuda 12``; the name carries cu12 and the sha of the sources)."""

from __future__ import annotations

import os
import pathlib
import re
import subprocess
import sys
import types

import pytest

from flliper.srt import formhp_pf2b_compute_1cat as C1
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

CONT = pathlib.Path(C1.__file__).parent / "layers" / "moe" / "formhp_v100_container"
REPO = pathlib.Path(C1.__file__).parents[3]


def test_v100_init_passes_the_tms_directory_through_the_peers_clean_env_only_when_it_is_complete():
    src = (CONT / "v100_init.sh").read_text()
    assert "TMS_DIR=${DREI_V100_TMS_DIR:-$V100_HOME/tms}" in src
    assert '"FLLIPER_V100_TMS_DIR=$TMS_DIR" "FLLIPER_V100_TMS_SO=$TMS_SO"' in src
    assert '${TMS_ENV[@]+"${TMS_ENV[@]}"}' in src and src.index("${TMS_ENV[@]+") < src.index('setsid "$NVV"')
    assert 'say "V100-INIT TMS none' in src and "has no cu12 preload hook" in src                     # absent / incomplete = named, no variable, nothing else changes


def test_nvv_c_preloads_the_hook_on_the_final_command_only():
    src = (CONT / "nvv_c.sh").read_text()
    i, j = src.index("export LD_PRELOAD=$FLLIPER_V100_TMS_SO"), src.index('exec "$cmd" "$@"')
    assert src.index("exec unshare") < i < j and "[ -f \"$FLLIPER_V100_TMS_SO\" ]" in src
    assert src.count("LD_PRELOAD") == 1                                                                   # the one export, nowhere before unshare / mount


def test_v100_rank_appends_the_tms_directory_after_the_venv_and_the_tree(tmp_path):
    src = (CONT / "v100_rank.py").read_text()
    assert src.index("sys.path.append(tree_py)") < src.index('os.environ.get("FLLIPER_V100_TMS_DIR"') < src.index("guard = install_guard()")
    d = tmp_path / "tms"
    (d / "torch_memory_saver").mkdir(parents=True)
    (d / "torch_memory_saver" / "__init__.py").write_text("marker = 1\n")
    code = ("import sys, runpy\nsys.argv = ['v100_rank.py', '--lean-dry-run']\n"
            "import os\nos.environ['DREI_V100_LEAN_ROOTS'] = ''\n")
    # a dry run through the real entry: the TMS line names the directory and whether the hook is preloaded
    env = {"PATH": "/usr/bin:/bin", "HOME": str(tmp_path), "PYTHONDONTWRITEBYTECODE": "1", "CUDA_VISIBLE_DEVICES": "", "FLLIPER_V100_TMS_DIR": str(d),
           "DREI_V100_TREE_PYTHON": str(REPO), "DREI_V100_LEAN_CHAIN": "off", "DREI_V100_LEAN_ROOTS": "flliper.srt.environ"}
    p = subprocess.run([sys.executable, "-I", str(CONT / "v100_rank.py"), "--lean-dry-run"], env=env, capture_output=True, text=True, timeout=120, cwd=str(tmp_path))
    out = p.stdout + p.stderr
    assert f"V100-LEAN TMS dir={d} preload=nein" in out, out
    env.pop("FLLIPER_V100_TMS_DIR")
    p = subprocess.run([sys.executable, "-I", str(CONT / "v100_rank.py"), "--lean-dry-run"], env=env, capture_output=True, text=True, timeout=120, cwd=str(tmp_path))
    assert "V100-LEAN TMS" not in p.stdout + p.stderr                                                    # no variable, no line


def test_the_offload_capability_needs_the_hook_on_ld_preload_and_names_the_reason(monkeypatch):
    monkeypatch.delenv("LD_PRELOAD", raising=False)
    ad, why = C1.offload_adapter()
    assert ad is None and "preload hook is not on LD_PRELOAD" in why
    # a stage without the hook is refused by name: boot_capture's capability answer
    logs = []
    assert C1.boot_capture(None, None, vmm=lambda: (True, ""), logf=logs.append) is None
    assert any("no vmm offload" in l and "LD_PRELOAD" in l for l in logs), logs
    # with the hook preloaded and a real adapter module: the adapter comes back
    fake_mod = types.SimpleNamespace(TorchMemorySaverAdapter=types.SimpleNamespace(create=lambda enable: types.SimpleNamespace(enabled=True)))
    monkeypatch.setenv("LD_PRELOAD", "/x/torch_memory_saver_hook_mode_preload_cu12_ring_current.so")
    monkeypatch.setattr(C1, "_load_adapter_module", lambda: fake_mod)
    ad, why = C1.offload_adapter()
    assert ad is not None and why == ""
    monkeypatch.setattr(C1, "_load_adapter_module", lambda: types.SimpleNamespace(TorchMemorySaverAdapter=types.SimpleNamespace(
        create=lambda enable: (_ for _ in ()).throw(ImportError("No module named torch_memory_saver")))))
    ad, why = C1.offload_adapter()
    assert ad is None and "torch_memory_saver unavailable" in why


def test_the_adapter_file_is_loaded_by_path_when_the_utils_package_is_not_importable(monkeypatch):
    """The lean hull cannot import flliper.srt.utils (orjson & co.): the SAME file loads by path under a name of its own."""
    import builtins

    real = builtins.__import__

    def refuse(name, *a, **k):
        if name == "flliper.srt.utils" or (name == "flliper.srt" and a and a[2] and "utils" in (a[2] or ())):
            raise ImportError("lean hull: no orjson")
        return real(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", refuse)
    monkeypatch.delitem(sys.modules, "flliper_tms_adapter_lean", raising=False)
    m = C1._load_adapter_module()
    assert m.__name__ == "flliper_tms_adapter_lean" and hasattr(m, "TorchMemorySaverAdapter")


def test_the_tms_build_script_builds_the_cu12_variant_from_the_same_sources():
    src = (REPO.parent / "scripts" / "pdflip" / "tms" / "build_tms_preload.sh").read_text() if (REPO.parent / "scripts").exists() else None
    if src is None:
        pytest.skip("scripts/ is not part of this export")
    assert "--cuda) CUDA=$2" in src and 'preload_cu${CUDA}_ring_$SHA.so' in src and "libcudart.so.12" in src and "cuda_runtime" in src
    assert re.search(r'13\) .*RT_FLAGS="-lcudart"', src)                                                  # the cu13 build is unchanged
    subprocess.run(["bash", "-n", str(REPO.parent / "scripts" / "pdflip" / "tms" / "build_tms_preload.sh")], check=True)
