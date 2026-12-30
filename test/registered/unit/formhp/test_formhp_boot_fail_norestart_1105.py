# SPDX-License-Identifier: Apache-2.0
"""cxx-dauerschleife-1105 §14e (230dc): a strict FORMHP-CXXWARM BOOT FAIL ended the process, the container exited non-zero and
Docker's ``--restart on-failure`` started the same deterministic failure again. A deliberate boot failure now leaves
``$DREI_TMP/boot_fail_norestart`` BEFORE the kill; the container init (drei_init.sh, host patch) ends with rc 0 when it is there."""

from __future__ import annotations

import inspect

import pytest

try:
    from flliper.test.ci.ci_register import register_cpu_ci

    register_cpu_ci(est_time=5, suite="base-a-test-cpu")
except Exception:  # noqa: BLE001
    pass


def test_a_strict_boot_fail_leaves_the_no_restart_marker(monkeypatch, tmp_path):
    hs = pytest.importorskip("flliper.srt.entrypoints.http_server")
    monkeypatch.setenv("DREI_TMP", str(tmp_path))
    hs._formhp_boot_fail_norestart("FORMHP-CXXWARM BOOT FAIL (strict)")
    assert "FORMHP-CXXWARM BOOT FAIL (strict)" in (tmp_path / "boot_fail_norestart").read_text()


def test_both_warmup_paths_write_the_marker_before_the_kill():
    hs = pytest.importorskip("flliper.srt.entrypoints.http_server")
    src = inspect.getsource(hs._wait_and_warmup)
    i_m = src.index('_formhp_boot_fail_norestart("FORMHP-CXXWARM BOOT FAIL (strict)")', src.index("_formhp_cxxwarm_standalone"))
    assert i_m < src.index("kill_process_tree(os.getpid())", i_m)
    src2 = inspect.getsource(hs)
    j = src2.index("if not _formhp_cxxwarm(server_args, url, headers, ssl_verify, warmup_timeout):")
    assert src2.index('_formhp_boot_fail_norestart("FORMHP-CXXWARM BOOT FAIL (strict)")', j) < src2.index("kill_process_tree(os.getpid())", j)


def test_an_unwritable_marker_never_raises(monkeypatch, tmp_path):
    hs = pytest.importorskip("flliper.srt.entrypoints.http_server")
    f = tmp_path / "file"
    f.write_text("x")
    monkeypatch.setenv("DREI_TMP", str(f / "sub"))  # a path under a file: makedirs fails
    hs._formhp_boot_fail_norestart("FORMHP-CXXWARM BOOT FAIL (strict)")
