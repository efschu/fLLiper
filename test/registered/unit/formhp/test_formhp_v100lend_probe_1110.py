# SPDX-License-Identifier: Apache-2.0
"""v100lend-peer-1110 step 7 (contract section 4, G0): the device probe ``v100_vmm_lend_probe_1110.py`` (beside this file) -- written, checked on the CPU (syntax, no flliper import, its pure
functions against ``formhp_peer_rows``, the whole run against a mock machine whose driver keeps the VMM invariants), NEVER run on a GPU by this strand: the planner drives G0.
"""

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

import argparse
import ast
import importlib.util
import os

import pytest
import torch

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import flliper.srt.mem_cache.kv_vmm_backing as KV  # noqa: E402
from unittest import mock  # noqa: E402

from v100lend_fakes import G, MIB, FakeDriver, _fake_torch  # noqa: E402


class S:
    """The slice of the lender scenarios this file needs (the lender itself is not on this branch)."""
    FakeDriver = FakeDriver

    class patched:
        def __init__(self, KV_, drv=None):
            self.KV, self.drv = KV_, drv or FakeDriver()

        def __enter__(self):
            self.p = mock.patch.multiple(self.KV, _driver=lambda: self.drv, torch=_fake_torch())
            self.p.start()
            return self.drv

        def __exit__(self, *a):
            self.p.stop()
            return False


def _ref_chunk_yield(lo, hi, g):
    """An independent statement of the contract's yield: whole granules inside [lo, hi)."""
    return max(0, (hi // g) * g - -(-lo // g) * g)


def _ref_plan_yield(layers, kept, nsh, per, g):
    return sum(_ref_chunk_yield((off + k * nsh) * p, (off + cap * nsh) * p, g) for l, k in kept.items() for off, cap in [layers[l]] for p in per.values())

PROBE_PY = os.path.join(os.path.dirname(os.path.abspath(__file__)), "v100_vmm_lend_probe_1110.py")
_SPEC = importlib.util.spec_from_file_location("v100_vmm_lend_probe_1110", PROBE_PY)
PROBE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(PROBE)


def test_the_probe_is_valid_python_and_imports_no_flliper():
    tree = ast.parse(open(PROBE_PY).read())
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            assert (node.module or "").split(".")[0] != "flliper", node.lineno
        if isinstance(node, ast.Import):
            assert all(a.name.split(".")[0] != "flliper" for a in node.names), node.lineno


def test_help_runs_and_the_machine_is_only_touched_through_the_real_class():
    with pytest.raises(SystemExit) as e:
        PROBE.main(["--help"])
    assert e.value.code == 0
    assert open(PROBE_PY).read().count("Real(a)") == 1          # the machine is built in exactly one place (main); run_probe takes any env


def test_the_pure_functions_agree_with_the_peer_rows_yield():
    assert PROBE.parse_tails("10x40,4x94") == [(10, 40), (4, 94)]
    kept = PROBE.kept_by_layer(PROBE.parse_tails("2x40,1x94"), 4)
    assert kept == {0: 54, 1: 54, 2: 0}
    layers = {L: (L * PROBE.CAP * PROBE.NSH, PROBE.CAP) for L in range(4)}
    assert PROBE.predicted_yield(kept, 4, PROBE.CAP, G) == _ref_plan_yield(layers, kept, PROBE.NSH, PROBE.PER_SUB, G)
    for lo, hi in ((0, G), (1, G), (3, 3 * G + 5), (G - 1, 5 * G + 1)):
        assert PROBE.chunk_yield(lo, hi, G) == _ref_chunk_yield(lo, hi, G)
    assert PROBE.PER_SUB == {"w13": 409600, "w2": 204800, "c13": 51200, "c2": 25600}


class MockEnv:
    """A machine for the probe: the fake VMM driver, CPU memory behind the reservation (a chunk under the replacement page reads 0xFF), NVML-free from the driver's physical bytes."""
    dev_index = 0
    torch = torch

    def __init__(self, drv, nvml_ok=True, runs=1, stray_ok=True):
        self.drv, self.nvml_ok, self.runs, self.stray_ok = drv, nvml_ok, runs, stray_ok
        self.buf = None
        self.base = None

    def load_kv(self):
        return KV

    def attrs(self):
        return {"vmm": 1, "rdma_with_vmm": 0, "rdma": 1, "driver_version": 12080}

    def nvml_free_total(self):
        total = 32 << 30
        if not self.nvml_ok:
            return total - 10 * G, total
        return total - self.drv.physical(), total

    def tensor(self, va, nbytes):
        import numpy as np
        if self.buf is None:
            self.base = min(self.drv.reserved)
            self.buf = np.zeros(self.drv.reserved[self.base], dtype=np.uint8)
        off = va - self.base
        view = self.buf[off:off + nbytes]
        sink = next((h for h in self.drv.handles if self.drv.handles[h] == G and self.drv.mapped(self.drv.va_of_sink()) == h), None) if hasattr(self.drv, "va_of_sink") else None
        if self.stray_ok and sink is not None:
            for i in range(0, nbytes, G):
                a = va + i
                if self.drv.mapped(a) == sink:
                    view[i:i + G] = 0xFF
        return torch.from_numpy(view)

    def sync(self):
        pass

    def pin_cycle(self, window_bytes):
        return {"window_mib": window_bytes / MIB, "runs": self.runs, "status": 0, "probe_ok": True, "t_pin_ms": 1.0, "t_unpin_ms": 0.5, "unpin_rc": 0}

    def dmesg_counts(self):
        return {"pin": 0, "unpin": 0, "xid": 0}

    def vmallocinfo_count(self):
        return 0


def _args(**kw):
    a = argparse.Namespace(bdf="0000:3b:00.0", arena_mib=700, tails="1x40,1x94", windows=[64], loops=2, json=None, kv_path="-", no_pin=False, no_nvml=False)
    for k, v in kw.items():
        setattr(a, k, v)
    return a


def _run(env_kw=None, **argkw):
    lines = []
    with S.patched(KV) as drv:
        env = MockEnv(drv, **(env_kw or {}))
        # the replacement page's home: found from the live arena (the mock needs it to model a chunk under the page reading 0xFF)
        def sink_va():
            arenas = [a for a in KV._LIVE_ARENAS.values() if getattr(a, "_sink_handle", None) is not None and not a._closed]
            return arenas[-1]._sink_home
        drv.va_of_sink = sink_va
        res = PROBE.run_probe(_args(**argkw), env, say=lines.append)
    return res, lines


def _structural_failures(res):
    """The acceptance rows that failed and are NOT wall-clock limits (a mock machine under pytest cannot promise microseconds)."""
    return sorted(k for k, v in res["accept"].items() if not v and k not in PROBE.TIMING_ROWS)


def test_the_probe_passes_every_structural_row_on_a_machine_that_behaves_and_says_every_row():
    res, lines = _run()
    assert _structural_failures(res) == [], res["accept"]
    assert res["handles_end"] == res["handles"] and res["integrity_heads_equal"] and res["t6_stray_0xff"] is True
    assert abs(res["released_mib"] - res["yield_predicted_mib"]) < 0.01 and abs(res["released_mib"] - res["nvml_free_delta_unmap_mib"]) < 0.01
    assert any(ln.startswith("V100VMM-PROBE verdict=") for ln in lines) and any(ln.startswith("V100VMM-PROBE accept_attr102=PASS") for ln in lines)
    assert res["lend_layers"] == 2 and res["granule"] == G
    assert set(PROBE.TIMING_ROWS) <= set(res["accept"]), "every timing row is evaluated"


def test_an_nvml_that_does_not_see_the_yield_fails_the_probe():
    res, _ = _run({"nvml_ok": False})
    assert res["pass"] is False and res["accept"]["t3_yield_equals_nvml"] is False


def test_a_window_pinned_in_two_runs_fails_the_probe():
    res, _ = _run({"runs": 2})
    assert res["pass"] is False and res["accept"]["t4_runs_1_and_unpin_rc_0"] is False


def test_a_stray_read_that_does_not_see_0xFF_fails_the_probe():
    res, _ = _run({"stray_ok": False})
    assert res["pass"] is False and res["accept"]["t6_stray_0xff_no_error"] is False


def test_no_pin_and_no_nvml_skip_their_rows_only():
    res, _ = _run(no_pin=True, no_nvml=True)
    assert res["accept"]["t4_runs_1_and_unpin_rc_0"] and res["accept"]["t3_yield_equals_nvml"] and _structural_failures(res) == []
