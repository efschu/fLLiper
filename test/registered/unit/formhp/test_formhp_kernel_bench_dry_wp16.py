"""WP16: the kernel-bench skeleton's --dry mode (CPU only)."""

import importlib.util
import json
import os

import pytest

try:
    import torch

    from flliper.test.ci.ci_register import register_cpu_ci
except RuntimeError as _import_err:  # pragma: no cover - leak-dependent
    pytest.skip(f"import chain: {_import_err}", allow_module_level=True)

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

TOOL = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "tools", "formhp_kernel_bench.py"))


def _bench():
    spec = importlib.util.spec_from_file_location("formhp_kernel_bench", TOOL)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_routing_simulator_conserves_lookups_and_zipf_skews():
    b = _bench()
    uni, zipf = b.routing_counts(2048), b.routing_counts(2048, zipf_s=0.8)
    assert int(uni.sum()) == int(zipf.sum()) == 2048 * b.TOPK
    assert abs(float(uni.float().mean()) - 2048 * 10 / 512) < 1e-6  # 40 rows per expert at 2048 tokens
    assert int(zipf.max()) > int(uni.max())  # skew shows
    assert int(b.routing_counts(8192).float().mean()) == 160  # the design's per-expert M at the 8192 chunk


def test_plan_grid_matches_the_order():
    b = _bench()
    p = b.plan()
    assert len(p["decode"]) == 5 * 4 and {d["experts"] for d in p["decode"]} == {39, 75, 109, 193}
    assert {x["tokens"] for x in p["prefill"]} == {2048, 8192}
    assert abs(p["prefill"][1]["flops_per_layer_tflop"] - 0.805) < 0.002


def test_dry_run_writes_the_schema_and_the_cpu_round_trip_is_exact(tmp_path):
    b = _bench()
    out = tmp_path / "bench.json"
    assert b.main(["--dry", "--out", str(out)]) == 0
    res = json.loads(out.read_text())
    assert res["schema"] == "formhp-kernel-bench/1" and res["dry"] is True
    assert res["layout"]["cpu_round_trip_bit_exact"] is True
    assert res["numerics"]["cpu_f32_standin"]["cosine"] > 0.999999
    assert {"marlin_w4a16", "native_cutlass_w4a4", "basalt_int8dot_decode", "layout"} <= set(res["backends"])
    assert res["timing"]["warmup"] == 20 and res["timing"]["iters"] == 100
