# SPDX-License-Identifier: Apache-2.0
"""v100-1225: the Mistrals' routing kernel on a row that is not finite. Its picks were expert E, one that does not exist: the window counts such ids and ends the server (TierMapError). Now the row asks for the
first k experts with NaN for weights: it stays broken, and the server goes on. The kernel runs in Triton's interpreter, in a process of its own (Triton decides at import). CPU only."""
import os
import subprocess
import sys

import pytest

CODE = r'''
import sys, torch
fault = sys.argv[1]
try:
    from flliper.kernels.ops.moe import ml5_route as R
    if fault != "0":
        import importlib.util, tempfile
        src = open(R.__file__).read()
        a, b = {"ids": ("        idx = tl.where(broken, j, idx)\n", ""),
                "weights": ("out = tl.where(broken, float(\"nan\"), tl.math.div_rn(wv, total) * scale)", "out = tl.math.div_rn(wv, total) * scale"),
                "rows": ("broken = tl.sum(tl.where(keys != keys, 1, 0), axis=0) > 0", "broken = tl.sum(tl.where(keys != keys, 1, 0), axis=0) >= 0")}[fault]
        assert src.count(a) == 1, a
        path = tempfile.mkdtemp() + "/ml5_route_fault.py"
        open(path, "w").write(src.replace(a, b))
        spec = importlib.util.spec_from_file_location("ml5_route_fault", path)
        R = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(R)
    E, K, nan = 512, 10, float("nan")
    g = torch.Generator().manual_seed(1225)
    lg = torch.randn(6, E, generator=g) * 2.0
    lg[1] = nan
    lg[3, 400] = nan
    lg[4, 7], lg[4, 9] = float("inf"), float("-inf")
    for bias, logit_space in ((torch.randn(E, generator=g) * 0.05, False), (torch.randn(E, generator=g) * 0.05, True), (None, False)):
        ids, w = R.route_topk(lg, bias, logit_space, K, 3.16)
        assert int(ids.min()) >= 0 and int(ids.max()) < E, f"ids {int(ids.min())} .. {int(ids.max())} of {E}"
        for row in (1, 3):
            assert ids[row].tolist() == list(range(K)) and bool(torch.isnan(w[row]).all()), (row, ids[row].tolist(), w[row].tolist())
        keys, sc = R.route_keys(lg, bias, logit_space)
        whole = [0, 2, 4, 5]
        want_ids, want_w = R.route_expected(keys[whole], sc[whole], K, 3.16)
        assert torch.equal(ids[whole], want_ids) and torch.allclose(w[whole], want_w, rtol=1e-6), "a sound row beside it is routed as ever"
    print("DONE")
except AssertionError as exc:
    print("ASSERT", exc)
    raise SystemExit(3)
'''


def _run(fault="0"):
    env = dict(os.environ, TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES="")
    p = subprocess.run([sys.executable, "-c", CODE, fault], env=env, capture_output=True, text=True, timeout=600)
    return p.returncode, p.stdout + p.stderr[-2500:]


def test_a_broken_row_asks_for_experts_that_exist_and_stays_broken():
    rc, out = _run()
    assert rc == 0 and "DONE" in out, out


@pytest.mark.parametrize("fault, says", [("ids", " .. 512 of 512"), ("weights", "ASSERT"), ("rows", "ASSERT")])
def test_planted_faults_show(fault, says):
    rc, out = _run(fault)
    assert rc == 3 and says in out, out
