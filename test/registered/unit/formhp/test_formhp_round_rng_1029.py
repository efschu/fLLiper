# SPDX-License-Identifier: Apache-2.0
"""formhp-cxxloop-1029 (U4b): FORMHP-ROUND-RNG -- the sampling round's uniforms from ONE device counter word.

Pinned here (CPU; the kernel runs under TRITON_INTERPRET=1 in a subprocess, and is compiled for sm_120 + sm_86 without the
interpreter in another):
  * the self-test passes: counter +1 per fill, equal counter -> equal bits, values in [0, 1), mean / variance / KS;
  * a fill never touches torch's generator (the C++ engine's raw graph launch cannot advance it -- the reason for the word);
  * save / restore puts the next draw back (the C++ self-test's bracket);
  * ``rand`` is torch.rand outside Form B / with the switch off, the round source under Form B;
  * every call site that drew torch.rand in a sampling round now asks the round source (source check).
"""

from __future__ import annotations

import ast
import os
import subprocess
import sys
import textwrap

import pytest

try:
    from flliper.test.ci.ci_register import register_cpu_ci

    register_cpu_ci(est_time=120, suite="base-a-test-cpu")
except Exception:  # noqa: BLE001 -- bare checkout
    pass

_PY = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "python"))
_SRC = os.path.join(_PY, "flliper", "srt", "speculative")


def _run(code: str, interpret: bool, extra_env=None) -> dict:
    env = {k: v for k, v in os.environ.items() if k != "TRITON_INTERPRET"}
    env.update(CUDA_VISIBLE_DEVICES="", PYTHONPATH=_PY)
    if interpret:
        env["TRITON_INTERPRET"] = "1"
    env.update(extra_env or {})
    p = subprocess.run([sys.executable, "-c", textwrap.dedent(code)], env=env, capture_output=True, text=True, timeout=1800)
    out = [line for line in p.stdout.splitlines() if line.startswith("RES ")]
    assert out, p.stdout[-2000:] + p.stderr[-4000:]
    return ast.literal_eval(out[-1][4:])


_INTERP = """
import torch
from flliper.srt.speculative import formhp_round_rng as R
rng = R.RoundRng(torch.device("cpu"), seed=1234)
ok, why = R.selftest(rng)
res = {"ok": ok, "why": why, "word_after_selftest": int(rng.counter.item())}
g0 = torch.get_rng_state()
c0 = rng.save()
a = rng.rand(3, 5)
res["shape"] = list(a.shape)
res["word"] = int(rng.counter.item())
res["torch_gen_untouched"] = bool(torch.equal(g0, torch.get_rng_state()))
rng.restore(c0)
b = rng.rand(15)
res["restored_same"] = bool(torch.equal(a.reshape(-1).view(torch.int32), b.view(torch.int32)))
c = rng.rand(15)
res["next_differs"] = not bool(torch.equal(b, c))
big = R.RoundRng(torch.device("cpu"), seed=99).rand(2500)  # > BLOCK: the kernel's loop
res["big_ok"] = bool(((big >= 0) & (big < 1)).all()) and len(set(big.tolist())) > 2400
other_seed = R.RoundRng(torch.device("cpu"), seed=1235)
other_seed.restore(c0)
res["seed_matters"] = not bool(torch.equal(other_seed.rand(15), b))
print("RES", res)
"""


def test_round_rng_selftest_and_word_semantics_interpreted():
    r = _run(_INTERP, interpret=True)
    assert r["ok"], r["why"]
    assert r["word_after_selftest"] == 0  # the self-test puts the word back
    assert r["shape"] == [3, 5] and r["word"] == 1
    assert r["torch_gen_untouched"]
    assert r["restored_same"] and r["next_differs"] and r["big_ok"] and r["seed_matters"]


_SWITCH = """
import torch
from flliper.srt.speculative import formhp_round_rng as R
res = {}
R.reset_for_tests()
res["off_formb"] = R.for_device("cpu") is None
torch.manual_seed(5)
a = R.rand((4,), "cpu")
torch.manual_seed(5)
res["is_torch_rand"] = bool(torch.equal(a, torch.rand(4)))
import os
os.environ["FLLIPER_FORMHP"] = "1"
R.reset_for_tests()
rng = R.for_device("cpu")
res["on_formb"] = rng is not None
res["active_same"] = R.active("cpu") is rng
w0 = int(rng.counter.item())
R.rand((4,), "cpu")
res["advanced"] = int(rng.counter.item()) == w0 + 1
os.environ["FLLIPER_FORMHP_ROUND_RNG"] = "0"
R.reset_for_tests()
res["switch_off"] = R.for_device("cpu") is None and R.active("cpu") is None
print("RES", res)
"""


def test_round_rng_is_torch_rand_outside_formb_and_with_the_switch_off():
    r = _run(_SWITCH, interpret=True, extra_env={"FLLIPER_FORMHP": "0", "FLLIPER_FORMHP_ROUND_RNG": "1"})
    assert r == {"off_formb": True, "is_torch_rand": True, "on_formb": True, "active_same": True, "advanced": True,
                 "switch_off": True}, r


_COMPILE = """
import torch
from flliper.srt.speculative import formhp_round_rng as R
from flliper.test import triton_compile_check as tcc
with tcc.capture(R, "_round_rng_kernel") as rec:
    # the card's fills: selector uniforms bs x 7 (bs 1..8), accept bs x 8 + bs, the self-test's 77 / 1000 / 2^18
    for n in (7, 56, 9, 72, 77, 1000, 1 << 18, 9, 18, 26, 33, 43, 50, 64):  # + the aligned accept fills bs 1..7 (off + bs)
        rng = R.RoundRng(torch.device("cpu"), seed=7)
        rng.fill(torch.empty(n, dtype=torch.float32))
res = tcc.compile_all(rec, cc=120) + tcc.compile_all(rec, cc=86)
bad = [(k, e) for k, e in res if e is not None]
print("RES", [len(rec), len(res), [k + " -> " + e for k, e in bad][:4]])
"""


def test_round_rng_kernel_compiles_for_sm120_and_sm86():
    n_launch, n_variants, bad = _run(_COMPILE, interpret=False)
    assert n_launch == 14 and n_variants >= 2, (n_launch, n_variants)
    assert bad == [], bad


def test_every_sampling_draw_site_asks_the_round_source():
    """Source check: the four places a sampling round drew torch.rand now ask FORMHP-ROUND-RNG first."""
    w = open(os.path.join(_SRC, "dflash_worker_v2.py")).read()
    assert "self.rng.fill(self.uniforms[:bs]) if self.rng is not None else self.uniforms[:bs].uniform_()" in w
    assert "self.rng = _rrng.for_device(device)" in w  # decided eagerly in the draft sampler's __init__ (before its capture)
    assert "uniforms=_round_rand((bs, num_pred), device)" in w
    assert "mutable=([stats] if stats is not None else []) + _word" in w  # the selacc self-test brackets the word
    acc = open(os.path.join(_SRC, "dspark_components", "kernels", "dspark_accept.py")).read()
    assert "uniform_samples, uniform_samples_final = _rrng.split_accept_final(_rng, bs, gamma)" in acc
    u = open(os.path.join(_SRC, "dflash_utils.py")).read()
    assert "uniform_samples, uniform_samples_for_final_sampling = _rrng.split_accept_final(_rng, bs, draft_token_num)" in u
    r = open(os.path.join(_SRC, "formhp_round_rng.py")).read()
    k = r.index("def _round_rng_kernel")
    body = r[k:r.index("else:  # pragma: no cover", k)]
    assert body.index("tl.debug_barrier()") < body.index("tl.store(counter_ptr, c + 1)")  # Q1 S2: no warp stores before all loaded


def test_accept_and_final_uniforms_are_disjoint_and_the_final_block_is_aligned():
    """Q1 S3 (kills Mu3: final uniforms = the first accept uniforms): one fill, the accept block [0, bs*gamma), the final block on
    the next 16-byte boundary -- disjoint, for every bs the card runs."""
    import torch

    from flliper.srt.speculative import formhp_round_rng as R

    class _Fake:
        def rand(self, n):
            return torch.arange(n, dtype=torch.float32)

    for bs in range(1, 9):
        for gamma in (7, 8, 3):
            acc, fin = R.split_accept_final(_Fake(), bs, gamma)
            assert acc.shape == (bs, gamma) and fin.shape == (bs,)
            assert torch.equal(acc.reshape(-1), torch.arange(bs * gamma, dtype=torch.float32))
            off = int(fin[0])
            assert off >= bs * gamma and off % 4 == 0 and off - bs * gamma < 4  # disjoint, 16 B aligned, no gap past alignment
            assert torch.equal(fin, torch.arange(off, off + bs, dtype=torch.float32))


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
