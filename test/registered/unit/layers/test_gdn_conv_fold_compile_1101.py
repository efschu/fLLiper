# SPDX-License-Identifier: Apache-2.0
"""formhp-gdnconvfold-1101: the ReplaySSM verify kernel with the folded conv compiles for sm_86 (RTX 3080) and sm_120 (RTX 5090) without a card.

The interpreter test (test_gdn_conv_fold_1101.py) runs the kernel as Python and never meets the compiler's rules (a name bound inside a static
``if`` block, tl.broadcast_to / tl.where shape rules, constexpr strides through the nested jit helpers); this one compiles every launch the wrapper
makes with ``conv=`` (triton_compile_check, frontend through ptxas) at the NF geometry (H 16, HV 48, K = V = 128, ring 16, window 8): widths 3 / 4,
with and without bias, bf16 activations, fp32 and bf16 checkpoint, with and without the gnorm epilogue, V tiles 64 / 128, one and six requests;
plus the unfolded variant (the kernel as it was must still compile). One file, plain pytest, never -n.
"""

from __future__ import annotations

import ast
import os
import subprocess
import sys
import textwrap

from flliper.srt.layers import gdn_conv_fold as gcf
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=900, suite="base-a-test-cpu")

_PY = gcf.__file__.rsplit("/flliper/", 1)[0]

_COMPILE = textwrap.dedent(
    """
    import torch
    from flliper.srt.layers.attention.fla import gdn_replayssm_spec_decode as sd
    from flliper.test import triton_compile_check as tcc
    DT = torch.bfloat16
    H, HV, K, V, L, S = 16, 48, 128, 128, 16, 8
    dim = 2 * H * K + HV * V
    n_fold = 0
    with tcc.capture(sd, "gdn_replayssm_spec_circular_kernel") as rec:
        for B in (1, 6):
            T = B * S
            xb = torch.empty(T, dim + 64, dtype=DT)
            x = xb[:, :dim]
            q, k, v = x[:, :H * K].view(T, H, K), x[:, H * K:2 * H * K].view(T, H, K), x[:, 2 * H * K:].view(T, HV, V)
            ab = torch.empty(T, 2 * HV + 4, dtype=DT)
            zb = torch.empty(T, HV * V + 64, dtype=DT)
            z = zb[:, :HV * V].view(T, HV, V)
            for state_dt in (torch.float32, DT):
                for kw in (3, 4):
                    for bias in (False, True):
                        for gn_mode in (None, "swish"):
                            for bv in ((64, 128) if state_dt == torch.float32 else (64,)):
                                for fold in (True, False):
                                    if not fold and (kw == 3 or bias):
                                        continue          # the unfolded kernel has no conv parameters: one representative
                                    out = torch.empty(T, HV, V, dtype=DT)
                                    gn = None if gn_mode is None else dict(z=z, weight=torch.empty(V, dtype=DT), y=torch.empty_like(out),
                                                                           cnt=torch.zeros(64 * HV, dtype=torch.int32), eps=1e-6,
                                                                           swish=True, gpu_tree=True)
                                    conv = None
                                    if fold:
                                        conv = dict(x=x, pool=torch.empty(8, dim, kw - 1, dtype=DT), weight=torch.empty(dim, kw, dtype=DT),
                                                    bias=torch.empty(dim, dtype=DT) if bias else None, rows=torch.arange(B, dtype=torch.int32),
                                                    inter=torch.empty(8, S, dim, kw - 1, dtype=DT), silu=True)
                                        n_fold += 1
                                    sd.gdn_replayssm_spec_decode(
                                        q=q, k=k, v=v, a=ab[:, :HV], b=ab[:, HV:2 * HV], A_log=torch.empty(HV), dt_bias=torch.empty(HV),
                                        checkpoint_state=torch.empty(8, HV, V, K, dtype=state_dt), d_cache=torch.empty(8, HV, L, V, dtype=DT),
                                        k_cache=torch.empty(8, H, L, K, dtype=DT), g_cache=torch.empty(8, HV, L),
                                        rawv_cache=torch.empty(8, HV, L, V, dtype=DT), rawk_cache=torch.empty(8, H, L, K, dtype=DT),
                                        beta_cache=None, out=out, query_start_loc=torch.arange(0, T + 1, S, dtype=torch.int32),
                                        ssm_state_indices=torch.zeros(B, dtype=torch.int32), replay_indices=torch.zeros(B, dtype=torch.int32),
                                        write_pos=torch.zeros(8, dtype=torch.int32), cache_base=torch.zeros(8, dtype=torch.int32),
                                        is_flush=torch.zeros(8, dtype=torch.int8), max_cache_len=L, max_spec_len=S, scale=K ** -0.5,
                                        use_qk_l2norm_in_kernel=True, null_block_id=-1, launch_mode="verify", gnorm=gn, block_v=bv,
                                        dot_precision="tf32", conv=conv)
    bad = []
    for cc_ in (86, 120):
        res = tcc.compile_all(rec, cc=cc_)
        bad += [str(cc_) + " " + kk + " -> " + e for kk, e in res if e is not None]
    print("RES", [len(rec), n_fold, bad[:3]])
    """
)


def test_every_folded_conv_variant_compiles_for_sm86_and_sm120():
    env = {k: v for k, v in os.environ.items() if k != "TRITON_INTERPRET"}
    env.update(CUDA_VISIBLE_DEVICES="", PYTHONPATH=_PY)
    p = subprocess.run([sys.executable, "-c", _COMPILE], env=env, capture_output=True, text=True, timeout=7200)
    out = [ln for ln in p.stdout.splitlines() if ln.startswith("RES ")]
    assert out, p.stdout[-2000:] + p.stderr[-3000:]
    n_launch, n_fold, bad = ast.literal_eval(out[0][4:])
    assert n_fold >= 32 and n_launch > n_fold, (n_launch, n_fold)
    assert bad == [], bad
