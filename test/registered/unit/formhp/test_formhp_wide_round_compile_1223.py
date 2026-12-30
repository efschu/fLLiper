# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1223 (FORMHP-WIDE-ROUND): the kernels of a round of 64 rows of one request compile for the RTX 5090 (sm_120) without a card -- the recurrent layers' verify token by token (gdn_wide_verify) and, for a layout that one does not read, the ring's (the shape it
takes at 32 and 64 rows, conv and norm folded in, a ring of 64 steps), the commit behind it, the sparse attention's row data with the round's ring of keys; the 95B's step kernels with 32 rows. The interpreter
of the other tests never meets the compiler, and it does not know that a program gets 102 400 bytes of shared memory at most: the shape a drafter's round takes asks for 139 264 at 64 rows."""
from __future__ import annotations

import ast
import os
import subprocess
import sys
import textwrap

from flliper.srt.layers import gdn_conv_fold as gcf
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=600, suite="base-a-test-cpu")
_PY = gcf.__file__.rsplit("/flliper/", 1)[0]

_CODE = textwrap.dedent(
    """
    import multiprocessing as mp, torch
    from flliper.kernels.ops.mamba import gdp_step as gs
    from flliper.srt.layers import gdn_core_tune as gt
    from flliper.srt.layers.attention.fla import gdn_replayssm_spec_decode as sd
    from flliper.srt.layers.attention.qsa import graph_metadata as gm
    from flliper.test import triton_compile_check as tcc
    torch.set_num_threads(1)
    DT, H, HV, K, V, KW = torch.bfloat16, 16, 48, 128, 128, 4
    i32 = lambda n: torch.zeros(n, dtype=torch.int32)

    def verify(S):
        T, dim = S, 2 * H * K + HV * V
        x = torch.empty(T, dim + 64, dtype=DT)[:, :dim]
        q, k, v = x[:, :H * K].view(T, H, K), x[:, H * K:2 * H * K].view(T, H, K), x[:, 2 * H * K:].view(T, HV, V)
        ab, z, out = torch.empty(T, 2 * HV + 4, dtype=DT), torch.empty(T, HV * V + 64, dtype=DT)[:, :HV * V].view(T, HV, V), torch.empty(T, HV, V, dtype=DT)
        r9 = lambda *s, dt=DT: torch.empty(9, *s, dtype=dt)
        gn = dict(z=z, weight=torch.empty(V, dtype=DT), y=torch.empty_like(out), cnt=i32(64 * HV), eps=1e-6, swish=True, gpu_tree=True)
        conv = dict(x=x, pool=r9(dim, KW - 1), weight=torch.empty(dim, KW, dtype=DT), bias=None, rows=torch.arange(1, dtype=torch.int32), inter=r9(S, dim, KW - 1), silu=True)
        bv, nw, ns = gt.wide_shape(S)
        with tcc.capture(sd, "gdn_replayssm_spec_circular_kernel") as rec:
            sd._launch_gdn_spec(q, k, v, ab[:, :HV], ab[:, HV:2 * HV], torch.empty(HV), torch.empty(HV), out, r9(HV, V, K, dt=torch.float32), r9(HV, S, V), r9(H, S, K), r9(HV, S, dt=torch.float32),
                                r9(HV, S, V), r9(H, S, K), None, torch.arange(0, T + 1, S, dtype=torch.int32), i32(1), i32(1), i32(9), i32(9), torch.zeros(9, dtype=torch.int8), K ** -0.5, S, S, True,
                                False, bv, nw, ns, 2, 4, -1, "tf32", gnorm=gn, conv=conv)
        return rec

    def commit(S):
        rec, L = [], 36
        l9 = lambda *s, dt=DT: torch.empty(1, *s, dtype=dt).expand(L, *s)
        for track in (None, i32(1)):
            with tcc.capture(sd, "gdn_replayssm_compact_commit_kernel") as a, tcc.capture(sd, "_finish_gdn_replayssm_circular_fold_kernel") as b:
                sd.commit_gdn_replayssm_circular(checkpoint_state=l9(2, HV, V, K, dt=torch.float32), d_cache=l9(9, HV, S, V), k_cache=l9(9, H, S, K), g_cache=l9(9, HV, S, dt=torch.float32),
                                                 d_residual_cache=l9(9, HV, S, V), k_residual_cache=l9(9, H, S, K), state_batch_indices=i32(1), replay_indices=i32(1), write_pos=i32(9), cache_base=i32(9),
                                                 is_flush=torch.zeros(9, dtype=torch.int8), accept_lens=i32(1), mamba_track_indices=track, mamba_steps_to_track=track, null_block_id=-1)
            rec += a + b
        return rec

    def keys(S):
        n, cap = S, 4096
        rec = tcc.Launch(gm._qsa_graph_row_metadata_kernel, (i32(n), i32(n), i32(n), i32(n), torch.zeros(n, 64, dtype=torch.int32), i32(n), i32(n), torch.zeros(n, 4, dtype=torch.int32),
                                                            torch.zeros(9, 512, dtype=torch.int32), 512, 64, cap, cap // 16, i32(1)),
                         dict(RATIO=4, RING_DEPTH=S + 4, FULL_PAGE=64, PAGE_BLOCK=128, num_warps=1))
        return [rec]

    def step(S):
        names = ("_gdp_conv_kernel", "_gdp_delta_kernel", "_gdp_out_kernel", "_gdp_conv_tok_kernel")
        rec = [tcc.capture(gs, n) for n in names]
        got = [r.__enter__() for r in rec]
        kw, (ssm, win) = gs.delta_tiles_case("cpu", 24, 128, 64, 3, width=S)
        gs.gdp_step(**kw, inter=(torch.zeros(ssm), torch.zeros(win, dtype=kw["lin"].dtype), kw["slots"].clone()), conv_cm=False)
        [r.__exit__(None, None, None) for r in rec]
        return [x for g in got for x in g]

    def wide(S):
        import types
        from flliper.srt.layers.attention.fla import gdn_wide_verify as gw
        dim = 2 * H * K + HV * V
        r9 = lambda *s, dt=DT: torch.empty(9, *s, dtype=dt)
        layer = types.SimpleNamespace(num_k_heads=H, head_k_dim=K, num_v_heads=HV, head_v_dim=V, conv_weights=torch.empty(dim, KW, dtype=DT), bias=None, activation="silu", A_log=torch.empty(HV), dt_bias=torch.empty(HV))
        cache = types.SimpleNamespace(temporal=r9(HV, V, K, dt=torch.float32), replayssm_d=r9(HV, S, V), replayssm_k=r9(H, S, K), replayssm_g=r9(HV, S, dt=torch.float32), replayssm_rawv=r9(HV, S, V),
                                      replayssm_rawk=r9(H, S, K))
        gw.fits_on_a_card, gw.fits = gw.fits, lambda *a: True
        with tcc.capture(gw, "_gdn_wide_kernel") as c, tcc.capture(gs, "_gdp_conv_tok_kernel") as d:
            ab = torch.empty(S, 2 * HV + 4, dtype=DT)
            gw.run(layer, torch.empty(S, dim + 64, dtype=DT)[:, :dim], ab[:, :HV], ab[:, HV:2 * HV], r9(dim, KW - 1), cache, r9(dim, S + 2), i32(1), i32(1), i32(1), i32(9), S)
        return c + d

    def one(job):
        name, S = job
        shared = []
        got = tcc.compile_all(globals()[name](S), cc=120, shared_out=shared)
        return name, S, len(got), [e for _k, e in got if e], max([b for _k, b in shared], default=-1)

    with mp.get_context("fork").Pool(4) as pool:
        print("RES", pool.map(one, [("verify", 64), ("verify", 32), ("wide", 64), ("commit", 64), ("keys", 64), ("step", 32)], chunksize=1))
    """
)


def test_every_kernel_of_a_wide_round_compiles_and_fits_the_card():
    env = {k: v for k, v in os.environ.items() if k != "TRITON_INTERPRET"}
    env.update(CUDA_VISIBLE_DEVICES="", PYTHONPATH=_PY)
    p = subprocess.run([sys.executable, "-c", _CODE], env=env, capture_output=True, text=True, timeout=3000)
    out = [ln for ln in p.stdout.splitlines() if ln.startswith("RES ")]
    assert out, p.stdout[-2000:] + p.stderr[-3000:]
    res = ast.literal_eval(out[0][4:])
    print(res)
    assert [(name, rows, n) for name, rows, n, _bad, _shared in res] == [("verify", 64, 1), ("verify", 32, 1), ("wide", 64, 2), ("commit", 64, 3), ("keys", 64, 1), ("step", 32, 3)]
    for name, rows, _n, bad, shared in res:
        assert not bad and shared <= 101376, (name, rows, bad, shared)
