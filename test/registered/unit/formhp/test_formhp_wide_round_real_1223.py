# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1223 FORMHP-WIDE-ROUND on both models' own code: one request's rows in one wide round, then the SERVER'S commit (HybridLinearAttnBackend.update_mamba_state_after_mtp_verify).

  * 95B: the small Mistral Large 5 with the runtime's pools and backends (test_mistral_large_5_1219): the hidden rows are the sequence form's, and what decodes behind the round continues from its state;
  * both: the recurrent layers' backend (GDNAttnBackend with the ring of records and the conv folded in | GDPAttnBackend with a state a step), the metadata of a recorded round and the commit: rounds of the
    drafter's width one after the other against one wide round (formhp_wide_round_case_1223).

The kernels run in Triton's interpreter (in 32 bit: it has no bf16 that this kernel's sums survive -- the 16-bit records are the probe on the card's); the commit's two copies refuse a tensor that is on no card,
so the commit alone is told they are on one."""
import os
import subprocess
import sys
import types

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import pytest  # noqa: E402
import torch  # noqa: E402

import formhp_wide_round_case_1223 as C  # noqa: E402
from flliper.srt.speculative import formhp_wide_round as WR  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=300, suite="base-a-test-cpu")
_PY = WR.__file__.rsplit("/flliper/", 1)[0]


# -- the 95B ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def _ml5():
    sys.path.insert(0, os.path.join(os.path.dirname(HERE), "models"))
    import test_mistral_large_5_1219 as ML

    B = ML.TestMistralLarge5RuntimePools
    if not hasattr(B, "backend"):
        B.setUpClass()
    t = B("test_verify_passes_with_partial_acceptance")
    t.setUp()
    runner = types.SimpleNamespace(req_to_token_pool=B.r2t, token_to_kv_pool=B.pool, attn_backend=B.backend, model=B.m32, mambaish_config=object(), device=torch.device("cpu"))
    return ML, t, WR.Wide(C.graphs(runner, B.W), 16)


@pytest.mark.parametrize("n", [1, 3, 4, 5, 11, 16])
def test_the_95b_reads_a_rest_in_one_round(n):
    from flliper.test.triton_interpret import interpreted_kernels

    ML, t, w = _ml5()
    at, kept, c = 21, 7, t.r2t.mamba_pool.mamba_cache
    t.tokens = t.seqs
    t._pass("EXTEND", [1, 2], [0, 0], [at, at])
    toks = t.seqs[1].clone()
    toks[at + n:] = toks[at + n - 1]                                             # the rows behind the prompt's end
    table = t.r2t.req_to_token.clone()
    cells = [t.pool.get_key_buffer(i) for i in t.cfg.full_attention_layer_ids]
    before = [k.clone() for k in cells]
    t.tokens = {1: toks}
    chunks = [m.query_chunk for m in t.m32.modules() if hasattr(m, "query_chunk")]
    step, track = torch.tensor([n - 1]), torch.tensor([kept])
    with interpreted_kernels(), w.around(1, at, n, at + n, ()):
        assert {m.query_chunk for m in t.m32.modules() if hasattr(m, "query_chunk")} == {t.W} and chunks
        h = t._pass("TARGET_VERIFY", [1], [at], [16], spec_w=16)
        with pytest.raises(RuntimeError, match="has not said which states it reads"), C.on_a_card():
            t.backend.update_mamba_state_after_mtp_verify(last_correct_step_indices=step, mamba_track_indices=None, mamba_steps_to_track=None, model=t.m32)
        w.places.check([n - 1])
        with C.on_a_card():
            t.backend.update_mamba_state_after_mtp_verify(last_correct_step_indices=step, mamba_track_indices=track, mamba_steps_to_track=step, model=t.m32)
    assert ML.rel(h[:n], t.ref[1][at:at + n]) < 2e-4
    own = int(t.r2t.req_index_to_mamba_index_mapping[1])
    assert torch.equal(c.temporal[:, own], c.temporal[:, kept]) and torch.equal(c.conv[0][:, own], c.conv[0][:, kept])      # the prefix tree's slot got the same state
    mine = set(table[1, at:at + n].tolist()) | {0}
    for a, b in zip(before, cells):
        assert {i for i in range(a.shape[0]) if not torch.equal(a[i], b[i])} <= mine                          # nobody else's cells
    t.r2t.req_to_token.copy_(table)                                              # (the next admission writes the row's real cells)
    t.tokens = t.seqs
    for k in range(3):
        h = t._pass("DECODE", [1, 2], [at + n + k, at + k], [1, 1])
        assert ML.rel(h[0], t.ref[1][at + n + k]) < 2e-4 and ML.rel(h[1], t.ref[2][at + k]) < 2e-4, k         # both go on from their own states
    assert [m.query_chunk for m in t.m32.modules() if hasattr(m, "query_chunk")] == chunks


# -- the recurrent layers of both models, their kernels in the interpreter ------------------------------------------------------------------------------------------------------------------------------------
_CASE = """
import sys, torch
sys.path.insert(0, HERE)
import formhp_wide_round_case_1223 as C
torch.set_num_threads(1)
kind, wide, rows, drop = sys.argv[1], int(sys.argv[2]), eval(sys.argv[3]), (sys.argv[4:] or [None])[0]
if drop == "base":                                                               # (a mutant: the ring's cursors stay where the kept state's commit left them)
    from flliper.srt.speculative import formhp_short_read as SR
    real = SR._keep_apart
    def moved(runner, items, b, device):
        base = runner.req_to_token_pool.mamba_pool.replayssm_cache_base
        real(runner, items, b, device)
        base[C.ROW] += 1
    SR._keep_apart = moved
from flliper.srt.layers.attention.fla import gdn_wide_verify as GW
run, used = GW.run, []
GW.run = lambda *a: (lambda out: (used.append((a[-1], out is not None)), out)[1])(run(*a))
c = C.Case(kind, wide, **(dict(H=2, HV=4, K=32, V=32) if kind == "qwen" else dict(H=2, K=32, V=16)))
res = []
for n, keep in rows:
    r = c.compare(n, keep, drop)
    r.pop("wide")
    res.append(r)
print("RES", res)
print("KERNEL", sorted(set(used)))
"""


def _case(kind, wide, *args):
    env = dict(os.environ, TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES="", PYTHONPATH=_PY)
    p = subprocess.run([sys.executable, "-c", f"HERE = {HERE!r}\n" + _CASE, *map(str, (kind, wide, *args))], env=env, capture_output=True, text=True, timeout=1500)
    out = [ln for ln in p.stdout.splitlines() if ln.startswith("RES ")]
    if out and kind == "qwen" and len(args) == 1:                                # the long window by its own kernel (gdn_wide_verify), the drafter's by the ring's (a mutant's world may not fit it)
        assert f"KERNEL [(8, False), ({wide}, True)]" in p.stdout, p.stdout[-300:]
    return (eval(out[0][4:], {"nan": float("nan")}) if out else None), p.stderr  # noqa: S307 -- this file's own output


def _fits(r):
    return max(r["out"], r["state"], r["kept"], r["conv"]) < 1e-5 and r["others"] and r["moved"] > 0.1


@pytest.mark.parametrize("kind, wide, rows", [("qwen", 32, "[(27, (3, 9))]"), ("qwen", 64, "[(45, ()), (100, (36, 40, 100))]"), ("95B", 32, "[(1, (1,)), (32, (7, 16)), (75, (5, 11, 64))]")])
def test_the_recurrent_layers_read_a_rest_in_wide_rounds(kind, wide, rows):
    """.. and every state that is kept of it is the one behind exactly its row: at the end of a round, inside one, two and three in the same one."""
    res, err = _case(kind, wide, rows)
    assert res and all(_fits(r) for r in res), (res, err[-2500:])


@pytest.mark.parametrize("kind, name", [("qwen", "mamba_cache"), ("95B", "mamba_cache"), ("95B", "verify_places"), ("qwen", "base")])
def test_mutants(kind, name):
    res, _err = _case(kind, 32 if kind == "qwen" else 16, "[(27, (3, 9))]" if kind == "qwen" else "[(13, (3, 9))]", name)
    assert res is None or not _fits(res[0]), res
