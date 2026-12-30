# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1219 (p9): no Triton kernel of Mistral Large 5's mixers is built once a sequence length.

Device, the boot logs' own count (``JIT cold-build window ... (triton cold module load: <kernel>)``, one window a compiled
variant -- utils/triton_loader_window.py brackets ``CompiledKernel._init_handles``), host rank, per boot:

  serving boot 20.12. _dsa_score_kernel 106   _sparse_attn_rows_fwd 93   l2norm_fwd_kernel 8    every other kernel <= 6
  window boot  19.12. _dsa_score_kernel 152   _sparse_attn_rows_fwd 79   l2norm_fwd_kernel 16
  ladder boots _dsa_score_kernel 81/83 _sparse_attn_rows_fwd 70/71 (the launcher sets the l2norm switch)
  Qwen's serving boot 18.12.   no kernel above 24

and what it cost a request (line decode, 20.12.): the first prefill of a prompt length 532.7 against 65.7 ms. Three causes,
one class (H103 found the same one on Qwen's l2norm):

  * ``dsa_index_score``: the row stride of the scores was ``tl.constexpr`` = the context length -- every prefill pass;
  * ``qsa/sparse_attn._sparse_attn_rows_fwd``: the row stride of ``rows`` is ``tl.constexpr``; the QSA callers hand it
    [queries, top-k], Mistral handed it [queries, min(top-k, context)] -- every context below the top-k;
  * ``fla/l2norm``: the stock kernel takes the row count as ``tl.constexpr``; its run-time variant hangs on an env only
    the pdflip launcher sets -- every new chunk length of the GDP mixer's long way.

Pinned here, without a GPU:
  * Triton's OWN binder and cache key (only the launch is mocked; the way of test_h103_fla_l2norm_runtime_t.py) over the
    REAL mixer code -- ``SparseMQAMixer.pool_attend`` and ``GDPMixer.forward`` on rows that say ``is_cuda`` -- for many
    lengths: every kernel a bounded number of variants, the three named ones exactly one (ml5_kernel_census.py, a child
    process in compiled mode: this directory's conftest runs pytest's own process under the Triton interpreter);
  * the witnesses: the kernel as it was (dsa_score_constexpr_ref.py) one variant a length, the rows kernel one a width;
  * through Triton's interpreter in a child process (fp16: the interpreter of triton 3.6 has no bf16): the run-time-stride
    kernel == the constexpr kernel BIT FOR BIT; the rows kernel on the padded table == on the narrow one BIT FOR BIT, and
    neither the slot a masked lane's address falls back to (0) nor the one an index of -1 would wrap to (the last) reaches
    the result -- both are poisoned with NaN;
  * the kernel compiles for sm_120 and sm_86 in both variants (triton_compile_check)."""

from __future__ import annotations

import inspect
import json
import re
import os
import subprocess
import sys
import textwrap
from unittest import mock

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402
import torch  # noqa: E402

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(_HERE, "..", "models"))
import ml5_kernel_census as C  # noqa: E402  (the census itself runs as a child; its world is imported for the in-process cases)

from flliper.srt.layers.attention.qsa import sparse_attn as SA  # noqa: E402
from flliper.srt.models import mistral_large_5 as M  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=120, suite="base-a-test-cpu")


def _child(code: str, interpret: bool):
    env = {k: v for k, v in os.environ.items() if k != "TRITON_INTERPRET"}
    env["CUDA_VISIBLE_DEVICES"] = ""
    if interpret:
        env["TRITON_INTERPRET"] = "1"
    proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=900)
    line = [ln for ln in proc.stdout.splitlines() if ln.startswith("RESULT ")]
    assert line, proc.stdout[-2000:] + proc.stderr[-4000:]
    return json.loads(line[-1][len("RESULT "):])


@pytest.fixture(scope="module")
def census():
    out = _child(f"import sys; sys.path.insert(0, {_HERE!r}); import ml5_kernel_census as C; C.main()", interpret=False)
    assert out["kernel_type"] == "JITFunction", out["kernel_type"]
    return out


# ---------------------------------------------------------------------------------------------------------------------------------
# 1. the index score kernel: one variant for every length
# ---------------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("arch", ["120", "86"])
def test_one_index_score_kernel_over_every_context_length(census, arch):
    assert census["n_lengths"] == 308
    assert census["score"][arch] == {"_dsa_score_kernel": 1}, census["score"]
    assert census["score_both"][arch] == {"_dsa_score_kernel": 2}, census["score_both"]   # with / without the causal mask (the fast top-k's caller)


def test_the_constexpr_stride_is_why(census):
    assert census["score_ref"] == {"_dsa_score_kernel_constexpr_stride": census["n_lengths"]}, census["score_ref"]


def test_the_stride_is_the_run_time_length_and_never_specialised(census):
    # nemochonk-1220 (k36): + FP8 / ROW -- the key format of the pool (bf16 keys or 132-B e4m3 rows), fixed for a boot, never a length
    # v100 p3: + PROW -- the page-table form (the request's row of the runtime's table read in place, or a row handed over), fixed by the
    # call site, never a length
    assert census["params"] == {"constexpr": ["H", "HP", "D", "BN", "MASK", "FP8", "ROW", "PROW"], "n_ctx_unspecialised": True}   # nothing a length could reach


def test_the_compile_helper_knows_an_unspecialised_length(census):
    assert census["tcc"] == {"variants": 1, "n_ctx_alignment_attr": False}, census["tcc"]


# ---------------------------------------------------------------------------------------------------------------------------------
# 2. the attention mixer's real code: every kernel a bounded number of variants
# ---------------------------------------------------------------------------------------------------------------------------------
def test_the_attention_mixer_builds_no_kernel_a_length(census):
    # nemochonk-1221 (mmvf): the indexer's wk + weights_proj through ml5_mmvf up to 16 rows (mmvf2: 4) -- ONE variant over every length (the row
    # count is the kernel's run-time loop bound, never specialised); its first build named 6 (one a row bucket) and was fixed by that
    # nemochonk-1221 (ln1): the indexer's two norms (q_norm over the read's width, k_norm over the index head's) -- two variants fixed
    # by the model's widths, never by a length
    assert census["attn"] == {"_dsa_score_kernel": 1, "_sparse_attn_rows_fwd": 1, "_mmvf_kernel": 1, "_ln_kernel": 2}, census["attn"]
    assert census["attn_tables"] == {"n": len(C.CONTEXTS), "contexts": len(C.CONTEXTS), "all_top_k_wide": True}, census["attn_tables"]


def test_the_surplus_columns_say_not_attended_and_the_selection_is_untouched(census):
    assert census["pad"] == {"shape": [5, C.TOPK], "picked": [5, 19], "selection_kept": True, "surplus_minus_one": True, "some_live": True}, census["pad"]


def test_a_context_of_the_top_k_and_above_is_handed_over_as_it_was(census):
    assert census["pad_at_or_above_top_k"] == 0


def test_the_rows_kernels_constexpr_stride_is_why(census):
    assert census["rows_why"] == {"_sparse_attn_rows_fwd": 4}, census["rows_why"]          # four widths, four kernels
    assert census["rows_params"] == {"sr_m_constexpr": True, "topk_constexpr": False}       # the shared kernel is untouched: the caller keeps the stride fixed


def test_the_torch_attention_keeps_the_narrow_table():
    cfg = C._cfg()
    attn = C._filled(M.SparseMQAMixer(cfg, torch.bfloat16))
    attn.layer_id = 0
    x = torch.randn(5, cfg.hidden_size, generator=torch.Generator().manual_seed(3)).to(torch.bfloat16)   # a CPU tensor: the torch chain
    page = torch.arange(40, dtype=torch.int32)[None, :].contiguous()
    pos = torch.arange(14, 19)
    with mock.patch.object(M.F, "pad", side_effect=AssertionError("the torch chain is not padded")), torch.no_grad():
        out = attn.pool_attend(x, C._Pool(cfg, 64), pos.clone(), page, [0, 5], pos, [19])
    assert tuple(out.shape) == (5, cfg.hidden_size) and bool(torch.isfinite(out.float()).all())


def test_the_padding_sits_in_the_kernel_branch_only():
    # nemochonk-1219 (k24): the attention of a row block is its own function (the indexer's steps and the staged chunk share it)
    s = inspect.getsource(M._rows_attend)
    a, z = s.index('if kernel == "triton":'), s.index("off = rows < 0")
    assert s.count("F.pad(") == 1 and a < s.index("F.pad(") < s.index("sparse_attn_rows_triton(q.contiguous()") < z
    assert "F.pad(rows, (0, topk - int(rows.shape[1])), value=-1)" in s
    assert "F.pad(" not in inspect.getsource(M._mqa_pool_attend)


def test_the_rows_kernel_addresses_a_masked_lane_by_row_zero_never_by_minus_one():
    """What 'not attended' is in the shared kernel (read, not changed): the address of a lane is formed from ``safe_row`` (0 for
    a row below 0) and both loads carry the ``valid`` mask -- an index of -1 never reaches a pointer."""
    s = inspect.getsource(SA._sparse_attn_rows_fwd.fn)
    assert "valid = row >= 0" in s and "safe_row = tl.where(valid, row, 0)" in s
    assert s.count("safe_row[") == 2 and "mask=valid[None, :]" in s and "mask=valid[:, None]" in s
    assert re.search(r"(?<!safe_)row\[[^\]]*\] \* s[kv]_n", s) is None   # the raw row never forms an address
    assert "other=-1" in s                                           # beyond the table's width a lane is -1 too


# ---------------------------------------------------------------------------------------------------------------------------------
# 3. the GDP mixer's real code: the short way, the long way, the convolution
# ---------------------------------------------------------------------------------------------------------------------------------
def test_the_gdp_mixer_builds_no_kernel_a_length(census):
    keys, half = census["gdp"], census["gdp_half"]
    assert census["gdp_both_ways"]
    assert "l2norm_fwd_kernel" not in keys, keys                     # the stock kernel: one a row count (H103)
    assert keys.get("l2norm_fwd_kernel_rt") == 1, keys
    assert keys.get("_causal_conv1d_fwd_kernel", 0) >= 1 and keys.get("fused_recurrent_gated_delta_rule_fwd_kernel", 0) >= 1, keys
    # bounded whatever the number of lengths: the chunked h kernel has its three NT buckets, a fresh / continued sequence two
    assert max(keys.values()) <= 4, keys
    more = {k: (half.get(k), v) for k, v in keys.items() if v > 2 and v > half.get(k, 0)}
    assert not more, more                                            # no kernel whose variants follow the number of lengths
    tuned, tuned_half = census["gdp_autotune"], census["gdp_half_autotune"]
    assert tuned and max(tuned.values()) <= 3, tuned                 # an autotuned kernel benchmarks once a key: the NT buckets at most
    assert tuned == tuned_half, (tuned_half, tuned)


def test_the_stock_l2norm_is_why_and_the_env_still_decides_for_the_other_callers(census):
    no_env, asked, env_refused, env = census["l2"]
    assert no_env == {"l2norm_fwd_kernel": 3}, no_env                # no env, no argument: as before (the 27B strand's default)
    assert asked == {"l2norm_fwd_kernel_rt": 1}, asked
    assert env_refused == {"l2norm_fwd_kernel": 3}, env_refused      # the argument, when given, is the caller's word
    assert env == {"l2norm_fwd_kernel_rt": 1}, env


# ---------------------------------------------------------------------------------------------------------------------------------
# 4. numerics: the interpreter runs the real kernels on the CPU
# ---------------------------------------------------------------------------------------------------------------------------------
_WORKER = textwrap.dedent("""
    import json, os, sys
    assert os.environ["TRITON_INTERPRET"] == "1"
    sys.path.insert(0, %(here)r)
    import torch
    import dsa_score_constexpr_ref as REF
    from flliper.kernels.ops.attention import dsa_index_score as K
    from flliper.srt.layers.attention.qsa import sparse_attn as SA

    out = {"kernel_type": type(K._dsa_score_kernel).__name__, "score": [], "rows": []}
    g = torch.Generator().manual_seed(1219)
    H, D, F16 = 4, 32, torch.float16
    for n_ctx in (1, 5, 16, 63, 64, 65, 130, 300):
        for t in (1, 3, 9):
            for masked in (True, False):
                slots = n_ctx + 37
                q = torch.randn(t, H, D, generator=g).to(F16)
                w = torch.randn(t, H, generator=g)
                keys = torch.randn(slots, D, generator=g).to(F16)
                page = torch.randperm(slots, generator=g)[:n_ctx].to(torch.int32).contiguous()
                pos = torch.randint(0, n_ctx, (t,), generator=g).to(torch.int32) if masked else None
                new = K.dsa_index_scores(q, w, keys, page, n_ctx, pos=pos)
                old = REF.dsa_index_scores_constexpr_stride(q, w, keys, page, n_ctx, pos=pos)
                ref = torch.einsum("thn,th->tn", torch.relu(torch.einsum("thd,nd->thn", q.float(), keys[page.long()].float())), w)
                live = torch.isfinite(new)
                out["score"].append({
                    "n_ctx": n_ctx, "t": t, "masked": masked,
                    "bit_equal": bool(torch.equal(new.view(torch.int32), old.view(torch.int32))),
                    "shape": list(new.shape) == [t, n_ctx] == list(old.shape),
                    "masked_right": (not masked) or bool((live == (torch.arange(n_ctx)[None, :] <= pos[:, None])).all()),
                    "ref_rel_err": float(((new - ref)[live].abs().max() / ref[live].abs().max().clamp_min(1e-6))) if bool(live.any()) else 0.0,
                })
    # the rows kernel: the narrow table [t, k] against the same rows padded with -1 to the top-k. Slot 0 (the address a masked
    # lane falls back to) and the LAST slot (where an index of -1 would wrap to) hold NaN in the poisoned pools.
    SA.pin_rows_config((64, 4, 2))
    SA._note_rows_prewarm_sig = lambda *a, **k: None
    SA._note_rows_launch = lambda *a, **k: None
    heads, hd, topk, slots = 4, 64, 256, 300
    for k_n, t in ((1, 2), (6, 3), (19, 5), (64, 3), (65, 2), (200, 3)):
        q = torch.randn(t, heads, hd, generator=g).to(F16)
        kp = torch.randn(slots, 1, hd, generator=g).to(F16)
        vp = torch.randn(slots, 1, hd, generator=g).to(F16)
        rows = torch.stack([1 + torch.randperm(slots - 2, generator=g)[:k_n] for _ in range(t)]).to(torch.int32)   # never slot 0, never the last
        dead = torch.rand(t, k_n, generator=g) < 0.3                # entries behind a row's position, as the selection leaves them
        dead[:, 0] = False
        if k_n > 2:
            dead[0, 1:] = True                                      # a row with one causal key
        rows = torch.where(dead, torch.full_like(rows, -1), rows).contiguous()
        wide = torch.nn.functional.pad(rows, (0, topk - k_n), value=-1)
        kq, vq = kp.clone(), vp.clone()
        for buf in (kq, vq):
            buf[0], buf[slots - 1] = float("nan"), float("nan")
        o_n, l_n = SA.sparse_attn_rows_triton(q, kp, vp, rows, hd ** -0.5)
        o_w, l_w = SA.sparse_attn_rows_triton(q, kp, vp, wide, hd ** -0.5)
        o_p, l_p = SA.sparse_attn_rows_triton(q, kq, vq, wide, hd ** -0.5)
        out["rows"].append({
            "k_n": k_n, "t": t, "wide": list(wide.shape),
            "out_bit_equal": bool(torch.equal(o_n.view(torch.int16), o_w.view(torch.int16))),
            "lse_bit_equal": bool(torch.equal(l_n.view(torch.int32), l_w.view(torch.int32))),
            "poison_bit_equal": bool(torch.equal(o_w.view(torch.int16), o_p.view(torch.int16)) and torch.equal(l_w.view(torch.int32), l_p.view(torch.int32))),
            "finite": bool(torch.isfinite(o_p.float()).all()) and bool(torch.isfinite(l_p).all()),
            "not_trivial": float(o_n.float().abs().max()) > 0.0,
        })
    print("RESULT " + json.dumps(out))
""")


@pytest.fixture(scope="module")
def interpreted():
    out = _child(_WORKER % {"here": _HERE}, interpret=True)
    assert "Interpreted" in out["kernel_type"]
    return out


def test_the_run_time_stride_kernel_equals_the_constexpr_kernel_bit_for_bit(interpreted):
    cases = interpreted["score"]
    assert len(cases) == 8 * 3 * 2
    for c in cases:
        assert c["shape"] and c["bit_equal"] and c["masked_right"], c
        assert c["ref_rel_err"] < 2e-2, c                            # 16-bit products against the float32 chain


def test_the_padded_rows_table_equals_the_narrow_one_bit_for_bit_and_reads_no_padded_lane(interpreted):
    cases = interpreted["rows"]
    assert len(cases) == 6
    for c in cases:
        assert c["wide"][1] == 256 and c["out_bit_equal"] and c["lse_bit_equal"], c
        assert c["poison_bit_equal"] and c["finite"] and c["not_trivial"], c


# ---------------------------------------------------------------------------------------------------------------------------------
# 5. the compiler's word (an interpreter test never meets it)
# ---------------------------------------------------------------------------------------------------------------------------------
_COMPILE = textwrap.dedent("""
    import json, torch
    from flliper.kernels.ops.attention import dsa_index_score as K
    from flliper.test import triton_compile_check as tcc
    with tcc.capture(K, "_dsa_score_kernel") as rec:
        for n in (1, 16, 19, 4080, 1048576):
            for masked in (True, False):
                q = torch.zeros(7, 4, 128, dtype=torch.bfloat16)
                K.dsa_index_scores(q, torch.zeros(7, 4), torch.zeros(8, 128, dtype=torch.bfloat16), torch.zeros(n, dtype=torch.int32), n,
                                   pos=torch.zeros(7, dtype=torch.int32) if masked else None)
    out = []
    for cc in (120, 86):
        res = tcc.compile_all(list(rec), cc=cc)
        out.append([cc, len(res), [k + " -> " + e for k, e in res if e is not None][:2]])
    print("RESULT " + json.dumps([len(rec), out]))
""")


def test_both_variants_compile_for_the_cards():
    n, out = _child(_COMPILE, interpret=False)
    assert n == 10
    assert out == [[120, 2, []], [86, 2, []]], out                   # ten launches, two variants a card, no error
