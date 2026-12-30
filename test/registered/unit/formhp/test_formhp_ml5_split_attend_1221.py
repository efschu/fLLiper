# SPDX-License-Identifier: Apache-2.0
"""v100 mixer.
Pinned: the split count comes from the card's SMs and the call's rows (a prefill chunk keeps one program a row); the split kernel + merge give
the one-program kernel's output under the tolerance contract (formhp_tolerance.tol_pair: summation order free) and its lse, with and without
per-row counts, a row without keys stays 0 / -inf; the persistent score kernel gives the tile kernel's scores bit for bit at every position
<= the row's, every row length, several programs a row; the mixer takes the persistent launch only for a captured width (ctx == the page
width) and only in the SDSA top-k path. The Triton kernels run in the CPU interpreter (TRITON_INTERPRET=1) in a subprocess of their own, in
fp16 (the interpreter has no bf16; the kernels take the query dtype as it comes -- the boot self-test runs them in bf16 on the card).
Under the rows pin (formhp-attnsel-1029: the same bits in a prefill chunk and a verify) a launch keeps one program a row. The boot runs
both checks on the card at the model's geometry (bf16, depths 1k/64k/262k/1M; the persistent one also feeds NaN behind every row to the SDSA
top-k, which must pick the same slots), their bytes booked in the distributor's scope before they allocate.
MUTANTS caught: the merge without the rescale, overlapping splits, a persistent walk that skips tiles, a split count that ignores the card,
a split under the rows pin."""
from __future__ import annotations

import inspect
import os
import subprocess
import sys
import textwrap

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

#: the interpreter's run: builds a packed int8 pool, runs the one-program kernel and the split path, the tile and the persistent score kernel;
#: prints one RESULT line per check. ``MUT`` (env) applies a mutant to the sources first (the module text is rewritten and exec'd).
SCRIPT = r'''
import os, sys, math, re, types
os.environ["TRITON_INTERPRET"] = "1"
import torch
import triton
from flliper.srt.layers.attention.qsa import sparse_attn as sa
from flliper.kernels.ops.attention import dsa_index_score as ds
from flliper.srt import formhp_kvint8 as ki
from flliper.srt.layers.formhp_tolerance import tol_pair

MUT = os.environ.get("MUT", "")
def mutate(mod, old, new):
    # Triton builds a kernel from the source FILE (inspect.getsource), so a mutant is a copy of the module on disk, loaded as its own module
    import importlib.util, tempfile
    src = open(mod.__file__).read()
    assert src.count(old) == 1, old
    path = os.path.join(tempfile.mkdtemp(), "mut_" + os.path.basename(mod.__file__))
    with open(path, "w") as fh:
        fh.write(src.replace(old, new))
    spec = importlib.util.spec_from_file_location("mut_" + mod.__name__.rsplit(".", 1)[-1], path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m
if MUT == "merge_no_rescale":
    # every merge form: the one-slice / m2 merge and the m3 head merge (the default) lose their rescale
    sa = mutate(sa, "w = tl.where(m_s == -float(\"inf\"), 0.0, tl.math.exp2(m_s - total_max))", "w = tl.where(m_s == -float(\"inf\"), 0.0, 1.0)")
    sa = mutate(sa, "w_s = tl.where(m_s == -float(\"inf\"), 0.0, tl.math.exp2(m_s - total_max))", "w_s = tl.where(m_s == -float(\"inf\"), 0.0, 1.0 + 0.0 * m_s)")
if MUT == "m3_one_split_step":
    sa = mutate(sa, "    for s0 in range(0, splits, SP):\n        sm = (s0 + sp) < splits\n        m_s = tl.load(", "    for s0 in range(0, 1, SP):\n        sm = (s0 + sp) < splits\n        m_s = tl.load(")
if MUT == "split_overlap":
    sa = mutate(sa, "    first = split * split_keys\n", "    first = split * (split_keys - BLOCK_N)\n")
if MUT == "persist_skip":
    ds = mutate(ds, "for i_n in range(i_p, tiles, progs):", "for i_n in range(i_p, tiles, progs + 1):")

torch.manual_seed(0)
heads, hd, cells, topk = 16, 256, 700, 256
g = ki.geometry(1, hd, align=16)
kk = (torch.randn(cells, 1, hd) * 0.5).to(torch.float16)
vv = torch.randn(cells, 1, hd).to(torch.float16)
kp, vp = ki.pack_rows(kk, 1, hd, align=16), ki.pack_rows(vv, 1, hd, align=16)
def rows_for(t, valid):
    r = torch.randint(0, cells, (t, topk), dtype=torch.int32)
    for i, n in enumerate(valid):
        r[i, n:] = -1
    return r.contiguous()
s8 = int(kp.stride(0))
def run(q, rows, counts, splits):
    out = torch.empty_like(q); lse = torch.empty((q.shape[0], heads), dtype=torch.float32)
    use = counts is not None
    rc = counts if use else rows
    if splits > 1:
        sa._launch_int8_rows_split(q, kp, vp, rows, hd ** -0.5, rc, out, lse, s8, 1, heads, 16, 64, hd, use, 4, 1, q.shape[0], splits)
    else:
        sa._launch_int8_rows(q, kp, vp, rows, hd ** -0.5, rc, out, lse, s8, 1, heads, 16, 64, hd, use, 4, 1, q.shape[0])
    return out, lse
# sharp scores (std ~3 in log2 units): the splits' maxima differ by whole powers of two, so a merge that skips the rescale is far off
q = (torch.randn(4, heads, hd) * 4).to(torch.float16)
for name, valid, counts in (("full", [256, 256, 256, 256], None), ("short", [256, 100, 3, 0], None),
                            ("counts", [256, 130, 64, 1], torch.tensor([256, 130, 64, 1], dtype=torch.int32))):
    rows = rows_for(4, valid)
    o1, l1 = run(q, rows, counts, 1)
    o2, l2 = run(q, rows, counts, 3)
    ok, why, worst = tol_pair(o1, o2)
    fin = torch.isfinite(l1)
    lok = torch.equal(fin, torch.isfinite(l2)) and bool(((l1[fin] - l2[fin]).abs() <= 1e-4 * (1 + l1[fin].abs())).all())
    print(f"RESULT attend {name} out_ok={ok} worst={worst:.3g} {why} lse_ok={lok}")
    if name == "short":
        print(f"RESULT empty_row zero={bool((o2[3].float() == 0).all())} lse_inf={bool(torch.isinf(l2[3]).all())}")
# v100 m2: the merge in head-dimension slices (MERGE_BD) = the one-slice merge, bit for bit (the same order per output element);
# v100 m3: the head merge (Basalt's form, the default) = the one-slice merge under the tolerance contract (its sums associate MERGE_SP splits a step),
# with more filled splits than one step holds (32 > MERGE_SP) and a row without keys
rows_m = rows_for(4, [256, 100, 3, 0])
# m3 needs more FILLED splits than one step holds: 4096 keys a row (64 tiles of 64) over 40 splits -> 32 splits with keys (> MERGE_SP)
rows_w = torch.randint(0, cells, (4, 4096), dtype=torch.int32)
for i, n in enumerate([4096, 1500, 3, 0]):
    rows_w[i, n:] = -1
rows_w = rows_w.contiguous()
os.environ["FLLIPER_ML5_SPLIT_MERGE"] = "one"
o_one, l_one = run(q, rows_m, None, 3)
o_one35, l_one35 = run(q, rows_w, None, 40)
os.environ["FLLIPER_ML5_SPLIT_MERGE"] = "slices"
o_sl, l_sl = run(q, rows_m, None, 3)
os.environ["FLLIPER_ML5_SPLIT_MERGE"] = "heads"
o_h35, l_h35 = run(q, rows_w, None, 40)
os.environ.pop("FLLIPER_ML5_SPLIT_MERGE")
print(f"RESULT merge_slices equal={torch.equal(o_one, o_sl) and torch.equal(l_one, l_sl)} bd={sa.MERGE_BD}")
ok_h, why_h, worst_h = tol_pair(o_one35, o_h35)
fin_h = torch.isfinite(l_one35)
lok_h = torch.equal(fin_h, torch.isfinite(l_h35)) and bool(((l_one35[fin_h] - l_h35[fin_h]).abs() <= 1e-4 * (1 + l_one35[fin_h].abs())).all())
print(f"RESULT merge_heads out_ok={ok_h} worst={worst_h:.3g} {why_h} lse_ok={lok_h} form={sa.split_merge_form()} empty_zero={bool((o_h35[3].float() == 0).all())}")
# the split count from the card
print("RESULT splits", sa.rows_splits(4, 1, 2048, 64, 170), sa.rows_splits(32, 1, 2048, 64, 170), sa.rows_splits(4096, 1, 2048, 64, 170),
      sa.rows_splits(4, 1, 50, 64, 170), sa.rows_splits(4, 1, 2048, 64, 1))
# v100: at least SPLIT_MIN_KEYS (64, Basalt's chunk) keys a split -- a 32-key tile (bs1's block_n) no longer makes 64 splits of 2048 keys
os.environ["FLLIPER_ML5_SPLIT_MIN_KEYS"] = "0"
old32 = sa.rows_splits(4, 1, 2048, 32, 170)
os.environ.pop("FLLIPER_ML5_SPLIT_MIN_KEYS")
print("RESULT minkeys", sa.rows_splits(4, 1, 2048, 32, 170), old32, sa.rows_splits(4, 1, 50, 32, 170), sa.rows_splits(32, 1, 2048, 32, 170))
# the scores: tile kernel vs persistent kernel at every position <= the row's
H, D, slots, n_ctx = 8, 64, 900, 640
qi = torch.randn(3, H, D).to(torch.float16)
wi = torch.randn(3, H).float()
keys = torch.randn(slots, D).to(torch.float16)
page = torch.randperm(slots)[:n_ctx].to(torch.int32).contiguous()
pos = torch.tensor([0, 200, 639], dtype=torch.int32)
ref = ds.dsa_index_scores(qi, wi, keys, page, n_ctx, pos=pos)
ok_all = True
for progs in (1, 3, 7):
    ds._SMS.clear()
    orig = ds.persistent_programs
    ds.persistent_programs = lambda rows, n, sms, _p=progs: _p
    got = ds.dsa_index_scores(qi, wi, keys, page, n_ctx, pos=pos, causal_only=True)
    ds.persistent_programs = orig
    for t in range(3):
        n = int(pos[t]) + 1
        if not torch.equal(ref[t, :n], got[t, :n]):
            ok_all = False
print(f"RESULT scores bit_equal={ok_all}")
'''


def _run(mut: str = "") -> str:
    env = dict(os.environ)
    env.update(TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES="", MUT=mut)
    p = subprocess.run([sys.executable, "-c", SCRIPT], capture_output=True, text=True, timeout=600, env=env)
    assert p.returncode == 0, (p.stdout[-2000:], p.stderr[-4000:])
    return p.stdout


@pytest.fixture(scope="module")
def plain() -> str:
    return _run()


def _check_attend(out: str) -> None:
    for name in ("full", "short", "counts"):
        line = [ln for ln in out.splitlines() if ln.startswith(f"RESULT attend {name} ")]
        assert line and "out_ok=True" in line[0] and "lse_ok=True" in line[0], (name, line)


def test_the_split_path_is_the_one_program_kernel_under_the_tolerance_contract(plain):
    _check_attend(plain)
    assert "RESULT empty_row zero=True lse_inf=True" in plain


def test_the_merge_in_head_slices_is_the_one_slice_merge_bit_for_bit(plain):
    assert "RESULT merge_slices equal=True bd=32" in plain, plain[-800:]


def test_the_head_merge_is_the_default_and_the_one_slice_merge_under_the_tolerance_contract(plain):
    line = [ln for ln in plain.splitlines() if ln.startswith("RESULT merge_heads ")]
    assert line and "out_ok=True" in line[0] and "lse_ok=True" in line[0] and "form=heads" in line[0] and "empty_zero=True" in line[0], line


def test_mutant_the_head_merge_reading_only_its_first_split_step_is_caught():
    out = _run("m3_one_split_step")
    line = [ln for ln in out.splitlines() if ln.startswith("RESULT merge_heads ")]
    assert line and "out_ok=False" in line[0], line


def test_the_split_count_comes_from_the_card_and_the_rows(plain):
    line = [ln for ln in plain.splitlines() if ln.startswith("RESULT splits ")][0]
    assert line.split()[2:] == ["32", "11", "1", "1", "1"], line        # 4 rows: 32 tiles; 32 rows: ceil(340/32); a prefill chunk / one tile / no card: 1


def test_a_split_holds_at_least_basalts_64_keys(plain):
    line = [ln for ln in plain.splitlines() if ln.startswith("RESULT minkeys ")][0]
    # bs1's 32-key tile: 32 splits of 64 keys (64 of 32 before, FLLIPER_ML5_SPLIT_MIN_KEYS=0); 50 keys: one split; 32 rows: ceil(340/32) as before
    assert line.split()[2:] == ["32", "64", "1", "11"], line


def _check_scores(out: str) -> None:
    assert "RESULT scores bit_equal=True" in out, out[-800:]


def test_the_persistent_scores_are_the_tile_kernel_bit_for_bit_up_to_each_row(plain):
    _check_scores(plain)


def test_the_mixer_takes_the_persistent_launch_only_for_the_captured_width():
    from flliper.srt.models import mistral_large_5 as m

    src = inspect.getsource(m._mqa_pool_attend)
    assert "causal_only=bool(SDSA_TOPK) and ctx == width, **kkw)" in src                    # v100 p3: width = the page table's
    from flliper.srt.layers.attention.qsa import sparse_attn as sa

    body = inspect.getsource(sa._sparse_attn_rows_int8)
    assert ('splits = 1 if _ROWS_PIN["cfg"] is not None else rows_splits(total_q, num_kv_heads, int(rows.shape[-1]), int(block_n), '
            '_sms(q.device))') in body


def _pin_sequence(ns) -> list:
    """Two calls of ``_sparse_attn_rows_int8`` (from the namespace ``ns``) of a 4-row verify on a 170-SM card, the launchers recorded: one
    without the rows pin, one with it."""
    import torch

    from flliper.srt import formhp_kvint8 as ki

    seen = []
    ns["_launch_int8_rows"] = lambda *a, **k: seen.append("one")
    ns["_launch_int8_rows_split"] = lambda *a, **k: seen.append(("split", a[-1]))
    ns["_sms"] = lambda device: 170
    ns["_ROWS_PREWARM_SIG"] = {"done": True}
    ns["_ROWS_PIN"] = {"cfg": None}
    geo = ki.geometry(1, 256, 16)
    q = torch.zeros(4, 16, 256, dtype=torch.float16)
    kp = torch.zeros(8, 1, int(geo.row_bytes), dtype=torch.uint8)
    rows = torch.zeros(4, 2048, dtype=torch.int32)
    ns["_sparse_attn_rows_int8"](q, kp, kp, rows, 0.1, None, geo, (32, 8, 2))
    ns["_ROWS_PIN"]["cfg"] = (32, 8, 2)
    ns["_sparse_attn_rows_int8"](q, kp, kp, rows, 0.1, None, geo, (32, 8, 2))
    return seen


def _rows_int8_ns(old: str = "", new: str = "") -> dict:
    from flliper.srt.layers.attention.qsa import sparse_attn as sa

    src = textwrap.dedent(inspect.getsource(sa._sparse_attn_rows_int8))
    if old:
        assert src.count(old) == 1
        src = src.replace(old, new)
    ns = dict(sa.__dict__)
    exec(src, ns)
    return ns


def test_a_verify_splits_on_the_card_and_the_rows_pin_keeps_one_program_a_row():
    # 4 rows x 1 K/V head on 170 SMs: min(2048 keys / max(32-key tile, SPLIT_MIN_KEYS 64) = 32, ceil(340 / 4)) = 32 splits (v100: Basalt's
    # 64-key chunks; one 32-key tile a split made 64); under the pin (same bits prefill / verify): one
    assert _pin_sequence(_rows_int8_ns()) == [("split", 32), "one"]


def test_mutant_a_split_under_the_rows_pin_is_caught():
    assert _pin_sequence(_rows_int8_ns('1 if _ROWS_PIN["cfg"] is not None else ', "")) != [("split", 32), "one"]


def test_the_selftests_book_their_largest_tensors(monkeypatch):
    from flliper.kernels.ops.attention import dsa_index_score as ds
    from flliper.srt.layers.attention.qsa import sparse_attn as sa

    monkeypatch.setattr(sa, "_get_rows_config", lambda t: (32, 8, 2) if t <= 8 else (64, 4, 2))
    b = sa.split_attend_selftest_bytes(16, 256, 2048, 16, 170)
    pacc_128 = 128 * sa.rows_splits(128, 1, 2048, 64, 170) * 16 * 256 * 4          # the largest call's partials
    pool = 2 * sa.SELFTEST_POOL_ROWS * 272                                           # the packed K + V rows
    assert b >= pacc_128 + pool
    d = max(ds.SELFTEST_DEPTHS)
    assert ds.persistent_selftest_bytes(4, 128, True, 2048, 170) >= d * 4 + 2 * ds.SELFTEST_ROWS * d * 4   # page + both score rows


def test_mutant_the_merge_without_the_rescale_is_caught():
    with pytest.raises(AssertionError):
        _check_attend(_run("merge_no_rescale"))


def test_mutant_overlapping_splits_are_caught():
    with pytest.raises(AssertionError):
        _check_attend(_run("split_overlap"))


def test_mutant_a_persistent_walk_that_skips_tiles_is_caught():
    with pytest.raises(AssertionError):
        _check_scores(_run("persist_skip"))


def test_mutant_a_split_count_that_ignores_the_card_is_caught(monkeypatch):
    from flliper.srt.layers.attention.qsa import sparse_attn as sa

    src = textwrap.dedent(inspect.getsource(sa.rows_splits))
    old = "    return max(1, min(tiles, want))"
    assert src.count(old) == 1
    ns = dict(sa.__dict__)
    exec(src.replace(old, "    return 1"), ns)
    assert ns["rows_splits"](4, 1, 2048, 64, 170) != 32


def test_the_host_boot_runs_both_selftests_on_the_card_at_the_models_geometry():
    from flliper.srt.models import mistral_large_5 as m

    src = "".join(inspect.getsource(m).split())
    for want in ('with _fvl.scope("ML5 mixer selftest (split attend + persistent index scores)", need / float(1 << 20)):',
                 "_qsa_sa.split_attend_selftest(self.home, int(mixer.heads), int(mixer.hd), topk, _smqa.KV_ROW_ALIGN)",
                 "_dsi.persistent_selftest(self.home, int(mixer.indexer.heads), int(mixer.indexer.dim), fp8, topk=topk)",
                 "topk, fp8 = int(mixer.indexer.topk), bool(_smqa.index_fp8_on())"):
        assert "".join(want.split()) in src, want
    from flliper.kernels.ops.attention import dsa_index_score as ds
    from flliper.srt.layers.attention.qsa import sparse_attn as sa

    assert inspect.signature(sa.split_attend_selftest).parameters["depths"].default == (1024, 65536, 262144, 1048576)
    assert ds.SELFTEST_DEPTHS == (1024, 65536, 262144, 1048576)
    assert inspect.signature(ds.persistent_selftest).parameters["depths"].default == ds.SELFTEST_DEPTHS
