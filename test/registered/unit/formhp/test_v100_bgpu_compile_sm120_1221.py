"""v100:
the kernels of this line compiled for sm_120
(the 5090 that runs the draft head, the draft ring and the SDSA attention) WITHOUT a GPU (``flliper.test.triton_compile_check``: the
wrappers' launches recorded on CPU tensors of the model's dtypes, each compiled by ``triton.compile``):

  * 3a / 3b: the draft head's screen + the parallel rescore (and the one-program rescore) + the pick -- x bf16 [1 / 4 / 8 rows, 3072], the MXFP8 codes
    and swizzled scales uint8, 65 792 subset ids int64, the 2-bit copy (levels uint8, scales fp16);
  * 2b: the draft ring's split kernel and its merge, sliced and one-program -- Mistral Large 5's bf16 1 x 256 cells, GQA 16, W 32768;
  * m2 / m3: the SDSA split attention's split kernel and its merges (m3's head merge, the default; m2's head-dim slices; the one-slice
    merge) -- q bf16, the int8 packed pools, int32 rows, with and without counts, decode / verify / draft row counts.
Boot b50c3cb75f died on a dtype only the compiler checks (tl.exp of a bf16 load) after the interpreter tests had passed.
"""
import os
import subprocess
import sys

import pytest

CODE = r'''
import os, types, torch
from flliper.test import triton_compile_check as tcc
from flliper.srt.models import ml5_mxfp8 as X
from flliper.srt.speculative import formhp_mtp_draft_vocab as dv
from flliper.srt.speculative import formhp_mtp_ring as mr
from flliper.srt.layers.attention.qsa import sparse_attn as SA
from flliper.srt import formhp_kvint8 as KI
launches = []
# 3a: the screen + rescore at the release's subset (65 792 ids) and hidden 3072
# (3a again at the shipped list's length, 94 528: its rows are kept by 128, another variant of the pick and of the one-program rescore)
H, NV, V = 3072, 65792, 100000
mx = types.SimpleNamespace(codes=torch.empty(V, H, dtype=torch.uint8), sw=torch.empty(X.swizzled_bytes(V, H), dtype=torch.uint8))
for rows, NV in ((1, 65792), (4, 65792), (8, 65792), (16, 65792), (1, 94528), (8, 94528)):
    ids = torch.arange(NV, dtype=torch.int64)
    lv, sc = torch.empty(NV, H // 4, dtype=torch.uint8), torch.empty(NV, H // 32, dtype=torch.float16)
    for res in ("par", "one"):
        for scr in ("q8", "fp16"):                     # 3c: the q8 dp4a screen (the default) and the fp16 tl.dot screen
            os.environ["FLLIPER_ML5_DVOCAB_SCREEN_KERNEL"] = scr
            with tcc.capture(dv, "_dvocab_screen_kernel") as r1, tcc.capture(dv, "_dvocab_rescore_par_kernel") as r2, \
                    tcc.capture(dv, "_dvocab_rescore_mx_kernel") as r3, tcc.capture(dv, "_dvocab_pick_kernel") as r5, \
                    tcc.capture(dv, "_q8_rows_kernel") as r6, tcc.capture(dv, "_dvocab_screen_q8_kernel") as r7:
                x = torch.zeros(rows, H, dtype=torch.bfloat16)
                try:
                    dv.subset_logits_screen(x, mx, ids, lv, sc, rescore=res)
                except RuntimeError:
                    pass    # torch's ops after a recorded launch read the recorder's unwritten outputs -- the launches are recorded
            assert len(r1) + len(r7) == 1 and len(r6) == len(r7) and len(r2) + len(r3) == 1 and len(r5) == len(r2), \
                (scr, res, len(r1), len(r7), len(r6), len(r2), len(r3), len(r5))
            assert [ln.kwargs["KP"] for ln in r5] + [ln.kwargs["NC"] for ln in r3] == [{65792: 64, 94528: 128}[NV]], (NV, res)
            launches += r1 + r2 + r3 + r5 + r6 + r7
os.environ.pop("FLLIPER_ML5_DVOCAB_SCREEN_KERNEL", None)
# 2b: the ring's split + merge, Mistral Large 5's form
geo = mr.geometry(1, 32768, 2, kv_heads=1, head_dim=256, fmt="bf16")
ring = mr.MtpDraftRing(geo)
for rows in (1, 4, 8):
    for merge in ("sliced", "one"):
        os.environ["FLLIPER_FORMHP_MTP_RING_MERGE"] = merge
        with tcc.capture(mr, "_ring_attn_split_kernel") as r1, tcc.capture(mr, "_ring_merge_kernel") as r2:
            q = torch.zeros(rows, 16, 256, dtype=torch.bfloat16)
            os.environ["TRITON_INTERPRET"] = "1"    # only the wrapper's path choice (CPU tensors take the kernel path); the kernels are recorders
            try:
                mr.window_attention(q, ring, torch.zeros(rows, dtype=torch.int64), torch.full((rows,), 100, dtype=torch.int64))
            finally:
                os.environ.pop("TRITON_INTERPRET", None)
        assert len(r1) == 1 and len(r2) == 1, (len(r1), len(r2))
        launches += r1 + r2
os.environ.pop("FLLIPER_FORMHP_MTP_RING_MERGE", None)
# m2: the SDSA split attention + its sliced merge (q bf16, int8 packed pools, int32 rows), heads 16 / head_dim 256 and 32 / 128
SA._sms = lambda device: 170
SA._device_arch = lambda: 120      # the 5090's rows table (no GPU here)
for heads, hd in ((16, 256), (32, 128)):
    g = KI.geometry(1, hd, 16)
    kp = KI.pack_rows(torch.zeros(64, 1, hd, dtype=torch.bfloat16), 1, hd, align=16)
    vp = KI.pack_rows(torch.zeros(64, 1, hd, dtype=torch.bfloat16), 1, hd, align=16)
    for t in (1, 4, 8, 32):
        q = torch.zeros(t, heads, hd, dtype=torch.bfloat16)
        rows_ = torch.zeros(t, 2048, dtype=torch.int32)
        for counts in (None, torch.full((t,), 2048, dtype=torch.int32)):
            for form in ("heads", "slices", "one"):       # m3 (the default), m2, the one-slice merge
                os.environ["FLLIPER_ML5_SPLIT_MERGE"] = form
                with tcc.capture(SA, "_sparse_attn_rows_int8_split_fwd") as r1, tcc.capture(SA, "_sparse_attn_rows_merge") as r2, \
                        tcc.capture(SA, "_sparse_attn_rows_int8_fwd") as r3, tcc.capture(SA, "_sparse_attn_rows_merge_heads") as r4:
                    SA._sparse_attn_rows_int8(q, kp, vp, rows_, hd ** -0.5, counts, g, SA._get_rows_config(t))
                launches += r1 + r2 + r3 + r4
os.environ.pop("FLLIPER_ML5_SPLIT_MERGE", None)
names = sorted({ln.fn.__name__ for ln in launches})
res = tcc.compile_all(launches, cc=120)
bad = [(k, e) for k, e in res if e]
print("KERNELS", names)
print("COMPILED", len(res), "BAD", len(bad))
for k, e in bad[:6]:
    print("BAD", k[:200], "|", e[:300])
need = {"_dvocab_screen_kernel", "_dvocab_screen_q8_kernel", "_q8_rows_kernel", "_dvocab_rescore_par_kernel", "_dvocab_rescore_mx_kernel",
        "_dvocab_pick_kernel", "_ring_attn_split_kernel",
        "_ring_merge_kernel",
        "_sparse_attn_rows_int8_split_fwd", "_sparse_attn_rows_merge", "_sparse_attn_rows_merge_heads"}
assert need <= set(names), f"not recorded: {need - set(names)}"
assert not bad, f"{len(bad)} of {len(res)} variants do not compile for sm_120"
print("BGPU-COMPILE OK", len(res))
'''


def test_the_lines_kernels_compile_for_sm120_with_the_models_dtypes():
    pytest.importorskip("triton")
    env = {k: v for k, v in os.environ.items() if k not in ("TRITON_INTERPRET", "FLLIPER_FORMHP_MTP_RING_MERGE", "FLLIPER_ML5_DVOCAB_RESCORE",
                                                             "FLLIPER_ML5_SPLIT_MERGE", "FLLIPER_ML5_DVOCAB_PICK",
                                                             "FLLIPER_ML5_DVOCAB_SCREEN_KERNEL")}
    env["CUDA_VISIBLE_DEVICES"] = ""
    r = subprocess.run([sys.executable, "-c", CODE], env=env, capture_output=True, text=True, timeout=1700)
    out = (r.stdout or "") + (r.stderr or "")
    if "No module named 'triton.backends.nvidia'" in out:
        pytest.skip("no NVIDIA Triton backend in this environment")
    assert r.returncode == 0 and "BGPU-COMPILE OK" in r.stdout, out[-4000:]
