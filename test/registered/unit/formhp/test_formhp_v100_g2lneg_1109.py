# SPDX-License-Identifier: Apache-2.0
"""v100-g2l-neg-1109: a routed expert id < 0 (adaptive-K: every non-verified verify row is shipped as ids32 = -1, w = 0, to ALL peers) is a FOREIGN lane
on the V100, never a read of ``g2l[-1]``. CPU only; the Triton pack kernel runs in the Triton interpreter (TRITON_INTERPRET=1).

Commit 1: the Triton pack ``_v100_decode_pack`` (the decode-graph path). The route kernels already guard (``okid``). The CUDA W13 / W2 kernels
read only the already-local ids of the pack output (``expert >= 0 && expert < kExperts``).
The poison: g2l is handed in as a VIEW of a larger buffer whose element in front of it holds a VALID local slot, so an unguarded ``g2l[-1]`` read
turns the -1 lane into a (wrong) valid lane; a guarded kernel never reads it.
"""
from __future__ import annotations

import importlib.util
import inspect
import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt.layers.moe import formhp_v100_experts as X  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

K, H, NS = X.K, X.H, X.NSH
E = 16
POISON_SLOT = 5   # the g2l element in front of the table: a VALID local slot


def _g2l(held):
    """g2l view [E] whose element at index -1 (the 4 bytes in front) is POISON_SLOT; ``held`` = {global expert: local slot}."""
    big = torch.full((E + 1,), -1, dtype=torch.int32)
    big[0] = POISON_SLOT
    for e, s in held.items():
        big[1 + e] = s
    return big[1:]


def _ref(ids, w, g2l, T):
    """numpy re-statement of the pack: valid = id >= 0 and g2l[id] >= 0; packed to the front per token / shard, groups of K."""
    G = T * NS
    out_ids = np.full(G * K, -1, np.int32)
    out_w = np.zeros(G * K, np.float32)
    gmeta = np.zeros((T, 2), np.int32)
    gstart = 0
    for t in range(T):
        pos = 0
        for c in range(K * NS):
            j, sh = c // NS, c % NS
            gid = int(ids[t, j])
            loc = int(g2l[gid]) if gid >= 0 else -1
            if loc >= 0:
                d = (gstart + pos // K) * K + pos % K
                out_ids[d] = loc * NS + sh
                out_w[d] = w[t, j]
                pos += 1
        g = (pos + K - 1) // K
        gmeta[t] = (gstart, g)
        gstart += g
    return out_ids, out_w, gmeta


def _run(kernel, ids, w, g2l):
    T = ids.shape[0]
    G = T * NS
    tp = max(16, 1 << (T - 1).bit_length())
    fb = max(1024, 1 << (G * K - 1).bit_length())
    h = torch.randn(T, H).to(torch.bfloat16)
    out_ids = torch.full((G * K,), 7, dtype=torch.int32)
    out_w = torch.full((G * K,), 7.0, dtype=torch.float32)
    out_x = torch.zeros(G, H, dtype=torch.float16)
    gmeta = torch.zeros(T, 2, dtype=torch.int32)
    kernel[(G,)](ids, w, g2l, h, out_ids, out_w, out_x, gmeta, T, TP=tp, KK=K, NS=NS, CP=64, HH=H, HB=4096, FB=fb)
    return out_ids.numpy(), out_w.numpy(), gmeta.numpy()


def _window():
    """3 tokens: token 0 all real ids (some held), token 1 all -1 (a masked adaptive-K row), token 2 mixed with -1 lanes."""
    torch.manual_seed(1)
    held = {2: 0, 3: 1, 9: 2, 11: 3}
    ids = torch.full((3, K), -1, dtype=torch.int32)
    pat0 = ([2, 3, 4, 9, 1, 0, 11, 15] * 3)[:K]
    pat2 = ([3, -1, 9, -1, -1, 2, -1, 11] * 3)[:K]
    ids[0, :] = torch.tensor(pat0, dtype=torch.int32)
    ids[2, :] = torch.tensor(pat2, dtype=torch.int32)
    w = torch.rand(3, K)
    w[1] = 0.0
    return held, ids, w


def test_negative_ids_are_foreign_lanes_and_g2l_minus_one_is_never_read():
    held, ids, w = _window()
    g2l = _g2l(held)
    oi, ow, gm = _run(X._v100_decode_pack, ids, w, g2l)
    ri, rw, rg = _ref(ids.numpy(), w.numpy(), g2l.numpy(), 3)
    assert (oi == ri).all() and np.allclose(ow, rw) and (gm == rg).all(), (oi, ri)
    assert (gm[1] == (gm[1][0], 0)).all()          # the all -1 token owns no group at all
    # no lane of the -1 ids became valid through the poisoned slot: every packed local id comes from a held expert
    held_slots = {s for s in held.values()}
    assert {int(v) // NS for v in oi if v >= 0} <= held_slots
    assert POISON_SLOT not in {int(v) // NS for v in oi if v >= 0}


def test_all_minus_one_window_packs_nothing():
    ids = torch.full((4, K), -1, dtype=torch.int32)
    w = torch.zeros(4, K)
    oi, ow, gm = _run(X._v100_decode_pack, ids, w, _g2l({0: 0, 1: 1}))
    assert (oi == -1).all() and (ow == 0).all() and (gm[:, 1] == 0).all()


def test_source_pin_guard_before_the_g2l_load():
    src = inspect.getsource(getattr(X._v100_decode_pack, "fn", X._v100_decode_pack))
    assert "okid = m & (gid >= 0)" in src
    assert "tl.load(g2l_ptr + gid, mask=okid, other=-1)" in src
    assert "valid = okid & (loc >= 0)" in src
    assert "mask=m, other=-1)" not in src


def _mutant_kernel(tmp_path, name, subst):
    src = inspect.getsource(getattr(X._v100_decode_pack, "fn", X._v100_decode_pack))
    for a, b in subst:
        assert a in src, a
        src = src.replace(a, b)
    f = tmp_path / f"{name}.py"
    f.write_text("import triton\nimport triton.language as tl\n\n\n" + src)
    spec = importlib.util.spec_from_file_location(name, str(f))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod._v100_decode_pack


def test_mutant_without_the_guard_is_caught(tmp_path):
    """The old kernel (load masked by m only): the -1 lanes read the poisoned g2l[-1] and pack as valid -> the same window goes RED."""
    mut = _mutant_kernel(tmp_path, "mut_noguard",
                         [("    okid = m & (gid >= 0)\n", ""), ("mask=okid, other=-1)", "mask=m, other=-1)"), ("valid = okid & (loc >= 0)", "valid = m & (loc >= 0)")])
    held, ids, w = _window()
    g2l = _g2l(held)
    oi, ow, gm = _run(mut, ids, w, g2l)
    ri, rw, rg = _ref(ids.numpy(), w.numpy(), g2l.numpy(), 3)
    assert not ((oi == ri).all() and (gm == rg).all()), "mutant (no id<0 guard) must differ from the reference"


def test_mutant_guard_on_the_valid_only_still_reads_g2l_minus_one(tmp_path):
    """Half a guard (valid masked, the load not) reads g2l[-1] but packs correctly: the source pin catches it, the result alone would not."""
    mut = _mutant_kernel(tmp_path, "mut_halfguard", [("mask=okid, other=-1)", "mask=m, other=-1)")])
    src = inspect.getsource(getattr(mut, "fn", mut))
    assert "tl.load(g2l_ptr + gid, mask=okid, other=-1)" not in src
