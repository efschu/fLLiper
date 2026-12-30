# SPDX-License-Identifier: Apache-2.0
"""FORMHP-ONE-PIECE for Qwen3.8-Flash-Next: a slot of the state pool (states and convolutions' inputs of all layers) and a request's row of the check (its lists of updates) lie in one piece on pages of their own. A seat of
FORMHP-SEATS is one slot, one row and its part of the K/V ring then, where it was half a pair whose pages hung together. CPU only:

(1) what the plan books, with the model's own shapes: one conversation takes what a server with one seat takes;
(2) the same numbers, bit for bit, through the check, the commit and every copy the pool makes, as in a pool that lies layer by layer (Triton's interpreter, a process of its own);
(3) a window of many rows of one request, likewise."""
from __future__ import annotations

import os
import subprocess
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "layers", "attention")]

import pytest

from flliper.srt import formhp_gdn_state as G
from flliper.srt import formhp_one_piece as O
from flliper.srt import formhp_seats as FS
from flliper.srt import formhp_statecache as S
from flliper.test.ci.ci_register import register_cpu_ci
from test_formhp_gdn_state_1026 import QWEN38_FLASH_NEXT, _sa

register_cpu_ci(est_time=150, suite="base-a-test-cpu")
MIB = 1 << 20


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    for k in (O.ENV, FS.ENV, S.ENV_SPARE, S.ENV_ANCHOR_TOKENS):
        monkeypatch.delenv(k, raising=False)
    for k, v in (("FLLIPER_FORMHP", "1"), ("FLLIPER_PDFLIP_GROUP", "D"), ("FLLIPER_MAMBA_SSM_DTYPE", "float32")):
        monkeypatch.setenv(k, v)


def plan(seats=8, **kw):
    sa = _sa(**{**dict(max_running_requests=seats, cuda_graph_bs_decode=list(range(1, seats + 1)), chunked_prefill_size=16384, enable_linear_replayssm_spec=True, linear_replayssm_cache_len=16), **kw})
    return G.post_from_server_args(sa, "", 1 << 20, QWEN38_FLASH_NEXT, statecache=True)


# ---- (1) the plan ----------------------------------------------------------------------------------------------------------------------
def test_one_conversation_takes_what_a_server_with_one_seat_takes(monkeypatch):
    monkeypatch.setattr(FS, "plan_allows", lambda sa, n: (True, ""))
    post, sc = plan(), plan().statecache
    assert (sc.entry_bytes, sc.row_bytes, sc.seats) == (112 * MIB, 26 * MIB, True)
    assert (sc.hot_slots, sc.zone_floor, sc.track_ids, post.align_slots) == (9, 2, 0, 0), "eight seats and one spare; one seat and the spare stay, the others come one by one"
    zp = FS.zone_plan(8, sc.entry_bytes, sc.granule, track_per_seat=0)
    assert (zp.step, zp.pairs, [zp.seats_for_pairs(m) for m in range(8)]) == (1, 7, list(range(1, 9)))
    away = zp.pairs * (sc.entry_bytes + sc.row_bytes)
    one = plan(seats=1)
    assert one.statecache.zone_floor == 0 and post.total_bytes - away == one.total_bytes == (2 + 2 * 112 + 2 * 26) * MIB, "the first page of nobody's slot, two slots, nobody's row and one row"
    monkeypatch.setenv(O.ENV, "0")
    old = plan()
    assert (old.statecache.entry_bytes, old.statecache.zone_floor, old.statecache.track_ids, old.statecache.hot_slots) == (0, 3, 24, 9)
    assert old.total_bytes - 3 * 2 * 108 * MIB > 2.9 * one.total_bytes, "what one conversation took before"


def test_a_check_that_keeps_every_steps_state_and_a_tree_of_drafts_stay_as_they_were():
    assert plan(enable_linear_replayssm_spec=False).statecache.entry_bytes == 0
    assert plan(speculative_eagle_topk=4).statecache.entry_bytes == 0
    assert plan(enable_linear_replayssm=True).statecache.entry_bytes == 0


# ---- (2), (3) the numbers --------------------------------------------------------------------------------------------------------------
MINE = r'''
import functools, sys
sys.path[:0] = [%(here)r, "."]
from test_formhp_statecache_1029 import FakeDriver
from flliper.srt import formhp_one_piece as O, formhp_statecache as S

PAGE = 1 << 14


def in_one_piece(make):
    """The pool ``make`` builds, born with every slot and row on pages of its own (the driver is a stand-in)."""
    a, b, real, wants = FakeDriver(gran=PAGE), FakeDriver(gran=PAGE), S.born_pool, S.wants_pool

    def born(size, rows, params, steps, device, *, ring=0):
        slot, row = O.entries_of(params, steps, PAGE, ring)
        S._STATE.clear()
        S.wants_pool = lambda n: S.StateCacheGeom(hot_slots=4, granule=PAGE, entry_bytes=slot.bytes, row_bytes=row.bytes, seats=True, zone_floor=2)
        return real(size, rows, params, steps, device, ring=ring, slots_kw=dict(driver=a, as_tensor=a.as_tensor, zone_mapped=True), rows_kw=dict(driver=b, as_tensor=b.as_tensor))

    S.born_pool = born
    try:
        p = make()
    finally:
        S.born_pool, S.wants_pool = real, wants
    c = p.mamba_pool.mamba_cache
    assert not c.temporal.is_contiguous() and not c.replayssm_d.is_contiguous() and c.temporal.stride(1) * 4 == S.one_piece().bytes
    return p


FIELDS = ("temporal", *O.LISTS)


def all_of(p):
    c = p.mamba_pool.mamba_cache
    return {**{n: getattr(c, n) for n in FIELDS if getattr(c, n) is not None}, "conv": c.conv[0], "window": p.mamba_pool._intermediate_conv_window_phys[0]}


def same(a, b, what):
    x, y = all_of(a), all_of(b)
    assert set(x) == set(y), what
    for n in x:
        assert x[n].shape == y[n].shape and torch.equal(x[n], y[n]), (what, n)


def the_check_and_the_commit():
    gen = torch.Generator().manual_seed(1228)
    old, new = pool(True, torch.float16, torch.float32), in_one_piece(lambda: pool(True, torch.float16, torch.float32))
    seed_state(old, gen), copy_state(new, old)
    lay, slots, rows = layers_(gen), torch.tensor(SLOTS, dtype=torch.int32), torch.tensor(ROWS, dtype=torch.int64)
    for step, (last, track) in enumerate((([2, 0], [TRACK, -1]), ([3, 3], [-1, TRACK]), ([-1, 1], [-1, -1]))):
        win = window(gen, torch.float16, 2)
        conv_windows(old, gen)
        new.mamba_pool._intermediate_conv_window_phys[0].copy_(old.mamba_pool._intermediate_conv_window_phys[0])
        a, b = (verify(p, lay, win, slots, rows, 2, ring=True) for p in (old, new))
        assert all(torch.equal(x, y) for x, y in zip(a, b)), step
        for p in (old, new):
            commit(p, slots, rows, torch.tensor(last), torch.tensor(track), torch.tensor([1 if t >= 0 else -1 for t in track]), ring=True)
        same(old, new, f"round {step}")
    gone = [torch.equal(x, y) for x, y in zip(a, b)]
    return old, new


def every_copy(old, new):
    gen = torch.Generator().manual_seed(3)
    for p in (old, new):
        m = p.mamba_pool
        m.copy_from(torch.tensor([1, 3]), torch.tensor([2, 6]))
        m.copy_from_inplace([2], [4])
        m.clear_slots(torch.tensor([3]))
        m.import_state_blob(3, m.export_state_blob(6))
        m.load_cpu_copy(m.get_cpu_copy(torch.tensor([1, 5])), torch.tensor([4, 2]))
    same(old, new, "copies")
    assert bool(new.mamba_pool.mamba_cache.temporal.any())
    for keep in (3, 0):
        for p in (old, new):
            p.mamba_pool.reset_state(keep)
        same(old, new, f"reset, {keep} kept")
    assert not bool(S._STATE["raw"].any()) and not bool(new.mamba_pool.mamba_cache.temporal.any())


def a_window_of_many_rows():
    from flliper.srt.layers.attention.fla import gdn_wide_verify as W

    global STEPS, L
    was, (STEPS, L) = (STEPS, L), (32, 32)
    gen = torch.Generator().manual_seed(5)
    old, new = pool(True, torch.float16, torch.float32), in_one_piece(lambda: pool(True, torch.float16, torch.float32))
    seed_state(old, gen), copy_state(new, old)
    w, n = 20, 2
    x, a, b = torch.randn(n * w, CONV_DIM, generator=gen).half(), torch.randn(n * w, HV, generator=gen).half(), torch.randn(n * w, HV, generator=gen).half()
    for li in range(2):
        layer = SimpleNamespace(num_k_heads=H, head_k_dim=K, num_v_heads=HV, head_v_dim=V, bias=None, activation="silu", conv_weights=torch.randn(CONV_DIM, 4, generator=gen).half(),
                                A_log=torch.randn(HV, generator=gen), dt_bias=torch.randn(HV, generator=gen))
        got = []
        for p in (old, new):
            c = p.mamba2_layer_cache(LAYERS[li])
            got.append(W.run(layer, x, a, b, c.conv[0], c, p.mamba_pool._intermediate_conv_window_phys[0][li], torch.tensor([1, 0]), torch.tensor([3, 1]), torch.tensor([2, 4]), p.mamba_pool.replayssm_cache_base, w))
        assert got[0] is not None and got[1] is not None, "both layouts go through the kernels of the wide window"
        assert torch.equal(*got) and bool(got[0].any())
    same(old, new, "wide")
    STEPS, L = was


pools = the_check_and_the_commit()
print("PIECE check")
every_copy(*pools)
print("PIECE copies")
a_window_of_many_rows()
print("PIECE wide")
'''


def interpreted(change=lambda code: code):
    pytest.importorskip("triton")
    from test_replayssm_spec_route_s3 import _WORKER

    helpers = _WORKER.split("\nres = {}\n")[0]
    code = change(helpers + "\n" + MINE % {"here": HERE})
    r = subprocess.run([sys.executable, "-c", code], env=dict(os.environ, TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES=""), capture_output=True, text=True, timeout=1500)
    return (r.stdout or "") + (r.stderr or "")


def test_the_same_numbers_bit_for_bit():
    out = interpreted()
    assert [w for w in ("check", "copies", "wide") if f"PIECE {w}" not in out] == [], out[-3500:]
