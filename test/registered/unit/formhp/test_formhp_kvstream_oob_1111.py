# SPDX-License-Identifier: Apache-2.0
"""formhp-kvs-oob-1111 (APPEND-OOB instrument): append_kernel names a bad out_cache_loc cell instead of dying as Xid 13.

hf6s: ``formhp_kvs::append_kernel`` wrote host_v at loc[7] = 54 849 536 into a pool of 2 097 216 rows. The kernel
checks a row against the pool limit (n_blocks * CELLS_PER_BLOCK) now: an out-of-limit row is NOT written and NOT pushed,
it is counted in ctl[35] and the FIRST case names itself in ctl[36] (token position t) / ctl[37] (row), guarded by the
winner-add on ctl[38] under __threadfence. The instrument only shows the named defect line -- the cause is fixed at its
source afterwards; nothing here refuses or waits. CPU only: the host simulation (build_sim) drives the REAL kernels.

Pinned:
  * a valid append is byte-equal to the old path (same writes, same ring pushes, counters 0);
  * rows AT the limit (row == pool_rows) and far above it are discarded: no write, no push, counted twice, first case = smaller t;
  * loc == -1 stays exactly as before (no count, no write, no push);
  * the periodic FORMHP-KVSTREAM line carries " | APPEND-OOB n=... first: layer= t= row= row%64= row/64= pool_rows=" and the
    FIRST such line logs at ERROR once; without a case the line is byte-equal to before;
  * reset(force=True) zeroes ctl[35..38] and keeps the live-ring word ctl[34];
  * the ABI mirror: CTL_INTS == the sim library's kCtlInts == 39 (counters fill out[0..18]);
  * append_oob_context: None without a case; one host-only line with (rid, req_pool_idx, kv_committed_len, kv_allocated_len, seat>=7).
"""

from __future__ import annotations

import logging
import os
from types import SimpleNamespace

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

ROWS = 64            # pool rows of the test layer (limit == ROWS: row ROWS itself is already out)
RB = 512             # one K cell: 2 heads x 256 fp8
SLOTS = 2048         # ring slots (> RT so set_live_slots has a real value to set)


@pytest.fixture(scope="module")
def ks():
    from flliper.srt import formhp_kvstream as m

    return m


def _fill(rows, rb, seed):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, 256, (rows, rb), dtype=torch.uint8, generator=g)


def make_layer(ks, rows=ROWS, rb=RB, seed=1):
    hk, hv = _fill(rows, rb, seed), _fill(rows, rb, seed + 1)
    ak, av = torch.zeros(SLOTS * 4, rb, dtype=torch.uint8), torch.zeros(SLOTS * 4, rb, dtype=torch.uint8)
    return ks.LayerStream(hk, hv, ak, av, SLOTS), hk, hv


def _ring_tails(layer):
    c = layer.ctl
    return int(c[14]) + (int(c[15]) << 32), int(c[16]) + (int(c[17]) << 32)


def _mk_pool(ks):
    ks._reset_for_tests()
    ks.configure(8, 2051)
    return ks.pool_class()(size=60, page_size=4, dtype=torch.float16, head_num=2, head_dim=256, layer_num=2, device="cpu", enable_memory_saver=False)


# ---------------------------------------------------------------- a) the valid path stays byte-equal
def test_valid_append_is_the_old_path_and_counts_nothing(ks):
    layer, hk, _hv = make_layer(ks)
    ks_src = _fill(3, RB, 7)
    vs_src = _fill(3, RB, 8)
    hk0 = hk.clone()
    head0, tail0 = _ring_tails(layer)
    layer.append(torch.tensor([5, 6, 7], dtype=torch.int32), ks_src, vs_src)
    assert torch.equal(hk[5], ks_src[0]) and torch.equal(hk[6], ks_src[1]) and torch.equal(hk[7], ks_src[2])
    assert torch.equal(hk[:5], hk0[:5])                                 # rows outside the ask stand untouched
    c = layer.counters()
    assert c["append_oob"] == 0 and c["oob_first"] == 0
    assert int(layer.ctl[35]) == 0 and int(layer.ctl[36]) == 0 and int(layer.ctl[37]) == 0 and int(layer.ctl[38]) == 0
    head1, tail1 = _ring_tails(layer)
    assert tail1 == tail0 + 3                                           # one push per valid row, nothing more
    assert head1 == head0


# ---------------------------------------------------------------- b) rows at / above the limit: counted once each, first case named
def test_limit_and_far_rows_are_discarded_and_named(ks):
    layer, hk, hv = make_layer(ks)
    ks_src = _fill(8, RB, 11)
    vs_src = _fill(8, RB, 12)
    hk0, hv0 = hk.clone(), hv.clone()
    loc = torch.tensor([3, ROWS, 1, 2, 54_849_536, 9, 10, 11], dtype=torch.int32)   # loc[1] on the border, loc[4] far above
    head0, tail0 = _ring_tails(layer)
    layer.append(loc, ks_src, vs_src)
    c = layer.counters()
    assert c["append_oob"] == 2
    assert c["oob_first"] >= 1
    assert int(layer.ctl[36]) == 1 and int(layer.ctl[37]) == ROWS                    # the FIRST case: the smaller t (sequential sim)
    for r, i in ((3, 0), (1, 2), (2, 3), (9, 5), (10, 6), (11, 7)):                  # every valid row landed (src index = t):
        assert torch.equal(hk[r], ks_src[i]) and torch.equal(hv[r], vs_src[i])
    assert torch.equal(hk[0], hk0[0]) and torch.equal(hk[4], hk0[4])                # rows outside the ask stay untouched
    head1, tail1 = _ring_tails(layer)
    assert tail1 == tail0 + 6                                                         # the two discarded rows pushed NOTHING


# ---------------------------------------------------------------- c) -1 keeps its old shape
def test_negative_loc_stays_a_plain_skip(ks):
    layer, hk, hv = make_layer(ks)
    ks_src = _fill(2, RB, 21)
    vs_src = _fill(2, RB, 22)
    hk0 = hk.clone()
    head0, tail0 = _ring_tails(layer)
    layer.append(torch.tensor([-1, 4], dtype=torch.int32), ks_src, vs_src)
    c = layer.counters()
    assert c["append_oob"] == 0 and int(layer.ctl[38]) == 0                           # -1 never counts
    assert torch.equal(hk[:4], hk0[:4]) and torch.equal(hk[4], ks_src[1])
    head1, tail1 = _ring_tails(layer)
    assert tail1 == tail0 + 1                                                         # only the valid row pushed


# ---------------------------------------------------------------- d) the named line: ERROR once, suffix in every periodic line
def test_counters_line_names_the_case_and_errors_once(ks, caplog):
    pool = _mk_pool(ks)
    try:
        rows = torch.tensor([[4, 5, 6, 7]], dtype=torch.int32)
        pool.layer_streams[0].resolve(rows)                                            # calls>0: a line exists at all
        line = pool.counters_line()
        assert line is not None and "| APPEND-OOB" not in line                         # without a case: byte-equal to before
        pool.layer_streams[0].append(torch.tensor([8, ROWS], dtype=torch.int32),
                                      _fill(2, RB, 31), _fill(2, RB, 32))              # one row past the limit
        with caplog.at_level(logging.ERROR):
            second = pool.counters_line()
        assert "| APPEND-OOB n=1 first: layer=0 t=1 row=64 row%64=0 row/64=1 pool_rows=64" in second
        errs = [r.getMessage() for r in caplog.records if "APPEND-OOB" in r.getMessage()]
        assert len(errs) == 1 and errs[0].startswith("FORMHP-KVSTREAM")
        third = pool.counters_line()                                                   # later lines carry the suffix, no second ERROR
        assert "| APPEND-OOB" in third
        assert len([r.getMessage() for r in caplog.records if "APPEND-OOB" in r.getMessage()]) == 1
    finally:
        ks._reset_for_tests()


# ---------------------------------------------------------------- e) reset zeroes the four words, the live ring stays
def test_reset_clears_the_case_words_and_keeps_the_live_ring(ks):
    layer, _hk, _hv = make_layer(ks)
    layer.append(torch.tensor([ROWS + 3], dtype=torch.int32), _fill(1, RB, 41), _fill(1, RB, 42))
    assert layer.counters()["append_oob"] == 1 and int(layer.ctl[38]) == 1
    assert layer.set_live_slots(SLOTS // 2) >= 0
    assert int(layer.ctl[34]) == SLOTS // 2                                            # kCtlLive: configuration
    layer.reset(force=True)
    c = layer.counters()
    assert c["append_oob"] == 0 and int(layer.ctl[36]) == 0 and int(layer.ctl[37]) == 0 and int(layer.ctl[38]) == 0
    assert int(layer.ctl[34]) == SLOTS // 2                                            # the live ring survives the reset


# ---------------------------------------------------------------- f) the ABI mirror
def test_abi_mirrors_k_ctl_ints_48(ks):
    assert ks.CTL_INTS == 48                                                             # 39 + the running call's own words (v100-1224)
    S = ks.sim_lib()
    ks._abi_check(S, "formhp_kvs_sim_abi")          # drift raises: sizeof(Map), sizeof(Runs), RT and kCtlInts from the built sim
    u64 = __import__("ctypes").c_uint64
    buf = (u64 * 4)()
    S.formhp_kvs_sim_abi(buf, 4)
    assert int(buf[3]) == ks.CTL_INTS == 48


# ---------------------------------------------------------------- g) the RUN-end context line is pure host work
def _stash(count=1, last_n=0, t=1, row=ROWS):
    return {"count": count, "layer": 0, "t": t, "row": row, "pool_rows": ROWS, "last_n": last_n}


def _req(**kw):
    return SimpleNamespace(**kw)


def test_append_oob_context_none_without_a_case(ks):
    ks._reset_for_tests()
    ks._OOB_STASH = None
    assert ks.append_oob_context([_req(rid="a", req_pool_idx=3, kv_committed_len=10, kv_allocated_len=16)]) is None


def test_context_fires_only_while_the_counter_rises(ks):
    """Point 1: one line per NEW case; a later RUN-end without a new case stays quiet (and cannot age the names)."""
    ks._reset_for_tests()
    ks._OOB_STASH = _stash(count=1, last_n=0)
    reqs = [_req(rid="r7", req_pool_idx=7, kv_committed_len=64, kv_allocated_len=72)]
    line = ks.append_oob_context(reqs)
    assert line is not None and "n=1 new=1" in line
    assert ks.append_oob_context(reqs) is None                    # nothing new since the line: quiet again
    ks._OOB_STASH["count"] = 3                                    # a second case lands (append counted again)
    later = ks.append_oob_context([_req(rid="r9", req_pool_idx=9, kv_committed_len=8, kv_allocated_len=8)])
    assert later is not None and "n=3 new=2" in later and "r9" in later and "r7" not in later
    ks._OOB_STASH = None


def test_zero_pool_index_stays_zero(ks):
    """Point 2: req_pool_idx 0 (and 0-lengths) print as 0 -- only a missing value is -1."""
    ks._reset_for_tests()
    ks._OOB_STASH = _stash()
    line = ks.append_oob_context([_req(rid="z", req_pool_idx=0, kv_committed_len=0, kv_allocated_len=0)])
    assert "('z', 0, 0, 0, False)" in line
    assert "row>=7" in line and "src=pool_idx" in line
    ks._OOB_STASH = _stash()
    line2 = ks.append_oob_context([SimpleNamespace(rid="m")])    # attributes absent -> -1
    assert "('m', -1, -1, -1, False)" in line2
    ks._OOB_STASH = None


def test_seat_hint_names_its_field_and_the_source(ks):
    """Point 3: with a real seat hint the field is seat_row>=7/src=seat; without it row>=7/src=pool_idx."""
    ks._reset_for_tests()
    ks._OOB_STASH = _stash()
    a = ks.append_oob_context([_req(rid="s", req_pool_idx=2, kv_committed_len=4, kv_allocated_len=4, seat_row=9)])
    assert "seat_row>=7:" in a and "src=seat" in a and "('s', 2, 4, 4, True)" in a
    ks._OOB_STASH = _stash()
    pool = SimpleNamespace(seat_row_of=lambda rpi: 7 + int(rpi))
    b = ks.append_oob_context([SimpleNamespace(rid="p", req_pool_idx=0, kv_committed_len=1, kv_allocated_len=1)], pool)
    assert "seat_row>=7:" in b and "src=seat" in b and "('p', 0, 1, 1, True)" in b    # hint wins over the idx
    ks._OOB_STASH = _stash()
    c = ks.append_oob_context([SimpleNamespace(rid="q", req_pool_idx=7, kv_committed_len=1, kv_allocated_len=1)],
                              SimpleNamespace(seat_row_of=lambda rpi: (_ for _ in ()).throw(RuntimeError("no host map"))))
    assert "seat_row>=7:" not in c and " row>=7:" in c and "src=pool_idx" in c       # broken hint -> honest idx field
    assert "not proven to be the writer" in c                                        # context, never a proof claim
    ks._OOB_STASH = None


# ---------------------------------------------------------------- h) the limit edge stays the OLD edge (O5/O6)
def test_padding_row_zero_is_written_and_pushed_like_any_row(ks):
    """O5: row 0 is the pool's padding slot but a VALID row -- the old path wrote and pushed it; the new guard only
    fires at/above the limit, never at row 0."""
    layer, hk, hv = make_layer(ks)
    ks_src = _fill(2, RB, 51)
    vs_src = _fill(2, RB, 52)
    hk0 = hk.clone()
    assert not torch.equal(hk[0], ks_src[0])                      # the layer's own fill differs from the append bytes
    head0, tail0 = _ring_tails(layer)
    layer.append(torch.tensor([0, 5], dtype=torch.int32), ks_src, vs_src)
    assert torch.equal(hk[0], ks_src[0]) and torch.equal(hv[0], vs_src[0])   # row 0 written like any other row
    assert torch.equal(hk[5], ks_src[1]) and hk[1] is not None and torch.equal(hk[1], hk0[1])
    head1, tail1 = _ring_tails(layer)
    assert tail1 == tail0 + 2                                     # and pushed: two entries, row 0 included
    assert layer.counters()["append_oob"] == 0


def test_last_valid_row_and_the_middle_are_inside_the_limit(ks):
    """O6: the limit is n_blocks * CELLS_PER_BLOCK -- rows BETWEEN half-the-limit and the limit (middle row ROWS//2+1,
    last valid row ROWS-1) are INSIDE and keep the old write+push shape."""
    layer, hk, hv = make_layer(ks)
    ks_src = _fill(2, RB, 61)
    vs_src = _fill(2, RB, 62)
    hk0 = hk.clone()
    head0, tail0 = _ring_tails(layer)
    mid, last = ROWS // 2 + 1, ROWS - 1                           # 33 and 63: above half (32), below the limit (64)
    layer.append(torch.tensor([mid, last], dtype=torch.int32), ks_src, vs_src)
    assert torch.equal(hk[mid], ks_src[0]) and torch.equal(hv[mid], vs_src[0])
    assert torch.equal(hk[last], ks_src[1]) and torch.equal(hv[last], vs_src[1])
    assert torch.equal(hk[mid - 1], hk0[mid - 1])                 # untouched rows stand
    head1, tail1 = _ring_tails(layer)
    assert tail1 == tail0 + 2
    c = layer.counters()
    assert c["append_oob"] == 0 and int(layer.ctl[38]) == 0       # these rows are NOT an APPEND-OOB case


def test_counters_read_updates_the_stash_count_and_never_resets_last_n(ks):
    """The monitor's read feeds the RUN-end line: ``count`` follows the summed append_oob word, ``last_n`` (moved only by a printed line) survives the read."""
    ks._reset_for_tests()
    ks._OOB_STASH = None
    pool = object.__new__(ks._pool_class())
    state = {"n": 2}
    base = {"misses": 0, "lookups": 0, "calls": 1, "overflow": 0, "max_need": 0, "bad_ids": 0, "ring_drops": 0, "refreshed": 0, "invalidated": 0, "max_set": 1,
            "misses_new": 0, "misses_evicted": 0, "resolve_ns": 0, "copy_ns": 0, "wset_sum": 0, "oob_t": 4, "oob_row": 77, "oob_first": 1}
    ls = SimpleNamespace(layer=3, n_blocks=16, counters_async=lambda: dict(base, append_oob=state["n"]))
    pool.layer_streams = [ls]
    pool.counters_read()
    assert ks._OOB_STASH["count"] == 2 and ks._OOB_STASH["last_n"] == 0 and (ks._OOB_STASH["layer"], ks._OOB_STASH["t"], ks._OOB_STASH["row"]) == (3, 4, 77)
    assert ks.append_oob_context([SimpleNamespace(rid="a", req_pool_idx=1)]) is not None and ks._OOB_STASH["last_n"] == 2
    state["n"] = 5
    pool.counters_read()
    assert ks._OOB_STASH["count"] == 5 and ks._OOB_STASH["last_n"] == 2, "the read raises the count and leaves last_n alone"
    assert "n=5 new=3" in ks.append_oob_context([SimpleNamespace(rid="b", req_pool_idx=2)])
    ks._OOB_STASH = None
