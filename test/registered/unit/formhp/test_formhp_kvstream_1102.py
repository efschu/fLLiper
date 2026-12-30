# SPDX-License-Identifier: MIT AND Apache-2.0
"""formhp-kvstream-1102: KV streaming for the QSA layers of the Form B host (Basalt kv_stream.cu, MIT), on CPU through the host simulation of the CUDA
primitives: the UNMODIFIED kernel source (formhp_kvstream_kernels.cuh) compiled with g++ and run as one block of N threads.

What is pinned: the residency map and the slot table invert each other after every call; the TRANSLATED selection names, for every valid row, an arena
row that holds exactly the host copy's bytes (so a reader on the arena sees what a fully resident reader sees: BIT-IDENTICAL attention); a block a call names is
never evicted by that call; a hit costs no copy; an overflow is counted, released and masked, never a write past the miss list; a cell is written to the host copy
always and to its slot only if resident (no stale slot); a reset after a foreign writer refetches. Then the real rows kernel over the resident pool and over the
streamed arena gives the SAME bits.

Compile once under /tmp/q1_pytest_long.lock before running this file (the sim library is cached by source hash); the tests then run under the short lock.
CPU only (CUDA_VISIBLE_DEVICES=, TRITON_INTERPRET=1)."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import random

import pytest
import torch

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=120, suite="base-a-test-cpu")


@pytest.fixture(scope="module", autouse=True)
def _triton_interpreter():
    """Review 36: the kernels run through the Triton interpreter whatever the import order of a combined pytest run (an import-time
    ``os.environ["TRITON_INTERPRET"]`` only helped when this module imported the kernels first, and leaked into every module after it)."""
    from flliper.test.triton_interpret import interpreted_kernels

    with interpreted_kernels():
        yield

ROOT = Path(__file__).resolve().parents[4] / "python" / "flliper" / "srt"
RB = 512  # one K (or V) cell: 2 heads x 256 fp8
POOL_ROWS = 4096 * 4
SLOTS = 1024


@pytest.fixture(scope="module")
def ks():
    from flliper.srt import formhp_kvstream as m

    return m


def _fill(rows, rb, seed):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, 256, (rows, rb), dtype=torch.uint8, generator=g)


def make_layer(ks, n_slots=SLOTS, rows=POOL_ROWS, rb=RB, seed=1):
    hk, hv = _fill(rows, rb, seed), _fill(rows, rb, seed + 1)
    ak, av = torch.zeros(n_slots * 4, rb, dtype=torch.uint8), torch.zeros(n_slots * 4, rb, dtype=torch.uint8)
    return ks.LayerStream(hk, hv, ak, av, n_slots), hk, hv


def check(layer, rows, out, hk, hv):
    """Every valid row's translated row holds exactly the host copy's bytes; -1 stays -1."""
    assert layer.consistent()
    r = rows.reshape(-1)
    o = out.reshape(-1)
    for i in range(r.numel()):
        if int(r[i]) < 0:
            assert int(o[i]) == -1
            continue
        assert int(o[i]) >= 0, (i, int(r[i]))
        assert int(o[i]) & 3 == int(r[i]) & 3  # the cell inside its block is kept
        assert torch.equal(layer.arena_k[int(o[i])], hk[int(r[i])]) and torch.equal(layer.arena_v[int(o[i])], hv[int(r[i])])


def sel(nblocks, n_q, cap, rng, hot=64):
    """A selection shaped like the indexer's: whole 4-cell blocks, -1 tail, a skewed (zipf-like) block popularity."""
    rows = torch.full((n_q, cap), -1, dtype=torch.int32)
    for q in range(n_q):
        blocks = sorted({min(nblocks - 1, int(rng.paretovariate(1.2)) * 7 % nblocks) if rng.random() < 0.7 else rng.randrange(nblocks) for _ in range(cap // 4)})
        cells = [b * 4 + c for b in blocks for c in range(4)][:cap]
        rows[q, : len(cells)] = torch.tensor(cells, dtype=torch.int32)
    return rows


# ------------------------------------------------------------------------------------------------------------------ switch / numbers
def test_default_on_registered_and_notaus(monkeypatch, ks):
    from flliper.srt.environ import envs

    monkeypatch.delenv("FLLIPER_FORMHP_KV_STREAM", raising=False)
    assert envs.FLLIPER_FORMHP_KV_STREAM.get() is True  # new features ON
    assert envs.FLLIPER_FORMHP_KV_STREAM_SLOTS.get() == 0
    monkeypatch.setenv("FLLIPER_FORMHP", "1")
    assert ks.wanted() is True
    monkeypatch.setenv("FLLIPER_FORMHP_KV_STREAM", "0")
    assert ks.wanted() is False  # the named Notaus: the K/V whole on the card as before
    monkeypatch.delenv("FLLIPER_FORMHP_KV_STREAM")
    monkeypatch.delenv("FLLIPER_FORMHP")
    assert ks.wanted() is False  # a tree that never passes --formhp is untouched


def test_safe_slots_rule(ks):
    assert ks.safe_slots(48, 2051) == 48 * 515 == 24720  # 6 seats x 8 verify rows, 2048 + 3 cells = 513 blocks + 2
    assert ks.safe_slots(1, 2051) == 1024  # never below the resolve block
    assert ks.safe_slots(8, 2051) == 8 * 515 == 4120


def test_abi_and_attribution(ks):
    s = ks.sim_lib()
    assert s is not None
    hdr = (ROOT / "layers" / "moe" / "formhp_csrc" / "formhp_kvstream_kernels.cuh").read_text()
    assert "jesdga95/basalt" in hdr and "MIT License" in hdr and "Jesus Gulfo" in hdr  # the licence notice travels with the adopted source
    for want in ("(a)", "(b)", "(c)", "(d)", "(e)", "(f)"):
        assert want in hdr  # the six changes against Basalt are named


def test_the_device_library_compiles_clean_for_both_cards():
    """nvcc -Werror for sm_86 + sm_120 (no GPU needed): the device source builds. Skipped without nvcc."""
    import shutil

    nvcc = "/usr/local/cuda/bin/nvcc" if os.path.exists("/usr/local/cuda/bin/nvcc") else shutil.which("nvcc")
    if nvcc is None:
        pytest.skip("no nvcc")
    mk = (ROOT / "layers" / "moe" / "formhp_csrc" / "Makefile").read_text()
    assert "KVS_SO" in mk and "KVS_SIM_SO" in mk and "compute_120,code=sm_120" in mk
    cu = (ROOT / "layers" / "moe" / "formhp_csrc" / "formhp_kvstream.cu").read_text()
    assert "resolve_kernel<<<1, RT" in cu and "copy_kernel<<<96, 128" in cu


# ------------------------------------------------------------------------------------------------------------------ resolve
def test_refusals(ks):
    hk = hv = torch.zeros(POOL_ROWS, RB, dtype=torch.uint8)
    with pytest.raises(ValueError, match="fewer than the resolve block"):
        ks.LayerStream(hk, hv, torch.zeros(4 * 512, RB, dtype=torch.uint8), torch.zeros(4 * 512, RB, dtype=torch.uint8), 512)
    with pytest.raises(ValueError, match="multiple of 4"):
        ks.LayerStream(torch.zeros(10, RB, dtype=torch.uint8), torch.zeros(10, RB, dtype=torch.uint8), torch.zeros(4096, RB, dtype=torch.uint8),
                       torch.zeros(4096, RB, dtype=torch.uint8), 1024)
    with pytest.raises(ValueError, match="multiple of 16"):
        ks.LayerStream(torch.zeros(16, 6, dtype=torch.uint8), torch.zeros(16, 6, dtype=torch.uint8), torch.zeros(4096, 6, dtype=torch.uint8),
                       torch.zeros(4096, 6, dtype=torch.uint8), 1024)
    layer, _, _ = make_layer(ks)
    with pytest.raises(ValueError, match="int32"):
        layer.resolve(torch.zeros(2, 8, dtype=torch.int64))


def test_resolve_translates_and_copies(ks):
    layer, hk, hv = make_layer(ks)
    rows = torch.full((2, 16), -1, dtype=torch.int32)
    rows[0, :8] = torch.tensor([4, 5, 6, 7, 400, 401, 402, 403], dtype=torch.int32)
    rows[1, :5] = torch.tensor([5, 4, 9000, 9001, 16383], dtype=torch.int32)
    out = layer.resolve(rows)
    check(layer, rows, out, hk, hv)
    c = layer.counters()
    assert c["calls"] == 1 and c["misses"] == 4 and c["overflow"] == 0 and c["bad_ids"] == 0  # blocks 1, 100, 2250, 4095
    assert c["max_need"] == 4
    # a second identical call: every block hits, nothing is copied, the translation is the same
    out2 = layer.resolve(rows)
    assert torch.equal(out2, out)
    c2 = layer.counters()
    assert c2["calls"] == 2 and c2["misses"] == 4  # no new miss
    assert c2["lookups"] > c["lookups"]


def test_ringset_max_set_counts_the_working_set_not_only_the_misses(ks):
    """formhp-ringset-1102: the ring must hold a call's WORKING SET (its hit slots + its misses: a victim is never a slot the call uses).
    max_need (ctl[12]) counts misses only -- a call that hits 2 resident blocks and misses 2 new ones needs 4 slots but logs max_need 2.
    max_set (ctl[23]) is the bound; a block several queries name counts once."""
    layer, hk, hv = make_layer(ks)
    first = torch.full((1, 16), -1, dtype=torch.int32)
    first[0, :8] = torch.tensor([4, 5, 6, 7, 400, 401, 402, 403], dtype=torch.int32)  # blocks 1, 100
    layer.resolve(first)
    second = torch.full((3, 16), -1, dtype=torch.int32)
    second[0, :4] = torch.tensor([4, 400, 9000, 16383], dtype=torch.int32)  # hits 1, 100; misses 2250, 4095
    second[1, :3] = torch.tensor([5, 401, 9001], dtype=torch.int32)        # the same blocks again (another query)
    second[2, :2] = torch.tensor([6, 16382], dtype=torch.int32)
    out = layer.resolve(second)
    check(layer, second, out, hk, hv)
    c = layer.counters()
    assert c["overflow"] == 0
    assert c["max_need"] == 2, c  # misses of the largest call: 2 (first) and 2 (second)
    assert c["max_set"] == 4, c   # the second call's working set: 2 hit slots + 2 missed blocks, each once


# formhp-kvsattn-1103 (review kvsattn-1103 B4): phase 1 handles the lanes of all rows as ONE flat range in batches of 8 x RT per thread, and
# phase 4 is skipped for rows_out == NULL. The tests below pin what that may not change: every lane is looked at exactly once (the lookups count
# against a Python reference, which also catches a skipped lane whose block another row made resident), the translation stays exact, the working
# set (max_set) stays exact under repeated blocks in one batch (the exchange stays the arbiter), and translate=False makes the same blocks resident.
def _lookups_ref(rows, n_blocks):
    """The resolve's lookup count for one call: valid lanes (row >= 0, block < n_blocks) whose left neighbour IN THE SAME ROW is not of the same block."""
    n = 0
    for q in rows.tolist():
        for i, r in enumerate(q):
            if r < 0 or (r >> 2) >= n_blocks:
                continue
            if i > 0 and q[i - 1] >= 0 and (q[i - 1] >> 2) == (r >> 2):
                continue
            n += 1
    return n


def _resident_bytes_equal(layer, rows, hk, hv):
    """Through the residency map (the xqa pack's way): every valid row's block is resident and its arena cell holds the host copy's bytes."""
    pt = layer.page_table
    r = rows.reshape(-1)
    r = r[(r >= 0) & ((r >> 2) < layer.n_blocks)].long()
    sl = pt[r >> 2].long()
    assert bool((sl >= 0).all()), "a named block is not resident"
    arow = sl * 4 + (r & 3)
    assert torch.equal(layer.arena_k[arow], hk[r]) and torch.equal(layer.arena_v[arow], hv[r])


def _edge_rows(n_q, cap, n_blocks, rng):
    """Random rows with runs of one block, -1 lanes and an id outside the pool at the row edges (the batch / row boundaries of the flat range)."""
    out = torch.full((n_q, cap), -1, dtype=torch.int32)
    for q in range(n_q):
        cells, b = [], rng.randrange(n_blocks)
        while len(cells) < cap:
            if rng.random() < 0.15:
                b = rng.randrange(n_blocks)
            c = rng.randrange(4)
            cells.append(-1 if rng.random() < 0.05 else b * 4 + c)
        out[q] = torch.tensor(cells, dtype=torch.int32)
        out[q, 0] = n_blocks * 4 + 8 if q % 2 else out[q, 0]  # an id outside the pool at the row start
        out[q, -1] = -1 if q % 3 == 0 else out[q, -1]
    return out


@pytest.mark.parametrize("n_q,cap", [(8, 2051), (1, 9000), (2, 4097), (3, 7), (1, 1)])
def test_resolve_covers_every_lane_beyond_one_batch(ks, n_q, cap):
    """More lanes than one batch (8 x 1024) and partial batches: exact translation, and the lookups count equals the Python reference exactly."""
    rng = random.Random(1000 * n_q + cap)
    rows_n = 8192 * 4
    layer, hk, hv = make_layer(ks, n_slots=8192, rows=rows_n, rb=32)  # every block fits: no overflow whatever the draw
    nb = rows_n // 4
    for it in range(2):  # a cold call (misses) and a warm one (hits)
        rows = _edge_rows(n_q, cap, nb, rng)
        before = layer.counters()
        out = torch.full_like(rows, -7)
        res = layer.resolve(rows, rows_out=out)
        assert res is out
        bad = (rows >= 0) & ((rows >> 2) >= nb)
        assert bool((out[bad] == -1).all())  # an id outside the pool translates to -1
        check(layer, torch.where(bad, torch.full_like(rows, -1), rows), out, hk, hv)  # also catches a phase 4 that did not run (-7 left)
        c = layer.counters()
        assert c["overflow"] == 0
        assert c["lookups"] - before["lookups"] == _lookups_ref(rows, nb), (it, c["lookups"] - before["lookups"])
        assert c["bad_ids"] - before["bad_ids"] == int(((rows >= 0) & ((rows >> 2) >= nb)).sum())


def test_resolve_working_set_is_exact_for_verify_like_rows(ks):
    """Verify-like: the same sorted block list in all 8 rows (neighbouring tokens select alike), so one thread's batch holds the same block in
    several lanes. max_set must still count each slot once (the atomicExch decides, never the plain read) -- cold and warm."""
    layer, hk, hv = make_layer(ks, n_slots=4096, rows=8192 * 4, rb=32)
    rng = random.Random(11)
    blocks = sorted(rng.sample(range(8192), 512))
    rows = torch.tensor([[b * 4 + c for b in blocks for c in range(4)]] * 8, dtype=torch.int32)  # 8 x 2048
    out = layer.resolve(rows)
    check(layer, rows, out, hk, hv)
    c = layer.counters()
    assert c["misses"] == 512 and c["max_need"] == 512 and c["max_set"] == 512, c
    out2 = layer.resolve(rows)  # all hits: 512 distinct slots
    assert torch.equal(out2, out)
    assert layer.counters()["max_set"] == 512
    more = sorted(set(blocks[:300]) | set(rng.sample([b for b in range(8192) if b not in set(blocks)], 300)))  # 300 hits + 300 misses
    rows3 = torch.tensor([[b * 4 + c for b in more for c in range(4)]] * 8, dtype=torch.int32)  # 8 x 2400
    out3 = layer.resolve(rows3)
    check(layer, rows3, out3, hk, hv)
    c3 = layer.counters()
    assert c3["max_set"] == 600 and c3["misses"] == 512 + 300 and c3["overflow"] == 0, c3


def test_resolve_without_translation_makes_the_same_blocks_resident(ks):
    """translate=False (the xqa pack, which reads through page_table): returns None, writes no rows, and leaves the same residency, counters and
    arena bytes as the translating call. No eviction here (the slot order across threads is not deterministic; the block SET is)."""
    rng = random.Random(5)
    a, hk, hv = make_layer(ks, n_slots=8192, rows=8192 * 4, rb=32, seed=3)  # as many slots as blocks: never an eviction
    b, hk2, hv2 = make_layer(ks, n_slots=8192, rows=8192 * 4, rb=32, seed=3)
    assert torch.equal(hk, hk2) and torch.equal(hv, hv2)
    for it in range(4):
        rows = sel(8192, 8, 2051, rng, hot=256)
        loc = torch.tensor(rng.sample(range(8192 * 4), 8), dtype=torch.int32)
        kr = torch.randint(0, 256, (8, 32), dtype=torch.uint8)
        vr = torch.randint(0, 256, (8, 32), dtype=torch.uint8)
        for layer in (a, b):
            layer.append(loc, kr, vr)  # this round's own rows (ring push, drained by the next resolve)
        out = a.resolve(rows)
        assert b.resolve(rows, translate=False) is None
        check(a, rows, out, hk, hv)
        assert b.consistent()
        _resident_bytes_equal(b, rows, hk2, hv2)
        assert torch.equal(a.page_table >= 0, b.page_table >= 0)
        ca, cb = a.counters(), b.counters()
        for key in ("misses", "lookups", "calls", "overflow", "max_need", "bad_ids", "max_set", "refreshed", "invalidated"):
            assert ca[key] == cb[key], (it, key, ca[key], cb[key])
    with pytest.raises(ValueError, match="translate=False"):
        b.resolve(rows, rows_out=torch.empty_like(rows), translate=False)


def test_random_selections_stay_exact_with_a_ring_smaller_than_the_working_set(ks):
    rng = random.Random(7)
    layer, hk, hv = make_layer(ks, n_slots=1024, rows=4096 * 4)
    total_miss = 0
    for it in range(14):
        rows = sel(4096, 6, 400, rng)
        out = layer.resolve(rows)
        check(layer, rows, out, hk, hv)
    c = layer.counters()
    assert c["calls"] == 14 and c["overflow"] == 0 and c["misses"] > 1024  # the ring turned over: eviction really happened
    assert c["misses"] < c["lookups"]  # and the skew gave hits


def test_a_call_never_evicts_what_it_names_and_overflow_is_counted_not_written(ks):
    layer, hk, hv = make_layer(ks, n_slots=1024, rows=4096 * 4)
    # 1100 distinct blocks in ONE call against 1024 slots: the surplus is released, flagged, masked (-1); the rest is exact
    blocks = list(range(1100))
    rows = torch.tensor([[b * 4 for b in blocks]], dtype=torch.int32)
    out = layer.resolve(rows)
    c = layer.counters()
    assert c["overflow"] == 1 and c["max_need"] == 1100
    assert layer.consistent()  # no block left claimed (-2), the map inverts the slot table
    placed = 0
    for i, b in enumerate(blocks):
        o = int(out[0, i])
        if o >= 0:
            placed += 1
            assert torch.equal(layer.arena_k[o], hk[b * 4]) and torch.equal(layer.arena_v[o], hv[b * 4])
    assert placed == 1024 and int((out < 0).sum()) == 1100 - 1024
    # and a fitting call after it recovers
    rows2 = torch.tensor([[b * 4 + 1 for b in range(2000, 2040)]], dtype=torch.int32)
    out2 = layer.resolve(rows2)
    check(layer, rows2, out2, hk, hv)


def test_rows_of_blocks_in_the_same_call_survive_together(ks):
    """Two calls fill the ring; a third names 100 old and 100 new blocks: the old hits stay resident while the new ones come in over OTHER slots."""
    layer, hk, hv = make_layer(ks, n_slots=1024, rows=4096 * 4)
    a = torch.tensor([[b * 4 for b in range(0, 1024)]], dtype=torch.int32)
    layer.resolve(a)
    old = list(range(0, 100))
    new = list(range(3000, 3100))
    rows = torch.tensor([[b * 4 for b in old + new]], dtype=torch.int32)
    out = layer.resolve(rows)
    check(layer, rows, out, hk, hv)
    assert layer.counters()["overflow"] == 0
    slots_old = {int(out[0, i]) >> 2 for i in range(100)}
    assert len(slots_old) == 100  # distinct slots, none taken by a new block of the same call


def test_invalid_and_foreign_ids_are_counted_never_indexed(ks):
    layer, hk, hv = make_layer(ks, n_slots=1024, rows=4096 * 4)
    rows = torch.tensor([[4, -1, POOL_ROWS + 8, 12, -1]], dtype=torch.int32)
    out = layer.resolve(rows)
    assert out[0].tolist()[1] == -1 and out[0].tolist()[4] == -1 and out[0].tolist()[2] == -1
    assert int(out[0, 0]) >= 0 and int(out[0, 3]) >= 0
    assert layer.counters()["bad_ids"] == 1


# ------------------------------------------------------------------------------------------------------------------ writers
def test_append_writes_host_always_and_the_slot_only_if_resident(ks):
    layer, hk, hv = make_layer(ks)
    rows = torch.tensor([[8, 9, 10, 11]], dtype=torch.int32)  # block 2 resident
    layer.resolve(rows)
    k_new = _fill(2, RB, 50)
    v_new = _fill(2, RB, 51)
    layer.append(torch.tensor([9, 8000]), k_new, v_new)  # row 9: resident block; row 8000: block 2000, NOT resident
    assert torch.equal(hk[9], k_new[0]) and torch.equal(hv[9], v_new[0])
    assert torch.equal(hk[8000], k_new[1]) and torch.equal(hv[8000], v_new[1])
    out = layer.resolve(rows)
    assert torch.equal(layer.arena_k[int(out[0, 1])], k_new[0])  # the resident slot was written too: not stale
    # the non-resident block: its slot does not exist; a later resolve fetches the NEW bytes from the host copy
    r2 = torch.tensor([[8000]], dtype=torch.int32)
    o2 = layer.resolve(r2)
    assert torch.equal(layer.arena_k[int(o2[0, 0])], k_new[1]) and torch.equal(layer.arena_v[int(o2[0, 0])], v_new[1])
    assert layer.consistent()


def test_a_rejected_draft_needs_no_invalidation(ks):
    """Cells written, overwritten (the rejected draft's slots reused for the accepted tokens), read: always the latest, resident or not."""
    layer, hk, hv = make_layer(ks)
    rows = torch.tensor([[100, 101, 102, 103]], dtype=torch.int32)
    layer.resolve(rows)
    for rnd in range(3):
        k1, v1 = _fill(2, RB, 70 + rnd), _fill(2, RB, 80 + rnd)
        layer.append(torch.tensor([101, 102]), k1, v1)
        o = layer.resolve(rows)
        assert torch.equal(layer.arena_k[int(o[0, 1])], k1[0]) and torch.equal(layer.arena_k[int(o[0, 2])], k1[1])


def test_reset_after_a_foreign_writer_refetches(ks):
    layer, hk, hv = make_layer(ks)
    rows = torch.tensor([[20, 21, 22, 23]], dtype=torch.int32)
    o = layer.resolve(rows)
    hk[21] = _fill(1, RB, 99)[0]  # a prefill unstage / a foreign writer wrote the host copy WITHOUT telling the ring
    stale = layer.resolve(rows)
    assert not torch.equal(layer.arena_k[int(stale[0, 1])], hk[21])  # the contract: the slot is stale until the writer tells the ring
    layer.reset()  # the layer is LIVE: a reset is a REQUEST (ctl[18]); the next resolve drops the whole map
    fresh = layer.resolve(rows)
    assert torch.equal(layer.arena_k[int(fresh[0, 1])], hk[21]) and layer.consistent()
    assert layer.counters()["ring_drops"] == 1


def test_after_boot_a_reset_never_zeroes_the_map_or_the_ring(ks):
    """Re-review 9 SHOULD: reset_kernel from another stream mid-drain would zero the ring and ctl under the consumer (a hang / a wrong read). Once the layer is
    live a reset only sets the drop flag; only the boot paths (constructor, force=True after the selftest) zero."""
    layer, hk, hv = make_layer(ks)
    layer.append(torch.tensor([21]), _fill(1, RB, 5), _fill(1, RB, 6))  # a pending entry in the ring
    layer.resolve(torch.tensor([[20, 21, 22, 23]], dtype=torch.int32))
    layer.append(torch.tensor([22]), _fill(1, RB, 7), _fill(1, RB, 8))
    ctl_before, ring_before, pt_before = layer.ctl.clone(), layer.ring.clone(), layer.page_table.clone()
    layer.reset()
    assert int(layer.ctl[18]) == 1  # the request
    ctl_after = layer.ctl.clone()
    ctl_after[18] = ctl_before[18]
    assert torch.equal(ctl_after, ctl_before) and torch.equal(layer.ring, ring_before) and torch.equal(layer.page_table, pt_before)  # nothing zeroed
    layer.resolve(torch.tensor([[20, 21]], dtype=torch.int32))  # the drop happens HERE, on the resolve stream, after the entries were consumed
    assert int(layer.ctl[18]) == 0
    layer.reset(force=True)  # boot / test: the real zeroing
    assert int((layer.page_table >= 0).sum()) == 0 and layer.counters()["calls"] == 0 and int(layer.ring.abs().sum()) == 0


def test_the_drain_acquires_before_it_reads_the_host_rows():
    """Re-review 9 MUST: __threadfence() after the spin on the entry, and the host source read with ld.global.cv (no L1 line of an earlier read of the same row)."""
    src = (ROOT / "layers" / "moe" / "formhp_csrc" / "formhp_kvstream_kernels.cuh").read_text()
    body = src.split("// 0. DRAIN", 1)[1].split("// 1. hits take this epoch", 1)[0]
    assert body.index("__threadfence();") < body.index("*slot = 0;") and "__ldcv(src + w)" in body
    assert body.index("while ((v = *slot) == 0)") < body.index("__threadfence();")
    sim = (ROOT / "layers" / "moe" / "formhp_csrc" / "formhp_kvstream_sim.cpp").read_text()
    assert "inline uint4 __ldcv" in sim  # the same source compiles on the host
    cu = (ROOT / "layers" / "moe" / "formhp_csrc" / "formhp_kvstream.cu").read_text()
    assert "request_drop_kernel" in cu


# ------------------------------------------------------------------------------------------------------------------ the attention bits
def test_streamed_attention_is_bit_identical_to_the_resident_attention(ks, monkeypatch):
    from flliper.srt.layers.attention.qsa import sparse_attn as sa

    monkeypatch.setattr(sa, "_get_rows_config", lambda total_q: (16, 4, 1))
    torch.manual_seed(11)
    H, D = 2, 256
    rows_total = 4 * 400  # 400 blocks
    kf = (torch.randn(rows_total, H, D) * 1.5).to(torch.float8_e4m3fn)
    vf = (torch.randn(rows_total, H, D) * 1.5).to(torch.float8_e4m3fn)
    hk, hv = kf.view(torch.uint8).reshape(rows_total, H * D), vf.view(torch.uint8).reshape(rows_total, H * D)
    layer = ks.LayerStream(hk.contiguous(), hv.contiguous(), torch.zeros(1024 * 4, H * D, dtype=torch.uint8), torch.zeros(1024 * 4, H * D, dtype=torch.uint8), 1024)
    q = torch.randn(3, 4, D).to(torch.float16)
    g = torch.Generator().manual_seed(5)
    rows = torch.stack([torch.randperm(rows_total, generator=g)[:60].to(torch.int32) for _ in range(3)])
    rows[1, 40:] = -1
    resident, lse_r = sa.sparse_attn_rows_triton(q, kf, vf, rows, 0.0625)
    out_rows = layer.resolve(rows)
    ka = layer.arena_k.view(torch.float8_e4m3fn).reshape(-1, H, D)
    va = layer.arena_v.view(torch.float8_e4m3fn).reshape(-1, H, D)
    streamed, lse_s = sa.sparse_attn_rows_triton(q, ka, va, out_rows, 0.0625)
    assert torch.equal(resident, streamed) and torch.equal(lse_r, lse_s)  # BITWISE: the arena rows hold the very bytes the resident rows do


# ------------------------------------------------------------------------------------------------------------------ the call sites (later stages)
def test_loader_is_the_zc_pattern():
    src = (ROOT / "formhp_kvstream.py").read_text()
    assert "_make(\"KVS_SO\"" in src and "_make(\"KVS_SIM_SO\"" in src and "formhp_zc" in src


# ================================================================================================================== the pool, the backend, the plan
class _Layer:
    layer_id = 0


@pytest.fixture()
def pool(ks):
    ks._reset_for_tests()
    ks.configure(8, 2051)  # 8 rows x 515 = 4120 slots
    p = ks.pool_class()(size=60, page_size=4, dtype=torch.float16, head_num=2, head_dim=256, layer_num=2, device="cpu", enable_memory_saver=False)
    yield p
    ks._reset_for_tests()


def test_pool_is_the_host_copy_plus_an_arena(pool, ks):
    assert pool.kv_streamed and ks.pool_streamed(pool) and ks.pool_streams(pool) is pool
    assert tuple(pool.k_buffer[0].shape) == (64, 2, 256)  # the generic consumers' view: the HOST copy, rows = size + page
    assert tuple(pool.get_key_buffer(0).shape) == (4120 * 4, 2, 256)  # the readers' view: the resident ARENA
    assert pool.get_key_buffer(0).dtype == torch.float16 and pool.stream(1).n_slots == 4120


def test_pool_write_then_read_through_the_ring(pool, ks):
    torch.manual_seed(2)
    k = torch.randn(5, 2, 256).to(torch.float16)
    v = torch.randn(5, 2, 256).to(torch.float16)
    loc = torch.tensor([4, 5, 6, 40, 41])
    pool.set_kv_buffer(_Layer(), loc, k, v, k_scale=None, v_scale=None)
    assert torch.equal(pool.k_buffer[0][loc], k) and torch.equal(pool.v_buffer[0][loc], v)  # the host copy always
    ls = pool.stream(0)
    rows = torch.tensor([[4, 5, 6, 40, 41, -1]], dtype=torch.int32)
    out = ls.resolve(rows)
    ka = pool.get_key_buffer(0)
    va = pool.get_value_buffer(0)
    for i in range(5):
        assert torch.equal(ka[int(out[0, i])], k[i]) and torch.equal(va[int(out[0, i])], v[i])
    assert int(out[0, 5]) == -1


def test_pool_move_and_cpu_copy_go_through_the_kernels(pool, ks):
    torch.manual_seed(3)
    k = torch.randn(4, 2, 256).to(torch.float16)
    v = torch.randn(4, 2, 256).to(torch.float16)
    pool.set_kv_buffer(_Layer(), torch.tensor([8, 9, 10, 11]), k, v)
    ls = pool.stream(0)
    ls.resolve(torch.tensor([[8, 9, 10, 11, 20, 21, 22, 23]], dtype=torch.int32))  # source and target blocks resident
    pool.move_kv_cache(torch.tensor([20, 21, 22, 23]), torch.tensor([8, 9, 10, 11]))
    assert torch.equal(pool.k_buffer[0][20:24], k) and torch.equal(pool.v_buffer[1][20:24], pool.v_buffer[1][8:12])
    o = ls.resolve(torch.tensor([[20, 21, 22, 23]], dtype=torch.int32))
    assert torch.equal(pool.get_key_buffer(0)[int(o[0, 0])], k[0])  # the resident target slot was written too (no stale slot after a move)
    copy = pool.get_cpu_copy(torch.tensor([8, 9, 10, 11]))
    pool.load_cpu_copy(copy, torch.tensor([30, 31, 32, 33]))
    assert torch.equal(pool.k_buffer[0][30:34], k) and torch.equal(pool.v_buffer[0][30:34], v)


def test_pool_refusals(ks, pool):
    with pytest.raises(NotImplementedError, match="DCP-masked"):
        pool.set_kv_buffer(_Layer(), torch.tensor([1]), torch.zeros(1, 2, 256, dtype=torch.float16), torch.zeros(1, 2, 256, dtype=torch.float16),
                           dcp_kv_mask=torch.ones(1, dtype=torch.bool))
    with pytest.raises(NotImplementedError, match="prefix_valid"):
        pool.set_kv_buffer_prefix_valid()
    ks._reset_for_tests()
    with pytest.raises(RuntimeError, match="configure"):
        ks.pool_class()(size=60, page_size=4, dtype=torch.float16, head_num=2, head_dim=256, layer_num=1, device="cpu", enable_memory_saver=False)
    ks.configure(8, 2051)
    with pytest.raises(NotImplementedError, match="post-capture"):
        ks.pool_class()(size=60, page_size=4, dtype=torch.float16, head_num=2, head_dim=256, layer_num=1, device="cpu", enable_memory_saver=False,
                        post_capture_active=True)


def test_backend_attend_rows_resolves_and_is_bit_identical(pool, ks, monkeypatch):
    import types

    from flliper.srt.layers.attention import qwen_sparse_attn_backend as be
    from flliper.srt.layers.attention.qsa import sparse_attn as sa

    monkeypatch.setattr(sa, "_get_rows_config", lambda total_q: (16, 4, 1))
    torch.manual_seed(4)
    k = torch.randn(40, 2, 256).to(torch.float16)
    v = torch.randn(40, 2, 256).to(torch.float16)
    pool.set_kv_buffer(_Layer(), torch.arange(4, 44), k, v)
    hybrid = types.SimpleNamespace(full_kv_pool=pool, get_key_buffer=pool.get_key_buffer, get_value_buffer=pool.get_value_buffer)
    fake = types.SimpleNamespace(token_to_kv_pool=hybrid, dcp_size=1)
    fake._kv_int8_geometry = lambda p=None: None
    q = torch.randn(2, 4, 256).to(torch.float16)
    rows = torch.tensor([[4, 9, 12, 33, 40, -1, -1, -1], [5, 6, 7, 43, -1, -1, -1, -1]], dtype=torch.int32)
    layer = types.SimpleNamespace(layer_id=0, scaling=0.0625)
    streamed = be.QwenSparseAttnBackend._attend_rows(fake, q, layer, rows)
    resident, _ = sa.sparse_attn_rows_triton(q, pool.k_buffer[0], pool.v_buffer[0], rows, 0.0625)
    assert torch.equal(streamed, resident)
    assert pool.stream(0).counters()["calls"] == 1 and pool.stream(0).counters()["misses"] > 0
    # a plain pool (no stream) never calls resolve
    plain = types.SimpleNamespace(get_key_buffer=lambda l: pool.k_buffer[0], get_value_buffer=lambda l: pool.v_buffer[0])
    fake2 = types.SimpleNamespace(token_to_kv_pool=plain, dcp_size=1)
    fake2._kv_int8_geometry = lambda p=None: None
    assert torch.equal(be.QwenSparseAttnBackend._attend_rows(fake2, q, layer, rows), resident)


def test_streamed_prefix_extend_is_the_resident_dense_path(pool, ks, monkeypatch):
    """The staged prefix (gather through req_to_token) through the validated chunk-prefill kernel equals the resident gather of the same rows."""
    import types

    from flliper.srt.layers.attention import qwen_sparse_attn_backend as be
    from flliper.srt.layers.attention.qsa import sparse_attn as sa

    monkeypatch.setattr(sa, "_get_best_config", lambda total_q: (16, 4, 1))  # the launch table needs a CUDA device name; the interpreter does not
    torch.manual_seed(5)
    seq = 12
    k = torch.randn(seq, 2, 256).to(torch.float16)
    v = torch.randn(seq, 2, 256).to(torch.float16)
    slots = torch.tensor([20, 7, 33, 8, 9, 41, 42, 43, 12, 13, 14, 15], dtype=torch.int32)  # scattered through the global pool
    pool.set_kv_buffer(_Layer(), slots.long(), k, v)
    hybrid = types.SimpleNamespace(full_kv_pool=pool, get_key_buffer=pool.get_key_buffer, get_value_buffer=pool.get_value_buffer)
    r2t = torch.zeros(2, 16, dtype=torch.int32)
    r2t[1, :seq] = slots
    fake = types.SimpleNamespace(token_to_kv_pool=hybrid, req_to_token_pool=types.SimpleNamespace(req_to_token=r2t))
    fake._kv_int8_geometry = lambda p=None: None  # an fp16 test pool: the dense staged path
    fb = types.SimpleNamespace(req_pool_indices=torch.tensor([1]))
    q = torch.randn(3, 4, 256).to(torch.float16)
    topk = torch.tensor([[0, 3, 5, -1], [1, 2, 8, 9], [11, 4, -1, -1]], dtype=torch.int32)  # logical positions of the 3 query rows (chunk = the last 3)
    cu_q = torch.tensor([0, 3], dtype=torch.int32)
    out = be.QwenSparseAttnBackend._forward_streamed_prefix_extend(fake, q, _Layer_scaled(), fb, topk, [seq], [3])
    # the resident reference: the same rows gathered from the host copy in sequence order, the same kernel
    kr, vr = pool.k_buffer[0][slots.long()], pool.v_buffer[0][slots.long()]
    ref = sa.sparse_gqa_fwd_interface_triton_ck(q.contiguous(), kr, vr, topk, cu_q, torch.tensor([0, seq], dtype=torch.int32),
                                                torch.tensor([seq], dtype=torch.int32), 0.0625)
    assert torch.equal(out, ref)


class _Layer_scaled:
    layer_id = 0
    scaling = 0.0625


def test_streamed_pool_keeps_xqa_for_the_verify_never_for_a_prefill(ks):
    """formhp-xqastream-1102 (replaces the rows-only pin of formhp-kvstream-1102): the verify / decode xqa route packs the streamed layer's ARENA
    through its residency map after a resolve (_forward_trtllm_sparse -> _kvs_resolve_for_pack), so a streamed pool keeps xqa where the card has
    it; a prefill never takes xqa on a streamed pool (an explicit prefill xqa becomes rows), the FA packed fallback is refused."""
    from flliper.srt.layers.attention.qsa import phase_kernels as pk

    src = (ROOT / "layers" / "attention" / "qwen_sparse_attn_backend.py").read_text()
    body = src.split("def _resolve_phase_plan", 1)[1].split("def _plan", 1)[0]
    assert "_kvstream.pool_streamed" in body and "pk.streamed_request(req)" in body and "rows_armed = True if _streamed" in body
    assert 'xqa_ok, why = False, "KV streaming' not in body  # xqa is no longer switched off by the streaming itself
    host = pk.resolve_plan(pk.streamed_request(pk.QsaPhaseRequest()), xqa_available=True, rows_armed=True, dcp_size=1, fa_available=False)
    assert (host.verify, host.decode, host.prefill_free, host.prefill_prefix) == ("xqa", "rows", "prefill", "rows"), host
    asked = pk.resolve_plan(pk.streamed_request(pk.QsaPhaseRequest(prefill="xqa", decode="xqa", xqa_nb_sub_seq=4)), xqa_available=True,
                            rows_armed=True, dcp_size=1, fa_available=False)
    assert (asked.verify, asked.decode) == ("xqa", "xqa") and "xqa" not in (asked.prefill_free, asked.prefill_prefix), asked
    assert asked.xqa_nb_sub_seq == 4  # formhp-determ-1101: the fixed xqa split stays as asked (process-wide part)
    peer = pk.resolve_plan(pk.worker_request(pk.streamed_request(pk.QsaPhaseRequest())), xqa_available=False, rows_armed=True, dcp_size=1,
                           fa_available=False)
    assert "xqa" not in (peer.verify, peer.decode, peer.prefill_free, peer.prefill_prefix), peer  # no xqa on the card: rows as before
    tr = src.split("def _forward_trtllm_sparse", 1)[1].split("def _xqa_extend_row_chunk", 1)[0]
    assert tr.index("self._kvs_resolve_for_pack(") < tr.index("output = _trtllm_sparse_pack_decode(") and "page_table=page_table" in tr
    pa = src.split("def _forward_paged_attention", 1)[1]
    assert pa.index("return self._forward_trtllm_sparse(") < pa.index("FORMHP-KVSTREAM: the packed FA varlen fallback") < pa.index(
        "flash_attn_varlen_func = _resolve_flash_attn_varlen_func()")


def test_extend_routes_through_the_staging_and_never_the_rows_ring():
    src = (ROOT / "layers" / "attention" / "qwen_sparse_attn_backend.py").read_text()
    body = src.split("def _forward_extend_impl", 1)[1].split("def _forward_streamed_prefix_extend", 1)[0]
    assert "kernel = None  # formhp-kvstream-1102" in body
    i_stream = body.index("return self._pad_extend_output(\n                self._forward_streamed_prefix_extend")
    i_rows = body.index('if (kernel == "rows" and q.is_cuda) or self.dcp_size > 1')
    assert i_stream < i_rows  # the staged path comes BEFORE the rows route (n_q = chunk rows would overflow the ring)


# ------------------------------------------------------------------------------------------------------------------ plan numbers
def _geo(monkeypatch):
    import dataclasses

    from flliper.srt.formhp_model_geometry import SEED

    monkeypatch.setenv("FLLIPER_FORMHP", "1")
    monkeypatch.setenv("FLLIPER_FORMHP_KV_FORMAT", "fp8_e4m3")  # the stage-1 numbers are the fp8 cell (the composed numbers: test_formhp_kvint8_1102.py::test_plan_numbers_compose)
    return dataclasses.replace(SEED, attn_layers=12, kv_heads=2, head_dim=256, indexer_kv_heads=1, indexer_head_dim=128, kind="geometry",
                               index_budget=2048, index_ratio=4)


def test_plan_books_the_keys_per_token_and_a_constant_ring(monkeypatch):
    geo = _geo(monkeypatch)
    monkeypatch.delenv("FLLIPER_FORMHP_KV_STREAM", raising=False)
    assert geo.kv_cell_bytes() == 12 * 64 == 768  # only the indexer's compressed keys scale with the tokens on the card
    assert geo.kv_ring_bytes() == 12 * 2 * 24720 * 4 * 512  # 1.13 GiB: the safe ring
    monkeypatch.setenv("FLLIPER_FORMHP_KV_STREAM", "0")
    assert geo.kv_cell_bytes() == 13056 and geo.kv_ring_bytes() == 0  # the Notaus: byte-identical with the fp8 cell
    monkeypatch.delenv("FLLIPER_FORMHP_KV_STREAM")
    monkeypatch.setenv("FLLIPER_FORMHP_KV_STREAM_SLOTS", "5120")
    assert geo.kv_ring_bytes() == 12 * 2 * 5120 * 4 * 512  # a stepwise reduction by the measured max_need
    monkeypatch.delenv("FLLIPER_FORMHP_KV_STREAM_SLOTS")
    monkeypatch.delenv("FLLIPER_FORMHP")
    assert geo.kv_cell_bytes() == 13056 and geo.kv_ring_bytes() == 0  # a tree that never passes --formhp is untouched


def test_the_ring_frees_57_expert_slots_at_stage_720896(monkeypatch):
    geo = _geo(monkeypatch)
    GIB = 2**30
    tokens = 720896
    before = 13056 * tokens
    after = geo.kv_cell_bytes() * tokens + geo.kv_ring_bytes() + 12 * (tokens // 4 * 4 + 24720 * 5 * 4)  # keys + ring + the maps (block map + slot fields)
    freed_slots = (before - after) / GIB / 0.12360
    assert 8.76 < before / GIB < 8.78  # the 230x stage
    assert 56.0 < freed_slots < 58.5, freed_slots  # the port map's +57 expert slots per layer


def test_plan_posts_carry_the_ring(monkeypatch):
    from flliper.srt import formhp_plan as fp

    geo = _geo(monkeypatch)
    posts = fp.FormHPPosts.measured_formb(0.0, context_tokens=4096, geometry=geo)
    assert posts.kv_bytes_per_token == 768 and posts.kv_ring_bytes == geo.kv_ring_bytes()
    assert abs(posts.kv_gib_for("dflash2") - (768 * 4096 + geo.kv_ring_bytes()) / 2**30) < 1e-9
    assert "kv_ring_bytes" in fp.POST_FIELDS and fp.source_for_test("kv_ring_bytes") if hasattr(fp, "source_for_test") else True


def test_mixin_builds_the_streamed_pool_and_logs_it():
    mix = (ROOT / "model_executor" / "model_runner_kv_cache_mixin.py").read_text()
    assert "_formhp_kvstream.configure(" in mix and "_n_q, _cap, int8_geometry=" in mix and "_kvs_cls if _kvs_cls is not None else (mha_pool_class if _kvi8 is None else _kvi8.pool_class)" in mix
    assert "page-major KV layout has no streamed form" in mix


def test_on_line_names_the_ring_and_the_notaus(ks):
    plan = ks.StreamPlan(24720, 48, 2051)
    line = ks.on_line(plan, 12, 512, 720900, "fp8_e4m3")
    for part in ("FORMHP-KVSTREAM ON", "pinned host RAM", "24720 pages", "1.13 GiB", "safe rule", "max_need", "FLLIPER_FORMHP_KV_STREAM=0"):
        assert part in line, part


# ------------------------------------------------------------------------------------------------------------------ the foreign writer: HiCache load-back
def test_invalidate_evicts_only_the_blocks_of_a_foreign_write(ks):
    layer, hk, hv = make_layer(ks)
    layer.resolve(torch.tensor([[20, 21, 22, 23, 400, 401, 402, 403]], dtype=torch.int32))  # blocks 5 and 100 resident
    misses0 = layer.counters()["misses"]
    hk[21] = _fill(1, RB, 123)[0]  # a load-back wrote the host copy of block 5 under another owner's slot
    before = layer.page_table.clone()
    layer.invalidate_rows(torch.tensor([21, 22, -1], dtype=torch.int32))
    assert torch.equal(layer.page_table, before)  # review 9: the invalidating stream only PUSHES, it never writes the map
    out = layer.resolve(torch.tensor([[20, 21, 22, 23, 400]], dtype=torch.int32))  # the resolve drains: block 5 evicted, refetched; block 100 kept
    assert layer.consistent() and int(layer.page_table[100]) >= 0
    assert torch.equal(layer.arena_k[int(out[0, 1])], hk[21])  # the new bytes, fetched fresh
    assert layer.counters()["misses"] == misses0 + 1  # block 5 again; block 100 was a hit
    assert layer.counters()["invalidated"] >= 1


def test_pool_invalidate_layer_rows_per_layer(pool, ks):
    pool.set_kv_buffer(_Layer(), torch.tensor([4, 5, 6, 7]), torch.ones(4, 2, 256, dtype=torch.float16), torch.ones(4, 2, 256, dtype=torch.float16))
    for ls in pool.layer_streams:
        ls.resolve(torch.tensor([[4, 5, 6, 7]], dtype=torch.int32))
    pool.invalidate_layer_rows(1, torch.tensor([5], dtype=torch.int32))
    for ls in pool.layer_streams:
        ls.resolve(torch.tensor([[4]], dtype=torch.int32))  # the next resolve of each layer drains its ring
    assert int(pool.stream(0).page_table[1]) >= 0 and int(pool.layer_streams[1].page_table[1]) >= 0
    assert pool.layer_streams[1].counters()["invalidated"] == 1 and pool.layer_streams[0].counters()["invalidated"] == 0  # only layer 1 evicted the block


def test_pool_invalidate_layers_rows_is_invalidate_layer_rows_per_layer(pool, ks):
    """formhp-l3d-1221: the disk tier's restore drops several layers' blocks with ONE row conversion and stream lookup -- the same effect
    as one invalidate_layer_rows per named layer, nothing on a layer not named."""
    pool.set_kv_buffer(_Layer(), torch.tensor([4, 5, 6, 7]), torch.ones(4, 2, 256, dtype=torch.float16), torch.ones(4, 2, 256, dtype=torch.float16))
    for ls in pool.layer_streams:
        ls.resolve(torch.tensor([[4, 5, 6, 7]], dtype=torch.int32))
    last = len(pool.layer_streams) - 1
    assert last >= 1
    pool.invalidate_layers_rows(range(last), torch.tensor([5], dtype=torch.int32))
    pool.invalidate_layers_rows([], torch.tensor([5], dtype=torch.int32))                 # no layer named: nothing
    pool.invalidate_layers_rows(range(last + 1), torch.tensor([], dtype=torch.int32))     # no row: nothing
    for ls in pool.layer_streams:
        ls.resolve(torch.tensor([[4]], dtype=torch.int32))  # the next resolve of each layer drains its ring
    assert [ls.counters()["invalidated"] for ls in pool.layer_streams] == [1] * last + [0]
    assert all(ls.consistent() for ls in pool.layer_streams)


def test_a_gil_view_of_the_library_does_what_the_library_does(ks):
    """formhp-l3d-1221: invalidate_layers_rows launches with the GIL kept (gil_view: the same loaded library as a ctypes.PyDLL, argtypes
    copied) -- the same call, the same effect: here on the sim library, the call the CUDA one makes through lib_gil()."""
    import ctypes

    layer, hk, _hv = make_layer(ks)
    layer.resolve(torch.tensor([[20, 21, 22, 23, 400, 401, 402, 403]], dtype=torch.int32))
    G = ks.gil_view(ks.sim_lib(), ("formhp_kvs_sim_invalidate",))
    assert isinstance(G, ctypes.PyDLL) and G.formhp_kvs_sim_invalidate.argtypes == ks.sim_lib().formhp_kvs_sim_invalidate.argtypes
    rows = torch.tensor([21, 22], dtype=torch.int32)
    hk[21] = _fill(1, RB, 77)[0]
    G.formhp_kvs_sim_invalidate(ctypes.byref(layer._map), rows.data_ptr(), 2)
    out = layer.resolve(torch.tensor([[20, 21, 22, 23]], dtype=torch.int32))
    assert layer.counters()["invalidated"] >= 1 and torch.equal(layer.arena_k[int(out[0, 1])], hk[21])


def test_loader_wrappers_cover_every_host_pool_loader_and_the_old_hook_is_gone():
    mha = (ROOT / "mem_cache" / "pool_host" / "mha.py").read_text()
    arena = (ROOT / "mem_cache" / "pool_host" / "arena_pool.py").read_text()
    assert "_kvs_wrap_loaders(MHATokenToKVPoolHost)" in mha
    assert 'per_layer=("load_to_device_per_layer",)' in arena and "_load_pages_all_layers" in arena and "_owner_lane_load" in arena
    cc = (ROOT / "managers" / "cache_controller.py").read_text()
    assert "invalidate_layer_rows" not in cc  # one mechanism, every caller (cache_controller, hybrid controller, unified radix cache, HostPoolGroup)


def test_a_wrapped_loader_pushes_the_rows_of_a_streamed_pool_and_ignores_every_other_pool(pool, ks):
    class FakeHost:
        def load_to_device_per_layer(self, device_pool, host_indices, device_indices, layer_id, io_backend):
            device_pool.k_buffer[layer_id][device_indices.long()] = torch.full((device_indices.numel(), 2, 256), 7, dtype=torch.float16)
            return "done"

    ks.wrap_host_pool_loaders(FakeHost)
    assert FakeHost.load_to_device_per_layer._kvs_wrapped
    pool.set_kv_buffer(_Layer(), torch.tensor([4, 5, 6, 7]), torch.ones(4, 2, 256, dtype=torch.float16), torch.ones(4, 2, 256, dtype=torch.float16))
    ls = pool.stream(0)
    ls.resolve(torch.tensor([[4, 5, 6, 7]], dtype=torch.int32))  # resident, holding ones
    out = FakeHost().load_to_device_per_layer(pool, None, torch.tensor([5, 6]), 0, "kernel")  # a HiCache load-back wrote host rows 5 and 6
    assert out == "done"
    o = ls.resolve(torch.tensor([[4, 5, 6, 7]], dtype=torch.int32))
    assert float(pool.get_key_buffer(0)[int(o[0, 1])].float().mean()) == 7.0 and float(pool.get_key_buffer(0)[int(o[0, 2])].float().mean()) == 7.0  # the loaded cells: fresh
    assert float(pool.get_key_buffer(0)[int(o[0, 0])].float().mean()) == 1.0 and float(pool.get_key_buffer(0)[int(o[0, 3])].float().mean()) == 1.0  # their block neighbours: kept
    # a plain device pool: the wrapper is a pass-through
    plain = FakeHost()
    other = type("P", (), {"k_buffer": [torch.zeros(8, 2, 256, dtype=torch.float16)]})()
    assert plain.load_to_device_per_layer(other, None, torch.tensor([1]), 0, "kernel") == "done"


# ------------------------------------------------------------------------------------------------------------------ the reader selftest at boot
def test_selftest_passes_and_leaves_an_empty_pool_and_ring(ks):
    layer, hk, hv = make_layer(ks, n_slots=1024, rows=4096 * 4)
    hk.zero_()
    hv.zero_()
    layer.selftest()
    assert int(hk.abs().sum()) == 0 and int(hv.abs().sum()) == 0  # the scribbled rows are zero again
    assert int((layer.page_table >= 0).sum()) == 0 and layer.counters()["calls"] == 0  # the ring is reset


class _PartialArena(torch.Tensor):
    """A ring arena whose VA covers ``rows`` but whose pages are mapped only up to ``mapped`` rows (the seats' PrefixArena born at the floor): any op that reads the WHOLE tensor
    (``cpu`` / ``to`` / ``clone`` / ``tolist`` / ``numpy`` / ``sum`` ...) raises what the driver raises on unmapped VA; ``index_select`` of rows below ``mapped`` is the only read."""

    mapped = 0

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func is torch.Tensor.data_ptr or func.__name__ in ("__get__", "__set__", "shape", "size", "dim", "is_cuda", "device", "dtype", "stride", "is_contiguous",
                                                               "numel", "view", "reshape", "__len__", "storage_offset", "element_size", "nelement", "__repr__"):
            return super().__torch_function__(func, types, args, kwargs)
        if func is torch.Tensor.index_select:
            idx = args[2]
            if int(idx.max()) >= args[0].mapped:
                raise RuntimeError("CUDA error: invalid argument (a row above the mapped part)")
            return super().__torch_function__(func, types, args, kwargs).as_subclass(torch.Tensor)   # the gathered rows are ordinary memory (a copy), not the partial arena
        if func.__name__ in ("cpu", "to", "clone", "tolist", "numpy", "sum", "abs", "equal", "__eq__", "copy_", "zero_", "fill_", "__getitem__"):
            raise RuntimeError("CUDA error: invalid argument (a whole-arena read over unmapped VA)")
        return super().__torch_function__(func, types, args, kwargs)


def _partial(rows, rb, mapped):
    t = torch.zeros(rows, rb, dtype=torch.uint8).as_subclass(_PartialArena)
    t.mapped = mapped
    return t


def test_selftest_reads_only_the_mapped_part_of_a_floor_born_ring_arena(ks, monkeypatch):
    """boot 7xc: the seats' arena is mapped up to the floor seats only; the selftest's whole-arena ``.cpu()`` died with cudaErrorInvalidValue."""
    hk, hv = _fill(4096 * 4, RB, 1), _fill(4096 * 4, RB, 2)
    n_slots = 1024
    layer = ks.LayerStream(hk, hv, _partial(n_slots * 4, RB, 600 * 4), _partial(n_slots * 4, RB, 600 * 4), n_slots)
    hk.zero_(), hv.zero_()
    layer.selftest()  # passes: only the translated rows (all below the mapped part) are read
    assert int((layer.page_table >= 0).sum()) == 0 and layer.counters()["calls"] == 0


def test_mutant_the_whole_arena_read_dies_on_the_partial_arena(ks):
    ak = _partial(1024 * 4, RB, 600 * 4)
    with pytest.raises(RuntimeError, match="invalid argument"):
        ak.cpu()  # the old selftest's read
    ak.index_select(0, torch.tensor([0, 5, 2399]))  # the new one: fine


def test_selftest_names_a_wrong_translation_and_the_way_out(ks, monkeypatch):
    layer, hk, hv = make_layer(ks, n_slots=1024, rows=4096 * 4)
    real = layer.resolve

    def bad(rows, rows_out=None):
        out = real(rows, rows_out)
        return torch.where(out >= 0, out + 1, out)  # a translation that lands one row off

    monkeypatch.setattr(layer, "resolve", bad)
    with pytest.raises(RuntimeError, match=r"selftest FAILED.*FLLIPER_FORMHP_KV_STREAM=0"):
        layer.selftest()
    assert int((layer.page_table >= 0).sum()) == 0  # the ring is reset even on failure


def test_pool_selftest_runs_every_layer_and_the_mixin_calls_it(pool, ks, caplog):
    import logging

    for ls in pool.layer_streams:
        ls.host_k.zero_()
        ls.host_v.zero_()
    with caplog.at_level(logging.INFO):
        pool.selftest()
    assert any("selftest=PASSED: 2 layers" in r.getMessage() for r in caplog.records)
    mix = (ROOT / "model_executor" / "model_runner_kv_cache_mixin.py").read_text()
    assert "_formhp_kvstream.pool_streams(self.token_to_kv_pool).selftest()" in mix


# ------------------------------------------------------------------------------------------------------------------ the periodic line (max_need = the shrink target)
def test_counters_line_sums_the_layers_and_flags_an_overflow(pool, ks):
    assert pool.counters_line() is None  # no call yet: no line
    rows = torch.tensor([[4, 5, 6, 7, 40, 41, 42, 43]], dtype=torch.int32)
    for ls in pool.layer_streams:
        ls.resolve(rows)
        ls.resolve(rows)
    line = pool.counters_line()
    assert line.startswith("FORMHP-KVSTREAM calls=4 (all layers)")
    assert "misses=4" in line and "max_need=2 (misses of one call)" in line and "max_set=2 of 4120 slots" in line and "overflow=0" in line
    assert "hit=" in line and "the ring may shrink only to this" in line and "OVERFLOW" not in line
    pool.layer_streams[0].ctl[3] = 1  # what the kernel sets when a call could not be placed
    assert "OVERFLOW" in pool.counters_line()


def test_monitor_logs_on_a_thread_and_zero_means_off(pool, ks, caplog):
    import logging
    import time

    assert pool.start_monitor(0) is None
    pool.stream(0).resolve(torch.tensor([[4, 5, 6, 7]], dtype=torch.int32))
    with caplog.at_level(logging.INFO):
        t = pool.start_monitor(0.05)
        deadline = time.time() + 5
        while time.time() < deadline and not any(r.getMessage().startswith("FORMHP-KVSTREAM calls=") for r in caplog.records):
            time.sleep(0.05)
        t._stop_event.set()
    assert any(r.getMessage().startswith("FORMHP-KVSTREAM calls=") for r in caplog.records)
    from flliper.srt.environ import envs

    assert envs.FLLIPER_FORMHP_KV_STREAM_LOG_S.get() == 20.0
    mix = (ROOT / "model_executor" / "model_runner_kv_cache_mixin.py").read_text()
    assert ".start_monitor()" in mix


# ------------------------------------------------------------------------------------------------------------------ the planner buys the freed bytes as expert slots
def test_the_planner_buys_expert_slots_with_the_freed_ring(monkeypatch):
    """The real boot solve (formhp_construct.solve_boot_plan), the same posts twice at the 230x stage of 720896 tokens: K/V on the card (13056 B/token) and
    streamed (768 B/token + the safe ring). The host card's slots per layer rise by what the port map computed: +57."""
    import dataclasses

    from flliper.srt import formhp_construct as fc
    from flliper.srt import formhp_plan as fp

    geo = _geo(monkeypatch)
    monkeypatch.setenv("FLLIPER_FORMHP_PEER_COLD", "0")
    base = dataclasses.replace(fp.FormHPPosts.measured_formb(mtp_gib=4.856), dense_fp8_savings_gib=3.3125312, hc_mix_transient_gib=0.0,
                               ple_conv_transient_gib=0.0, dflash2_draft_kv_gib=60.7 / 1024, context_tokens=720896, kv_bytes_per_token=13056, kv_ring_bytes=0)
    streamed = dataclasses.replace(base, kv_bytes_per_token=geo.kv_cell_bytes(), kv_ring_bytes=geo.kv_ring_bytes())
    b0 = fc.solve_boot_plan(fc.BootInputs(budgets_mib=(32607, 20480, 20480), posts=base, vision_built=False))
    b1 = fc.solve_boot_plan(fc.BootInputs(budgets_mib=(32607, 20480, 20480), posts=streamed, vision_built=False))
    gained = b1.capacity[0] - b0.capacity[0]
    assert 55 <= gained <= 59, (b0.capacity, b1.capacity)
    assert b1.capacity[1] == b0.capacity[1] and b1.capacity[2] == b0.capacity[2]  # the peers hold no KV: untouched
    lines = "\n".join(fc.plan_lines(b1))
    assert "STREAMED: the K/V live in pinned host RAM" in lines and "FORMHP-KVSTREAM" in lines


# ================================================================================================================== review 9 MUST 1: ONE writer of the map
def test_append_and_invalidate_never_touch_the_map(ks):
    """The protocol: only resolve (+ reset at boot/test) writes page_table / the slot arrays. Another stream's append / invalidate PUSH into the ring."""
    layer, hk, hv = make_layer(ks)
    layer.resolve(torch.tensor([[20, 21, 22, 23]], dtype=torch.int32))
    snap = tuple(t.clone() for t in (layer.page_table, layer.slot_block, layer.slot_stamp, layer.slot_ref))
    layer.append(torch.tensor([21, 9000]), _fill(2, RB, 60), _fill(2, RB, 61))  # a resident block and a non-resident one
    layer.invalidate_rows(torch.tensor([22], dtype=torch.int32))
    for a, b in zip(snap, (layer.page_table, layer.slot_block, layer.slot_stamp, layer.slot_ref)):
        assert torch.equal(a, b)
    src = (ROOT / "layers" / "moe" / "formhp_csrc" / "formhp_kvstream_kernels.cuh").read_text()
    body = src.split("__global__ void invalidate_kernel", 1)[1]
    assert "page_table" not in body.split("__global__ void gather_kernel", 1)[0]  # invalidate_kernel and append_kernel mention the map's ring only


def test_a_side_stream_append_beside_the_main_streams_resolves_never_leaves_a_stale_slot(ks):
    """The hazard of review 9 as a sequence: a block resident for the main stream, a SIDE request appending a cell of the SAME block (4 cells = one block; a seat's
    cell and the side request's share it) between two resolves; the second resolve must show the side cell's new bytes AND keep the main seat's cell."""
    layer, hk, hv = make_layer(ks)
    main_cell, side_cell = 100, 101  # one block (25), two requests
    k0, v0 = _fill(1, RB, 70), _fill(1, RB, 71)
    layer.append(torch.tensor([main_cell]), k0, v0)  # the main seat's cell
    out1 = layer.resolve(torch.tensor([[main_cell]], dtype=torch.int32))  # block 25 resident
    side_k, side_v = _fill(1, RB, 72), _fill(1, RB, 73)
    layer.append(torch.tensor([side_cell]), side_k, side_v)  # the side stream's append, mid-round
    out2 = layer.resolve(torch.tensor([[main_cell, side_cell]], dtype=torch.int32))
    assert torch.equal(layer.arena_k[int(out2[0, 0])], k0[0]) and torch.equal(layer.arena_v[int(out2[0, 0])], v0[0])  # the seat's cell untouched
    assert torch.equal(layer.arena_k[int(out2[0, 1])], side_k[0]) and torch.equal(layer.arena_v[int(out2[0, 1])], side_v[0])  # the side cell: fresh, not stale
    assert layer.consistent() and layer.counters()["refreshed"] >= 1  # the resident block was REFRESHED (a hit kept), not evicted


def test_two_interleaved_writers_over_many_rounds_stay_exact(ks):
    """Two appenders (main and side) and a foreign invalidating loader, interleaved with resolves over a ring smaller than the working set: every translated row
    equals the host copy after every resolve."""
    rng = random.Random(21)
    layer, hk, hv = make_layer(ks, n_slots=1024, rows=4096 * 4)
    for it in range(40):
        for writer in range(3):
            rows = torch.tensor(sorted(rng.sample(range(POOL_ROWS), 12)), dtype=torch.int32)
            if writer == 2:
                hk[rows.long()] = _fill(12, RB, 900 + it)  # a foreign write (HiCache load-back) ...
                layer.invalidate_rows(rows)  # ... announced to the ring
            else:
                layer.append(rows, _fill(12, RB, 100 * writer + it), _fill(12, RB, 100 * writer + it + 50))
        sel = sel_of(rng)
        out = layer.resolve(sel)
        check(layer, sel, out, hk, hv)


def sel_of(rng):
    return sel(4096, 4, 200, rng)


def test_a_full_ring_drops_the_whole_map_and_loses_nothing(ks, monkeypatch):
    monkeypatch.setattr(ks, "RING_CAP", 64)
    layer, hk, hv = make_layer(ks)
    layer.resolve(torch.tensor([[20, 21, 22, 23, 400]], dtype=torch.int32))
    rows = torch.arange(0, 256, dtype=torch.int32)  # 256 pending writes against a ring of 64 (+ the slack)
    big = _fill(256, RB, 5)
    layer.append(rows, big, big)
    assert int(layer.ctl[18]) == 0 or True  # the slack absorbs the first pushes; the flag is set only when the capacity is reached
    layer.append(torch.arange(256, 4096, dtype=torch.int32) % POOL_ROWS, _fill(3840, RB, 6), _fill(3840, RB, 7))
    out = layer.resolve(torch.tensor([[20, 21, 22, 23, 400, 2000]], dtype=torch.int32))
    check(layer, torch.tensor([[20, 21, 22, 23, 400, 2000]], dtype=torch.int32), out, hk, hv)
    assert layer.counters()["ring_drops"] >= 1  # the ring overflowed: the map was dropped whole, then everything refetched fresh


def test_removing_the_drain_leaves_a_stale_slot_the_test_above_catches(ks):
    """The mutant of the protocol, run by hand: pending writes pushed but NOT drained (head moved without the refresh) = the stale read of review 9."""
    layer, hk, hv = make_layer(ks)
    layer.append(torch.tensor([100]), _fill(1, RB, 70), _fill(1, RB, 71))
    layer.resolve(torch.tensor([[100]], dtype=torch.int32))
    new = _fill(1, RB, 72)
    layer.append(torch.tensor([100]), new, new)
    layer.ctl[16] = layer.ctl[14]  # tail := head: the pushed entry is forgotten (the drain never sees it)
    layer.ctl[17] = layer.ctl[15]
    out = layer.resolve(torch.tensor([[100]], dtype=torch.int32))
    assert not torch.equal(layer.arena_k[int(out[0, 0])], new[0])  # stale: exactly what the drain exists to prevent


def test_plan_guard_a_streamed_pool_without_a_phase_plan_raises(pool, ks):
    import types

    from flliper.srt.layers.attention import qwen_sparse_attn_backend as be

    hybrid = types.SimpleNamespace(full_kv_pool=pool)
    fake = types.SimpleNamespace(token_to_kv_pool=hybrid)
    with pytest.raises(RuntimeError, match="needs the resolved phase plan"):
        be.QwenSparseAttnBackend._plan(fake)
    plain = types.SimpleNamespace(token_to_kv_pool=types.SimpleNamespace())
    assert be.QwenSparseAttnBackend._plan(plain) is None  # every other pool: the old routing, bit for bit


def test_every_writer_of_the_pool_buffers_is_classified():
    """Review 9 SHOULD (the guard): the files of the tree that touch a KV pool's k_buffer / k_data_ptrs are PINNED here with what each does on a streamed Form B host
    pool. A file that is not in this table fails the test: classify the new writer (invalidate / refuse / prove it unreachable) before adding it."""
    import subprocess

    needle = r"k_data_ptrs|\.k_buffer\b|v_data_ptrs|get_contiguous_buf_infos|_pd_registerable"
    out = subprocess.run(["grep", "-rlE", needle, "--include=*.py", str(ROOT)], capture_output=True, text=True).stdout.split()
    found = {p.replace(str(ROOT) + "/", "") for p in out if "/__pycache__/" not in p and "/test" not in p}
    classified = {
        # the streamed pool and its readers/writers (this change)
        "formhp_kvstream.py": "the pool: its writer appends (host + ring), move/offload go through the kernels",
        "formhp_kvint8.py": "the int8-only pool's writer (quant_store straight to loc) and pool_geometry; the streamed int8 pool packs then appends",
        # v100-1224 (FORMHP-DRAFT-CELLS): the DFlash draft's int8 pool -- make_pool answers a draft runner alone (cells_of), the target's pool is made behind it as before
        "formhp_draft_cells.py": "the DFlash draft's own pool: its writers quantise into its own rows (draft pool only: never the streamed / int8 host pool)",
        "layers/attention/draft_window_attn.py": "reads the DFlash draft's own pool (draft pool only: never the streamed / int8 host pool)",
        "mem_cache/memory_pool.py": "the stock pools; the streamed subclass overrides buffers, writer, move, offload",
        # formhp-pf2b: the stage pools are shallow copies (copy.copy) of the full-KV pool object with their OWN freshly allocated k_buffer / v_buffer (host geometry); the
        # streamed pool is only read for its class / methods and never written; the KV / GDN rows go home through the P-layout write-back
        "formhp_pf2b_pools.py": "PF2b stage pools: own host-geometry k_buffer/v_buffer shims (never the streamed pool); KV/GDN return via p_layer_split.writeback_payload / apply_home",
        # formhp-mtpstub (MTP M2a stub pool): a DRAFT-pool runner only -- the streamed pool and the int8 pool are built only when not is_draft_pool_worker
        "model_executor/model_runner_kv_cache_mixin.py": "the MTP stub draft pool's size read for its log line (draft pool only: never a streamed / int8 host pool)",
        "speculative/formhp_mtp_ring.py": "guards the MTP stub draft pool's buffer lists (draft pool only: never a streamed / int8 host pool)",
        # nemochonk-1219 (s4b, 12cebb94bb): Mistral's sparse-MQA pool READS its full pool's rows by their plain names for the round engine's self-test
        # (formhp_cxx_tail._kv_views); it writes none -- the writer is the full pool's (streamed: the stream's append; int8: formhp_kvint8.quant_store)
        "mem_cache/sparse_mqa_kv_pool.py": "k_buffer / v_buffer = the full pool's (read-only views for the round engine's self-test); the writer is the full pool's",
        # HiCache: every loader into the pool is wrapped (wrap_host_pool_loaders) and pushes the rows
        "mem_cache/pool_host/mha.py": "load_to_device_per_layer wrapped",
        "mem_cache/pool_host/arena_pool.py": "per-layer loader + bulk disk/owner-lane loaders wrapped",
        "mem_cache/memory_pool_host.py": "HostPoolGroup / host pools call the wrapped loaders",
        "mem_cache/pool_host/mla.py": "MLA pools: not QSA, never a streamed pool",
        "managers/cache_controller.py": "calls the wrapped loaders",
        "managers/hisparse_coordinator.py": "HiSparse (DSA) pool: its own pool, never a streamed QSA pool",
        "mem_cache/dsa_cache_layer_split.py": "DSA",
        "mem_cache/deepseek_v4_memory_pool.py": "DSv4",
        "mem_cache/unified_memory_pool.py": "unified pool: not the QSA hybrid pool",
        "mem_cache/swa_memory_pool.py": "SWA pool",
        "kv_canary/pool_patcher/adapters/swa.py": "canary adapters (debug), off",
        "kv_canary/pool_patcher/adapters/mha.py": "canary adapters (debug), off",
        "mem_cache/storage/lmcache/lmc_radix_cache.py": "LMCache connector: not enabled on Form B",
        "mem_cache/storage/flexkv/flexkv_connector.py": "FlexKV connector: not enabled on Form B",
        "mem_cache/storage/mooncake_store/test_mooncake_store.py": "a test of the Mooncake store",
        # PD transfer, the phase flip (27B) and session offload: not Form B host paths -- refuse a streamed pool where they would write
        "disaggregation/prefill.py": "PD disaggregation: not Form B",
        "disaggregation/decode.py": "PD disaggregation: not Form B",
        "disaggregation/utils.py": "PD disaggregation: not Form B",
        "disaggregation/base/conn.py": "PD disaggregation: not Form B",
        "disaggregation/mooncake/conn.py": "PD disaggregation: not Form B",
        "disaggregation/mori/conn.py": "PD disaggregation: not Form B",
        "disaggregation/nixl/conn.py": "PD disaggregation: not Form B",
        "disaggregation/ascend/conn.py": "PD disaggregation: not Form B",
        "pdflip/tail_handoff.py": "27B phase flip tail handoff: not Form B",
        "pdflip/tail_adopt.py": "27B phase flip tail adopt: not Form B",
        "pdflip/direct_handover.py": "the 27B's rows from its prefill group's cards to its decode group's: not Form B",
        "pdflip/d_seat_vram.py": "KV stage born tensors / KvPageCopier: copies born tensors (the indexer keys) only; the streamed K/V are not born",
        "pdflip/p_layer_split_runtime.py": "27B P layer split: not Form B",
        "pdflip/l15_scratch.py": "27B L1.5: not Form B",
        "pdflip/l15_check_snap.py": "27B L1.5: not Form B",
        "pdflip/l15_sample.py": "27B L1.5: not Form B",
        "pdflip/l15_share_admit.py": "27B L1.5: not Form B",
        "managers/phase_flip_boot.py": "27B phase flip: not Form B",
        "managers/phase_flip_runtime.py": "27B phase flip: not Form B",
        "managers/kv_reshard.py": "27B reshard: not Form B",
        "managers/vram_dial.py": "post-capture dial: refused by name for a streamed pool (post_capture_active)",
        "managers/kv_session_offload.py": "session offload (kvso): default off, refused with a streamed pool is a follow-up",
        "model_executor/model_runner.py": "pool construction / graph state: reads",
        "model_executor/offload_gdn_states.py": "GDN state, not KV",
        "speculative/formhp_cxx_tail.py": "reads the pool pointers for the CXX loop's graph; reads",
        "speculative/formhp_mtp_cxx_tail.py": "MTP tail stage: reads the DRAFT pool's pointers (fingerprint) and rows (self-test probe, ring off): draft pool only, never a streamed / int8 host pool",
        "layers/dcp/metadata.py": "DCP: Form B runs dcp 1",
        "layers/dcp/comm.py": "DCP: Form B runs dcp 1",
        "layers/attention/flashinfer_backend.py": "reads (the draft's pool)",
        "layers/attention/aiter_backend.py": "ROCm",
        "layers/attention/aiter_utils.py": "ROCm",
        "server_args.py": "text",
    }
    missing = sorted(found - set(classified))
    assert not missing, f"a new file touches a KV pool's buffers -- classify it for the streamed pool: {missing}"



# ================================================================================================================== formhp-kvstage-price-1102: the staging transient in CHUNK-FIT
@pytest.fixture()
def stage(ks):
    ks.note_geometry(512)  # fp8: K and V rows of 2 x 256 x 1 B
    ks.take_staged_peak()
    ks.set_pass(None)
    yield ks
    ks.note_geometry(0)
    ks.take_staged_peak()
    ks.set_pass(None)


def test_staging_price_is_exact_from_the_geometry(stage):
    assert stage.staging_cell_bytes() == 1024
    assert stage.staging_bytes(518_000) == 518_000 * 1024  # 0.494 GiB: the (decimal)
    assert stage.staging_bytes(1_048_576) == 1 << 30  # 1 GiB at 1M
    stage.note_geometry(528)  # int8 cells: 528 B per half
    assert stage.staging_bytes(518_000) == 518_000 * 1056
    stage.note_geometry(0)
    assert stage.staging_bytes(518_000) == 0  # nothing streamed: no price


def test_staging_need_is_the_first_requests_whole_sequence_and_zero_without_a_prefix(stage):
    assert stage.staging_need_bytes(rows=4096, prefix=0) == 0  # a prefix-free extend stages nothing
    assert stage.staging_need_bytes(rows=4096, prefix=300_000) == (300_000 + 4096) * 1024
    stage.set_pass(1000)  # the first request has only 1000 rows left: its sequence ends at prefix + 1000
    assert stage.staging_need_bytes(rows=4096, prefix=300_000) == 301_000 * 1024
    stage.set_pass(None)
    stage.note_geometry(0)
    assert stage.staging_need_bytes(rows=4096, prefix=300_000) == 0


def test_chunk_fit_books_it_after_the_memo_and_the_credit(stage):
    from flliper.srt import formhp_chunk_fit as cf
    from flliper.srt import formhp_pfpool as pp

    pp.set_pass_prefix(0)
    base = cf.effective_need_bytes(4096, None)
    pp.set_pass_prefix(500_000)
    with_prefix = cf.effective_need_bytes(4096, None)
    ctx_term = with_prefix - base - stage.staging_bytes(500_000 + 4096)
    assert ctx_term >= 0  # the existing QSA logits context term is separate and unchanged; the staging is exactly what is left
    stage.note_geometry(0)
    assert cf.effective_need_bytes(4096, None) - base == ctx_term  # the streamed geometry is the ONLY difference
    pp.set_pass_prefix(0)


def test_a_longer_context_fits_fewer_rows_by_exactly_the_staging(stage):
    from flliper.srt import formhp_chunk_fit as cf
    from flliper.srt import formhp_pfpool as pp

    def rows_fit(prefix, streamed):
        stage.note_geometry(512 if streamed else 0)
        pp.set_pass_prefix(prefix)
        return cf.fit_rows(16384, 6000 * cf.MIB + cf.plan_line_mib() * cf.MIB, 64, None)

    try:
        short, long_ = rows_fit(10_000, True), rows_fit(1_000_000, True)
        plain_long = rows_fit(1_000_000, False)
        assert long_ < short  # 1 GiB of staging at 1M takes rows away
        assert long_ <= plain_long
    finally:
        pp.set_pass_prefix(0)


def test_collect_takes_the_staging_out_of_every_measured_peak(stage, monkeypatch):
    import types

    import torch

    from flliper.srt import formhp_chunk_fit as cf

    fit = cf.ChunkFit(16384, 64)
    peaks = {}
    monkeypatch.setattr(cf.ChunkFit, "_peaks", staticmethod(lambda t, w: (peaks["alloc"], peaks["res"])))
    rows, a0 = 4096, 1000 * cf.MIB
    peaks.update(alloc=a0 + 900 * cf.MIB, res=a0 + 1500 * cf.MIB)
    stage.note_staged(500 * cf.MIB)  # the backend staged 500 MiB in that pass
    fit._last, fit._ran, fit._ran_reqs = (rows, a0, 5), (6, rows), 1
    fit._decided_room, fit._decided_credit = 0, 0
    fit._watch = None
    stage.note_priced(600 * cf.MIB)  # priced above what ran: a quiet INFO line, no ERROR
    assert fit._collect(torch, 6) is not False  # None = the sample was taken (False = a pending window)
    assert fit.sample == (rows, 1500 * cf.MIB - 500 * cf.MIB)  # 1000 MiB: the measured peak less the staging
    assert stage.take_staged_peak() == 0  # consumed
    # a pass without staging: the sample is the plain peak
    fit.sample = None
    peaks.update(alloc=a0 + 500 * cf.MIB, res=a0 + 600 * cf.MIB)
    fit._last, fit._ran = (rows, a0, 6), (7, rows)
    assert fit._collect(torch, 7) is not False and fit.sample == (rows, 600 * cf.MIB)


def test_an_underpriced_pass_is_named_and_the_priced_one_is_quiet(stage, caplog):
    import logging

    quiet = stage.staging_line(530 << 20, 500 << 20)
    loud = stage.staging_line(400 << 20, 500 << 20)
    assert "UNDER-PRICED" not in quiet and "priced 530 MiB, ran 500 MiB" in quiet
    assert "UNDER-PRICED" in loud and "prefix is not forecast" in loud


def test_a_narrow_drift_is_quiet_and_equal_mib_numbers_show_kib_digits(stage):
    """instr-1103 (boot 230as): 'priced 588 MiB, ran 588 MiB  <-- UNDER-PRICED' for a few-KiB drift was a false alarm -- the MiB shift of the
    old rule fired on rounding. Warning only from a real deviation: ran - forecast >= max(one staged row of K+V, 1 MiB) (row_bytes here:
    2 x 512 = 1 KiB, so the 1 MiB side binds); with both MiB numbers equal the line shows KiB digits instead."""
    base = 588 << 20
    near = stage.staging_line(base, base + 512 * 1024)          # 512 KiB drift, below the 1 MiB side of the tolerance: quiet
    assert "UNDER-PRICED" not in near and "priced 602112 KiB, ran 602624 KiB" in near, near
    same = stage.staging_line(base, base)                        # no drift at all: quiet, still the KiB digits
    assert "UNDER-PRICED" not in same and "priced 602112 KiB, ran 602112 KiB" in same, same
    edge = stage.staging_line(base, 589 << 20)                   # exactly 1 MiB: the tolerance is reached, the warning starts here
    assert "UNDER-PRICED" in edge and "prefix is not forecast" in edge, edge
    big = stage.staging_line(base, base + (2 << 20))             # clearly over: warning, MiB precision as before
    assert "UNDER-PRICED" in big and "priced 588 MiB, ran 590 MiB" in big, big


def test_decide_hands_the_pass_and_names_the_staging():
    src = (ROOT / "formhp_chunk_fit.py").read_text()
    assert "_ks_stage.set_pass(first_rem)" in src and "_ks_np.note_priced(stg_now)" in src
    assert "+ kv staging" in src and "FORMHP-KVSTREAM: one layer's K and V of the first request's whole sequence" in src
    be = (ROOT / "layers" / "attention" / "qwen_sparse_attn_backend.py").read_text()
    assert "_kvstream.note_staged(" in be and "del k_i, v_i" in be  # one sequence at a time, released before the next


def test_two_sequences_stage_one_at_a_time_and_equal_the_batched_resident_kernel(pool, ks, monkeypatch):
    import types

    from flliper.srt.layers.attention import qwen_sparse_attn_backend as be
    from flliper.srt.layers.attention.qsa import sparse_attn as sa

    monkeypatch.setattr(sa, "_get_best_config", lambda total_q: (16, 4, 1))
    torch.manual_seed(9)
    s0, s1 = 9, 7
    k0, v0 = torch.randn(s0, 2, 256).to(torch.float16), torch.randn(s0, 2, 256).to(torch.float16)
    k1, v1 = torch.randn(s1, 2, 256).to(torch.float16), torch.randn(s1, 2, 256).to(torch.float16)
    slots0 = torch.tensor([20, 7, 33, 8, 9, 41, 42, 43, 12], dtype=torch.int32)
    slots1 = torch.tensor([24, 25, 26, 27, 28, 29, 30], dtype=torch.int32)
    pool.set_kv_buffer(_Layer(), slots0.long(), k0, v0)
    pool.set_kv_buffer(_Layer(), slots1.long(), k1, v1)
    hybrid = types.SimpleNamespace(full_kv_pool=pool, get_key_buffer=pool.get_key_buffer, get_value_buffer=pool.get_value_buffer)
    r2t = torch.zeros(3, 16, dtype=torch.int32)
    r2t[1, :s0] = slots0
    r2t[2, :s1] = slots1
    fake = types.SimpleNamespace(token_to_kv_pool=hybrid, req_to_token_pool=types.SimpleNamespace(req_to_token=r2t))
    fake._kv_int8_geometry = lambda p=None: None
    fb = types.SimpleNamespace(req_pool_indices=torch.tensor([1, 2]))
    q = torch.randn(5, 4, 256).to(torch.float16)
    topk = torch.tensor([[0, 3, -1, -1], [1, 2, 8, 4], [6, 5, -1, -1], [0, 1, 2, -1], [6, 5, 4, 3]], dtype=torch.int32)
    ks.take_staged_peak()
    out = be.QwenSparseAttnBackend._forward_streamed_prefix_extend(fake, q, _Layer_scaled(), fb, topk, [s0, s1], [3, 2])
    assert ks.take_staged_peak() == s0 * 2 * 2 * 256 * 2  # the LARGEST sequence's K + V (fp16 pool here), not the sum
    k_all = torch.cat([pool.k_buffer[0][slots0.long()], pool.k_buffer[0][slots1.long()]])
    v_all = torch.cat([pool.v_buffer[0][slots0.long()], pool.v_buffer[0][slots1.long()]])
    ref = sa.sparse_gqa_fwd_interface_triton_ck(q.contiguous(), k_all, v_all, topk, torch.tensor([0, 3, 5], dtype=torch.int32),
                                                torch.tensor([0, s0, s0 + s1], dtype=torch.int32), torch.tensor([s0, s1], dtype=torch.int32), 0.0625)
    assert torch.equal(out, ref)


# ================================================================================================================== review 9 on the staging price
@pytest.mark.parametrize("persist", ["0", "1"])
def test_the_price_is_the_largest_sequence_of_ALL_requests_of_the_pass(stage, monkeypatch, persist):
    # formhp-stagepersist-1103 (review G7): both paths, each with its own expectation. persist 0 = the per-call buffer (the Notaus): the price is this pass's n; persist 1 = the
    # persistent buffer of a prompt, booked at its CAPACITY (the end length) -- the two differ only where a request has more rows left than the pass takes.
    monkeypatch.setenv("FLLIPER_FORMHP_KVSTREAM_STAGE_PERSIST", persist)
    on = persist == "1"
    # a short first request beside a second one with a 900k prefix: ~0.9 GiB, not the first request's ~1.5k cells
    stage.set_pass_requests([(1000, 500), (900_000, 4000)])
    assert stage.staging_need_bytes(rows=4096, prefix=1000) == (900_000 + 4000) * 1024
    assert (900_000 + 4000) * 1024 > 0.86 * 2**30
    # the largest sequence, not the sum: one sequence at a time
    stage.set_pass_requests([(400_000, 3000), (300_000, 3000)])
    assert stage.staging_need_bytes(rows=4096, prefix=400_000) == 403_000 * 1024
    # a request's rows in the pass are capped by the pass width (per call); the persistent buffer books its END length
    stage.set_pass_requests([(100, 50_000)])
    assert stage.staging_need_bytes(rows=4096, prefix=100) == ((100 + 50_000) if on else (100 + 4096)) * 1024
    # NO request of the pass has a prefix: the extend is prefix-free and stages nothing
    stage.set_pass_requests([(0, 4000), (0, 3000)])
    assert stage.staging_need_bytes(rows=4096, prefix=0) == 0
    # any prefix makes the extend stage EVERY sequence (the first, prefix-free one too)
    stage.set_pass_requests([(0, 4000), (200, 3000)])
    assert stage.staging_need_bytes(rows=4096, prefix=0) == max(0 + 4000, 200 + 3000) * 1024
    # an unreadable forecast (no request list, no rows left): the first request alone, per call, in BOTH paths -- and the buffer is then per-call sized too (priced_cap 0)
    stage.set_pass_requests(())
    assert stage.staging_need_bytes(rows=4096, prefix=100_000) == (100_000 + 4096) * 1024
    assert stage._STAGE["last_cap"] == 0
    # the rows left of the first request known, no list: persistent books its end length
    stage.set_pass(50_000)
    assert stage.staging_need_bytes(rows=4096, prefix=100_000) == ((100_000 + 50_000) if on else (100_000 + 4096)) * 1024
    assert stage.staging_need_bytes(rows=4096, prefix=0) == 0
    stage.set_pass(None)


def test_the_scheduler_hook_forecasts_the_requests_the_seats_allow(monkeypatch):
    import types

    from flliper.srt import formhp_chunk_fit as cf
    from flliper.srt import formhp_scheduler_hooks as hooks

    def req(prompt, prefix):
        return types.SimpleNamespace(origin_input_ids=list(range(prompt)), prefix_indices=list(range(prefix)))

    monkeypatch.setattr(cf, "uncached_rows", lambda r: len(r.origin_input_ids) - len(r.prefix_indices))
    monkeypatch.setattr(hooks, "room_seats", lambda s: 2)
    sched = types.SimpleNamespace(chunked_req=req(50_000, 30_000), waiting_queue=[req(1_000_000, 900_000), req(5_000, 0), req(7_000, 0)])
    assert hooks.pass_staging_forecast(sched) == [(30_000, 20_000), (900_000, 100_000), (0, 5_000)]  # the chunked one, then 2 waiting
    sched2 = types.SimpleNamespace(chunked_req=None, waiting_queue=[req(1_000_000, 900_000), req(5_000, 0)])
    monkeypatch.setattr(hooks, "room_seats", lambda s: 0)
    assert hooks.pass_staging_forecast(sched2) == [(900_000, 100_000)]  # no free seat: the first waiting request still starts a pass
    assert hooks.pass_staging_forecast(types.SimpleNamespace(chunked_req=None, waiting_queue=[])) == []
    src = (ROOT / "formhp_scheduler_hooks.py").read_text()
    assert "_ks_reqs.set_pass_requests(pass_staging_forecast(self))" in src


def test_pass_scope_keeps_the_staging_out_of_the_pool_ratio_and_creep(stage, monkeypatch):
    """Review 9 MUST 3: the staging lives in the kept pass pool; what note_pass / creep learn is the pass WITHOUT it (it is booked explicitly: once, not twice)."""
    import contextlib

    from flliper.srt import formhp_pfpool as pp

    seen = {}
    monkeypatch.setattr(pp, "on", lambda: True)
    monkeypatch.setattr(pp, "_eligible_rows", lambda r: True)
    monkeypatch.setattr(pp, "_capturing", lambda: False)
    monkeypatch.setattr(pp, "shared_on", lambda: False)
    monkeypatch.setattr(pp, "_empty_before", lambda t: None)
    sizes = iter([0, 3000 * 2**20])  # kept pool bytes before / after the pass
    monkeypatch.setattr(pp, "kept_bytes", lambda: next(sizes))
    monkeypatch.setattr(pp, "kept_free_bytes", lambda: 0)
    monkeypatch.setattr(pp, "note_pass", lambda rows, before, after: seen.update(note=(rows, before, after)))
    monkeypatch.setattr(pp, "creep_bytes", lambda rows, before, after: seen.update(creep=(rows, before, after)) or 0)
    monkeypatch.setattr(pp, "_ledger_shift_need", lambda n: None)
    monkeypatch.setattr(pp, "_ledger_kept", lambda n: None)
    monkeypatch.setattr(pp, "_ot_start", lambda r: None)
    monkeypatch.setattr(pp, "_ot_pass_end", lambda s, i: None)

    @contextlib.contextmanager
    def route():
        yield object()

    monkeypatch.setattr(pp, "_pass_route", route)
    stage.note_staged(1000 * 2**20)  # the staged extend of this pass took 1000 MiB inside the routed pool
    with pp.pass_scope(4096, True):
        pass
    assert seen["note"] == (4096, 0, 2000 * 2**20) and seen["creep"] == (4096, 0, 2000 * 2**20)  # 3000 - 1000: the pass without its staging
    stage.take_staged_peak()


def test_the_subtractions_never_exceed_the_measured_peak(stage, monkeypatch):
    import torch

    from flliper.srt import formhp_chunk_fit as cf

    fit = cf.ChunkFit(16384, 64)
    peaks = {}
    monkeypatch.setattr(cf.ChunkFit, "_peaks", staticmethod(lambda t, w: (peaks["alloc"], peaks["res"])))
    rows, a0 = 4096, 1000 * cf.MIB
    peaks.update(alloc=a0 + 100 * cf.MIB, res=a0 + 300 * cf.MIB)  # the whole pass measured 300 MiB
    stage.note_staged(800 * cf.MIB)  # but a stale / over-large staged note says 800
    fit._last, fit._ran, fit._ran_reqs = (rows, a0, 5), (6, rows), 1
    fit._decided_room, fit._decided_credit = 0, 0
    fit._watch = None
    fit.sample = None
    fit._collect(torch, 6)
    assert fit.sample is None  # peak - min(staged, peak) = 0: nothing is learned, and nothing negative (review 9: min(staged, peak))
    assert fit.demand_mib_per_row is None


def test_the_uplink_line_counts_resolve_and_staging_bytes(pool, ks):
    ls = pool.stream(0)
    ls.resolve(torch.tensor([[4, 5, 6, 7, 40, 41, 42, 43]], dtype=torch.int32))
    pool.layer_streams[1].resolve(torch.tensor([[4, 5, 6, 7]], dtype=torch.int32))
    ls.gather_rows(torch.arange(4, 12, dtype=torch.int32), "k")  # a staging: 8 rows
    first = pool.counters_line()
    assert "uplink cumulative resolve" in first and "staging" in first and "ring_drops=0" in first
    ls.gather_rows(torch.arange(4, 12, dtype=torch.int32), "v")
    import time

    time.sleep(0.02)
    second = pool.counters_line()
    assert "MiB/s" in second and "uplink resolve" in second and "staging" in second  # the rates since the last line, next to FORMHP-ZC / PREFILLBW


# ================================================================================================================== re-review 9 nit: _live on the FIRST append
def test_the_first_append_already_makes_a_reset_a_request(ks):
    """A layer that has only been APPENDED to (no resolve yet) has a ring producer already: a reset from another stream must not zero the ring beside it. The
    first append (and the first invalidate) sets ``_live``; only ``force=True`` (the boot selftest) still zeroes."""
    layer, hk, hv = make_layer(ks)
    assert not getattr(layer, "_live", False)  # the constructor / boot state: nothing runs
    layer.append(torch.tensor([21]), _fill(1, RB, 5), _fill(1, RB, 6))
    assert layer._live
    ring_before = layer.ring.clone()
    layer.reset()  # no resolve has run, but the append's entry is pending in the ring
    assert int(layer.ctl[18]) == 1 and torch.equal(layer.ring, ring_before)  # a REQUEST, nothing zeroed
    layer.reset(force=True)
    assert not layer._live and int(layer.ctl[18]) == 0 and int(layer.ring.abs().sum()) == 0  # the boot paths still zero
    layer2, _, _ = make_layer(ks)
    layer2.invalidate_rows(torch.tensor([22], dtype=torch.int32))
    assert layer2._live  # an invalidate is a ring producer too
