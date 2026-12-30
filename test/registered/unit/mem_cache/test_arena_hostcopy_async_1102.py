"""formhp-l2l3async-1102 (strand 5): L2 / L3 load and save of a STREAMED KV pool off TP0's scheduler thread.

Boots 145213 / 165056 / 175900: the scheduler thread sat 4-7 s in _load_pages_all_layers (arena_pool.py:2620), _load_disk_pages_all_layers
(:2287) and _backup_paged_copy (:2842) -> > 10 s -> TP1/TP2 FormhpPeerDeadline. Since KV streaming (7556c6e96) the
streamed pool's k_buffer[l] is its PINNED HOST COPY (a CPU tensor), so these paths ran as host memcpys of the whole prefix in the scheduler
thread. The fix copies arena <-> host copy (and the L3 stage -> host copy) with ONE launch of the hicache pointer kernel on the caller's
stream; here the kernel is replayed on the CPU by arena_gather.emulate_all_mla (its pointer math), bytes compared against the torch path.

Hermetic: the real ArenaMHAHostPool methods on bare instances with CPU tensors (the pattern of test_arena_page_load_duplicate_rows_1424)."""
from __future__ import annotations

import os
import time
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt.mem_cache.pool_host import arena_pool as ap  # noqa: E402
from flliper.srt.pdflip import arena_gather as ag  # noqa: E402


def _geometry(P, L, H, D, dtype, slots):
    e = torch.empty(0, dtype=dtype).element_size()
    cell = H * D * e
    block = P * cell
    pb = 2 * L * block + 16  # a page tail like the real layout's header room (offsets stay 16-aligned)
    k_offs = [l * block for l in range(L)]
    v_offs = [L * block + l * block for l in range(L)]
    return cell, block, pb, k_offs, v_offs


def _pool(P=4, L=3, H=2, D=8, dtype=torch.float16, slots=12, seed=0):
    cell, block, pb, k_offs, v_offs = _geometry(P, L, H, D, dtype, slots)
    pool = object.__new__(ap.ArenaMHAHostPool)
    pool._arena_page_tokens = P
    g = torch.Generator().manual_seed(seed)
    pool._page_view = torch.randint(0, 256, (slots, pb), dtype=torch.uint8, generator=g)
    pool._page_bytes = pb
    pool._k_offs_b, pool._v_offs_b = k_offs, v_offs
    pool._k_offs, pool._v_offs = k_offs, v_offs
    pool._data_base = int(pool._page_view.data_ptr())
    pool._all_pinned = True  # the bind's pre-pin registered the whole region (FLLIPER_HICACHE_ARENA_PREPIN=1, the default)
    pool.head_num, pool.head_dim, pool.dtype = H, D, _store(dtype)  # the host pool carries the device pool's store dtype
    pool.element_dim = H * D
    pool.pin_slots = lambda s: 0
    pool._page_stages = None
    pool._page_events = None
    pool._page_loaded_key = None
    pool._page_key_hint = None
    pool._dma_piece_pages = 1 << 20
    pool._page_mode = None
    pool.row_slot = None
    return pool, cell


def _store(dtype):
    """The pool's store dtype: an fp8 KV lives as uint8 rows (MHATokenToKVPool.store_dtype), as the streamed host copy does."""
    return torch.uint8 if dtype == torch.float8_e4m3fn else dtype


def _streamed(rows, L, H, D, dtype, seed=1):
    g = torch.Generator().manual_seed(seed)
    sd = _store(dtype)
    kb = [torch.randint(0 if sd == torch.uint8 else -50, 50, (rows, H, D), generator=g).to(sd) for _ in range(L)]
    vb = [torch.randint(0 if sd == torch.uint8 else -50, 50, (rows, H, D), generator=g).to(sd) for _ in range(L)]
    return _sp(kb, vb, H * D * kb[0].element_size())


INVALIDATED = []


def _sp(kb, vb, row_bytes):
    """A streamed pool stand-in: the host copies, their device pointers, and the ring calls the KV-stream wrapper makes after a load."""
    lss = [types.SimpleNamespace(_hk=int(kb[l].data_ptr()), _hv=int(vb[l].data_ptr()), row_bytes=row_bytes,
                                 invalidate_rows=lambda di, l=l: INVALIDATED.append((l, int(di.numel()))))
           for l in range(len(kb))]
    return types.SimpleNamespace(kv_streamed=True, k_buffer=kb, v_buffer=vb, layer_streams=lss,
                                 invalidate_layer_rows=lambda layer, di: INVALIDATED.append((layer, int(di.numel()))))


def _clone(dp):
    kb = [t.clone() for t in dp.k_buffer]
    vb = [t.clone() for t in dp.v_buffer]
    return _sp(kb, vb, dp.layer_streams[0].row_bytes)


@pytest.fixture(autouse=True)
def _state(monkeypatch):
    getattr(ap, "_HOSTCOPY_UNPINNED_SAID", set()).clear()
    h = getattr(ap, "_HOSTCOPY", None)
    if h is not None:
        for k in ("load", "disk", "save"):
            h[k] = None
        h["verified"].clear()
    monkeypatch.delenv("FLLIPER_FORMHP_ARENA_HOSTCOPY_BUNDLE", raising=False)
    yield


def _emulate(monkeypatch, counter=None):
    def launch(ptr_dst, idx_dst, ptr_src, idx_src, s_src, s_dst, el):
        if counter is not None:
            counter.append(int(torch.as_tensor(idx_dst).numel()))
        ag.emulate_all_mla(ptr_dst, idx_dst, ptr_src, idx_src, s_src, s_dst, el)
    monkeypatch.setattr(ap, "_HOSTCOPY_LAUNCH", launch, raising=False)


def _torch_path(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_ARENA_HOSTCOPY_BUNDLE", "0")


@pytest.mark.parametrize("dtype", [torch.float16, torch.float8_e4m3fn])
def test_l2_load_into_the_host_copy_is_bit_identical_to_the_torch_page_load(monkeypatch, dtype):
    P, L, H, D = 4, 3, 2, 16 if dtype == torch.float8_e4m3fn else 8
    pool, cell = _pool(P, L, H, D, dtype)
    rows = 64
    dp = _streamed(rows, L, H, D, dtype)
    ref = _clone(dp)
    slots = torch.tensor([7, 2, 3, 9, 0], dtype=torch.int64)
    didx = torch.randperm(rows)[: slots.numel() * P]
    _torch_path(monkeypatch)
    ap.ArenaMHAHostPool._load_pages_all_layers(pool, ref, slots, didx)
    monkeypatch.delenv("FLLIPER_FORMHP_ARENA_HOSTCOPY_BUNDLE")
    n = []
    _emulate(monkeypatch, n)
    ap.ArenaMHAHostPool._load_pages_all_layers(pool, dp, slots, didx)
    assert n == [slots.numel() * P], n  # ONE launch (all 2L layers) for this load
    for l in range(L):
        assert torch.equal(dp.k_buffer[l].view(torch.uint8), ref.k_buffer[l].view(torch.uint8)), l
        assert torch.equal(dp.v_buffer[l].view(torch.uint8), ref.v_buffer[l].view(torch.uint8)), l
    assert ap._HOSTCOPY["load"] is True
    assert (0, slots.numel() * P) in INVALIDATED  # the KV-stream wrapper still told the ring after the load (formhp_kvstream.py:618)


def test_save_from_the_host_copy_is_bit_identical_to_the_torch_paged_copy(monkeypatch):
    P, L, H, D, dtype = 4, 3, 2, 8, torch.float16
    pool, cell = _pool(P, L, H, D, dtype, seed=3)
    pool_ref, _ = _pool(P, L, H, D, dtype, seed=3)
    dp = _streamed(64, L, H, D, dtype, seed=4)
    slots = torch.tensor([5, 1, 10], dtype=torch.int64)
    didx = torch.randperm(64)[: slots.numel() * P]
    _torch_path(monkeypatch)
    ap.ArenaMHAHostPool._backup_paged_copy(pool_ref, dp, slots, didx)
    monkeypatch.delenv("FLLIPER_FORMHP_ARENA_HOSTCOPY_BUNDLE")
    n = []
    _emulate(monkeypatch, n)
    ap.ArenaMHAHostPool._backup_paged_copy(pool, dp, slots, didx)
    assert n == [slots.numel() * P], n
    assert torch.equal(pool._page_view, pool_ref._page_view)  # every byte of every slot, untouched slots and page tails included


def test_l3_stage_scatter_is_bit_identical_to_the_torch_scatter(monkeypatch):
    P, L, H, D, dtype = 4, 3, 2, 8, torch.float16
    pool, cell = _pool(P, L, H, D, dtype)
    b = 5
    g = torch.Generator().manual_seed(9)
    host_stage = torch.randint(0, 256, (b, pool._page_bytes), dtype=torch.uint8, generator=g)
    dp = _streamed(64, L, H, D, dtype)
    ref = _clone(dp)
    loc = torch.tensor([0, 0, 2, 4, 1, 3, 3], dtype=torch.int64)
    ln = torch.tensor([0, 3, 1, 2, 0, 1, 2], dtype=torch.int64)
    dst = torch.tensor([10, 11, 20, 30, 40, 41, 42], dtype=torch.int64)
    for l in range(L):  # the torch scatter of _load_disk_pages_all_layers
        for off, buf in ((pool._k_offs_b[l], ref.k_buffer[l]), (pool._v_offs_b[l], ref.v_buffer[l])):
            blk = host_stage[:b, off:off + P * cell].view(b, P, cell)
            buf.index_copy_(0, dst, blk[loc, ln].reshape(-1).view(buf.dtype).view(-1, H, D))
    _emulate(monkeypatch)
    assert ap._hostcopy_disk_scatter(pool, dp, host_stage, b, loc, ln, dst) is True
    for l in range(L):
        assert torch.equal(dp.k_buffer[l].view(torch.uint8), ref.k_buffer[l].view(torch.uint8))
        assert torch.equal(dp.v_buffer[l].view(torch.uint8), ref.v_buffer[l].view(torch.uint8))


def test_a_wrong_copy_switches_the_bundle_off_and_the_torch_path_writes(monkeypatch):
    """The first load of a form is compared against the torch path; a kernel that writes wrong bytes switches the bundle off for good
    and the torch page load fills every row (never a silent wrong KV)."""
    P, L, H, D, dtype = 4, 3, 2, 8, torch.float16
    pool, cell = _pool(P, L, H, D, dtype)
    dp = _streamed(64, L, H, D, dtype)
    ref = _clone(dp)
    slots = torch.tensor([1, 2], dtype=torch.int64)
    didx = torch.arange(8)
    _torch_path(monkeypatch)
    ap.ArenaMHAHostPool._load_pages_all_layers(pool, ref, slots, didx)
    monkeypatch.delenv("FLLIPER_FORMHP_ARENA_HOSTCOPY_BUNDLE")
    monkeypatch.setattr(ap, "_HOSTCOPY_LAUNCH", lambda *a: None, raising=False)  # a kernel that writes nothing
    ap.ArenaMHAHostPool._load_pages_all_layers(pool, dp, slots, didx)
    assert ap._HOSTCOPY["load"] is False
    for l in range(L):
        assert torch.equal(dp.k_buffer[l].view(torch.uint8), ref.k_buffer[l].view(torch.uint8))


def test_a_device_pool_keeps_its_path(monkeypatch):
    """Not a streamed pool (no kv_streamed): the bundle declines, the device path is untouched."""
    P, L, H, D, dtype = 4, 3, 2, 8, torch.float16
    pool, cell = _pool(P, L, H, D, dtype)
    dp = _streamed(64, L, H, D, dtype)
    dp.kv_streamed = False
    n = []
    _emulate(monkeypatch, n)
    assert ap._hostcopy_load(pool, dp, torch.tensor([1]), torch.arange(4)) is False and n == []
    assert ap._hostcopy_save(pool, dp, torch.tensor([1]), torch.arange(4)) is False and n == []


# --------------------------------------------------------------------------------------------------------------------------------
# scheduler-thread time: production geometry (12 QSA layers, cell 2 x 256 fp8 = 512 B, 64 tokens a page)
# --------------------------------------------------------------------------------------------------------------------------------
PROD = dict(P=64, L=12, H=2, D=256, dtype=torch.float8_e4m3fn)


def _prod(tokens, monkeypatch, verified=True, plan_only=False):
    """plan_only: no bytes behind the rows (1-row buffers, a 1-slot page view) -- the launches are counting no-ops and the form is
    pre-verified, so only the index plan and the launches run (the 586k-token case would otherwise hold 2 x 7.2 GB of host RAM)."""
    P, L, H, D, dtype = PROD["P"], PROD["L"], PROD["H"], PROD["D"], PROD["dtype"]
    pages = tokens // P
    rows = 1 if plan_only else tokens
    pool, cell = _pool(P, L, H, D, dtype, slots=1 if plan_only else pages)
    dp = types.SimpleNamespace(kv_streamed=True,
                               k_buffer=[torch.zeros((rows, H, D), dtype=_store(dtype)) for _ in range(L)],
                               v_buffer=[torch.zeros((rows, H, D), dtype=_store(dtype)) for _ in range(L)])
    dp = _sp(dp.k_buffer, dp.v_buffer, cell)
    if verified and hasattr(ap, "_HOSTCOPY"):
        pb = pool._page_bytes
        ap._HOSTCOPY["verified"].update({("load", P, P, L, cell, pb), ("save", P, L, cell, pb)})
    return pool, dp, torch.arange(pages, dtype=torch.int64), torch.arange(tokens, dtype=torch.int64)


SCHED_MS = 25.0  # the scheduler thread may only enqueue: a few launches + the index plan


def test_the_scheduler_thread_only_enqueues_a_load(monkeypatch):
    """RED before the fix: the real _load_pages_all_layers on a streamed pool copies the prefix in host memory in the scheduler thread
    (8k tokens here: ~100 MB through two passes; 586k tokens = 7.2 GB -> seconds). After: the launches are enqueued (the kernel replaced
    by a counting no-op -- the copy is the GPU's, on the load stream) in a few ms; at 586k tokens 9 launches."""
    pool, dp, slots, didx = _prod(8192, monkeypatch)
    n = []
    monkeypatch.setattr(ap, "_HOSTCOPY_LAUNCH", lambda pd, idd, ps, isr, *a: n.append(int(idd.numel())), raising=False)
    t0 = time.perf_counter()
    ap.ArenaMHAHostPool._load_pages_all_layers(pool, dp, slots, didx)
    ms = (time.perf_counter() - t0) * 1e3
    assert ms < SCHED_MS and sum(n) == 8192, (ms, n)
    # the 586k-token prefix of the crash boots: the plan and the launches only (no bytes move on the CPU)
    pool, dp, slots, didx = _prod(586 * 1024 // 64 * 64, monkeypatch, plan_only=True)
    n.clear()
    t0 = time.perf_counter()
    ap.ArenaMHAHostPool._load_pages_all_layers(pool, dp, slots, didx)
    ms586 = (time.perf_counter() - t0) * 1e3
    assert len(n) == -(-int(slots.numel()) // ap.HOSTCOPY_CHUNK_PAGES) and sum(n) == int(didx.numel()), n
    assert ms586 < 4 * SCHED_MS, ms586


def test_the_scheduler_thread_only_enqueues_a_save(monkeypatch):
    """RED before the fix: _backup_paged_copy gathers and writes the pages in host memory in the scheduler thread. After: enqueued."""
    pool, dp, slots, didx = _prod(8192, monkeypatch)
    n = []
    monkeypatch.setattr(ap, "_HOSTCOPY_LAUNCH", lambda pd, idd, ps, isr, *a: n.append(int(idd.numel())), raising=False)
    t0 = time.perf_counter()
    ap.ArenaMHAHostPool._backup_paged_copy(pool, dp, slots, didx)
    ms = (time.perf_counter() - t0) * 1e3
    assert ms < SCHED_MS and sum(n) == 8192, (ms, n)


def test_review62_an_arena_not_registered_as_a_whole_never_meets_the_kernel(monkeypatch, caplog):
    """Review 62 MUST: with the pre-pin off (FLLIPER_HICACHE_ARENA_PREPIN=0 / pinning off) only slots pinned lazily are registered --
    the kernel would dereference unregistered arena memory. _all_pinned False: no launch, the torch path writes, one named line."""
    import logging

    P, L, H, D, dtype = 4, 3, 2, 8, torch.float16
    pool, cell = _pool(P, L, H, D, dtype)
    pool._all_pinned = False
    dp = _streamed(64, L, H, D, dtype)
    ref = _clone(dp)
    slots, didx = torch.tensor([1, 2], dtype=torch.int64), torch.arange(8)
    _torch_path(monkeypatch)
    ap.ArenaMHAHostPool._load_pages_all_layers(pool, ref, slots, didx)
    monkeypatch.delenv("FLLIPER_FORMHP_ARENA_HOSTCOPY_BUNDLE")
    n = []
    _emulate(monkeypatch, n)
    with caplog.at_level(logging.WARNING):
        ap.ArenaMHAHostPool._load_pages_all_layers(pool, dp, slots, didx)
        pool_s, _ = _pool(P, L, H, D, dtype, seed=5)
        pool_s._all_pinned = False
        ap.ArenaMHAHostPool._backup_paged_copy(pool_s, dp, slots, didx)
    assert n == []  # no kernel launch for either
    for l in range(L):
        assert torch.equal(dp.k_buffer[l].view(torch.uint8), ref.k_buffer[l].view(torch.uint8))  # the torch path loaded
    msgs = [r.getMessage() for r in caplog.records]
    assert any("FORMHP-ARENA-HOSTCOPY load via the torch path" in m for m in msgs)
    assert any("FORMHP-ARENA-HOSTCOPY save via the torch path" in m for m in msgs)
    assert ap._HOSTCOPY["load"] is not False and ap._HOSTCOPY["save"] is not False  # declined, not switched off


# --------------------------------------------------------------------------------------------------------------------------------
# formhp-kvissue-1102: the kv issue of START-LOADING (boot 862730a3c 1102_193243: kv=147-308 ms for 176-199k tokens) -- every layer of
# the load (the group calls load_to_device_per_layer for each of the 12 QSA layers), through the KV-stream wrapper
# --------------------------------------------------------------------------------------------------------------------------------
S_ROWS = 64


def _layered(pool, slots_total):
    """The fields the per-layer entry needs on a bare instance: an arena, the staging ring before it, no owner cut, no guard."""
    pool.arena = object()
    pool.staging_rows = S_ROWS
    pool.arena_tokens = slots_total * ap._psz(pool)
    pool._arena_load_guard = lambda *a, **k: None
    pool._whole_page_key = None
    return pool


def _all_layers(pool, dp, hi, di, L):
    for layer in range(L):
        ap.ArenaMHAHostPool.load_to_device_per_layer(pool, dp, hi, di, layer, "direct")


def test_kvissue_layers_after_the_whole_page_load_return_before_the_masks(monkeypatch):
    """RED on 862730a3c: layers 1..L-1 each ran _arena_mask + any/all + rows - S over the whole index (~0.75 ms per layer at 199k rows)
    before the page-load key return inside _load_arena. After: layer 0 only; bytes identical to the torch path."""
    P, L, H, D, dtype = 4, 3, 2, 8, torch.float16
    pool, cell = _pool(P, L, H, D, dtype)
    _layered(pool, 12)
    slots = torch.tensor([7, 2, 3, 9, 0], dtype=torch.int64)
    hi = (S_ROWS + slots[:, None] * P + torch.arange(P)[None, :]).reshape(-1)
    rows = 64
    dp = _streamed(rows, L, H, D, dtype)
    ref = _clone(dp)
    di = torch.randperm(rows)[: hi.numel()]
    _torch_path(monkeypatch)
    _all_layers(pool, ref, hi, di, L)
    monkeypatch.delenv("FLLIPER_FORMHP_ARENA_HOSTCOPY_BUNDLE")
    calls = []
    real = ap._arena_mask
    monkeypatch.setattr(ap, "_arena_mask", lambda p, h: (calls.append(1), real(p, h))[1])
    n = []
    _emulate(monkeypatch, n)
    _all_layers(pool, dp, hi, di, L)
    assert len(calls) == 1, calls  # layer 0 only
    assert n == [hi.numel()]
    for l in range(L):
        assert torch.equal(dp.k_buffer[l].view(torch.uint8), ref.k_buffer[l].view(torch.uint8)), l
        assert torch.equal(dp.v_buffer[l].view(torch.uint8), ref.v_buffer[l].view(torch.uint8)), l
    # a NEW load (other index objects) starts at layer 0 again: the key of the last one never skips it
    hi2, di2 = hi.clone(), di.clone()
    calls.clear()
    _all_layers(pool, dp, hi2, di2, L)
    assert len(calls) == 1


def test_kvissue_a_load_that_is_not_whole_pages_still_runs_every_layer(monkeypatch):
    """The danger direction of the early return: rows that are not whole consecutive pages (duplicated rows after the sort) take the
    per-layer gather -- every layer must still copy its own rows."""
    P, L, H, D, dtype = 4, 3, 2, 8, torch.float16
    pool, cell = _pool(P, L, H, D, dtype)
    _layered(pool, 12)
    page = S_ROWS + 1 * P + torch.arange(P)
    hi, _ = torch.cat([page, page]).sort()
    di = torch.arange(hi.numel())
    dp = _streamed(64, L, H, D, dtype)
    seen = []
    pool._transfer_paged = lambda dpool, r, d, layer: seen.append(layer)
    _all_layers(pool, dp, hi, di, L)
    assert seen == list(range(L)), seen
    assert pool._whole_page_key is None


def test_kvissue_the_ring_index_crosses_once_per_load(monkeypatch):
    """RED on 862730a3c: the wrapper handed the host index to every invalidate_rows, which moved it to the card with a pageable (blocking)
    .to() each time: L per-layer calls + L in the all-layer call per load, the first waiting for the whole copy on the load stream. After:
    one crossing per load (the same object, version, pointer, length, stream), reused for every layer; an in-place write converts again."""
    from flliper.srt import formhp_kvstream as ks

    P, L, H, D, dtype = 4, 3, 2, 8, torch.float16
    pool, cell = _pool(P, L, H, D, dtype)
    _layered(pool, 12)
    slots = torch.tensor([1, 4], dtype=torch.int64)
    hi = (S_ROWS + slots[:, None] * P + torch.arange(P)[None, :]).reshape(-1)
    di = torch.arange(10, 10 + hi.numel(), dtype=torch.int64)
    dp = _streamed(64, L, H, D, dtype)
    got = []
    for l, ls in enumerate(dp.layer_streams):
        ls.arena_k = torch.empty(0)  # a CPU ring (the sim): the crossing is a plain cast here
        ls.invalidate_rows = lambda r, l=l: got.append((l, r))
    dp.invalidate_layer_rows = lambda layer, r: got.append((layer, r))
    conv = []
    real = ks.ring_rows_to
    monkeypatch.setattr(ks, "ring_rows_to", lambda r, dev: (conv.append(int(r.numel())), real(r, dev))[1])
    _emulate(monkeypatch)
    _all_layers(pool, dp, hi, di, L)
    assert len(conv) == 1, conv
    assert len(got) == 2 * L  # every layer still told the ring: L from the all-layer page load + L per-layer calls
    assert all(r.dtype == torch.int32 and torch.equal(r.to(torch.int64), di) for _, r in got)
    di.add_(0)  # in place: the version counter moves -> converted again
    _all_layers(pool, dp, hi, di, L)
    assert len(conv) == 2, conv


def test_kvissue_the_whole_start_loading_of_199k_tokens_only_enqueues(monkeypatch):
    """Production geometry, every layer as the group calls it (12 QSA layers, through the KV-stream wrapper), 199k tokens: the
    scheduler thread's kv issue (the PDFLIP-START-LOADING 'kv' component) only plans and enqueues -- target 10 ms on the metal."""
    pool, dp, slots, didx = _prod(198656, monkeypatch, plan_only=True)
    _layered(pool, int(slots.numel()))
    for ls in dp.layer_streams:
        ls.arena_k = torch.empty(0)
    hi = S_ROWS + torch.arange(int(didx.numel()), dtype=torch.int64)
    n = []
    monkeypatch.setattr(ap, "_HOSTCOPY_LAUNCH", lambda pd, idd, ps, isr, *a: n.append(int(idd.numel())), raising=False)
    INVALIDATED.clear()
    t0 = time.perf_counter()
    _all_layers(pool, dp, hi, didx, PROD["L"])
    ms = (time.perf_counter() - t0) * 1e3
    print(f"kv issue 199k tokens x 12 layers: {ms:.1f} ms, launches {len(n)}")
    assert sum(n) == int(didx.numel()) and len(n) == -(-int(slots.numel()) // ap.HOSTCOPY_CHUNK_PAGES), n
    assert ms < SCHED_MS, ms


def test_kvissue_a_refilled_index_buffer_converts_again_at_the_next_load(monkeypatch):
    """Review 69 MUST 1: the SAME index buffer refilled through a numpy view (no ``_version`` bump, same pointer, same length)
    between two loads. RED on the identity/_version/data_ptr cache of v1 (the second load reused the first load's ring index -> the
    wrong blocks invalidated, stale KV). After: the cache lives for one load, the second load converts its own rows."""
    from flliper.srt import formhp_kvstream as ks

    P, L, H, D, dtype = 4, 3, 2, 8, torch.float16
    pool, cell = _pool(P, L, H, D, dtype)
    _layered(pool, 12)
    slots = torch.tensor([1, 4], dtype=torch.int64)
    hi = (S_ROWS + slots[:, None] * P + torch.arange(P)[None, :]).reshape(-1)
    di = torch.arange(10, 10 + hi.numel(), dtype=torch.int64)
    dp = _streamed(64, L, H, D, dtype)
    got = []
    for l, ls in enumerate(dp.layer_streams):
        ls.arena_k = torch.empty(0)
        ls.invalidate_rows = lambda r, l=l: got.append((l, r.clone()))
    dp.invalidate_layer_rows = lambda layer, r: got.append((layer, r.clone()))
    conv = []
    real = ks.ring_rows_to
    monkeypatch.setattr(ks, "ring_rows_to", lambda r, dev: (conv.append(1), real(r, dev))[1])
    _emulate(monkeypatch)
    _all_layers(pool, dp, hi, di, L)
    v0, p0 = di._version, di.data_ptr()
    di.numpy()[:] = torch.arange(40, 40 + hi.numel()).numpy()  # a raw refill: the version counter does not move
    assert di._version == v0 and di.data_ptr() == p0
    got.clear()
    _all_layers(pool, dp, hi, di, L)
    assert len(conv) == 2, conv
    assert len(got) == 2 * L and all(torch.equal(r.to(torch.int64), di) for _, r in got), got[:2]


def test_r1_effect_line_on_the_framework(monkeypatch):
    """Review 69 MUST 2: the r1_hostcopy line comes from feature_effect.py (register / observe / count + verdict_fn), physics
    unknown with its reason (review 65), extra keys \\w+."""
    import re

    from flliper.srt import feature_effect as fe
    from flliper.srt import formhp_r1_effect as r1

    fe.reset_for_tests()
    t = [1000.0]
    monkeypatch.setattr(fe, "_clock", lambda: t[0])
    feed = r1.R1Feed()
    feed.issue(4.0)
    feed.issue(6.0)
    feed.call("load", 3.0, "kernel")
    feed.call("save", 1.0, "kernel")
    t[0] += 61.0
    lines = fe.tick()
    assert len(lines) == 1, lines
    f = dict(re.findall(r"(\w+)=(\S+)", lines[0]))
    assert f["name"] == "r1_hostcopy" and f["metric"] == "kv_issue_ms_per_load" and f["verdict"] == "OK", f
    assert f["physics"] == "unknown" and f["physics_src"].startswith("unknown("), f
    assert f["kernel_load"] == "1" and f["torch_load"] == "0" and f["kernel_save"] == "1" and f["share_kernel"] == "1.000"
    assert f["n"] == "2" and f["target"] in ("10", "10.0", "10.00")
    assert feed.load_calls_total == 1
    feed.issue(150.0)
    t[0] += 61.0
    assert "verdict=IMPL_GAP" in fe.tick()[0]
    feed.issue(2.0)
    feed.call("load", 0.0, "torch")
    t[0] += 61.0
    assert "verdict=HARM" in fe.tick()[0]
    t[0] += 61.0
    assert fe.tick() == []  # a window without activity writes nothing
    fe.reset_for_tests()
