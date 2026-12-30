"""formhp-arenaidx-1111: the 11.11 int10 crash constellation.

Boot boot_weg2_dkrnfnvfp4bbar1sw311110801_88efc95360_1111_080205.D.log:

    PDFLIP-ARENA-LOAD rows=88512 hits=1383 miss=0 slot=[1150,12712] of 15887
        dst=[4160,13067199] of 1048640 pinned=all layer=0
    RuntimeError: #1424 PDFLIP-ARENA-LOAD REFUSED: device rows [4160,13067199]
        outside the pool of 1048640 rows (layer 0, 88512 rows)

MECHANISM (proven from the code path, not guessed): the load-back's device rows
come from the paged KV allocator's ``alloc`` (hybrid_cache_controller.load ->
full_allocator.alloc), which expands free PAGE ids by the device page size
(``paged.py`` alloc: ``page*P + lane``). The free list held TOKEN-row ids
treated as PAGE ids: 13067199 = 204174*64 + 63 and 4160 = 65*64, i.e. the
"pages" [65, 204174] are token-row-scale values, all < 1048640. Expanded by 64
they land far outside the 1048640-row pool. The same prefix had loaded fine 57 s
earlier (dst=[5120,1041919], log line 84210); the large load-back alloc after
pool exhaustion drew the contaminated region of the free list.

The arena guard refused CORRECTLY and stays. These tests pin (a) the allocator
expansion that turns a contaminated free list into out-of-range device rows,
(b) the guard's refusal, and (c) the refusal naming the page-vs-token
contamination signature so the next crash log carries the finding. The
crash-preventing fix (refuse out-of-range page ids at the allocator alloc) is
upstream of arena_pool.py and is delivered as a patch in the report.
"""
from __future__ import annotations

import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt.mem_cache.allocator.paged import (  # noqa: E402
    PagedTokenToKVPoolAllocator,
)
from flliper.srt.mem_cache.pool_host import arena_pool as ap  # noqa: E402

# The boot's geometry: 1048576 KV tokens + one 64-row padding page = 1048640
# device rows; page_size 64; the crash load was 88512 rows = 1383 pages.
POOL_TOKENS = 1048576
PAGE = 64
POOL_ROWS = POOL_TOKENS + PAGE  # 1048640
CRASH_ROWS = 88512
CRASH_PAGES = CRASH_ROWS // PAGE  # 1383
CRASH_DST_MIN = 4160  # 65 * 64
CRASH_DST_MAX = 13067199  # 204174 * 64 + 63


def _allocator():
    kvcache = types.SimpleNamespace(page_size=PAGE)
    a = PagedTokenToKVPoolAllocator(
        POOL_TOKENS, page_size=PAGE, dtype=torch.int64, device="cpu",
        kvcache=kvcache, need_sort=False,
    )
    assert a.num_pages == POOL_TOKENS // PAGE == 16384
    return a


def _contaminated_free_pages():
    """1383 'pages' whose head is 65 and tail is 204174 -- token-row ids
    sitting in the page free list, exactly the crash's [65, 204174] span."""
    mid = list(range(66, 66 + (CRASH_PAGES - 2)))  # 1381 interior values
    pages = [65] + mid + [204174]
    assert len(pages) == CRASH_PAGES
    return torch.tensor(pages, dtype=torch.int64)


def _device_pool():
    # The guard only reads k_buffer[layer].shape[0] and page_size; a 1-byte
    # row keeps the fixture light while carrying the real 1048640 row count.
    return types.SimpleNamespace(
        k_buffer=[torch.zeros((POOL_ROWS, 1, 1), dtype=torch.uint8)],
        v_buffer=[torch.zeros((POOL_ROWS, 1, 1), dtype=torch.uint8)],
        page_size=PAGE,
    )


def _guard_stand_in():
    return types.SimpleNamespace(arena_slots=15887, _pinned=None)


def test_contaminated_free_list_alloc_expands_token_ids_out_of_range():
    """The mechanism: token-row ids in the page free list, expanded by the
    page size, reproduce the crash's exact device-row range."""
    a = _allocator()
    a.free_pages = _contaminated_free_pages()
    out = a.alloc(CRASH_ROWS)
    assert out is not None
    assert int(out.numel()) == CRASH_ROWS
    assert int(out.min()) == CRASH_DST_MIN
    assert int(out.max()) == CRASH_DST_MAX
    # out of range of the real pool -- this is what the guard must refuse
    assert int(out.max()) >= POOL_ROWS
    # the page quotients are all INSIDE the pool: the contamination signature
    assert int(out.max()) // PAGE < POOL_ROWS
    assert int(out.min()) // PAGE < POOL_ROWS


def test_healthy_free_list_alloc_stays_in_range_and_guard_passes():
    """Positive control: an uncontaminated free list allocates in-range rows
    and the guard does not refuse."""
    a = _allocator()  # clear() built arange(1, 16385)
    out = a.alloc(CRASH_ROWS)
    assert out is not None
    assert int(out.min()) >= 0
    assert int(out.max()) < POOL_ROWS
    s = _guard_stand_in()
    slots = torch.arange(CRASH_PAGES, dtype=torch.int64)  # valid arena slots
    # must NOT raise
    ap.ArenaMHAHostPool._arena_load_guard(
        s, _device_pool(), slots, out, 0, nrows=CRASH_ROWS, nmiss=0)


def test_guard_refuses_the_crash_rows_and_names_the_contamination():
    """The exact crash: device rows [4160,13067199] of 1048640 are refused,
    and the refusal names the page-expanded-token-id signature."""
    a = _allocator()
    a.free_pages = _contaminated_free_pages()
    out = a.alloc(CRASH_ROWS)
    s = _guard_stand_in()
    slots = torch.arange(1150, 1150 + CRASH_PAGES, dtype=torch.int64)
    with pytest.raises(RuntimeError) as ei:
        ap.ArenaMHAHostPool._arena_load_guard(
            s, _device_pool(), slots, out, 0, nrows=CRASH_ROWS, nmiss=0)
    msg = str(ei.value)
    assert "#1424 PDFLIP-ARENA-LOAD REFUSED" in msg
    assert "device rows [4160,13067199] outside the pool of 1048640 rows" in msg
    # the new diagnostic: the signature that identifies the upstream cause
    assert "page-expanded TOKEN ids" in msg
    assert "quotients [65,204174]" in msg
    assert "free-list contamination" in msg


def test_guard_refuses_plain_out_of_range_without_the_token_signature():
    """A genuinely out-of-range row whose page quotient is ALSO out of range
    (e.g. a routing/owner defect) is still refused, but NOT labelled the
    token-id contamination -- the signature must not over-claim."""
    s = _guard_stand_in()
    # rows far beyond pool*PAGE: quotient >= POOL_ROWS too
    out = torch.tensor([POOL_ROWS * PAGE + 5, POOL_ROWS * PAGE + 9], dtype=torch.int64)
    slots = torch.tensor([0, 1], dtype=torch.int64)
    with pytest.raises(RuntimeError) as ei:
        ap.ArenaMHAHostPool._arena_load_guard(
            s, _device_pool(), slots, out, 0, nrows=2, nmiss=0)
    msg = str(ei.value)
    assert "outside the pool" in msg
    assert "page-expanded TOKEN ids" not in msg
