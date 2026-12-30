# SPDX-License-Identifier: Apache-2.0
"""formhp-draftgil-1027: the draft L3 read never touches pages outside the draft host pool.

formb120/121: "Draft L3 read failed: IndexError: index 699520 is out of bounds for dimension 0 with size 353664 (766
page(s) counted as misses; cumulative hit=0 miss=6020)"; thread pdflip-draft-get_0 held the GIL 16-35 ms per decode round
(FORMHP-DSTEP thr=) for reads that fetched every page from the store and then failed on the write. Pinned:
  * out-of-pool pages are misses by name, the reader sees only the addressable pages (in order), flags in page order;
  * all pages addressable: the reader gets the batch unchanged (the path before this fix);
  * no addressable page: the reader is not called at all.
CPU only, one file, plain pytest.
"""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import types

import torch

from flliper.srt.managers.cache_controller import HiCacheController
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

PS = 4


def _ctl(size, reader):
    c = types.SimpleNamespace(page_size=PS, mem_pool_host_draft=types.SimpleNamespace(size=size),
                              draft_page_get_func=reader, _draft_l3_hits=0, _draft_l3_misses=0,
                              _draft_get_warned_at=1, _log_draft_l3_progress=lambda: None)
    c._draft_addressable_pages = types.MethodType(HiCacheController._draft_addressable_pages, c)
    c._draft_page_get_flags = types.MethodType(HiCacheController._draft_page_get_flags, c)
    return c


def _rows(starts):
    return torch.cat([torch.arange(s, s + PS) for s in starts])


def test_out_of_pool_pages_are_misses_and_never_reach_the_reader():
    seen = []

    def reader(hashes, idx):
        seen.append((list(hashes), idx.tolist()))
        return [True] * len(hashes)

    c = _ctl(16, reader)
    flags = c._draft_page_get_flags(["a", "b", "c", "d"], _rows([0, 699520, 8, 1 << 40]))
    assert flags == [True, False, True, False]
    assert seen == [(["a", "c"], list(range(0, 4)) + list(range(8, 12)))]
    assert c._draft_l3_misses == 2


def test_all_addressable_is_the_old_path_and_none_skips_the_reader():
    calls = []

    def reader(hashes, idx):
        calls.append(len(hashes))
        return [False, True]

    c = _ctl(16, reader)
    assert c._draft_page_get_flags(["a", "b"], _rows([0, 12])) == [False, True]
    assert calls == [2]
    c2 = _ctl(16, lambda h, i: (_ for _ in ()).throw(AssertionError("reader called")))
    assert c2._draft_page_get_flags(["x", "y"], _rows([16, 400000])) == [False, False]
    assert c2._draft_l3_misses == 2
