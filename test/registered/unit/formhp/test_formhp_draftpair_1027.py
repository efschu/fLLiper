# SPDX-License-Identifier: Apache-2.0
"""formhp-draftpair-1027: an unequal draft host/device pair skips the draft half of a load by name instead of killing the rank.

formb118 (cb68843089) TP0: transfer_kv_direct "The size of tensor a (2011) must match the size of tensor b (0)" in
the draft half of start_loading -> CUDA error: invalid argument, all ranks down. The draft KV only feeds the DFlash
draft's acceptance (the over-threshold skip already loads without it). CPU only, one file, plain pytest.
"""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import torch  # noqa: E402

from flliper.srt.mem_cache.hybrid_cache import hybrid_cache_controller as hc  # noqa: E402


def test_formb118_unequal_pair_skips_the_draft_half():
    rows, skipped = hc._draft_pair_or_skip(torch.empty(0, dtype=torch.int64), torch.arange(2011), False,
                                           torch.empty(0, dtype=torch.int64))
    assert rows is None and skipped is True


def test_equal_pair_and_an_earlier_skip_pass_through():
    d = torch.arange(2048)
    rows, skipped = hc._draft_pair_or_skip(d, torch.arange(2048), False, d)
    assert rows is d and skipped is False
    assert hc._draft_pair_or_skip(None, None, True, d) == (None, True)


# --- formhp-draftdisk-1027: the real root ------------------------------------------
class _HostPool:
    size = 353664  # formb118: staging 4096 + 5461 x 64 + 1 page


def test_formb118_disk_ids_are_dropped_before_the_window():
    disk = (1 << 40) + torch.arange(87 * 64)
    h = torch.cat([torch.arange(100, 2100), disk])  # host-sorted, as move_indices leaves it: the disk ids are the tail
    d = torch.arange(h.numel())
    hh, dd = hc._draft_host_addressable(_HostPool(), h, d)
    assert hh.numel() == 2000 and int(hh.max()) < _HostPool.size and torch.equal(dd, torch.arange(2000))


def test_in_pool_rows_pass_unchanged():
    h, d = torch.arange(2048), torch.arange(2048) + 7
    hh, dd = hc._draft_host_addressable(_HostPool(), h, d)
    assert torch.equal(hh, h) and torch.equal(dd, d)
