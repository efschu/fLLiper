# SPDX-License-Identifier: Apache-2.0
"""§47: the cold-group term of the chunk price learns the grouped batches' measured bytes per window-width bucket (230dt: peak 266-279 MiB
against the geometry bound 675 MiB) -- the geometry bound until a bucket has seen GROUP_MIN_LAYERS grouped layers, then the bucket's largest
batch (up to that bucket) x GROUP_MARGIN + one expert pair, never above the bound."""

import logging
import types

import pytest
import torch

from flliper.srt import formhp_plan as P
from flliper.srt.layers.moe import formhp_cold_stream as cst


class _CS:
    """The ring of the 230dy boot: ring_groups(T) = max(2, min(8, T // 512)), 12 from 16384 (the deep ring). §65: the bucket of a width IS that group count."""

    grouped_scales, wave = True, 32

    def ring_groups(self, T):
        return 12 if int(T) >= 16384 else max(2, min(8, int(T) // 512))


@pytest.fixture
def runtime(monkeypatch):
    from flliper.srt import formhp_model_geometry as fmg
    from flliper.srt import formhp_worker_forward as fwf

    monkeypatch.setattr(fwf, "get_formhp_host_runtime", lambda: types.SimpleNamespace(cold_stream=_CS()))
    geo = fmg.boot_geometry()
    monkeypatch.setattr(fmg, "boot_geometry", lambda: types.SimpleNamespace(top_k=10, hidden=getattr(geo, "hidden", 2560),
                                                                              moe_intermediate=getattr(geo, "moe_intermediate", 640)))
    monkeypatch.setattr(P, "expert_layer_bytes", lambda fmt=None, geo=None: 2764800)  # the NVFP4 row (isolated from other tests' formats)
    cst.GROUP_MEASURED.clear()
    yield
    cst.GROUP_MEASURED.clear()


def _feed(T, nbytes, n):
    cs = _CS()
    t = torch.empty(int(nbytes), dtype=torch.uint8)                    # (its size is all anybody asks for: nobody writes the 20 GB of the widest one)
    for _ in range(n):
        cst._group_batch_note(cs, T, (t,))


def test_the_geometry_bound_until_the_bucket_has_its_layers(runtime):
    per = P.expert_layer_bytes()
    geo = 4 * 32 * per * 2                                            # T 2048: 4 ring groups
    assert P.cold_group_batch_bytes(2048) == geo
    _feed(2048, 275 * 2**20, cst.GROUP_MIN_LAYERS - 1)
    assert P.cold_group_batch_bytes(2048) == geo                      # one layer short
    _feed(2048, 266 * 2**20, 1)
    want = int(275 * 2**20 * cst.GROUP_MARGIN) + int(per * 2)
    assert P.cold_group_batch_bytes(2048) == min(geo, want) < geo


def test_monotone_in_the_width_and_never_above_the_bound(runtime):
    per = P.expert_layer_bytes()
    geo = lambda groups: groups * 32 * per * 2  # noqa: E731
    _feed(4096, 300 * 2**20, cst.GROUP_MIN_LAYERS)                   # bucket of 4096 = 8 ring groups
    _feed(64, 100 * 2**20, cst.GROUP_MIN_LAYERS)                     # bucket of 64 = 2 ring groups
    assert P.cold_group_batch_bytes(64) == int(100 * 2**20 * cst.GROUP_MARGIN) + int(per * 2)
    assert P.cold_group_batch_bytes(4096) == int(300 * 2**20 * cst.GROUP_MARGIN) + int(per * 2)
    assert P.cold_group_batch_bytes(1536) == geo(3)                   # its own bucket (3 groups) never measured: the bound
    _feed(16384, 10 * geo(12), cst.GROUP_MIN_LAYERS)                 # the deep ring's bucket (12 groups)
    assert P.cold_group_batch_bytes(16384) == geo(12)
    _feed(64, 400 * 2**20, 1)                                          # a narrower window once gathered more: the wider price follows it
    assert P.cold_group_batch_bytes(4096) == int(400 * 2**20 * cst.GROUP_MARGIN) + int(per * 2)


def test_the_line_names_the_price_source(runtime, caplog):
    caplog.set_level(logging.INFO)
    _feed(2048, 275 * 2**20, 1)                                       # the first layer writes a line: geometry
    assert any("price_src=geometry" in m for m in caplog.messages if "GROUP-BATCH" in m)
    caplog.clear()
    cs = _CS()
    cs._gb = {"n": cst.GROUP_LINE_EVERY - 1, "peak": 0, "peak_T": 0, "over": 0}
    _feed(2048, 275 * 2**20, cst.GROUP_MIN_LAYERS)
    cst._group_batch_note(cs, 2048, (torch.zeros(10, dtype=torch.uint8),))
    assert any("price_src=measured" in m for m in caplog.messages if "GROUP-BATCH" in m)
