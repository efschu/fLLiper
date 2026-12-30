# SPDX-License-Identifier: Apache-2.0
"""formhp-dedup-cell-1111 (b), corrected (review): the dup the r1_dedup / chash walk measures is HOST RAM held twice (a KV-stream host copy and a
COMPLETE arena slot of the same page), so every figure -- dup_gib, arena_dup_gib and the residual handed to formhp_chash.walk_done -- is priced with
the HOST arena cell (12672 B/token under FORMHP-KVSTREAM). The first version of (b) priced them with the CARD cell (768 B/token, the indexer's
compressed keys) and called the 1.2 GiB a measurement error: every chash arena field was ~16.5x too small under KVSTREAM. The card price survives
as the EXTRA field ``dup_card_gib`` (the VRAM the same pages hold as index keys). CPU only.

Pinned: _arena_geometry returns the host cell as bytes_per_token / page_bytes and the card page bytes apart; the tick's dup_gib / arena_dup_gib /
chash walk_done page_bytes are host-priced under KVSTREAM, dup_card_gib card-priced; without KVSTREAM all coincide. Mutants: the card price handed
to walk_done; the card price in arena_dup_gib; dup_card_gib at the host price.
"""

from __future__ import annotations

import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from flliper.srt import feature_effect as fe  # noqa: E402
from flliper.srt import formhp_chash as ch  # noqa: E402
from flliper.srt import formhp_kvstream as ks  # noqa: E402
from flliper.srt import formhp_model_geometry as fmg  # noqa: E402
from flliper.srt import formhp_r1_dedup_effect as r1d  # noqa: E402
from flliper.srt.mem_cache.unified_cache_components import ComponentType  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

FULL = int(ComponentType.FULL)
HOST_CELL = 12672          # the full K/V cell the host arena pages carry (B/token)
CARD_CELL = 768            # the indexer's compressed keys on the card under KVSTREAM (12 x 64)
P = 64


def _node(value=None, host=None, children=()):
    cd = [types.SimpleNamespace(value=None, host_value=None) for _ in range(FULL + 2)]
    cd[FULL].value = None if value is None else torch.arange(value)
    cd[FULL].host_value = None if host is None else torch.arange(host)
    return types.SimpleNamespace(component_data=cd, children={i: c for i, c in enumerate(children)})


def _tree():
    a = _node(value=128, host=128, children=(_node(value=64), _node(host=256)))
    d = _node(value=64, host=64)
    return _node(children=(a, d))


def _sched(root, complete=1000, slots=16384):
    arena = types.SimpleNamespace(stats=lambda: {"slots": slots, "complete": complete})
    hp = types.SimpleNamespace(_page_bytes=HOST_CELL * P, _arena_page_tokens=P, arena=arena)
    group = types.SimpleNamespace(anchor_entry=types.SimpleNamespace(host_pool=hp), page_size=P)
    return types.SimpleNamespace(tree_cache=types.SimpleNamespace(root_node=root, cache_controller=types.SimpleNamespace(mem_pool_host=group)))


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    fe.reset_for_tests()
    r1d._STATE["t"] = None
    r1d._STATE["walk"] = None
    monkeypatch.delenv("FLLIPER_FORMHP_R1_DEDUP_S", raising=False)
    yield
    fe.reset_for_tests()
    r1d._STATE["t"] = None
    r1d._STATE["walk"] = None


def _stream(monkeypatch, on):
    monkeypatch.setattr(ks, "wanted", lambda: on)
    monkeypatch.setattr(fmg, "boot_geometry", lambda: types.SimpleNamespace(kv_cell_bytes=lambda *a, **k: CARD_CELL))


def test_kvstream_host_cell_for_the_figures_card_cell_apart(monkeypatch):
    _stream(monkeypatch, True)
    bpt, complete, slots, pb, card_pb = r1d._arena_geometry(_sched(_tree()).tree_cache)
    assert bpt == HOST_CELL and pb == HOST_CELL * P     # the host RAM arena cell prices the dup
    assert card_pb == CARD_CELL * P                     # the card's index keys apart (dup_card_gib only)
    assert complete == 1000 and slots == 16384


def test_without_kvstream_the_card_price_equals_the_host_price(monkeypatch):
    _stream(monkeypatch, False)
    bpt, complete, slots, pb, card_pb = r1d._arena_geometry(_sched(_tree()).tree_cache)
    assert bpt == HOST_CELL and pb == HOST_CELL * P and card_pb == pb


def _hashed_tree(pages=5):
    cd = [types.SimpleNamespace(value=None, host_value=None) for _ in range(FULL + 2)]
    cd[FULL].value = torch.arange(P * pages)
    n = types.SimpleNamespace(component_data=cd, children={}, hash_value=[f"h{i}" for i in range(pages)], l3_present=False)
    return _node(children=(n,))


class _Rel(ch.Releaser):
    """A real Releaser (its walk_done is under test), no arena: the walk releases nothing, walk_done's return is kept."""

    def __init__(self):
        super().__init__(types.SimpleNamespace(), types.SimpleNamespace(), None, None)
        self.done = []

    def on_batch(self, keys, slots, states, l1, elig, nodes=None):
        return np.zeros(len(keys), dtype=bool)

    def walk_done(self, residual_dup_pages, page_bytes, complete, slots):
        r = super().walk_done(residual_dup_pages, page_bytes, complete, slots)
        self.done.append((residual_dup_pages, page_bytes, r))
        return r


def _tick_with_pages(monkeypatch, on, pages=5):
    _stream(monkeypatch, on)
    rel = _Rel()
    monkeypatch.setattr(r1d, "_lookup_for", lambda tree: (lambda keys: (np.arange(len(keys), dtype=np.int64), np.full(len(keys), 2, dtype=np.int8))))
    monkeypatch.setattr(ch, "releaser_for", lambda tree: rel)
    monkeypatch.setattr(ch, "enabled", lambda: True)
    s = _sched(_hashed_tree(pages))
    s.running_batch = None
    res = r1d.tick(s, now=1000.0)
    assert res is not None and res["arena_dup_pages"] == pages
    return res, rel


def test_kvstream_every_figure_incl_the_chash_residual_is_host_priced_card_price_is_the_extra_field(monkeypatch):
    res, rel = _tick_with_pages(monkeypatch, True, pages=5)
    assert res["bytes_per_token"] == HOST_CELL
    assert res["arena_dup_gib"] == pytest.approx(5 * HOST_CELL * P / 2**30)            # host RAM held twice
    assert res["dup_card_gib"] == pytest.approx(5 * CARD_CELL * P / 2**30)             # the extra field: the same pages as index keys on the card
    assert res["arena_dup_gib"] == pytest.approx(res["dup_card_gib"] * HOST_CELL / CARD_CELL)   # 16.5x apart
    assert res["dup_gib"] == pytest.approx(res["dup_tokens"] * HOST_CELL / 2**30)
    assert res["arena_complete_gib"] == pytest.approx(1000 * HOST_CELL * P / 2**30)
    pages, page_bytes, walk = rel.done[-1]
    assert pages == 5 and page_bytes == HOST_CELL * P                                   # formhp_chash gets the HOST page price
    assert walk["arena_dup_gib"] == pytest.approx(5 * HOST_CELL * P / 2**30)             # its arena fields are not 16.5x too small
    fe_line = r1d._verdict(fe._FEATURES[r1d.NAME], 60.0)[2]
    assert "dup_card_gib=" in fe_line


def test_without_kvstream_dup_card_gib_equals_arena_dup_gib(monkeypatch):
    res, rel = _tick_with_pages(monkeypatch, False, pages=3)
    assert res["arena_dup_gib"] == pytest.approx(3 * HOST_CELL * P / 2**30)
    assert res["dup_card_gib"] == pytest.approx(res["arena_dup_gib"])
    assert rel.done[-1][1] == HOST_CELL * P
