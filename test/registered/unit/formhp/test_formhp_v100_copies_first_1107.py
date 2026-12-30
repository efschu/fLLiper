# SPDX-License-Identifier: Apache-2.0
"""Review 1107 follow-up: with an EMPTY CPU tier (cpu_rest=0) the S5e prefill copies come BEFORE the KV-elastic RESERVE rows, so the peer
cold share holds them again (ON, as in the boots before 53e87b55e, 230v5h/i). CPU only, the synthetic NVFP4 checkpoint.

Pinned:
  (c) cpu_rest=0 with copies: the copies are the leading rows of their layers, ``n_shared`` counts exactly them, the cold-share layout
      has a region with them (ON), their bytes are the checkpoint's;
  (a) the reserve rows sit behind the copies (index shift), one per host expert, unfilled, with the copies' row geometry (no probe);
  (b) the copy rows ``place_reserve_and_copies`` returns are their real indices (the cascade's pinned_cpu_rows / the KV elastic's
      exclusions are built from them; the protection itself: test_formhp_v100_standby_1106 pins row 0 of every layer);
  (d) a CPU rest: reserve rows, then the copies behind every other row -- the a475dc5e8 order, byte for byte; no copies: as before.
"""

from __future__ import annotations

import inspect
import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt import formhp_construct as fc  # noqa: E402
from flliper.srt import formhp_kv_elastic as ke  # noqa: E402
from flliper.srt.layers.moe import formhp_peer_cold as pc  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

H, C = ke.TIER_HOST, ke.TIER_CPU


@pytest.fixture(scope="module")
def boot(tmp_path_factory):
    from test_formhp_construct_nvfp4_wp11b import make_boot

    return make_boot(tmp_path_factory.mktemp("copiesfirst"))


def _src():
    from test_formhp_construct_nvfp4_wp11b import SyntheticNvfp4Source

    return SyntheticNvfp4Source()


def _copies(t5, n=2):
    """Per layer the first ``n`` experts of the external tier as the decode-only card's unmirrored experts (S5e copies)."""
    return {l: [int(e) for e in np.flatnonzero(np.asarray(t5.tier_of[l]) == 4)[:n]] for l in range(t5.num_layers)}


def test_empty_cpu_tier_puts_the_copies_first_and_the_share_is_on(boot):
    from flliper.srt.layers.moe import formhp_cpu_nvfp4_avx2 as k
    from test_formhp_v100_standby_1106 import _tables_cpu_rest_0

    t5 = _tables_cpu_rest_0(boot)
    copies = _copies(t5)
    ca = fc.build_cpu_arenas(_src(), t5)
    assert all(len(v) == 0 for v in ca.values())
    res, rows, first = fc.place_reserve_and_copies(ca, t5, copies, _src, lazy=True)
    assert first and res == {l: {} for l in range(t5.num_layers)}
    src = _src()
    for l in range(t5.num_layers):
        n_c, n_h = len(copies[l]), len(fc._layer_order(t5, l, H))
        assert rows[l] == {e: j for j, e in enumerate(copies[l])}                      # (b) the copies' real rows: 0..n-1
        assert len(ca[l]) == n_c + n_h                                                  # (a) one reserve row per host expert behind
        assert pc.n_shared(ca[l]) == n_c                                                # (c) exactly the copies are shared
        assert all(getattr(r, "_reserve", False) and not r._filled for r in ca[l][n_c:])
        assert all(tuple(r.gu.shape) == tuple(ca[l][0].gu.shape) for r in ca[l][n_c:])  # the copies' row geometry (no probe)
        for j, e in enumerate(copies[l]):
            ref = k.expert_from_native_projections(*(lambda ne: (ne.gate, ne.up, ne.down))(src.native_expert(l, e)))
            assert torch.equal(ca[l][j].gu, ref.gu) and torch.equal(ca[l][j].down, ref.down)
    lay = pc.ColdShare.layout_for(ca)                                                   # (c) the share opens: ON
    assert sum(v[1] for v in lay["regions"].values()) == sum(len(v) for v in copies.values())


def test_a_cpu_rest_keeps_the_a475_order(boot):
    """(d): reserve rows, then the copies behind every other row -- the same rows as the old construct sequence."""
    t = boot.tables
    copies = {l: [int(e) for e in np.flatnonzero(np.asarray(t.tier_of[l]) == 1)[:2]] for l in range(t.num_layers)}
    a = fc.build_cpu_arenas(_src(), t)
    b = fc.build_cpu_arenas(_src(), t)
    assert any(len(v) for v in a.values())
    _res, rows_a, first = fc.place_reserve_and_copies(a, t, copies, _src, lazy=True)
    ke.append_reserve_rows(b, t)                       # the order of a475dc5e8
    rows_b = fc.append_prefill_copies(b, _src(), copies)
    assert not first and rows_a == rows_b
    for l in a:
        assert len(a[l]) == len(b[l])
        for x, y in zip(a[l], b[l]):
            assert bool(getattr(x, "_reserve", False)) == bool(getattr(y, "_reserve", False))
            assert tuple(x.gu.shape) == tuple(y.gu.shape)
            if not getattr(x, "_reserve", False):
                assert torch.equal(x.gu, y.gu) and torch.equal(x.down, y.down)


def test_no_copies_is_the_reserve_alone(boot):
    from test_formhp_v100_standby_1106 import _tables_cpu_rest_0

    t5 = _tables_cpu_rest_0(boot)
    ca = fc.build_cpu_arenas(_src(), t5)
    res, rows, first = fc.place_reserve_and_copies(ca, t5, {}, _src, lazy=True)
    assert not first and rows == {} and all(pc.n_shared(v) == 0 for v in ca.values())
    with pytest.raises(ValueError, match="nothing to share"):
        pc.ColdShare.layout_for(ca)


def test_construct_uses_the_helper():
    src = inspect.getsource(fc)
    assert "place_reserve_and_copies(cpu_arenas, boot.tables, boot.prefill_cpu_copies" in src
    assert "boot.prefill_copy_rows = _copy_rows" in src  # 07.11.: own name, _rows is the door row count
