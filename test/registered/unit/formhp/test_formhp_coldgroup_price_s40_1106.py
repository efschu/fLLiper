# SPDX-License-Identifier: Apache-2.0
"""§40: the grouped cold layer's batch (P-g: gathered ring slices + their converted copy) is a FIXED term of every prefill pass's price --
in the plan price, in the pass pool's fixed term (off before the ratio, back in the price) and named on the CHUNK-FIT line (230dq:
OOM card0 tried 168 / 100 MiB right before FORMHP-COLDSTREAM GROUPED OOM n_w 4 x W 32; booked 31189 vs allocated 32111)."""

import inspect
import logging
import types

import pytest
import torch

from flliper.srt import formhp_plan as P


class _CS:
    def __init__(self, grouped_scales=True, groups=8, wave=32):
        self.grouped_scales = grouped_scales
        self.wave = wave
        self._groups = groups

    def ring_groups(self, T):
        return self._groups


@pytest.fixture
def runtime(monkeypatch):
    from flliper.srt import formhp_model_geometry as fmg
    from flliper.srt import formhp_worker_forward as fwf

    box = {"cs": _CS()}
    monkeypatch.setattr(fwf, "get_formhp_host_runtime", lambda: types.SimpleNamespace(cold_stream=box["cs"]))
    geo = fmg.boot_geometry()
    monkeypatch.setattr(fmg, "boot_geometry", lambda: types.SimpleNamespace(**{**getattr(geo, "__dict__", {}), "top_k": 10,
                                                                               "hidden": getattr(geo, "hidden", 2560),
                                                                               "moe_intermediate": getattr(geo, "moe_intermediate", 640)}))
    return box


def test_the_term_is_the_ring_or_the_lookups_times_two_expert_layers(runtime):
    per = P.expert_layer_bytes()
    assert per > 0
    assert P.cold_group_batch_bytes(2048) == 8 * 32 * per * 2          # the whole ring of the window
    assert P.cold_group_batch_bytes(4) == 4 * 10 * per * 2            # at most rows x top_k distinct lookups
    assert P.cold_group_batch_mib(2048) == pytest.approx(8 * 32 * per * 2 / 2**20)
    runtime["cs"] = _CS(grouped_scales=False)                          # a format that converts the ring in place / grouped off
    assert P.cold_group_batch_bytes(2048) == 0
    runtime["cs"] = None
    assert P.cold_group_batch_bytes(2048) == 0
    assert P.cold_group_batch_bytes(0) == 0


def test_plan_price_and_pool_fixed_term_carry_it(runtime, monkeypatch):
    from flliper.srt import formhp_chunk_fit as CF
    from flliper.srt import formhp_pfpool as PP

    with_cg = CF.plan_need_bytes(2048)
    pool_fixed = PP.fmt_fixed_bytes(2048)
    runtime["cs"] = None
    without = CF.plan_need_bytes(2048)
    assert with_cg - without == pytest.approx(P.cold_group_batch_bytes(2048) or 8 * 32 * P.expert_layer_bytes() * 2, rel=1e-6, abs=2**20)
    assert pool_fixed - PP.fmt_fixed_bytes(2048) == 8 * 32 * P.expert_layer_bytes() * 2


def test_the_chunk_fit_line_names_it_and_the_price_memo_keys_it():
    from flliper.srt import formhp_chunk_fit as CF

    src = inspect.getsource(CF)
    assert "cold-group {_cg // MIB} MiB" in src and "P.cold_group_batch_mib(rows))" in src
    assert "int(P.cold_group_batch_bytes(1 << 14))" in inspect.getsource(CF._tier_sig)


def test_the_group_batch_line_compares_bytes_with_the_price(runtime, caplog):
    from flliper.srt.layers.moe import formhp_cold_stream as cst

    cs = types.SimpleNamespace()
    big = torch.zeros(int(8 * 32 * P.expert_layer_bytes() * 2) + 1, dtype=torch.uint8)  # one byte above the price
    with caplog.at_level(logging.INFO):
        cst._group_batch_note(cs, 2048, (big,))
    line = [m for m in caplog.messages if "GROUP-BATCH" in m]
    assert line and "layers=1" in line[0] and "over_price=1" in line[0] and "at T=2048" in line[0]
    assert cs._gb["n"] == 1 and cs._gb["peak"] == 0                   # the window restarts after its line
    assert "_group_batch_note(self, int(h.shape[0]), (w13u, w2u, gs13, gs2, mb))" in inspect.getsource(cst.GpuStreamColdWave._grouped_layer)
