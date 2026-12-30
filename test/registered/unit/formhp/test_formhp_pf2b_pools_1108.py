"""formhp-pf2b-runner-1108 S1k: stage pools in HOST geometry on a Form B worker (formhp_pf2b_pools, adapted from p_layer_split_runtime.bind_pools).

The REAL pool methods route (HybridLinearKVPool.get_key_buffer / get_value_buffer, QSATokenToKVPool's indexer accessors, HybridReqToTokenPool
.mamba2_layer_cache) are driven against a worker pool with 0 KV heads: the routed stage layers see the HOST's shapes, other layers are not
touched, the write-back round trip runs through p_layer_split.writeback_payload / apply_writeback (+ the indexer keys), unbind restores.
"""

from __future__ import annotations

import dataclasses
from typing import List

import pytest
import torch

from flliper.srt import formhp_pf2b_pools as SP
from flliper.srt.mem_cache import memory_pool as MP
from flliper.srt.mem_cache import qsa_kv_pool as QP
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class FakeMHA:
    def __init__(self):
        self.k_buffer = [torch.zeros(16, 0, 8)]            # the worker: 0 KV heads (uneven TP 1,0,0)
        self.v_buffer = [torch.zeros(16, 0, 8)]
        self.start_layer, self.layer_num, self.head_num = 3, 1, 0
        self._local_slot_of = {3: 0}
        self.layer_transfer_counter = "worker"

    def get_key_buffer(self, i):
        return self.k_buffer[i - self.start_layer]

    def get_value_buffer(self, i):
        return self.v_buffer[i - self.start_layer]


class FakeKV:
    _p_layer_split_kv = None
    _p_layer_split_qsa = None

    def __init__(self):
        self.full_kv_pool = FakeMHA()
        self.full_attention_layer_id_mapping = {3: 0}
        self.qsa_rope_position_buffer = torch.zeros(16, 3, dtype=torch.int64)

    def get_qsa_compressed_k_buffer(self, layer_id):   # marks a QSA pool (the real accessors are driven unbound below)
        raise AssertionError("never called directly")


@dataclasses.dataclass
class State:
    conv: List[torch.Tensor]
    temporal: torch.Tensor


class FakeMamba:
    def __init__(self):
        self.mamba_cache = State([torch.zeros(1, 1, 0, 4)], torch.zeros(1, 1, 0, 2, 2))   # 1 layer, 1 slot, 0 heads

    def mamba2_layer_cache(self, i):
        return [c[i] for c in self.mamba_cache.conv], self.mamba_cache.temporal[i]


class FakeReq:
    _p_layer_split_state = None

    def __init__(self):
        self.mamba_pool = FakeMamba()


def _geo():
    return SP.HostGeometry(kv_row=(2, 8), kv_dtype=torch.float32, qsa_ck_row=(1, 8), qsa_ck_dtype=torch.float32, qsa_ratio=4,
                           qsa_ks_rows_per_req=4, state_fields=(("conv", (6, 4), torch.float32), ("temporal", (6, 2, 2), torch.float32)))


def test_routes_land_in_host_geometry_and_unbind_restores():
    kv, req = FakeKV(), FakeReq()
    sp = SP.StagePools([7], [4, 5], _geo(), tokens=32, requests=2)
    got = sp.bind(kv, req)
    assert got["kv_bytes"] == 2 * 32 * 2 * 8 * 4 and got["qsa_bytes"] > 0 and got["state_bytes"] > 0
    k = MP.HybridLinearKVPool.get_key_buffer(kv, 7)
    v = MP.HybridLinearKVPool.get_value_buffer(kv, 7)
    assert k.shape == (32, 2, 8) and v.shape == (32, 2, 8)                       # the host's heads, not the worker's 0
    assert QP.QSATokenToKVPool.get_qsa_compressed_k_buffer(kv, 7).shape == (8, 1, 8)
    # formhp-pf2b-layerbound-1121 (28): the pending ring has ONE row count for the raw keys and their RoPE coordinates -- (requests + 2 request rows of the
    # stage's request pool) x depth = (2 + 2) x 4 -- and for the episode the pool's ATTRIBUTE is the stage's coordinate buffer (the indexer's fused prep
    # reads it directly: device Z1B52, 'Tensor match failed for Tensor<108, 3>' -- the worker's own 108-row ring beside the stage's key ring)
    assert sp.ring_slots == 16
    assert QP.QSATokenToKVPool.get_qsa_key_state_buffer(kv, 7).shape == (16, 1, 8)
    assert sp.qsa_shim.qsa_rope_position_buffer.shape == (16, 3)
    assert kv.qsa_rope_position_buffer is sp.qsa_shim.qsa_rope_position_buffer and sp._rope_home[0] is not kv.qsa_rope_position_buffer
    QP.QSATokenToKVPool.set_qsa_rope_position_buffer(kv, torch.tensor([1, 2]), torch.tensor([5, 6]))
    assert sp.qsa_shim.qsa_rope_position_buffer[1].tolist() == [5, 5, 5] and sp._rope_home[0].abs().sum() == 0
    conv, temporal = MP.HybridReqToTokenPool.mamba2_layer_cache(req, 5)
    assert conv[0].shape == (3, 6, 4) and temporal.shape == (3, 6, 2, 2)        # requests + scratch slot, the host's state shape
    assert sp.kv_shim.start_layer == 0 and sp.kv_shim.layer_transfer_counter is None and sp.kv_shim.head_num == 2
    assert kv.full_kv_pool.k_buffer[0].shape == (16, 0, 8)                       # the worker's own pool untouched
    home = sp._rope_home[0]
    sp.unbind()
    assert kv._p_layer_split_kv is None and kv._p_layer_split_qsa is None and req._p_layer_split_state is None
    assert kv.qsa_rope_position_buffer is home and home.abs().sum() == 0, "the worker's own ring coordinates are back, untouched"


def test_writeback_round_trip_through_p_layer_split():
    kv, req = FakeKV(), FakeReq()
    sp = SP.StagePools([7], [4], _geo(), tokens=32, requests=2)
    sp.bind(kv, req)
    k, v = sp.kv_of(7)
    loc = torch.tensor([3, 4, 5])
    k[loc] = torch.randn(3, 2, 8)
    v[loc] = torch.randn(3, 2, 8)
    for t in sp.state_of(4):
        t[1] = torch.randn(t.shape[1:])
    sp.qsa_shim.qsa_compressed_k_buffer_pool[0][torch.tensor([1])] = torch.randn(1, 1, 8)
    payload = sp.writeback(loc, torch.tensor([1]), gdn=True, ck_loc=torch.tensor([1]))
    home_k, home_v = torch.zeros(64, 2, 8), torch.zeros(64, 2, 8)
    home_state = (torch.zeros(4, 6, 4), torch.zeros(4, 6, 2, 2))
    home_ck = torch.zeros(16, 1, 8)
    hloc, hstate, hck = torch.tensor([40, 41, 42]), torch.tensor([2]), torch.tensor([10])
    SP.apply_home(payload, [7], [4], lambda l: (home_k, home_v), lambda l: home_state, hloc, hstate, gdn_wb=True,
                  qsa_ck=lambda l: home_ck, ck_loc=hck)
    assert torch.equal(home_k[hloc], k[loc]) and torch.equal(home_v[hloc], v[loc])
    assert torch.equal(home_state[1][2], sp.state_of(4)[1][1]) and torch.equal(home_ck[10], sp.qsa_shim.qsa_compressed_k_buffer_pool[0][1])
    del payload[f"{SP.WB_QK}7"]
    with pytest.raises(Exception, match="compressed keys of layer 7 missing"):
        SP.apply_home(payload, [7], [4], lambda l: (home_k, home_v), lambda l: home_state, hloc, hstate, gdn_wb=True,
                      qsa_ck=lambda l: home_ck, ck_loc=hck)


def test_refuses_page_major_and_a_worker_without_mamba_pool():
    class PageMajorKV(FakeKV):
        pass
    PageMajorKV.__name__ = "PageMajorHybridKV"
    with pytest.raises(RuntimeError, match="REFUSED"):
        SP.StagePools([7], [], _geo(), tokens=8, requests=1).bind(PageMajorKV(), FakeReq())
    r = FakeReq()
    r.mamba_pool = None
    with pytest.raises(RuntimeError, match="no mamba pool"):
        SP.StagePools([], [4], _geo(), tokens=8, requests=1).bind(FakeKV(), r)


def test_host_geometry_from_the_real_nf_config_and_7w_server_args():
    """HostGeometry from the REAL model config (the 7w boot's model: Qwen3.8-Flash-Next-ABLITERATED-NVFP4-dealignai config.json, stored beside
    this test) and the 7w boot's server args (boot_weg2_..._713bc9d42d_1108_223021.D.log: kv_cache_dtype int8_g64, page_size 64, DFLASH with 8
    draft tokens / 1 step, mamba_ssm_dtype float32) -- the shapes the host's pools have for one stage layer."""
    import json
    import pathlib

    from flliper.srt import formhp_kvint8 as KI
    from flliper.srt.configs.qwen4_exp import Qwen4ExpConfig

    raw = json.loads((pathlib.Path(__file__).parent / "data" / "nf_dealignai_config_1108.json").read_text())
    cfg = Qwen4ExpConfig(**raw)
    sa = {"kv_cache_dtype": "int8_g64", "page_size": 64, "speculative_algorithm": "DFLASH", "speculative_num_draft_tokens": 8,
          "speculative_num_steps": 1, "mamba_ssm_dtype": "float32"}
    g = SP.host_geometry(cfg, sa)
    # KV: 2 heads x 256 packed: 512 codes + 2 x 4 fp16 scales = 528 B per K (or V) row; the cell 1056 B per layer (the price uses 1088: +3 %)
    assert g.kv_row == (1, 528) and g.kv_dtype == torch.uint8 and KI.geometry(2, 256).cell_bytes == 1056
    # the indexer: 1 key head x 128, ratio 4; ring = qsa_ring_depth_for(4, window 8) = 12 rows per request (qsa8, boot 1026_063048)
    assert g.qsa_ck_row == (1, 128) and g.qsa_ratio == 4 and g.qsa_ks_rows_per_req == 12
    # GDN, the host's FULL state: conv_dim = 48 x 128 + 2 x 16 x 128 = 10240, kernel 4 -> 3 taps; temporal 48 x 128 x 128 fp32
    conv = dict((f, (s, d)) for f, s, d in g.state_fields)
    assert 10240 in conv["conv"][0] and 3 in conv["conv"][0] and conv["temporal"] == ((48, 128, 128), torch.float32)
    # fp8 form for the same model
    g8 = SP.host_geometry(cfg, {**sa, "kv_cache_dtype": "fp8_e4m3", "speculative_algorithm": None})
    assert g8.kv_row == (2, 256) and g8.kv_dtype == torch.float8_e4m3fn and g8.qsa_ks_rows_per_req == 4
    # and they build: a stage pool of these shapes on a 0-head worker pool
    sp = SP.StagePools([3], [0, 1], g, tokens=64, requests=2)
    kv, req = FakeKV(), FakeReq()
    sp.bind(kv, req)
    assert MP.HybridLinearKVPool.get_key_buffer(kv, 3).shape == (64, 1, 528)
    assert MP.HybridReqToTokenPool.mamba2_layer_cache(req, 1)[1].shape == (3, 48, 128, 128)
    sp.unbind()


def test_the_pool_answers_with_the_stages_int8_geometry_for_the_episode():
    """formhp-pf2b-layerbound-1121 (29): device Z1B53, 'sparse rows kernel: unsupported KV dtype torch.uint8' -- the stage's K/V shim holds the host's packed
    int8 cells, the attention backend asks the POOL for their geometry (formhp_kvint8.pool_geometry) and found the worker's plain pool. Bound, the pool
    answers with the stage's geometry; unbound, it answers as before (no attribute / its own value)."""
    from flliper.srt import formhp_kvint8 as K8

    geo8 = K8.geometry(2, 64)

    class Int8Pools(SP.StagePools):
        def _kv(self, kv_pool):
            shim = super()._kv(kv_pool)
            shim.kv_int8_geometry = geo8
            return shim

    kv, req = FakeKV(), FakeReq()
    assert K8.pool_geometry(kv) is None
    sp = Int8Pools([7], [4], _geo(), tokens=32, requests=2)
    sp.bind(kv, req)
    assert K8.pool_geometry(kv) is geo8, "the backend's question about the pool's cells"
    sp.unbind()
    assert K8.pool_geometry(kv) is None and "kv_int8_geometry" not in kv.__dict__
    own = object()
    kv.kv_int8_geometry = own                       # a pool with an answer of its own gets it back
    sp = Int8Pools([7], [4], _geo(), tokens=32, requests=2)
    sp.bind(kv, req)
    assert kv.kv_int8_geometry is geo8
    sp.unbind()
    assert kv.kv_int8_geometry is own
    plain = SP.StagePools([7], [4], _geo(), tokens=32, requests=2)      # a 16-bit / fp8 stage shim: the pool is not touched
    kv2 = FakeKV()
    plain.bind(kv2, FakeReq())
    assert "kv_int8_geometry" not in kv2.__dict__
    plain.unbind()
