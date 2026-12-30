# SPDX-License-Identifier: Apache-2.0
"""formhp-kvstream-layerid-1102: a caller that reaches the streamed full pool through the hybrid wrapper maps the GLOBAL layer id
to the full pool's local slot. 230z4: stream(layer.layer_id) with a global id -> IndexError in the first prefix extend."""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from flliper.srt import formhp_kvstream as K
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


class _Full:
    kv_streamed = True

    def __init__(self):
        self.layer_streams = [f"ls{i}" for i in range(12)]

    def stream(self, layer_id):
        return self.layer_streams[layer_id]


class _Hybrid:
    def __init__(self, full):
        self.full_kv_pool = full
        # QSA attention layers every 4th layer of 48: global 3, 7, ..., 47 -> local 0..11
        self.full_attention_layer_id_mapping = {4 * i + 3: i for i in range(12)}

    def _transfer_full_attention_id(self, layer_id):
        if layer_id not in self.full_attention_layer_id_mapping:
            raise ValueError(layer_id)
        return self.full_attention_layer_id_mapping[layer_id]


def test_repro_230z4_a_global_id_through_the_hybrid_maps_to_the_local_slot():
    full = _Full()
    hy = _Hybrid(full)
    assert K.layer_stream(hy, 47) == "ls11"
    assert K.layer_stream(hy, 3) == "ls0"


def test_the_full_pool_itself_takes_its_local_id():
    full = _Full()
    assert K.layer_stream(full, 5) == "ls5"


def test_no_streamed_pool_gives_none():
    class _Plain:
        kv_streamed = False

    assert K.layer_stream(_Plain(), 3) is None
