# SPDX-License-Identifier: Apache-2.0
"""formhp-expfmt-gguf-1030: the CPU tier store and the construction sources with GGUF rows (CPU only).

GGUF rows differ in size PER LAYER (the checkpoint picks the ggml type per layer and projection): the store keeps one geometry
per layer (meta ``geoms``), the first boot packs + writes, the second reads every row back bit for bit (crc), and the placed rows
are the format's own row objects (GgufCpuRows with the layer's types) -- the same bytes ``build_cpu_arenas`` builds.
"""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import json

import pytest
import torch

from flliper.srt import expfmt as ef
from flliper.srt import formhp_construct as fc
from flliper.srt.expfmt.formats import gguf as fg
from flliper.srt.expfmt.formats import gguf_types as gt
from flliper.srt.expfmt.kernel_impl import gguf_cpu as gc
from flliper.srt.layers.moe import formhp_cpu_store as cs

from test_formhp_construct_nvfp4_wp11b import make_boot  # noqa: E402

H, I = 256, 64
TYPES = {0: (21, 21, 20), 1: (23, 23, 8), 2: (21, 23, 8)}  # layer 2: gate / up of different types (flat gu rows)


class SyntheticGgufSource(fc.ExpertSource):
    def __init__(self):
        self.done = []

    def native_expert(self, layer, expert):
        tg, tu, td = TYPES[layer]
        g = torch.Generator().manual_seed(layer * 1009 + expert * 17)

        def p(t, rows, cols):
            return fg._projection(torch.randint(0, 256, (rows, gt.row_bytes(t, cols)), generator=g, dtype=torch.uint8), t)

        return fc.NativeExpert(p(tg, I, H), p(tu, I, H), p(td, H, I))

    def layer_done(self, layer):
        self.done.append(layer)


@pytest.fixture(autouse=True)
def _gguf_boot():
    fg._BOOT.update(types=dict(TYPES), model_dir=None, geometry=(H, I))
    ef.set_current(ef.FORMATS["gguf"])
    yield
    ef.set_current(None)
    fg.set_boot_checkpoint(None)


@pytest.fixture(scope="module")
def boot(tmp_path_factory):
    return make_boot(tmp_path_factory.mktemp("ggufstore"))


def _same(a, b):
    assert sorted(a) == sorted(b)
    for l in a:
        assert len(a[l]) == len(b[l]), l
        for x, y in zip(a[l], b[l]):
            assert isinstance(x, gc.GgufCpuRows) and x.types == TYPES[l]
            assert torch.equal(x.gu.reshape(-1), y.gu.reshape(-1)) and torch.equal(x.down, y.down), l


def test_store_per_layer_geometry_first_and_second_boot(boot, tmp_path):
    ref = fc.build_cpu_arenas(SyntheticGgufSource(), boot.tables)
    st = cs.CpuTierStore(str(tmp_path / "store"), "g1", boot.num_layers, boot.num_experts)
    a1, _h, r1 = cs.build_cpu_tier(SyntheticGgufSource(), boot.tables, store=st, threads=3)
    _same(a1, ref)
    assert r1.hits == 0 and r1.misses == r1.experts
    meta = json.load(open(os.path.join(st.dir, "meta.json")))
    assert meta["layout"] == "formhp-cpu-gguf-blocks/1" and set(meta["geoms"]) == {"0", "1", "2"}
    assert meta["geoms"]["2"][0] == [I * (gt.row_bytes(21, H) + gt.row_bytes(23, H))]
    st2 = cs.CpuTierStore(str(tmp_path / "store"), "g1", boot.num_layers, boot.num_experts)
    assert st2.geoms is not None and st2.geom is None

    class NoRead(SyntheticGgufSource):
        def native_expert(self, layer, expert):
            raise AssertionError("second boot must read the store")

    a2, _h2, r2 = cs.build_cpu_tier(NoRead(), boot.tables, store=st2, threads=3)
    _same(a2, ref)
    assert r2.misses == 0 and r2.hits == r2.experts
    x = torch.randn(2, H)
    for l in a2:
        for e1, e2 in zip(a2[l], ref[l]):
            assert torch.equal(gc.expert_forward(e1, x).view(torch.int32), gc.expert_forward(e2, x).view(torch.int32))


def test_store_refuses_other_layer_geometry(boot, tmp_path):
    st = cs.CpuTierStore(str(tmp_path / "s2"), "g2", boot.num_layers, boot.num_experts)
    cs.build_cpu_tier(SyntheticGgufSource(), boot.tables, store=st, threads=2)
    fg._BOOT["types"][1] = (21, 21, 20)
    st2 = cs.CpuTierStore(str(tmp_path / "s2"), "g2", boot.num_layers, boot.num_experts)
    with pytest.raises(ValueError, match="layer 1"):
        cs.build_cpu_tier(SyntheticGgufSource(), boot.tables, store=st2, threads=2)


def test_construct_write_and_read_back_cpu_rows(boot):
    src = SyntheticGgufSource()
    cpu = fc.build_cpu_arenas(src, boot.tables)
    l = next(l for l, v in cpu.items() if v)
    ne = src.native_expert(l, 0)
    rows = ef.current().ggml_from_native(ne.gate, ne.up, ne.down)
    g2, u2, d2 = ef.current().native_from_ggml(rows)
    assert torch.equal(g2.codes, ne.gate.codes) and torch.equal(u2.codes, ne.up.codes) and torch.equal(d2.codes, ne.down.codes)
    assert src.done == list(range(boot.num_layers))


def test_model_key_from_gguf_headers(monkeypatch):
    sib = "/models/Qwen3.8-Flash-Next-GGUF-unsloth-sibling"
    if not os.path.isdir(sib):
        pytest.skip("real GGUF checkpoint not on this host")
    k1 = cs.model_key(sib)
    assert len(k1) == 24 and k1 == cs.model_key(sib)
    ident = fg._GgufOps.checkpoint_identity(sib)
    assert ident.startswith("gguf:")
