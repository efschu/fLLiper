# SPDX-License-Identifier: Apache-2.0
"""formb219 (GGUF, per-layer ggml types: gate/up IQ3_S x47 + IQ4_XS x1, down IQ4_NL x43 + Q8_0 x5): both 3080s fell back to the host
("FORMHP-PEERCOLD FALLBACK ... GGUF cold ring: the layer's types are needed (mixed per-layer types) -- pass layer=") -- the 3080
stage called the converter without its layer; and COLDISSUE grouped_calls=0 although _cold_identity is grouped -- the counted
wrapper of ExpertFormat.cold_convert() carried ``wants_layer`` but not ``grouped``. CPU only, one file, plain pytest, never -n."""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest
import torch

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="base-a-test-cpu")
def _mixed_gguf(monkeypatch):
    from flliper.srt.expfmt.formats import gguf

    monkeypatch.setitem(gguf._BOOT, "types", {0: (21, 21, 20), 1: (21, 21, 8)})  # layer 1: Q8_0 down (formb219: x5)
    monkeypatch.setitem(gguf._BOOT, "geometry", (256, 64))
    return gguf


def test_peer_stage_passes_the_layer_to_the_gguf_converter(monkeypatch):
    from flliper.srt.layers.moe import formhp_peer_cold as PC

    gguf = _mixed_gguf(monkeypatch)
    seen = []

    def conv(w13, w2, gs13=None, gs2=None, *, layer=None):
        seen.append(layer)
        return gguf._cold_identity(w13, w2, layer=layer)

    conv.wants_layer = True

    class _Clock:
        active = False
        nbytes = 0

        class spans:  # noqa: N801
            @staticmethod
            def mark(*a):
                return None

            @staticmethod
            def add(*a):
                return None

    ex = object.__new__(PC.PeerColdExecutor)
    ex._stream = type("CS", (), {"convert": staticmethod(conv), "_copy_stream": None})()
    ex.clock, ex.cuda, ex.stats, ex.device = _Clock(), False, {"bytes": 0}, torch.device("cpu")
    for layer, td in ((0, 20), (1, 8)):
        w13 = torch.zeros((2, 128, 110), dtype=torch.uint8)
        w2 = torch.zeros((2, 256, 18 if td == 20 else 68), dtype=torch.uint8)
        st = ex.stage_finish(("cuda", layer, [0, 1], w13, w2, None, None, None, None))
        assert st is not None and st.mb.t2 == td  # the layer's own down type
    assert seen == [0, 1]


def test_without_the_layer_mixed_types_are_refused_by_name(monkeypatch):
    gguf = _mixed_gguf(monkeypatch)
    from flliper.srt.expfmt.descriptor import ExpertFormatError

    with pytest.raises(ExpertFormatError, match="pass layer"):
        gguf._cold_identity(torch.zeros((1, 128, 110), dtype=torch.uint8), torch.zeros((1, 256, 18), dtype=torch.uint8))


def test_counted_converter_keeps_wants_layer_and_grouped():
    from flliper.srt.expfmt import entry as E

    fmt = E.entry_named("gguf")
    c = fmt.cold_convert()
    assert getattr(c, "wants_layer", False) is True
    assert getattr(c, "grouped", False) is True  # formhp-coldh2d-1031: the counted wrapper must carry it (grouped layer call)
