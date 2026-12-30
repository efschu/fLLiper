"""Probe (tausch 11.11.): does any DOWN mailbox pack path drop the gs13/gs2 words?

The int9 boot d78f04f825 dropped jobs 11/12 at the commit entry with DOWN-GATE-DIAG
verdict=PACK_OR_COPY: the CPU source row is finite (row_has_bytes=1) but the mailbox
row's gs13/gs2 read zero. The conversion gate passed at staging, so the zero appears
between the converted fields and the mailbox row. This probe runs the real
put_fields_run over CPU tensors through every pack branch (plain, staged, direct,
chunked) and reads the gs words back with the shared decoder.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pytest
import torch

from flliper.srt.layers.moe import formhp_swap_cascade as sc
from flliper.test.ci.ci_register import register_cpu_ci

import test_formhp_nanscale_1029 as nz

register_cpu_ci(__file__)


def _mailbox(codec, slots=8, seats=4):
    need = sc.SwapMailbox.bytes_needed(codec, slots, seats)
    return sc.SwapMailbox(torch.zeros(need, dtype=torch.uint8), codec, slots, seats)


def _gs_words(mb, seat, k, n=1):
    codec = mb.codec
    cols = sc.mailbox_word_cols(codec, mb.rows(seat, sc.DOWN, k, n))
    return {f: cols[f].reshape(-1).tolist() for f in ("gs13", "gs2") if f in cols}


def _converted(n=4, seed=9):
    mv = sc.ExpertLayoutMover("cpu", mode="gpu")
    fields, exact = mv.cpu_to_marlin_stacked(nz._ggml_experts(n, seed))
    return {f: t.contiguous().clone() for f, t in fields.items()}, exact.contiguous().clone()


@pytest.mark.parametrize("path", ["plain", "staged", "direct"])
@pytest.mark.parametrize("chunk", [0, 1, 2])
def test_put_fields_run_keeps_gs_words(monkeypatch, path, chunk):
    fields, exact = _converted(4)
    codec = sc.MarlinPayloadCodec.from_block(nz._block(1))
    mb = _mailbox(codec)
    monkeypatch.setattr(sc, "_FORCE_STAGING", path == "staged")
    monkeypatch.setattr(sc, "_FORCE_DIRECT", path == "direct")
    if chunk:
        monkeypatch.setattr(sc, "_device_chunk", lambda dev, n, per: chunk)
    layers = [28] * 4
    experts = [488, 294, 100, 200]
    mb.put_fields_run(1, sc.DOWN, 0, 11, layers, experts, fields, exact)
    for k in range(4):
        w = _gs_words(mb, 1, k)
        for f, vals in w.items():
            a = np.asarray(vals, dtype=np.float32)
            assert np.isfinite(a).all(), f"path={path} chunk={chunk} k={k} {f} non-finite {vals}"
            assert (a != 0).all(), f"path={path} chunk={chunk} k={k} {f} ZERO {vals}"


def test_source_scales_are_finite_nonzero():
    ex = nz._ggml_experts(4, 9)
    for e in ex:
        assert float(e.sg) > 0 and float(e.sd) > 0