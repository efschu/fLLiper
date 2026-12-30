# SPDX-License-Identifier: Apache-2.0
"""§49b: (a) the per-wave cold path splits its wave time too (230dy 09:38: grouped_calls=0, waves=48 miss_waves=48 -> wave_split=-);
(b) review s40 H1: the caught GROUPED OOM tells the VRAM ledger (oom_caught) -- the raised RESERVE step goes back after the grace (card0
640 -> 768 -> 1024 on 230dy). Driven through the Paket-G CPU harness (test_formhp_coldgroupnvfp4_pkgG)."""

from __future__ import annotations

import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")

import torch

sys.path.insert(0, os.path.dirname(__file__))

import test_formhp_coldgroupnvfp4_pkgG as G  # noqa: E402

from flliper.srt import formhp_vram_ledger as fvl  # noqa: E402


def test_the_wave_path_fills_the_split():
    arenas, cs = G._cs(grouped=False)
    G._run(cs, arenas)
    split = {k[5:]: v for k, v in cs.__dict__.get("_iss", {}).items() if k.startswith("wave.")}
    assert {"wait", "convert", "slot", "tier", "book"} <= set(split)
    assert sum(split.values()) <= cs.__dict__["_iss"]["wave"] + 1e-6           # parts of the wave time, never more
    ln = cs.issue_line(0)
    assert "wave_split=wait:" in ln and "wave_split=-" not in ln


def test_a_caught_grouped_oom_is_told_to_the_ledger(monkeypatch):
    seen = []
    monkeypatch.setattr(fvl, "oom_caught", lambda why, exc=None: seen.append((why, type(exc).__name__)))
    n = {"c": 0}

    def convert(w13, w2, gs13, gs2, *, block=None):
        n["c"] += 1
        if gs13 is not None and n["c"] == 1:                                    # the first grouped batch does not fit
            raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 168.00 MiB")
        return (w13, w2, gs13 if gs13 is not None else torch.zeros(w13.shape[0]), gs2 if gs2 is not None else torch.zeros(w13.shape[0]))

    convert.grouped = True
    convert.grouped_scales = True
    arenas, cs = G._cs(convert=G.nvfp4_like_convert)
    cs.convert = convert
    G._run(cs, arenas)
    assert cs.stats["grouped_oom"] == 1 and cs.stats["grouped_fallback"] == 1
    assert seen == [("FORMHP-COLDSTREAM grouped batch", "OutOfMemoryError")]
