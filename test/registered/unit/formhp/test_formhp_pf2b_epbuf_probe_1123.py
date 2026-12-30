# SPDX-License-Identifier: Apache-2.0
"""formhp-pf2b-epbuf-1123 (69): the boot MEASUREMENT of the episode's RAM buffer and the release of a transient pinned block. CPU only.

Plan 0a items 2 / 14. Before the buffer is built its three rates are measured on the card (a process of its
own inside the running server has too little free VRAM on a 3080: 432 MiB, 23.11.). Here: the probe never runs without a card, never raises, leaves no file;
PinnedBlock.release() unmaps and unlinks."""
from __future__ import annotations

import glob
import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import torch

from flliper.srt.layers.moe import formhp_swap_direct as sd
from flliper.srt.layers.moe.formhp_formstore import PinnedBlock


def test_the_probe_is_a_measurement_default_on_and_does_nothing_without_a_card(monkeypatch):
    assert sd.epbuf_probe_mib() == 1024
    monkeypatch.setenv(sd.EPBUF_PROBE_ENV, "0")
    assert sd.epbuf_probe_mib() == 0
    monkeypatch.setenv(sd.EPBUF_PROBE_ENV, "abc")
    assert sd.epbuf_probe_mib() == 1024
    monkeypatch.delenv(sd.EPBUF_PROBE_ENV)
    mods = {0: types.SimpleNamespace(**{name: torch.zeros(2, 8) for _f, name in sd._field_params()})}
    assert sd.epbuf_probe(torch.device("cpu"), mods, None, lambda: 0, None, 1) is None
    assert glob.glob("/dev/shm/flliper-pf2b-epbuf-probe-*") == []


def test_a_probe_that_raises_is_named_and_leaves_no_file(monkeypatch, caplog):
    dev = types.SimpleNamespace(type="cuda")                       # a "card" whose first step fails: the probe must not take the boot with it
    with caplog.at_level("WARNING"):
        assert sd.epbuf_probe(dev, {}, None, lambda: 0, None, 2) is None
    assert "FORMHP-PF2B-EPBUF PROBE rank 2 raised" in caplog.text
    assert glob.glob("/dev/shm/flliper-pf2b-epbuf-probe-*") == []


def test_a_transient_block_is_unmapped_and_unlinked_by_release():
    path = f"/dev/shm/flliper-test-epbuf-{os.getpid()}"
    blk = PinnedBlock(1 << 20, shm_path=path)
    blk.t[:4] = torch.tensor([1, 2, 3, 4], dtype=torch.uint8)
    other = PinnedBlock.attach(path, 1 << 20)                      # another process's view of the same pages
    assert other.t[:4].tolist() == [1, 2, 3, 4]
    assert other.release() is True and os.path.exists(path)        # a reader that leaves does not take the file away
    assert blk.release() is True and not os.path.exists(path)
    assert blk.t is None and blk.pinned is False
    keep = PinnedBlock(1 << 20, shm_path=path)
    v = keep.view(0, 16)                                           # a view somebody still holds: the mapping stays, named by the return value
    assert keep.release() is False and not os.path.exists(path)
    del v
