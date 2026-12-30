# SPDX-License-Identifier: Apache-2.0
"""formhp-devdraft-ackfp-1028: FORMHP-ACKFP-NOSYNC -- the host reads the peers' ack fingerprints without a compute-stream sync.

On the host card the exchange window is a CUDA tensor (BAR1); ``_host_np`` (.cpu()) right after the verify launch synchronised the
compute stream (py-spy formb165 bs1: 9.3 % of the TP0 scheduler in _host_np under verify:396). CPU only: a window stand-in that
claims ``is_cuda`` and a recording read_words; the number of ``.cpu()`` reads counts the syncs. Red on 162200e79."""
from __future__ import annotations

import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt.layers.moe import formhp_control as fc  # noqa: E402
from flliper.srt.layers.moe import formhp_pfcpp  # noqa: E402


class _Win:
    """The host's BAR1 window as the control code sees it: is_cuda, sliceable; the bytes live in a CPU tensor."""

    is_cuda = True

    def __init__(self, n):
        self.t = torch.zeros(n, dtype=torch.uint8)

    def __getitem__(self, sl):
        return self.t[sl]

    def __setitem__(self, sl, v):
        self.t[sl] = v


class _Ex:
    def __init__(self, cuda=True):
        self.is_host = True
        self.exchange_mode = "put"
        self.rank = 0
        self._counter_base = 7
        self.geometry = types.SimpleNamespace(required_host_window_bytes=0, required_peer_window_bytes=0, peers=(1, 2),
                                              window_bytes=1 << 16)
        self.window = _Win(1 << 16) if cuda else torch.zeros(1 << 16, dtype=torch.uint8)

    def _pf_on(self):
        return True

    def _read_u32(self, off):
        return int(self.window[off:off + 4].view(torch.uint32).item())

    def _put_payload(self, dst, payload, off):
        pass

    def _write_flag(self, dst, off, value):
        pass

    def _spin(self, ready, **kw):
        assert ready()


@pytest.fixture
def world(monkeypatch):
    monkeypatch.delenv(fc.ACKFP_ENV, raising=False)
    cpu_reads = {"n": 0}
    real = fc._host_np

    def counting(t, dtype=None):
        cpu_reads["n"] += 1
        return real(t, dtype)

    monkeypatch.setattr(fc, "_host_np", counting)
    reads = {"n": 0, "corrupt": False}

    def read_words(window, off, n):
        reads["n"] += 1
        words = window.t[off:off + 4 * n].view(torch.uint32).tolist()
        if reads["corrupt"]:
            words[0] ^= 1
        return tuple(int(w) for w in words)

    monkeypatch.setattr(formhp_pfcpp, "read_words", read_words)
    return cpu_reads, reads


def _round(ex, ctl, fp):
    ctl.send(np.zeros((1, fc.CELL_WORDS), np.int32), fp)
    for seat in range(2):
        off = ctl.layout.ack_flag(seat)
        ex.window[off:off + 4] = torch.tensor([ctl.want], dtype=torch.uint32).view(torch.uint8)
        o = ctl.layout.ack_fp(seat)
        ex.window[o:o + 8] = torch.from_numpy(np.frombuffer(fp, np.uint8).copy())
    return ctl.verify(block=False)


def test_first_check_compares_then_no_cpu_read(world):
    cpu_reads, reads = world
    ex = _Ex()
    ctl = fc.HostControl(ex)
    assert _round(ex, ctl, bytes(range(8)))
    assert cpu_reads["n"] == 1 and ctl._ackfp_nosync is True  # the self-test's one .cpu() read
    for k in range(3):
        assert _round(ex, ctl, bytes([k + 9] * 4 + [1, 2, 3, 4]))
    assert cpu_reads["n"] == 1, "after the self-test no fingerprint read syncs the compute stream"
    assert reads["n"] == 2 + 3 * 2


def test_divergent_fingerprint_is_still_named(world):
    ex = _Ex()
    ctl = fc.HostControl(ex)
    assert _round(ex, ctl, bytes(range(8)))
    ctl.send(np.zeros((1, fc.CELL_WORDS), np.int32), b"\x01" * 8)
    for seat in range(2):
        off = ctl.layout.ack_flag(seat)
        ex.window[off:off + 4] = torch.tensor([ctl.want], dtype=torch.uint32).view(torch.uint8)
        o = ctl.layout.ack_fp(seat)
        ex.window[o:o + 8] = torch.from_numpy(np.frombuffer(b"\x02" * 8, np.uint8).copy())
    with pytest.raises(fc.FormhpTierMapDivergence):
        ctl.verify(block=False)


def test_selftest_failure_keeps_the_cpu_read(world):
    cpu_reads, reads = world
    reads["corrupt"] = True
    ex = _Ex()
    ctl = fc.HostControl(ex)
    assert _round(ex, ctl, bytes(range(8)))  # the round itself used the .cpu() bytes
    assert ctl._ackfp_nosync is False
    n = cpu_reads["n"]
    assert _round(ex, ctl, bytes(range(8)))
    assert cpu_reads["n"] == n + 2


def test_switch_off_and_cpu_window_use_the_cpu_read(world, monkeypatch):
    cpu_reads, reads = world
    ex = _Ex(cuda=False)
    ctl = fc.HostControl(ex)
    assert _round(ex, ctl, bytes(range(8)))
    assert reads["n"] == 0 and cpu_reads["n"] == 2
    monkeypatch.setenv(fc.ACKFP_ENV, "0")
    ex = _Ex()
    ctl = fc.HostControl(ex)
    n = cpu_reads["n"]
    assert _round(ex, ctl, bytes(range(8)))
    assert reads["n"] == 0 and cpu_reads["n"] == n + 2


def test_words_to_bytes_is_the_window_byte_order(world):
    ex = _Ex()
    ex.window[100:108] = torch.tensor([1, 2, 3, 4, 250, 251, 252, 253], dtype=torch.uint8)
    assert fc._window_words_bytes(ex, 100, 2) == bytes([1, 2, 3, 4, 250, 251, 252, 253])
