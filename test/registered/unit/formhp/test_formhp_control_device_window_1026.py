# SPDX-License-Identifier: Apache-2.0
"""formb14 (26.10.): both peers died at the first tier-table record.

``PeerControl._apply_one`` read the record header and cells with ``window[...].numpy()``; on a BAR1 peer the exchange
window is the card's landing zone -- a CUDA tensor -- so the read raised ``TypeError: can't convert cuda:0 device type
tensor to numpy`` (formhp_control.py:400) after 35 served decode rounds, and the host lost both peers.

The test stands a device-like window in (a tensor subclass whose ``.numpy()`` raises exactly that, as a CUDA tensor
does) and applies one COMMIT record through the real ``_apply_one``: red before the fix (cb6589958), green after
(16c0becba, ``.cpu()`` on the window reads).
"""

from __future__ import annotations

import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import pytest
import torch

from flliper.srt.layers.moe import formhp_control as ctl
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class _DeviceLike(torch.Tensor):
    """Behaves like a CUDA tensor where it matters here: no ``.numpy()``; ``.cpu()`` / ``.to('cpu')`` give a plain host
    copy."""

    @property
    def device(self):  # noqa: D401
        return torch.device("meta")

    def numpy(self, *a, **k):
        raise TypeError("can't convert cuda:0 device type tensor to numpy. Use Tensor.cpu() to copy the tensor to host "
                        "memory first.")

    def to(self, *a, **k):
        return self.as_subclass(torch.Tensor).clone()

    def cpu(self, *a, **k):
        return self.as_subclass(torch.Tensor).clone()


class _TierMap:
    def __init__(self, layers=2, experts=4):
        self.num_layers, self.num_experts = layers, experts
        self.tier_of = torch.zeros(layers, experts, dtype=torch.uint8)
        self.slot_of = torch.zeros(layers, experts, dtype=torch.int16)
        self.cpu_row = torch.full((layers, experts), -1, dtype=torch.int32)


def _peer_with_record(cells, *, device_window=True):
    lay = ctl.ControlLayout(base=0, max_cells=16, n_peers=2)
    tm = _TierMap()
    expected = _TierMap()
    ctl.apply_cells(expected, cells)
    fp_after = ctl.tier_map_digest(expected)
    raw = torch.zeros(lay.end + 64, dtype=torch.uint8)
    seq = 1
    hdr = torch.zeros(8, dtype=torch.int32)
    hdr[0], hdr[1], hdr[2], hdr[3] = seq, len(cells), ctl.KIND_COMMIT, 0
    hdr[4:6] = torch.from_numpy(np.frombuffer(fp_after, np.int32).copy())
    raw[lay.inbox_header:lay.inbox_header + 32] = hdr.view(torch.uint8)
    cb = torch.from_numpy(np.asarray(cells, np.int32).reshape(-1)).view(torch.uint8)
    raw[lay.inbox_cells:lay.inbox_cells + cb.numel()] = cb
    raw[lay.inbox_flag:lay.inbox_flag + 4] = torch.tensor([seq], dtype=torch.int32).view(torch.uint8)
    window = raw.as_subclass(_DeviceLike) if device_window else raw
    acks = []
    ex = types.SimpleNamespace(
        window=window, rank=1,
        geometry=types.SimpleNamespace(host_rank=0),
        _read_u32=lambda off: int(raw[off:off + 4].view(torch.int32)[0]),
        _put_payload=lambda dst, payload, off: acks.append(("fp", dst, bytes(payload.numpy().tobytes()), off)),
        _write_flag=lambda dst, off, value: acks.append(("flag", dst, off, value)),
    )
    pc = ctl.PeerControl.__new__(ctl.PeerControl)
    pc.ex, pc.tier_map, pc.layout, pc.seat, pc.counter_base, pc.n_applied, pc.data, pc.n_prepared = \
        ex, tm, lay, 0, 0, 0, None, 0
    return pc, tm, fp_after, acks


CELLS = np.array([[0, 1, 2, 3, -1], [1, 2, 3, -1, 5]], np.int32)


def test_record_applies_from_a_device_window():
    pc, tm, fp_after, acks = _peer_with_record(CELLS)
    assert pc.apply_pending() == 1
    assert ctl.tier_map_digest(tm) == fp_after
    assert ("flag", 0, pc.layout.ack_flag(0), 1) in acks


def test_device_window_numpy_is_refused_like_cuda():
    """The stand-in really refuses .numpy() the way the 3080 landing zone did (the red half of the fix)."""
    pc, *_ = _peer_with_record(CELLS)
    with pytest.raises(TypeError, match="cuda:0 device type"):
        pc.ex.window[0:8].numpy()


def test_host_staged_window_unchanged():
    pc, tm, fp_after, _ = _peer_with_record(CELLS, device_window=False)
    assert pc.apply_pending() == 1 and ctl.tier_map_digest(tm) == fp_after
