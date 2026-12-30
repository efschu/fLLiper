# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1220 (v100): the host's DOOR program takes a window only when every peer calls it a decode window.

Device 20.12., three d16 boots (8 seats x 16 verify tokens: "FORMHP-ROWS seats=8 tokens_per_bs=16 decode_rows=128", peer ladder "dense=1..64
above_dense=[80, 96, 112, 128]"), each right after a one-chunk window of 65..127 rows on no rung:
  aec05df03f d16 warm-up growbs-sampling-bs8 "FORMHP-PFGAP pass=20 rows=120"  -> "protocol raised by participant 2 at seq 644 (device
                              state words [23, 288793326105133700, 0, 2761663971344, 4194464, 644, 0, 180000000000])"
  aec05df03f d16k8 "Prefill batch, #new-seq: 1, #new-token: 90"                -> seq 113456, words [..., 487285514567696, 1787840, ...]
  f2038eeb19 d16   (no dfplan 2) "FORMHP-PFGAP pass=110 rows=90"                          -> seq 110516, words [..., 474658310717456, 1960384, ...]
Word 1 = reason 4 (FORMHP_ABORT_PROTOCOL) | who 2 (FORMHP_PARTICIPANT_PEER0 + seat 0 = rank 1, the 3080a) | seq; seq = round x 28 + layer 0; word 3 =
the header the host read in seat 0's slot: (seq - 1) << 32 | 16 = layer 27 of the decode round before, 16 rows; word 4 = 1.8..4.2 ms until the
seat's arrival flag came. The raising site: formhp_xchg_collect_seat (flag reached, header != [seq, 0, 1, rows]).
Cause: ``FormhpGraphRuntime.eligible`` gave the window to the door program by the slot size alone (``rows <= max_rows``), while every peer
classes it by THE one rule (``FormhpExchangeGeometry.is_prefill_window`` / ``formhp_rows.window_class``, formhp-pfrefuse-1110 S2a): above the
prefill floor 64 and on no rung it is a PREFILL piece, and the 3080s answer a prefill piece in PULL mode ("FORMHP-PDCONC-LANE ... pulled seats
[0, 1]": the header into their own out-slot, only the arrival flag into the host's window) -- the host's door collect saw the flag and read the
stale header. d8 (64 rows) and MTP (32) cannot form such a window (every count up to the slot is a rung or under the floor).
Pinned: the host's door choice == "every peer calls it decode" for every count 1..300; the device's 90 / 120 take the eager prefill runtime, the
rungs 16..128 the door; a capture of an off-rung bucket is refused by name; a geometry without the rule keeps the slot rule.
MUTANT (the slot rule of before): the 90 / 120 windows go to the door again -- the classification the peers do not share.
"""

from __future__ import annotations

import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt import formhp_graph_window as gw  # noqa: E402
from flliper.srt import formhp_rows as R  # noqa: E402
from flliper.srt.layers.moe import formhp_exchange as X  # noqa: E402

try:
    from flliper.test.ci.ci_register import register_cpu_ci

    register_cpu_ci(est_time=5, suite="base-a-test-cpu")
except Exception:  # noqa: BLE001
    pass

MAX_ROWS = 128
LADDER = tuple(range(1, 65)) + (80, 96, 112, 128)     # the device's peer ladder (FORMHP-PEER-LADDER rank=1..4: dense=1..64 above_dense=[80, 96, 112, 128])


def _geo(**over):
    kw = dict(host_rank=0, peers=(1, 2), max_decode_rows=MAX_ROWS, window_bytes=1 << 24, decode_buckets=LADDER)
    kw.update(over)
    return X.FormhpExchangeGeometry(**kw)


def _runtime(geo, *, capture=False):
    """A FormhpGraphRuntime with only what ``moe_forward``'s routing reads: the eager prefill runtime and the door program record the window."""
    went = []

    def _prefill(layer, h, ids, w, shared_out=None):
        went.append(("prefill", int(h.shape[0])))
        return h

    def _door(layer, h, ids, w, shared_out=None, shared_fn=None):
        went.append(("door", int(h.shape[0])))
        return h

    g = object.__new__(gw.FormhpGraphRuntime)
    g.rt = types.SimpleNamespace(exchange=types.SimpleNamespace(geometry=geo), moe_forward=_prefill)
    g.rt_large, g.max_rows, g.dry_depth = None, MAX_ROWS, 0
    g._capturing = lambda: capture
    g._capture_mode = lambda: capture
    g._eager_window = _door
    return g, went


def _window(g, rows):
    h = torch.zeros(rows, 4)
    return g.moe_forward(0, h, torch.zeros(rows, 2, dtype=torch.int32), torch.zeros(rows, 2), shared_out=h)


def _peers_call_it_decode(rows):
    return R.window_class(rows, 1, MAX_ROWS, LADDER) != "prefill"


def test_the_host_door_takes_exactly_the_windows_every_peer_calls_decode():
    g, _went = _runtime(_geo())
    for rows in range(1, 301):
        assert g.eligible(rows) == (rows <= MAX_ROWS and _peers_call_it_decode(rows)), rows
        assert g.eligible(rows) == (rows <= MAX_ROWS and not _geo().is_prefill_window(rows, 1)), rows


@pytest.mark.parametrize("rows, where", [
    (90, "prefill"),       # d16k8 / f2038eeb19: a 90-token prompt
    (120, "prefill"),      # d16: the warm-up's growbs-sampling-bs8, 8 x 15
    (65, "prefill"),
    (127, "prefill"),
    (200, "prefill"),      # above the slot: the eager runtime as before
    (16, "door"),          # a bs1 verify round (16 rows)
    (24, "door"),          # d16k8: a 24-token prompt on a dense rung -- the decode round after it was healthy
    (64, "door"),
    (80, "door"), (96, "door"), (112, "door"), (128, "door"),
])
def test_the_device_windows_route_like_the_peers_class_them(rows, where):
    g, went = _runtime(_geo())
    _window(g, rows)
    assert went == [(where, rows)]


def test_a_capture_of_an_off_rung_bucket_is_refused_by_name():
    g, went = _runtime(_geo(), capture=True)
    with pytest.raises(gw.FormhpGraphCaptureRefused) as ei:
        _window(g, 90)
    assert ei.value.op == "bucket" and "no decode rung above the prefill floor" in str(ei.value) and went == []
    with pytest.raises(gw.FormhpGraphCaptureRefused) as ei:
        _window(g, 200)
    assert "exceed the 128-row decode/door slot" in str(ei.value)


def test_without_the_ladder_or_the_rule_the_slot_rule_of_before_stands():
    g, _w = _runtime(_geo(decode_buckets=()))           # no ladder agreed: the wire rule on both sides -- 90 is a decode window everywhere
    assert g.eligible(90) and g.eligible(128) and not g.eligible(129)
    g, _w = _runtime(types.SimpleNamespace())           # a stub geometry without the rule
    assert g.eligible(90) and not g.eligible(0) and not g.eligible(129)


def test_mutant_the_slot_rule_sends_the_devices_windows_to_the_door_again(monkeypatch):
    """The code before: ``0 < rows <= max_rows`` -- the 90 / 120 windows are door rounds on the host while every peer runs a prefill piece."""
    monkeypatch.setattr(gw.FormhpGraphRuntime, "eligible", lambda self, rows: 0 < rows <= self.max_rows)
    g, went = _runtime(_geo())
    for rows in (90, 120):
        _window(g, rows)
        assert not _peers_call_it_decode(rows)
    assert [where for where, _rows in went] == ["door", "door"]  # the disagreement the device aborted on (filled up to the next rung it would be 96 and 128 rows)
    assert any(g.eligible(r) != (r <= MAX_ROWS and _peers_call_it_decode(r)) for r in range(1, 301))
