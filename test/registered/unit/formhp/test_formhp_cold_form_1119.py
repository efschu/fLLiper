# SPDX-License-Identifier: Apache-2.0
"""formhp-buffer-swap-1119 S6a: the prefill's cold stream builds a layer's packed Marlin block straight from the FORM records (no ggml ring copy, no convert):
row j*W+i of the block = the record of wave j's i-th CPU row; a missing record / an unknown row falls back to the ggml path (None); the tier call gets the
packed slot ids."""
from __future__ import annotations

import os
from types import SimpleNamespace

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import numpy as np  # noqa: E402
import torch  # noqa: E402

from flliper.srt.layers.moe import formhp_cold_stream as CS  # noqa: E402

FIELDS = ("w13", "w2", "s13", "s2", "gs13", "gs2")
SHAPES = {"w13": ((2, 3), torch.int32), "w2": ((3, 2), torch.int32), "s13": ((2, 2), torch.uint8), "s2": ((2, 2), torch.uint8),
          "gs13": ((1,), torch.bfloat16), "gs2": ((1,), torch.bfloat16)}


def _codec():
    off, offs = 0, {}
    for f in FIELDS:
        shp, dt = SHAPES[f]
        n = int(np.prod(shp)) * torch.empty((), dtype=dt).element_size()
        offs[f] = (off, n)
        off += n
    return SimpleNamespace(fields=FIELDS, shapes=SHAPES, offsets=offs, exact_off=off, nbytes=off + 8)


def _rec(codec, val):
    r = torch.zeros(codec.nbytes, dtype=torch.uint8)
    for f in FIELDS:
        a, n = codec.offsets[f]
        r[a:a + n] = val
    r[codec.exact_off:codec.exact_off + 8].view(torch.float32)[:] = torch.tensor([float(val) + 0.5, float(val) + 0.25])   # the exact pair
    return r


class _Store:
    def __init__(self, codec, miss=()):
        self.codec, self.miss, self.released = codec, set(miss), []

    def get_many(self, keys):
        return [None if k in self.miss else _rec(self.codec, 10 + k[1]) for k in keys]

    def release_after(self, l, e, ev):
        self.released.append((l, e))

    def release_now(self, l, e):
        self.released.append((l, e))


def _cs():
    cs = CS.GpuStreamColdWave({}, device="cpu", pin=False, copy_stream=False, prefetch=False)
    return cs


def test_the_packed_form_block_carries_each_waves_records_at_j_times_w_plus_i(monkeypatch):
    codec = _codec()
    st = _Store(codec)
    ids = np.array([5, 7, 9, 11, 13, -1])                     # CPU row -> expert id (row 5 has none)
    monkeypatch.setattr(CS, "FORM_SOURCE", {"store": st, "codec_fn": lambda l: codec, "row_expert_fn": lambda l: ids})
    cs = _cs()
    blk = cs._form_grouped(3, [(0, 1), (2,)], 2, None)
    assert blk is not None and blk.w13.shape[0] == 4          # 2 waves x W 2
    vals = [int(blk.w13[i].reshape(-1).view(torch.uint8)[0]) for i in (0, 1, 2)]
    assert vals == [10 + 5, 10 + 7, 10 + 9]                   # wave 0 rows 0,1 ; wave 1 row 0 at index 2 (= 1*W + 0)
    assert sorted(st.released) == [(3, 5), (3, 7), (3, 9)] and cs.stats["form_experts"] == 3
    assert blk.gs13_f32.tolist()[:3] == [15.5, 17.5, 19.5] and blk.gs2_f32.tolist()[:3] == [15.25, 17.25, 19.25]   # the exact sidecar, as the converter's
    assert cs._form_grouped(3, [(4, 5)], 2, None) is None and cs.stats["form_norow"] == 1        # an unknown row: the ggml path
    st.miss = {(3, 13)}
    assert cs._form_grouped(3, [(4,)], 2, None) is None and cs.stats["form_miss"] == 1            # a missing record: the ggml path


def test_the_tier_call_gets_packed_slot_ids():
    cs = _cs()
    seen = []
    cs.tier_fn = lambda mb, h, slot, w: (seen.append(slot.clone()) or torch.zeros(h.shape[0], 2))
    pos = torch.tensor([[0, 3], [-1, 2]])                     # wave positions (W = 2): 0 -> wave 0 row 0, 3 -> wave 1 row 1, 2 -> wave 1 row 0
    out = torch.zeros(2, 2)
    cs._form_compute(object(), [(0, 1), (2, 3)], 2, pos, torch.zeros(2, 4), torch.ones(2, 2), out)
    assert seen[0].tolist() == [[0, 3], [-1, 2]]


def test_a_record_without_a_finite_exact_pair_sends_the_layer_down_the_ggml_path(monkeypatch):
    codec = _codec()
    st = _Store(codec)
    orig = st.get_many

    def nan_exact(keys):
        recs = orig(keys)
        recs[0][codec.exact_off:codec.exact_off + 4].view(torch.float32)[:] = float("nan")
        return recs
    st.get_many = nan_exact
    monkeypatch.setattr(CS, "FORM_SOURCE", {"store": st, "codec_fn": lambda l: codec, "row_expert_fn": lambda l: np.array([5, 7])})
    cs = _cs()
    assert cs._form_grouped(0, [(0, 1)], 2, None) is None and cs.stats["form_noexact"] == 1 and sorted(st.released) == [(0, 5), (0, 7)]


class _RingStore(_Store):
    """A store that knows which records are in its ring (FormStore.in_ring) and counts its reads."""

    def __init__(self, codec, ring):
        super().__init__(codec)
        self.ring, self.reads = set(ring), 0

    def in_ring(self, keys):
        return all(k in self.ring for k in keys)

    def get_many(self, keys):
        self.reads += 1
        return super().get_many(keys)


def test_a_record_outside_the_ring_is_not_read_the_layer_takes_the_ggml_path(monkeypatch):
    """formhp-coldring-1121: P2B100 -- a lend of 4032 experts against a 3877-slot ring, every record of the form stream read from NVMe on the forward
    thread (issue_ms 6.0 s of 8.2 s per chunk). The form stream takes a layer only when ALL its records are in the ring; else None = the ggml path."""
    monkeypatch.delenv("FLLIPER_FORMHP_COLD_FORM_RING_ONLY", raising=False)
    codec = _codec()
    st = _RingStore(codec, ring={(3, 5), (3, 7)})
    monkeypatch.setattr(CS, "FORM_SOURCE", {"store": st, "codec_fn": lambda l: codec, "row_expert_fn": lambda l: np.array([5, 7, 9])})
    cs = _cs()
    assert cs._form_grouped(3, [(0, 1)], 2, None) is not None and st.reads == 1          # all in the ring: the form block, one read call (no file)
    assert cs._form_grouped(3, [(0, 2)], 2, None) is None                                # expert 9 is not in the ring
    assert st.reads == 1 and cs.stats["form_notinring"] == 1 and cs.stats.get("form_miss", 0) == 0     # ... and nobody read it
    monkeypatch.setenv("FLLIPER_FORMHP_COLD_FORM_RING_ONLY", "0")
    assert cs._form_grouped(3, [(0, 2)], 2, None) is not None and st.reads == 2          # the switch off: the blocking read of 19.11.
