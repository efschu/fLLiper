# SPDX-License-Identifier: Apache-2.0
"""formhp-v100-1106 S7: the V100 swap lane re-states host layouts (it runs where flliper cannot be imported) -- pin them to the real
classes. CPU only.

* ``formhp_arena_1cat.marlin_codec`` (the shared ``MarlinPayloadCodec`` over the V100's ``marlin_shapes``) == the codec of an NVFP4 block (H 2560, I 640):
  field order, offsets, exact_off, nbytes; ``marlin_to_payload`` bytes == ``MarlinPayloadCodec.pack``.
* the peer's mailbox constants == ``SwapMailbox`` (header bytes, slot alignment, DOWN / UP, slot base of (seat, direction, k)),
  ``BAR_K0`` / ``DIRECT_K0`` == the cascade's / formhp_swap_direct's.
* ``checkpoint_to_marlin`` == ``nvfp4_expert_layouts.native_to_marlin`` of the checkpoint block, and the inverse used by the LAND
  (the gather tables) gives the checkpoint bytes back (random valid NVFP4 expert).
"""
from __future__ import annotations

import importlib.util
import os
import sys
import unittest

import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
MOE = os.path.join(ROOT, "python", "flliper", "srt", "layers", "moe")


def _load(name: str, fn: str):
    spec = importlib.util.spec_from_file_location(name, os.path.join(MOE, fn))
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


G = _load("formhp_arena_1cat_t", "formhp_arena_1cat.py")
P = _load("formhp_v100_peer_t", "formhp_v100_peer.py")

from flliper.srt.layers.moe import formhp_swap_cascade as sc  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_direct as sd  # noqa: E402
from flliper.srt.layers.quantization import nvfp4_expert_layouts as nl  # noqa: E402

H, I = 2560, 640


def _random_expert(seed: int):
    g = torch.Generator().manual_seed(seed)
    codes = torch.arange(0x08, 0x7E, dtype=torch.uint8)  # valid e4m3 scale codes (exponent != 0, positive, finite)

    def proj(r, c):
        w = torch.randint(0, 256, (r, c // 2), generator=g, dtype=torch.int64).to(torch.uint8)
        s = codes[torch.randint(0, codes.numel(), (r, c // 16), generator=g)].view(torch.float8_e4m3fn)
        return w, s

    gw, gs = proj(I, H)
    uw, us = proj(I, H)
    dw, ds = proj(H, I)
    g13 = torch.tensor(0.0013, dtype=torch.float32)
    g2 = torch.tensor(0.00071, dtype=torch.float32)
    return {"gate_proj": {"weight": gw, "weight_scale": gs, "weight_scale_2": g13},
            "up_proj": {"weight": uw, "weight_scale": us, "weight_scale_2": g13.clone()},
            "down_proj": {"weight": dw, "weight_scale": ds, "weight_scale_2": g2}}


class TestV100IngestLayout(unittest.TestCase):
    def setUp(self):
        self.raw = _random_expert(1106)
        self.fields, self.exact = G.checkpoint_to_marlin(self.raw)
        blk = nl.MarlinExpertBlock(self.fields["w13"], self.fields["w2"], self.fields["s13"], self.fields["s2"],
                                   self.fields["gs13"], self.fields["gs2"])
        self.codec = sc.MarlinPayloadCodec.from_block(blk)

    def test_payload_layout_is_the_codec(self):
        # formhp-einecode-s5a-1110: the layout IS the host's class (``G.marlin_codec`` = ``sc.MarlinPayloadCodec`` over ``marlin_shapes``); what is pinned
        # here is the one statement the V100 keeps -- ``marlin_shapes(H, I)`` -- against the codec of a REAL ``MarlinExpertBlock``
        mc = G.marlin_codec(H, I)
        self.assertIs(type(mc), sc.MarlinPayloadCodec)
        self.assertEqual(tuple(mc.fields), tuple(self.codec.fields))
        self.assertEqual({f: tuple(v) for f, v in mc.offsets.items()}, {f: tuple(v) for f, v in self.codec.offsets.items()})
        self.assertEqual((mc.exact_off, mc.nbytes), (self.codec.exact_off, self.codec.nbytes))
        for f, (shape, dt) in G.marlin_shapes(H, I).items():
            self.assertEqual((tuple(shape), dt), (tuple(self.codec.shapes[f][0]), self.codec.shapes[f][1]), f)

    def test_payload_bytes_are_codec_pack(self):
        ours = G.marlin_to_payload(self.fields, self.exact)
        ref = torch.zeros(self.codec.nbytes, dtype=torch.uint8)
        self.codec.pack({f: self.fields[f] for f in sc.MARLIN_FIELDS}, (float(self.exact[0]), float(self.exact[1])), ref)
        self.assertTrue(torch.equal(ours, ref))
        views, ex = G.marlin_payload_views(ours)
        for f in sc.MARLIN_FIELDS:
            self.assertTrue(torch.equal(views[f].reshape(-1).view(torch.uint8), self.fields[f].reshape(-1).view(torch.uint8)), f)
        self.assertTrue(torch.equal(ex, self.exact))

    def test_checkpoint_to_marlin_is_native_to_marlin(self):
        r = self.raw
        nb = nl.native_block_from_checkpoint(
            torch.cat([r["gate_proj"]["weight"], r["up_proj"]["weight"]], 0)[None], r["down_proj"]["weight"][None],
            torch.cat([r["gate_proj"]["weight_scale"], r["up_proj"]["weight_scale"]], 0)[None], r["down_proj"]["weight_scale"][None],
            r["gate_proj"]["weight_scale_2"].reshape(1), r["down_proj"]["weight_scale_2"].reshape(1))
        mb = nl.native_to_marlin(nb)
        for f in sc.MARLIN_FIELDS:
            self.assertTrue(torch.equal(getattr(mb, f).view(torch.uint8), self.fields[f].view(torch.uint8)), f)

    def test_peer_mailbox_constants(self):
        # einecode S2: the peer IMPORTS these (identity, not equal-by-comparison)
        self.assertIs(P.BAR_K0, sc.BAR_K0)
        self.assertIs(P.DIRECT_K0, sd.DIRECT_K0)
        self.assertIs(P.MB_DOWN, sc.DOWN)
        self.assertIs(P.MB_UP, sc.UP)
        self.assertIs(P.MB_HDR_BYTES, sc._HDR_BYTES)
        self.assertIs(P.MB_SLOT_ALIGN, sc._SLOT_ALIGN)
        self.assertIs(P.slot_stride, sc.slot_stride)
        slots, n_seats = 3, 4
        mb = sc.SwapMailbox(torch.zeros(sc.SwapMailbox.bytes_needed(self.codec, slots, n_seats), dtype=torch.uint8), self.codec,
                            slots, n_seats=n_seats)
        stride = sc.slot_stride(self.codec.nbytes)
        self.assertEqual(mb.stride, stride)
        seat, k = 3, 2
        mb.put(seat, sc.UP, k, 21, 7, 99, {f: self.fields[f] for f in sc.MARLIN_FIELDS}, (float(self.exact[0]), float(self.exact[1])))
        base = ((seat * 2 + P.MB_UP) * slots + k) * stride  # formhp_swap_cascade.SwapMailbox._base (the V100 peer holds that class)
        self.assertEqual(tuple(mb.tensor[base:base + 16].view(torch.int32).tolist()), (21, 7, 99, 1))
        got = mb.tensor[base + P.MB_HDR_BYTES: base + P.MB_HDR_BYTES + self.codec.nbytes]
        self.assertTrue(torch.equal(got, G.marlin_to_payload(self.fields, self.exact)))

    def test_peer_validates_the_swap_section(self):
        nb = G.marlin_codec().nbytes
        stride = -(-(64 + nb) // 4096) * 4096
        sw = {"kind": "shm", "path": "m", "size": 4 * 2 * 4 * stride, "n_seats": 4, "seat": 3, "slots": 4, "stride": stride,
              "payload_bytes": nb, "spare_per_layer": 2}
        self.assertEqual(P.validate_swap(sw), sw)
        for case, why in ((dict(sw, kind="bar1"), "swap.kind"), (dict(sw, stride=stride + 64), "swap.stride"),
                          (dict(sw, seat=4), "seat"), (dict(sw, size=1), "swap.size"), (dict(sw, spare_per_layer=-1), "spare")):
            with self.assertRaises(P.V100PeerError) as cm:
                P.validate_swap(case)
            self.assertIn(why, str(cm.exception))


if __name__ == "__main__":
    unittest.main()
