# SPDX-License-Identifier: Apache-2.0
"""formhp-relocfast-1109: a V100 LAND of a payload WITHOUT its exact fp32 global pair (staged from a 5090 / 3080 Marlin arena) takes the
checkpoint's globals from the per-layer table and lands the payload itself -- no per-expert checkpoint read. CPU only (the ingest runs
its Marlin -> checkpoint conversion on ``dev = cpu``; the arena writer ``ingest_native`` and the checkpoint landing are recorders).

Boot 230v7x2 (09.11.): every room 'out' LAND went through ``ingest_checkpoint`` (fallback #1024 after ~1100 landings), 35-97 ms per
expert against 3-4 ms per expert for the PREPARE of the same card; the relocation jobs took 11-23 s and the lend waited for them.

Checks:
* table hit: the raw tensors handed to the arena writer are the checkpoint's, bit for bit (weight / weight_scale / weight_scale_2 of
  gate / up / down) -- the same bytes the checkpoint landing would write; the checkpoint landing is not called;
* the table is read ONCE per layer (scalars only, ``parts=("weight_scale_2",)``), also over several LANDs;
* GUARD (danger direction: a pair that is not the payload's expert): a payload of another expert with other globals under (L, e) ->
  the checkpoint landing, counted and named;
* gate != up in the checkpoint, an unreadable layer, the switch off -> the checkpoint landing (as before the fix);
* a payload WITH a finite exact pair keeps it (the table is not asked);
* the guard's processing is the loader's (``nvfp4_marlin_process_global_scale``) and ``native_to_marlin``'s;
* FEATURE-EFFECT line: deltas per call, None without a LAND; the peer prints it after a LAND job.
"""
from __future__ import annotations

import importlib.util
import os
import sys
import types
import unittest
from unittest import mock

import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
MOE = os.path.join(ROOT, "python", "flliper", "srt", "layers", "moe")


def _load(name: str, fn: str):
    spec = importlib.util.spec_from_file_location(name, os.path.join(MOE, fn))
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


G = _load("formhp_arena_1cat_t1109", "formhp_arena_1cat.py")

H, I, E = 2560, 640, 8
CODES = torch.arange(0x08, 0x7E, dtype=torch.uint8)  # valid e4m3 scale codes


def _expert(seed: int, g13: float, g2: float, gu: float = None):
    g = torch.Generator().manual_seed(seed)

    def proj(r, c):
        w = torch.randint(0, 256, (r, c // 2), generator=g, dtype=torch.int64).to(torch.uint8)
        s = CODES[torch.randint(0, CODES.numel(), (r, c // 16), generator=g)].view(torch.float8_e4m3fn)
        return w, s

    gw, gs = proj(I, H)
    uw, us = proj(I, H)
    dw, ds = proj(H, I)
    return {"gate_proj": {"weight": gw, "weight_scale": gs, "weight_scale_2": torch.tensor(g13, dtype=torch.float32)},
            "up_proj": {"weight": uw, "weight_scale": us, "weight_scale_2": torch.tensor(g13 if gu is None else gu, dtype=torch.float32)},
            "down_proj": {"weight": dw, "weight_scale": ds, "weight_scale_2": torch.tensor(g2, dtype=torch.float32)}}


class _Ckpt:
    """A checkpoint of 2 layers x E experts (globals distinct per expert); counts the reads like ``load_layer_raw``."""

    def __init__(self, gate_up_differ=(), unreadable=()):
        self.experts = {}
        for L in (0, 1):
            for e in range(E):
                g13 = 0.0011 + 0.0003 * e + 0.01 * L
                gu = g13 * 1.5 if (L, e) in gate_up_differ else None
                self.experts[(L, e)] = _expert(1000 * L + e, g13, 0.0007 + 0.0002 * e + 0.005 * L, gu)
        self.unreadable = set(unreadable)
        self.calls = []

    def load_layer_raw(self, ckpt, layer, experts, parts=("weight", "weight_scale", "weight_scale_2")):
        self.calls.append((int(layer), tuple(experts), tuple(parts)))
        if int(layer) in self.unreadable:
            raise FileNotFoundError(f"shard of layer {layer}")
        return {e: {p: {s: self.experts[(int(layer), e)][p][s] for s in parts} for p in G.PROJ} for e in experts}


def _ingest(ck: _Ckpt):
    ing = G.V100Ingest.__new__(G.V100Ingest)  # no live V100Experts: the stub carries what ingest_marlin / the table touch
    ing.X = types.SimpleNamespace(load_layer_raw=ck.load_layer_raw)
    ing.x = types.SimpleNamespace(ckpt="/ckpt")
    ing.dev = torch.device("cpu")
    ing.H, ing.I, ing.E = H, I, E
    ing.cap = {0: 4, 1: 4}
    ing._dev_tables = {}
    ing.logs = []
    ing.log = ing.logs.append
    ing.native, ing.ckpt_lands = [], []
    ing.ingest_native = lambda L, e, raw, **kw: ing.native.append((L, e, raw)) or 0
    ing.ingest_checkpoint = lambda L, e, **kw: ing.ckpt_lands.append((L, e)) or 0
    return ing


def _payload(raw, exact_nan=True):
    fields, exact = G.checkpoint_to_marlin(raw)
    if exact_nan:  # what a 5090 / 3080 Marlin arena stages: the processed bf16 globals only
        exact = torch.full((2,), float("nan"), dtype=torch.float32)
    return G.marlin_to_payload(fields, exact)


def _bits(t):
    return t.contiguous().reshape(-1).view(torch.uint8)


class TestExactTable(unittest.TestCase):
    def setUp(self):
        self.env = mock.patch.dict(os.environ, {"FLLIPER_FORMHP_V100_EXACT_TABLE": "1"})
        self.env.start()

    def tearDown(self):
        self.env.stop()

    def test_table_hit_lands_the_checkpoint_bytes(self):
        ck = _Ckpt()
        ing = _ingest(ck)
        for L, e in ((0, 3), (1, 5), (0, 6)):
            ing.ingest_marlin_payload(L, e, _payload(ck.experts[(L, e)]))
        self.assertEqual(ing.ckpt_lands, [])
        self.assertEqual(len(ing.native), 3)
        for L, e, raw in ing.native:
            ref = ck.experts[(L, e)]
            for p in G.PROJ:
                for s in ("weight", "weight_scale", "weight_scale_2"):
                    self.assertTrue(torch.equal(_bits(raw[p][s]), _bits(ref[p][s])), f"layer {L} expert {e} {p}.{s}")
        self.assertEqual(ing._exact_hits, 3)

    def test_table_read_once_per_layer_scalars_only(self):
        ck = _Ckpt()
        ing = _ingest(ck)
        for e in range(E):
            ing.ingest_marlin_payload(0, e, _payload(ck.experts[(0, e)]))
        ing.ingest_marlin_payload(1, 2, _payload(ck.experts[(1, 2)]))
        self.assertEqual([c[0] for c in ck.calls], [0, 1])
        self.assertTrue(all(c[2] == ("weight_scale_2",) and c[1] == tuple(range(E)) for c in ck.calls))

    def test_prewarm_reads_every_layer_of_the_card(self):
        ck = _Ckpt()
        ing = _ingest(ck)
        ing.prewarm_exact()
        self.assertEqual(sorted(c[0] for c in ck.calls), [0, 1])
        ing.ingest_marlin_payload(1, 7, _payload(ck.experts[(1, 7)]))
        self.assertEqual(len(ck.calls), 2)  # no read inside the LAND
        self.assertTrue(any("exact global table: 2/2 layers" in s for s in ing.logs), ing.logs)

    def test_guard_refuses_a_payload_of_another_expert(self):
        ck = _Ckpt()
        ing = _ingest(ck)
        ing.ingest_marlin_payload(0, 2, _payload(ck.experts[(0, 5)]))  # expert 5's bytes under the name of expert 2
        self.assertEqual(ing.native, [])
        self.assertEqual(ing.ckpt_lands, [(0, 2)])
        self.assertEqual(ing._exact_guard_miss, 1)
        self.assertTrue(any("GUARD layer 0 expert 2" in s for s in ing.logs), ing.logs)

    def test_gate_up_differ_lands_from_the_checkpoint(self):
        ck = _Ckpt(gate_up_differ={(0, 4)})
        ing = _ingest(ck)
        ing.ingest_marlin_payload(0, 4, _payload(_expert(0, 0.0023, 0.0015)))
        ing.ingest_marlin_payload(0, 1, _payload(ck.experts[(0, 1)]))
        self.assertEqual(ing.ckpt_lands, [(0, 4)])
        self.assertEqual([(L, e) for L, e, _ in ing.native], [(0, 1)])
        self.assertTrue(any("gate / up globals differ" in s for s in ing.logs), ing.logs)

    def test_unreadable_layer_lands_from_the_checkpoint(self):
        ck = _Ckpt(unreadable={1})
        ing = _ingest(ck)
        ing.ingest_marlin_payload(1, 0, _payload(ck.experts[(1, 0)]))
        ing.ingest_marlin_payload(1, 1, _payload(ck.experts[(1, 1)]))
        self.assertEqual(ing.ckpt_lands, [(1, 0), (1, 1)])
        self.assertEqual(len(ck.calls), 1)  # named once, not re-read per LAND
        self.assertEqual(sum("layer 1 unreadable" in s for s in ing.logs), 1)

    def test_switch_off_is_the_old_path(self):
        ck = _Ckpt()
        ing = _ingest(ck)
        with mock.patch.dict(os.environ, {"FLLIPER_FORMHP_V100_EXACT_TABLE": "0"}):
            ing.ingest_marlin_payload(0, 3, _payload(ck.experts[(0, 3)]))
            self.assertEqual(ing.prewarm_exact(), 0.0)
        self.assertEqual(ing.ckpt_lands, [(0, 3)])
        self.assertEqual(ck.calls, [])

    def test_default_is_on(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertTrue(G.exact_table_on())

    def test_finite_pair_in_the_payload_is_kept(self):
        ck = _Ckpt()
        ing = _ingest(ck)
        ing.ingest_marlin_payload(0, 3, _payload(ck.experts[(0, 3)], exact_nan=False))
        self.assertEqual(ck.calls, [])
        self.assertEqual(len(ing.native), 1)
        self.assertEqual(ing.ckpt_lands, [])

    def test_guard_processing_is_the_loaders(self):
        nl = G.load_layouts_lib()
        g = torch.tensor([0.0011, 0.00071, 3.7e-5, 0.25, 1.9e-3], dtype=torch.float32)
        ours = nl.global_scale_f32_to_marlin(g).reshape(-1)
        for i in range(g.numel()):  # native_to_marlin (what checkpoint_to_marlin / the payload carry)
            raw = _expert(7, float(g[i]), float(g[i]))
            f, _ = G.checkpoint_to_marlin(raw)
            self.assertTrue(torch.equal(f["gs13"].reshape(-1).view(torch.int16), ours[i:i + 1].view(torch.int16)))
        try:
            from flliper.srt.layers.quantization.marlin_utils_fp4 import nvfp4_marlin_process_global_scale
        except Exception as exc:  # noqa: BLE001
            self.skipTest(f"marlin_utils_fp4 not importable here: {exc}")
        ref = torch.stack([nvfp4_marlin_process_global_scale(x.to(torch.bfloat16)).reshape(()) for x in g])
        self.assertTrue(torch.equal(ref.view(torch.int16), ours.view(torch.int16)))

    def test_effect_line_deltas(self):
        ck = _Ckpt(gate_up_differ={(0, 4)})
        ing = _ingest(ck)
        self.assertIsNone(ing.exact_effect_line("job=1"))
        ing.ingest_marlin_payload(0, 1, _payload(ck.experts[(0, 1)]))
        ing.ingest_marlin_payload(0, 2, _payload(ck.experts[(0, 2)]))
        line = ing.exact_effect_line("job=2")
        self.assertIn("name=v100-exact-table job=2 table_lands=2 ckpt_lands=0 guard_miss=0", line)
        self.assertIn("verdict=OK", line)
        self.assertIsNone(ing.exact_effect_line("job=3"))
        ing.ingest_marlin_payload(0, 4, _payload(_expert(0, 0.0023, 0.0015)))
        line = ing.exact_effect_line("job=4")
        self.assertIn("table_lands=0 ckpt_lands=1", line)
        self.assertIn("verdict=CKPT_FALLBACK", line)

    def test_peer_prints_the_effect_after_a_land(self):
        src = open(os.path.join(MOE, "formhp_v100_peer.py")).read()
        i = src.index("def _job_effect_lines")      # formhp-einecode-s5a-1110: the effect line is booked at the job's completion (PeerSwapData's on_done), not in a private _swap_run
        body = src[i:src.index("def _ctl_settle", i)]     # einecode R3c: the instrument lines are ONE body (``_job_effect_lines``) for the own ack at completion AND PeerControl's settle hook
        j = src.index("def _ack_at_completion")
        self.assertIn("V100Peer._job_effect_lines(self, h)", src[j:src.index("def _nack_detail", j)])
        self.assertIn('ing_ = getattr(self, "ing", None)', body)   # the ingest hook is read once, None-safe
        self.assertIn('h.kind == "LAND" and callable(getattr(ing_, "exact_effect_line", None))', body)   # same guard as before: LAND only, callable-checked hook on the ingest
        warm = G.V100Ingest.warm
        self.assertIn("prewarm_exact", warm.__code__.co_names)


if __name__ == "__main__":
    unittest.main()
