# SPDX-License-Identifier: Apache-2.0
"""formhp-v100landnosync-1110 (T0.3, step 1): the exact-global GUARD of a V100 LAND WITHOUT a host sync.

``exact_globals_agree`` (``nvfp4_expert_layouts``) is the guard every landing that holds an exact fp32 global pair runs against the payload's
processed bf16 globals. Its default path pulls the payload's words onto the host (``got.to("cpu")``). The new V100 LAND path holds the table
pair ON the device already, so the comparison can stay there: ``on_device=True`` moves ``got`` to ``want``'s device instead and returns the
bool ``[n]`` without any host round trip -- the caller collects the rows and evaluates them once per job.

Checks:
* ``on_device=True`` answers with the SAME booleans as the default path, on a pair that fits and on one that does not (another expert's
  globals under the same row -> ``False``);
* the device path needs no host access: ``Tensor.cpu`` / ``.item`` / ``.tolist`` / ``.__bool__`` stay uncalled during the guarded call
  (counting wrappers that call the original through, so a host read WOULD be seen -- proven in the same test);
* the result is a ``torch.Tensor`` of dtype ``bool`` (shape ``[n]``, on the guard's own device).

Step 2 (``TestJobModeChecks``) covers the JOB mode on top of it: ``V100Ingest.begin_job`` / ``end_job`` keep every expert's check flags on
the card and answer for the whole job with ONE host sync -- measured against the old path, which still makes one sync per expert. Without
``begin_job``, and with ``FLLIPER_FORMHP_V100_LAND_NOSYNC=0``, every LAND behaves exactly as before.

Step 3 (``TestJobModePair``) puts the WHOLE Marlin decision on the card: ``ingest_marlin`` inside a job picks the exact fp32 pair with
``torch.where`` (the payload's own sidecar where it is finite and > 0, else the layer's checkpoint pair from the card-side table), runs the
guard there, and carries four bool flags into the job queue. ``end_job`` reads them with the job's one sync and re-lands every expert whose
pair was unusable FROM THE CHECKPOINT, in the same host-named slot, logged by name -- a V100 never keeps a bf16-rounded global, and nothing
is skipped silently. The job is bound to the thread that opened it (``abort_job`` gives it up).

CPU only, like every suite of this directory; the processed globals come from the layout library's own ``global_scale_f32_to_marlin``.
"""
from __future__ import annotations

import contextlib
import importlib.util
import os
import sys
import threading
import types
import unittest
from unittest import mock

import numpy as np
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
MOE = os.path.join(ROOT, "python", "flliper", "srt", "layers", "moe")


def _load(name: str, fn: str):
    spec = importlib.util.spec_from_file_location(name, os.path.join(MOE, fn))
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


G = _load("formhp_arena_1cat_t1110", "formhp_arena_1cat.py")

HOST_ATTRS = ("cpu", "item", "tolist", "__bool__")


def _counting(name: str, original, counts: dict):
    """A wrapper that counts the call and calls the ORIGINAL through (a stub that returned early would hide a real host sync)."""

    def wrapper(self_, *args, **kwargs):
        counts[name] += 1
        return original(self_, *args, **kwargs)

    return wrapper


class TestGuardDevice(unittest.TestCase):
    def setUp(self):
        self.nl = G.load_layouts_lib()
        # two experts with distinct globals, as a checkpoint's weight_scale_2 rows come in: row = (g13, g2)
        self.exact = torch.tensor([[0.0013, 0.00071], [0.5, 2.0]], dtype=torch.float32)
        self.other = torch.tensor([[0.0031, 0.0019], [0.125, 4.0]], dtype=torch.float32)
        nl = self.nl
        self.gs13 = nl.global_scale_f32_to_marlin(self.exact[:, 0]).reshape(-1)
        self.gs2 = nl.global_scale_f32_to_marlin(self.exact[:, 1]).reshape(-1)
        self.oth13 = nl.global_scale_f32_to_marlin(self.other[:, 0]).reshape(-1)
        self.oth2 = nl.global_scale_f32_to_marlin(self.other[:, 1]).reshape(-1)

    def test_on_device_answers_the_same_as_the_host_check(self):
        nl = self.nl
        ok_host = nl.exact_globals_agree(self.exact, self.gs13, self.gs2)
        ok_dev = nl.exact_globals_agree(self.exact, self.gs13, self.gs2, on_device=True)
        self.assertEqual(ok_host.tolist(), ok_dev.tolist())
        self.assertEqual(ok_dev.tolist(), [True, True])
        # another expert's globals under the same row: the guard refuses, on the device exactly as on the host
        bad_host = nl.exact_globals_agree(self.exact, self.oth13, self.oth2)
        bad_dev = nl.exact_globals_agree(self.exact, self.oth13, self.oth2, on_device=True)
        self.assertEqual(bad_host.tolist(), bad_dev.tolist())
        self.assertEqual(bad_dev.tolist(), [False, False])

    def test_on_device_makes_no_host_access(self):
        originals = {n: getattr(torch.Tensor, n) for n in HOST_ATTRS}
        counts = dict.fromkeys(HOST_ATTRS, 0)
        nl = self.nl
        with mock.patch.object(torch.Tensor, "cpu", _counting("cpu", originals["cpu"], counts)), \
                mock.patch.object(torch.Tensor, "item", _counting("item", originals["item"], counts)), \
                mock.patch.object(torch.Tensor, "tolist", _counting("tolist", originals["tolist"], counts)), \
                mock.patch.object(torch.Tensor, "__bool__", _counting("__bool__", originals["__bool__"], counts)):
            res = nl.exact_globals_agree(self.exact, self.gs13, self.gs2, on_device=True)
        self.assertEqual(counts, dict.fromkeys(HOST_ATTRS, 0))
        # the same call on the OLD path does reach the host, so the counters are not blind
        with mock.patch.object(torch.Tensor, "cpu", _counting("cpu", originals["cpu"], counts)), \
                mock.patch.object(torch.Tensor, "tolist", _counting("tolist", originals["tolist"], counts)):
            res.tolist()
        self.assertGreaterEqual(counts["tolist"], 1)
        self.assertEqual(res.tolist(), [True, True])

    def test_result_is_a_bool_tensor_on_the_guards_device(self):
        nl = self.nl
        res = nl.exact_globals_agree(self.exact, self.gs13, self.gs2, on_device=True)
        self.assertIsInstance(res, torch.Tensor)
        self.assertEqual(res.dtype, torch.bool)
        self.assertEqual(tuple(res.shape), (2,))
        self.assertEqual(res.device, self.exact.device)
        host = nl.exact_globals_agree(self.exact, self.gs13, self.gs2)
        self.assertIsInstance(host, torch.Tensor)
        self.assertEqual(host.dtype, torch.bool)


JOB_ATTRS = HOST_ATTRS + ("numpy",)
JOB_ENV = "FLLIPER_FORMHP_V100_LAND_NOSYNC"


@contextlib.contextmanager
def _count_host():
    """formhp-v100landnosync-1110 (T0.3): counting wrappers over every host-side tensor access and over ``torch.cuda.synchronize``.
    Each wrapper calls the ORIGINAL through, so a count > 0 is a real host round trip and 0 means the path never left the card."""
    counts = {n: 0 for n in JOB_ATTRS}
    counts["synchronize"] = 0
    originals = {n: getattr(torch.Tensor, n) for n in JOB_ATTRS}
    sync0 = torch.cuda.synchronize

    def _sync(*args, **kwargs):
        counts["synchronize"] += 1
        return sync0(*args, **kwargs)

    with contextlib.ExitStack() as stack:
        for name in JOB_ATTRS:
            stack.enter_context(mock.patch.object(torch.Tensor, name, _counting(name, originals[name], counts)))
        stack.enter_context(mock.patch.object(torch.cuda, "synchronize", _sync))
        yield counts


@contextlib.contextmanager
def _streams():
    """CPU-only stand-ins for the card's stream handling (fixture pattern of test_formhp_v100_room_1106.py). The Event stand-in
    mirrors that: ``release`` records a fence event on the (stubbed) stream, a real CUDA event needs a real stream."""
    class _Ev:
        def record(self, *a, **k):
            pass

    with contextlib.ExitStack() as stack:
        stack.enter_context(mock.patch.object(torch.cuda, "current_stream", lambda *a, **k: None))
        stack.enter_context(mock.patch.object(torch.cuda, "stream", lambda s=None: contextlib.nullcontext()))
        stack.enter_context(mock.patch.object(torch.cuda, "Event", _Ev))
        yield


def _stub(bad: dict):
    """A stub ingest of one layer with 8 free slots; ``_check_slot`` answers per LOCAL SLOT (the slot is the landing order in a job)."""
    ing = G.V100Ingest.__new__(G.V100Ingest)
    ing.dev = torch.device("cpu")
    ing.grouped = False
    ing.cap = {0: 8}
    ing.owner = {0: np.full(8, -1, np.int32)}
    ing.state = {0: np.full(8, G.FREE, np.int8)}
    ing._fence = {}
    ing.stats = {"ingest": 0, "release": 0, "publish": 0, "export": 0, "ingest_ms": [], "check_fail": 0}
    ing.E = 8
    ing.x = types.SimpleNamespace(experts={0: []})
    ing.logs = []
    ing.log = ing.logs.append
    ing._write_slot = lambda L, l, e, raw: (None, None)
    ing._check_slot = lambda L, l, p13, p2: bad.get(l, torch.zeros(5, dtype=torch.bool))
    return ing


class TestJobModeChecks(unittest.TestCase):
    """formhp-v100landnosync-1110 (T0.3): ``begin_job`` / ``end_job`` -- one host sync per LAND job, not one per expert."""

    def setUp(self):
        self.env = mock.patch.dict(os.environ, {JOB_ENV: "1"})
        self.env.start()

    def tearDown(self):
        self.env.stop()

    def test_job_mode_syncs_once_per_job_for_every_N(self):
        seen = []
        for n in (1, 3, 8):
            ing = _stub({})
            with _streams(), _count_host() as counts:
                ing.begin_job(7)
                slots = [ing.ingest_native(0, e, {}) for e in range(n)]
                during = dict(counts)
                for k in counts:
                    counts[k] = 0
                res = ing.end_job()
                seen.append(dict(counts))
            self.assertEqual(during, dict.fromkeys(during, 0), f"N={n}")     # no host read per expert
            self.assertEqual(counts["cpu"], 1, f"N={n}")                      # the job's single sync
            self.assertEqual(counts["synchronize"], 0, f"N={n}")
            self.assertEqual(counts["item"], 0, f"N={n}")
            self.assertEqual(res["syncs"], 1)
            self.assertEqual(res["n"], n)
            self.assertEqual(res["failed"], 0)
            self.assertEqual(slots, list(range(n)))
            self.assertEqual([int(v) for v in ing.state[0][:n]], [G.LANDED] * n)
            self.assertEqual([int(v) for v in ing.owner[0][:n]], list(range(n)))
        self.assertEqual(seen.count(seen[0]), len(seen), seen)     # the same counts for N = 1, 3, 8: one sync per JOB

    def test_old_path_still_syncs_per_expert(self):
        ing = _stub({})
        with mock.patch.dict(os.environ, {JOB_ENV: "0"}), _streams(), _count_host() as counts:
            ing.begin_job(7)                             # a no-op with the switch off
            self.assertIsNone(getattr(ing, "_jobq", None))
            for e in range(3):
                ing.ingest_native(0, e, {})
            self.assertEqual(counts["cpu"], 3)           # one sync per expert, as before the feature
            ing.end_job()
            self.assertEqual(counts["cpu"], 3)

    def test_a_bad_expert_is_freed_and_named_at_the_job_end(self):
        bad = {2: torch.tensor([0, 1, 0, 0, 0], dtype=torch.bool)}
        ing = _stub(bad)
        with _streams(), _count_host():
            ing.begin_job(11)
            slots = [ing.ingest_native(0, e, {}) for e in range(4)]     # the third lands into slot 2
            self.assertEqual(int(ing.state[0][2]), G.LANDED)            # the check is deferred, not skipped silently
            with self.assertRaises(G.V100IngestError) as cm:
                ing.end_job()
        msg = str(cm.exception)
        self.assertIn("stored codes do not reproduce", msg)
        self.assertIn("layer 0 expert 2 (local slot 2", msg)
        exc = cm.exception
        self.assertEqual(exc.failed, [(0, 2)])
        self.assertEqual(exc.layer, 0)
        self.assertEqual(exc.expert, 2)
        self.assertEqual(int(ing.state[0][2]), G.FREE)
        self.assertEqual(int(ing.owner[0][2]), -1)
        self.assertEqual([int(v) for v in ing.state[0][:4]], [G.LANDED, G.LANDED, G.FREE, G.LANDED])
        self.assertEqual([int(v) for v in ing.owner[0][:4]], [0, 1, -1, 3])
        self.assertEqual(ing.stats["check_fail"], 1)
        self.assertEqual(ing.stats["ingest"], 3)
        self.assertEqual(slots, [0, 1, 2, 3])

    def test_publish_stays_synchronous_inside_a_job(self):
        bad = {0: torch.tensor([0, 1, 0, 0, 0], dtype=torch.bool)}
        ing = _stub(bad)
        with _streams(), _count_host() as counts:
            ing.begin_job(3)
            with self.assertRaises(G.V100IngestError):
                ing.ingest_native(0, 4, {}, publish=True)               # COMMIT needs the verdict in this call
            self.assertEqual(counts["cpu"], 1)
        self.assertEqual(int(ing.state[0][0]), G.FREE)
        self.assertEqual(ing.stats["check_fail"], 1)
        self.assertEqual(ing.stats["ingest"], 0)

    def test_begin_job_drops_a_stuck_job_and_end_job_answers_without_one(self):
        ing = _stub({})
        with _streams(), _count_host() as counts:
            ing.begin_job(1)
            ing.ingest_native(0, 0, {})
            ing.begin_job(2)                                            # the stuck queue of job 1 is dropped
            res = ing.end_job()
            self.assertEqual(dict(counts), dict.fromkeys(counts, 0))
        self.assertEqual(res, dict(n=0, syncs=0, failed=0))
        fresh = _stub({})
        self.assertEqual(fresh.end_job(), dict(n=0, syncs=0, failed=0))

    def test_effect_line_once_per_job(self):
        ing = _stub({})
        with _streams(), _count_host():
            ing.begin_job(5)
            for e in range(3):
                ing.ingest_native(0, e, {})
            res = ing.end_job()
        named = [s for s in ing.logs if "name=v100-land-nosync" in s]
        self.assertEqual(len(named), 1, ing.logs)
        self.assertIn("syncs=1", named[0])
        self.assertIn("experts=3", named[0])
        self.assertIn("job=5", named[0])
        self.assertIn("failed=0", named[0])
        self.assertGreater(res["ms"], 0.0)
        ing2 = _stub({})
        ing2.end_job()
        self.assertEqual([s for s in ing2.logs if "name=v100-land-nosync" in s], [])

    def test_switch_default_and_off(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertTrue(G.land_nosync_on())
        for val in ("0", "false", "off", "no"):
            with mock.patch.dict(os.environ, {JOB_ENV: val}):
                self.assertFalse(G.land_nosync_on())


TBLE = "FLLIPER_FORMHP_V100_EXACT_TABLE"
PAIR_H, PAIR_I, PAIR_E = 2560, 640, 8
CODES = torch.arange(0x08, 0x7E, dtype=torch.uint8)     # valid e4m3 scale codes


def _expert(seed: int, g13: float, g2: float, gu: float = None):
    """One expert in checkpoint form (the helper of test_formhp_v100_exact_table_1109.py, copied -- tests do not import tests)."""
    g = torch.Generator().manual_seed(seed)

    def proj(r, c):
        w = torch.randint(0, 256, (r, c // 2), generator=g, dtype=torch.int64).to(torch.uint8)
        s = CODES[torch.randint(0, CODES.numel(), (r, c // 16), generator=g)].view(torch.float8_e4m3fn)
        return w, s

    gw, gs = proj(PAIR_I, PAIR_H)
    uw, us = proj(PAIR_I, PAIR_H)
    dw, ds = proj(PAIR_H, PAIR_I)
    return {"gate_proj": {"weight": gw, "weight_scale": gs, "weight_scale_2": torch.tensor(g13, dtype=torch.float32)},
            "up_proj": {"weight": uw, "weight_scale": us, "weight_scale_2": torch.tensor(g13 if gu is None else gu, dtype=torch.float32)},
            "down_proj": {"weight": dw, "weight_scale": ds, "weight_scale_2": torch.tensor(g2, dtype=torch.float32)}}


class _Ckpt:
    """Two layers x ``PAIR_E`` experts, globals distinct per expert; counts every ``load_layer_raw`` read.
    ``unreadable`` refuses the SCALAR-ONLY table read of that layer (what ``_exact_layer`` asks); the full read a checkpoint landing
    needs still answers -- a layer whose table cannot be built is exactly the case the fallback is for."""

    def __init__(self, gate_up_differ=(), unreadable=()):
        self.experts = {}
        for L in (0, 1):
            for e in range(PAIR_E):
                g13 = 0.0011 + 0.0003 * e + 0.01 * L
                gu = g13 * 1.5 if (L, e) in gate_up_differ else None
                self.experts[(L, e)] = _expert(1000 * L + e, g13, 0.0007 + 0.0002 * e + 0.005 * L, gu)
        self.unreadable = set(unreadable)
        self.calls = []

    def load_layer_raw(self, ckpt, layer, experts, parts=("weight", "weight_scale", "weight_scale_2")):
        self.calls.append((int(layer), tuple(experts), tuple(parts)))
        if int(layer) in self.unreadable and tuple(parts) == ("weight_scale_2",):
            raise FileNotFoundError(f"scalar shard of layer {layer}")
        return {e: {p: {s: self.experts[(int(layer), e)][p][s] for s in parts} for p in G.PROJ} for e in experts}


def _payload(raw, exact_nan=True):
    """The Marlin payload of a checkpoint expert; ``exact_nan`` is what a 5090 / 3080 arena stages (only the bf16-rounded global)."""
    fields, exact = G.checkpoint_to_marlin(raw)
    if exact_nan:
        exact = torch.full((2,), float("nan"), dtype=torch.float32)
    return G.marlin_to_payload(fields, exact)


def _bits(t):
    return t.contiguous().reshape(-1).view(torch.uint8)


def _pair_stub(ck: _Ckpt, bad: dict = None):
    """A stub ingest over ``_Ckpt`` with two layers of 8 slots, the REAL ``ingest_marlin`` / ``marlin_to_checkpoint`` / ``ingest_native``
    / ``ingest_checkpoint`` / ``end_job``; ``_write_slot`` records every raw it is handed, ``_check_slot`` answers per local slot."""
    ing = G.V100Ingest.__new__(G.V100Ingest)
    ing.dev = torch.device("cpu")
    ing.grouped = False
    ing.X = types.SimpleNamespace(load_layer_raw=ck.load_layer_raw, V100ExpertsError=RuntimeError)
    # li / g2l: the real release() stores g2l = -1 through _g2l_store (int13's g2l-race fix); the stub carries the two fields it reads
    ing.x = types.SimpleNamespace(ckpt="/ckpt", experts={0: [], 1: []}, li={0: 0, 1: 1},
                                  g2l=torch.zeros((2, PAIR_E), dtype=torch.int32))
    ing.H, ing.I, ing.E = PAIR_H, PAIR_I, PAIR_E
    ing.cap = {0: PAIR_E, 1: PAIR_E}
    ing.owner = {L: np.full(PAIR_E, -1, np.int32) for L in (0, 1)}
    ing.state = {L: np.full(PAIR_E, G.FREE, np.int8) for L in (0, 1)}
    ing._fence = {}
    ing._dev_tables = {}
    ing.stats = {"ingest": 0, "release": 0, "publish": 0, "export": 0, "ingest_ms": [], "check_fail": 0}
    ing.logs = []
    ing.log = ing.logs.append
    rec = []

    def _ws(L, l, e, raw):
        rec.append((int(L), int(l), int(e), raw))
        return (None, None)

    good = torch.zeros(5, dtype=torch.bool)
    ing._write_slot = _ws
    ing._check_slot = lambda L, l, a, b: good if bad is None else bad.get(int(l), good)
    return ing, rec


def _prepared(ck: _Ckpt, bad: dict = None):
    """Stub with its tables and gather tables built (preparation, not part of a count): ``prewarm_exact`` for the pair table, one
    uncounted LAND on layer 1 for the Marlin gather tables -- so what a counted job sees is a steady-state LAND."""
    ing, rec = _pair_stub(ck, bad)
    ing.prewarm_exact()
    with _streams():
        ing.ingest_marlin_payload(1, 0, _payload(ck.experts[(1, 0)]))
    rec.clear()
    for k in ("_exact_hits", "_exact_guard_miss", "_ckpt_fallbacks"):   # the warm-up LAND is not part of what a test counts
        ing.__dict__.pop(k, None)
    ing.logs.clear()
    return ing, rec


class TestJobModePair(unittest.TestCase):
    """formhp-v100landnosync-1110 (T0.3): ``ingest_marlin`` inside a job -- the pair is picked ON the card, the guard runs on the card,
    and only ``end_job`` reads the verdict. An expert whose pair is unusable is re-landed from the checkpoint in the SAME slot, by name."""

    def setUp(self):
        self.env = mock.patch.dict(os.environ, {JOB_ENV: "1", TBLE: "1"})
        self.env.start()

    def tearDown(self):
        self.env.stop()

    def test_table_hits_sync_once_per_job_for_every_N(self):
        ck = _Ckpt()
        seen = []
        for n in (1, 3, 6):
            ing, rec = _prepared(ck)
            pays = [_payload(ck.experts[(0, e)]) for e in range(n)]            # building a payload reads its sidecar: not part of the LAND
            with _streams(), _count_host() as counts:
                ing.begin_job(7)
                slots = [ing.ingest_marlin_payload(0, e, pays[e]) for e in range(n)]
                during = dict(counts)
                for k in counts:
                    counts[k] = 0
                res = ing.end_job()
                seen.append(dict(counts))
            self.assertEqual(during, dict.fromkeys(during, 0), f"N={n}: {counts}")     # no host read per expert
            self.assertEqual(counts["cpu"], 1, f"N={n}")                              # the job's single sync
            self.assertEqual(counts["synchronize"], 0, f"N={n}")
            self.assertEqual((res["syncs"], res["relands"], res["failed"]), (1, 0, 0))
            self.assertEqual(slots, list(range(n)))
            self.assertEqual([int(v) for v in ing.state[0][:n]], [G.LANDED] * n)
            self.assertEqual([int(v) for v in ing.owner[0][:n]], list(range(n)))
            self.assertEqual(getattr(ing, "_exact_hits", 0), n)                        # every one off the table
            self.assertEqual(getattr(ing, "_ckpt_fallbacks", 0), 0)
        self.assertEqual(seen.count(seen[0]), len(seen), seen)                         # the same counts for every N

    def test_job_lands_the_same_bytes_as_the_old_path(self):
        ck = _Ckpt()
        bufs = {e: _payload(ck.experts[(0, e)]) for e in range(3)}
        ing_job, rec_job = _prepared(ck)
        with _streams():
            ing_job.begin_job(4)
            for e, buf in bufs.items():
                ing_job.ingest_marlin_payload(0, e, buf)
            ing_job.end_job()
        ing_old, rec_old = _prepared(ck)                     # no begin_job: the old per-expert path
        with _streams():
            for e, buf in bufs.items():
                ing_old.ingest_marlin_payload(0, e, buf)
        self.assertEqual(len(rec_job), 3)
        self.assertEqual(len(rec_old), 3)
        for (_, l_j, e_j, raw_j), (_, l_o, e_o, raw_o) in zip(rec_job, rec_old):
            self.assertEqual((l_j, e_j), (l_o, e_o))
            for p in G.PROJ:
                for s in ("weight", "weight_scale", "weight_scale_2"):
                    self.assertTrue(torch.equal(_bits(raw_j[p][s]), _bits(raw_o[p][s])), f"expert {e_j} {p}.{s}")
                    self.assertTrue(torch.equal(_bits(raw_j[p][s]), _bits(ck.experts[(0, e_j)][p][s])), f"expert {e_j} {p}.{s} vs ckpt")
        self.assertEqual(getattr(ing_job, "_exact_hits", 0), getattr(ing_old, "_exact_hits", 0))
        self.assertTrue(all(c[2] == ("weight_scale_2",) for c in ck.calls), ck.calls)   # never a checkpoint landing

    def test_guard_miss_relands_from_the_checkpoint_in_the_same_slot(self):
        ck = _Ckpt()
        ing, rec = _prepared(ck)                             # expert 5's bytes under the name of expert 2
        with _streams():
            ing.begin_job(9)
            slot = ing.ingest_marlin_payload(0, 2, _payload(ck.experts[(0, 5)]))
            res = ing.end_job()
        self.assertEqual(slot, 0)
        self.assertEqual(res["relands"], 1)
        self.assertEqual(res["failed"], 0)
        self.assertEqual(getattr(ing, "_exact_guard_miss", 0), 1)
        self.assertEqual(getattr(ing, "_ckpt_fallbacks", 0), 1)
        self.assertEqual(getattr(ing, "_exact_hits", 0), 0)
        self.assertEqual(len(rec), 2, rec)                   # the payload, then the checkpoint re-land in the SAME slot
        self.assertEqual([(l, e) for (_L, l, e, _r) in rec], [(0, 2), (0, 2)])
        self.assertEqual(int(ing.state[0][0]), G.LANDED)
        self.assertEqual(int(ing.owner[0][0]), 2)
        self.assertTrue(any("GUARD layer 0 expert 2" in s and "found at the job end" in s for s in ing.logs), ing.logs)
        self.assertTrue(any("guard: payload's processed globals differ from the table's" in s for s in ing.logs), ing.logs)

    def test_gate_and_up_differ_lands_from_the_checkpoint(self):
        ck = _Ckpt(gate_up_differ={(0, 4)})
        ing, rec = _prepared(ck)
        with _streams():
            ing.begin_job(2)
            slot = ing.ingest_marlin_payload(0, 4, _payload(_expert(7, 0.0023, 0.0015)))
            res = ing.end_job()
        self.assertEqual((slot, res["relands"], res["failed"]), (0, 1, 0))
        self.assertEqual(len(rec), 2)
        self.assertEqual(int(ing.owner[0][0]), 4)
        self.assertTrue(any("no usable table pair" in s and "layer 0 expert 4" in s for s in ing.logs), ing.logs)

    def test_unreadable_table_lands_from_the_checkpoint(self):
        ck = _Ckpt(unreadable={0})
        ing = _pair_stub(ck)[0]
        ing.prewarm_exact()                                  # the layer's table read fails, named once
        self.assertTrue(any("layer 0 unreadable" in s for s in ing.logs), ing.logs)
        with _streams():
            ing.begin_job(3)
            slot = ing.ingest_marlin_payload(0, 1, _payload(ck.experts[(0, 1)]))
            res = ing.end_job()
        self.assertEqual((slot, res["relands"], res["failed"]), (0, 1, 0))
        self.assertEqual(int(ing.owner[0][0]), 1)
        self.assertTrue(any("no usable table pair" in s for s in ing.logs), ing.logs)

    def test_exact_table_off_lands_from_the_checkpoint(self):
        ck = _Ckpt()
        ing, rec = _prepared(ck)
        with mock.patch.dict(os.environ, {TBLE: "0"}), _streams():
            ing.begin_job(5)
            slot = ing.ingest_marlin_payload(0, 2, _payload(ck.experts[(0, 2)]))
            res = ing.end_job()
        self.assertEqual((slot, res["relands"], res["failed"]), (0, 1, 0))
        self.assertEqual(int(ing.owner[0][0]), 2)
        self.assertTrue(any("switch off" in s for s in ing.logs), ing.logs)
        self.assertEqual([s for s in ing.logs if "GUARD layer" in s], [])

    def test_payload_with_its_own_exact_pair_is_kept(self):
        ck = _Ckpt()
        fields, ex = G.checkpoint_to_marlin(ck.experts[(0, 3)])
        buf = G.marlin_to_payload(fields, ex)
        ing_on, rec_on = _prepared(ck)                       # production default: table on
        with _streams():
            ing_on.begin_job(1)
            slot = ing_on.ingest_marlin_payload(0, 3, buf)
            res_on = ing_on.end_job()
        for p in G.PROJ:                                     # the payload's own fp32 pair, untouched
            ref = _bits(ex[0] if p != "down_proj" else ex[1])
            self.assertTrue(torch.equal(_bits(rec_on[-1][3][p]["weight_scale_2"]), ref), p)
        self.assertEqual(getattr(ing_on, "_exact_hits", 0), 0)          # the table was not NEEDED
        self.assertEqual((res_on["relands"], res_on["failed"], slot), (0, 0, 0))
        self.assertTrue(all(c[2] == ("weight_scale_2",) for c in ck.calls), ck.calls)   # once per layer, scalars only
        ck_off = _Ckpt()
        ing_off, rec_off = _pair_stub(ck_off)
        ck_off.calls.clear()
        with mock.patch.dict(os.environ, {TBLE: "0"}), _streams():      # switch off: the table is not asked at all
            ing_off.begin_job(1)
            ing_off.ingest_marlin_payload(0, 3, buf)
            res_off = ing_off.end_job()
        self.assertEqual(ck_off.calls, [])
        self.assertEqual((res_off["relands"], res_off["failed"]), (0, 0))
        for p in G.PROJ:
            ref = _bits(ex[0] if p != "down_proj" else ex[1])
            self.assertTrue(torch.equal(_bits(rec_off[-1][3][p]["weight_scale_2"]), ref), p)

    def test_a_failing_reland_is_named_never_silent(self):
        ck = _Ckpt()
        ing, rec = _prepared(ck)
        ing.ingest_checkpoint = lambda L, e, **kw: (_ for _ in ()).throw(G.V100IngestError("checkpoint shard missing"))
        with _streams():
            ing.begin_job(6)
            ing.ingest_marlin_payload(0, 1, _payload(ck.experts[(0, 2)]))      # another expert's globals -> guard miss -> reland
            ing.ingest_marlin_payload(0, 3, _payload(ck.experts[(0, 3)]))      # a clean table hit
            with self.assertRaises(G.V100IngestError) as cm:
                ing.end_job()
        msg = str(cm.exception)
        self.assertIn("checkpoint landing at the job end failed", msg)
        self.assertIn("checkpoint shard missing", msg)
        self.assertEqual(cm.exception.failed, [(0, 1)])
        self.assertEqual(cm.exception.layer, 0)
        self.assertEqual(cm.exception.expert, 1)
        # expert 1's slot went back and its checkpoint landing failed (it never reached the slot writer); the clean hit of the SAME
        # job stayed in its slot -- a failing reland is named, it does not take the neighbours with it
        self.assertEqual([int(v) for v in ing.owner[0][:2]], [-1, 3])
        self.assertEqual([int(v) for v in ing.state[0][:2]], [G.FREE, G.LANDED])
        self.assertEqual(len(rec), 2, rec)

    def test_the_reland_carries_the_checkpoints_fp32_globals(self):
        ck = _Ckpt()
        ing, rec = _prepared(ck)                             # precision rule: never a bf16-rounded global
        with _streams():
            ing.begin_job(8)
            ing.ingest_marlin_payload(0, 2, _payload(ck.experts[(0, 5)]))
            ing.end_job()
        raw = rec[-1][3]                                     # the re-land's raw
        ref = ck.experts[(0, 2)]
        for p in G.PROJ:
            self.assertTrue(torch.equal(_bits(raw[p]["weight_scale_2"]), _bits(ref[p]["weight_scale_2"])), p)
            self.assertTrue(torch.equal(_bits(raw[p]["weight"]), _bits(ref[p]["weight"])), p)
            self.assertTrue(torch.equal(_bits(raw[p]["weight_scale"]), _bits(ref[p]["weight_scale"])), p)

    def test_a_land_from_another_thread_takes_the_old_path(self):
        ing = _stub({})
        out = {}
        with _streams(), _count_host() as counts:
            ing.begin_job(7)

            def _other():
                out["slot"] = ing.ingest_native(0, 1, {})

            t = threading.Thread(target=_other)
            t.start()
            t.join()
            self.assertEqual(out["slot"], 0)                 # it landed
            self.assertEqual(counts["cpu"], 1)               # the old path: its own sync, in that thread
            self.assertEqual(len(getattr(ing, "_jobq", [])), 0)   # nothing deferred into the other thread's job
            for k in counts:
                counts[k] = 0
            res = ing.end_job()
        self.assertEqual(res["n"], 0)                        # the job holds nothing but what it landed itself
        ing2 = _stub({})
        with _streams(), _count_host() as counts:
            ing2.begin_job(1)
            ing2.ingest_native(0, 0, {})
            ing2.abort_job()
            self.assertIsNone(getattr(ing2, "_jobq", "x"))
            ing2.ingest_native(0, 1, {})                     # after the abort: the old synchronous path again
            self.assertEqual(counts["cpu"], 1)
            self.assertEqual(ing2.end_job(), dict(n=0, syncs=0, failed=0))

    def test_effect_line_names_the_relands_and_the_hits(self):
        ck = _Ckpt()
        ing, rec = _prepared(ck)
        with _streams():
            ing.begin_job(12)
            ing.ingest_marlin_payload(0, 1, _payload(ck.experts[(0, 1)]))
            ing.ingest_marlin_payload(0, 2, _payload(ck.experts[(0, 5)]))      # guard miss -> reland
            ing.end_job()
        named = [s for s in ing.logs if "name=v100-land-nosync" in s]
        self.assertEqual(len(named), 1, ing.logs)
        self.assertIn("experts=2", named[0])
        self.assertIn("syncs=2", named[0])                                       # the job's one read + the one checkpoint re-land (its own sync)
        self.assertIn("ckpt_relands=1", named[0])
        self.assertIn("table_hits=1", named[0])
        self.assertIn("failed=0", named[0])


class _Rows:
    """The mailbox face ``OneCatArenaIO.land_run`` reads: ``rows(seat, DOWN, k0, n)`` -> uint8 ``[n, HDR + nbytes]`` with one payload
    per row behind the header bytes, and ``codec.for_layer(layer).nbytes``."""

    def __init__(self, bufs):
        self.hdr = int(G.codec_lib().HDR_BYTES)
        self.nb = int(bufs[0].numel())
        self.table = torch.zeros((len(bufs), self.hdr + self.nb), dtype=torch.uint8)
        for j, b in enumerate(bufs):
            self.table[j, self.hdr:self.hdr + self.nb] = b.reshape(-1)

    def rows(self, seat, direction, k0, n):
        return self.table

    def for_layer(self, layer):
        return types.SimpleNamespace(nbytes=self.nb)


def _peer(bufs):
    rows = _Rows(bufs)
    return types.SimpleNamespace(mailbox=types.SimpleNamespace(rows=rows.rows, codec=types.SimpleNamespace(for_layer=rows.for_layer)), seat=0)


def _caller_stub(ck: _Ckpt):
    """:func:`_pair_stub` plus a ``release`` that does what the card's release does to the slot tables (the real one adds a g2l store
    and a CUDA event -- neither is what the LAND job's callers are about)."""
    ing, rec = _pair_stub(ck)

    def _release(L, e, *, stream=None):
        l = ing.local_of(L, e)
        if l is None:
            raise G.V100IngestError(f"layer {L} expert {e}: not held on {ing.dev}, nothing to release")
        ing.owner[L][l] = -1
        ing.state[L][l] = G.FREE
        ing._sync_experts_list(L)
        ing.stats["release"] += 1
        return int(l)

    ing.release = _release
    return ing, rec


class TestCallers(unittest.TestCase):
    """formhp-v100landnosync-1110 (T0.3): who opens and closes the job. ``OneCatArenaIO`` forwards ``begin_job`` / ``end_job`` /
    ``abort_job`` to the card's ingest (a hook without them keeps the old path), and the shared LAND body of the cascade closes the
    job after its copies -- so a whole LAND job costs one host read, whatever number of experts it carries."""

    def setUp(self):
        self.env = mock.patch.dict(os.environ, {JOB_ENV: "1", TBLE: "1"})
        self.env.start()

    def tearDown(self):
        self.env.stop()

    def test_one_land_run_of_one_job_syncs_once(self):
        ck = _Ckpt()
        plans = {1: [(0, 0, 2, 2)],
                 3: [(0, 0, 1, 1), (1, 0, 4, 4), (2, 0, 6, 6)],
                 6: [(0, 0, 0, 0), (1, 0, 1, 1), (2, 0, 3, 3), (3, 0, 4, 4), (4, 0, 5, 5), (5, 0, 7, 7)]}
        seen = []
        for n, run in plans.items():
            bufs = [_payload(ck.experts[(0, e)]) for (_k, _L, e, _s) in run]     # built BEFORE the counters start (pack_record reads)
            peer = _peer(bufs)
            ing, rec = _prepared(ck)
            io = G.OneCatArenaIO(ing)
            with _streams(), _count_host() as counts:
                io.begin_job(7)
                self.assertIsNotNone(getattr(ing, "_jobq", None))
                moved, dev = io.land_run(peer, run)
                during = dict(counts)
                for key in counts:
                    counts[key] = 0
                io.end_job(7)
                after = dict(counts)
            seen.append(after)
            self.assertEqual(during, dict.fromkeys(during, 0), f"N={n}: {counts}")     # no host read per expert
            self.assertEqual(after["cpu"], 1, f"N={n}")                              # the job's single read
            self.assertEqual(after["synchronize"], 0, f"N={n}")
            self.assertEqual(moved, len(run) * peer.mailbox.codec.for_layer(0).nbytes)
            self.assertEqual(io.stats["landed"], n)
            self.assertEqual(io.stats["refused"], 0)
            self.assertEqual(len(rec), n)                                              # every named slot got its expert
            for (_k, L, e, slot) in run:
                self.assertEqual(int(ing.owner[L][slot]), e)
                self.assertEqual(int(ing.state[L][slot]), G.LANDED)
        self.assertEqual(seen.count(seen[0]), len(seen), seen)                         # the same counts for every N

    def test_guard_miss_through_the_arena_hook_relands_in_the_named_slot(self):
        ck = _Ckpt()
        peer = _peer([_payload(ck.experts[(0, 5)])])                                   # expert 5's bytes, named as expert 2
        ing, rec = _prepared(ck)
        io = G.OneCatArenaIO(ing)
        with _streams():
            io.begin_job(11)
            io.land_run(peer, [(0, 0, 2, 3)])                                          # the host names slot 3
            io.end_job(11)
        self.assertEqual(io.stats["refused"], 0)                                       # the fallback answered: no refusal
        self.assertEqual(io.stats["landed"], 1)
        self.assertEqual(ing.local_of(0, 2), 3)                                        # the SAME host-named slot
        self.assertEqual(int(ing.state[0][3]), G.LANDED)
        self.assertEqual([(l, e) for (_L, l, e, _r) in rec], [(3, 2), (3, 2)])          # payload, then the checkpoint re-land
        self.assertTrue(any("GUARD layer 0 expert 2" in s for s in ing.logs), ing.logs)

    def test_a_failing_reland_refuses_the_job_and_rolls_back_the_rest(self):
        ck = _Ckpt()
        bufs = [_payload(ck.experts[(0, 5)]), _payload(ck.experts[(0, 3)])]            # a guard miss + a clean hit
        peer = _peer(bufs)
        ing, rec = _prepared(ck)
        ing.ingest_checkpoint = lambda L, e, **kw: (_ for _ in ()).throw(G.V100IngestError("checkpoint shard missing"))
        io = G.OneCatArenaIO(ing)
        with _streams():
            io.begin_job(7)
            io.land_run(peer, [(0, 0, 2, 3), (1, 0, 3, 5)])
            with self.assertRaises(G.ArenaRefused) as cm:
                io.end_job(7)
            self.assertIn("checkpoint landing at the job end failed", str(cm.exception))
            self.assertEqual(io.stats["refused"], 1)
            io.rollback(7)                                                             # all or nothing, like any refused LAND
        self.assertEqual([int(v) for v in ing.state[0][[3, 5]]], [G.FREE, G.FREE])
        self.assertEqual(io.stats["rolled_back"], 1)                                   # only what was still held
        self.assertIsNone(getattr(ing, "_jobq", "x"))

    def test_rollback_ends_an_open_job_and_the_next_land_is_sync_again(self):
        ck = _Ckpt()
        peer = _peer([_payload(ck.experts[(0, 1)])])
        ing, rec = _prepared(ck)
        io = G.OneCatArenaIO(ing)
        with _streams():
            io.begin_job(9)
            io.land_run(peer, [(0, 0, 1, 1)])
            io.rollback(9)                                                             # no end_job before it: the job is given up
        self.assertIsNone(getattr(ing, "_jobq", "x"))
        self.assertEqual(io.stats["rolled_back"], 1)
        self.assertEqual(int(ing.state[0][1]), G.FREE)
        peer2 = _peer([_payload(ck.experts[(0, 4)])])                                  # built outside the counting
        with _streams(), _count_host() as counts:
            io.land_run(peer2, [(0, 0, 4, 4)])                                         # outside any job: the old path again
            self.assertGreaterEqual(counts["cpu"], 1, "after rollback the next LAND must sync again on the old path")     # int13's
            # sync path reads the payload exact + the guard + the check, so it is more than the job mode's one read per JOB
        self.assertEqual(int(ing.owner[0][4]), 4)

    def test_begin_job_resets_both_books_so_the_next_report_is_only_the_new_job(self):
        """D1 (review of the series): ``begin_job`` opens the NEXT job with empty books -- without the ``_reused`` reset the report of a
        later job would carry the reused entries of an older one (misassigned ``_landed_by``, negative ``sw['landed']``)."""
        ck = _Ckpt()
        ing, _rec = _prepared(ck)
        io = G.OneCatArenaIO(ing)
        io.begin_job(7)
        io._job.append((0, 2))                                     # what land_run books inside a job
        io._reused.add((0, 9))
        io.begin_job(8)                                            # the next job opens on the SAME hook
        self.assertEqual(io.job_report(), ([], set()))
        io.begin_job(9)
        io._job.append((1, 3))
        self.assertEqual(io.job_report(), ([(1, 3)], set()))       # only the CURRENT job's book reports

    def test_the_shared_land_body_and_the_peer_close_the_job(self):
        cas = open(os.path.join(MOE, "formhp_swap_cascade.py")).read()
        body = cas[cas.index("def _land_copy_body"):]
        body = body[:body.index("def _copy_in")]
        a = body.index("moved, dev = self._copy_in(todo, btodo, job)")
        b = body.index("end(job)")
        c = body.index("_sync(dev)")
        self.assertLess(a, b, "end(job) must answer for the job AFTER the copies")
        self.assertLess(b, c, "and BEFORE the device sync of the copies")
        self.assertIn('end = getattr(self.io, "end_job", None)', body)                 # a hook without it keeps the old path

        # int13 path (there is no V100Peer._swap_run anymore): the peer lands over PeerSwapData with the card profile's arena hook
        src = open(os.path.join(MOE, "formhp_v100_peer.py")).read()
        at = src.index("PeerSwapData(")
        near = src[max(0, at - 700):at + 400]
        self.assertIn("_prof.arena_io(", near, "the peer builds its arena through the card profile's hook")
        self.assertIn("arena_io=self.arena_io", near, "PeerSwapData lands over that arena hook")
        prof = open(os.path.normpath(os.path.join(MOE, "..", "..", "formhp_card_profile.py"))).read()
        ai = prof[prof.index("def arena_io"):]
        self.assertIn("OneCatArenaIO(", ai, "the sm70 profile's arena_io builds the OneCat arena")
        # the mailbox row copies non_blocking ONLY while a land job is open (the row stays stable until the receipt: end_job reads
        # the flags on the landing stream and syncs before the ack); without a job the old synchronous copy stands
        aca = open(os.path.join(MOE, "formhp_arena_1cat.py")).read()
        stage = aca[aca.index("def _stage"):]
        stage = stage[:stage.index("def land_run")]
        self.assertIn('getattr(self.ing, "_jobq", None) is not None', stage)             # the gate: a job must be OPEN
        self.assertIn("non_blocking=job_open", stage)
        calls: list = []
        orig = torch.Tensor.copy_

        def counted(self_, src_, **kw):
            calls.append(dict(kw))
            return orig(self_, src_, **kw)

        buf = torch.zeros(4)
        row = torch.ones(4)
        with mock.patch.object(torch.Tensor, "copy_", counted):
            G.OneCatArenaIO._stage(types.SimpleNamespace(hdr=0, buf_down=buf, ing=types.SimpleNamespace(_jobq=[])), row, 4)
            self.assertEqual(calls[-1].get("non_blocking"), True, "an open job copies the mailbox row non_blocking")
            G.OneCatArenaIO._stage(types.SimpleNamespace(hdr=0, buf_down=buf, ing=types.SimpleNamespace(_jobq=None)), row, 4)
            self.assertEqual(calls[-1].get("non_blocking"), False, "without a job the synchronous copy stands")


def _tracked_x(ing):
    """``ing.x`` with the arena hooks of v3 (S5b): ``claim_slot`` / ``release_slot`` as counters + the held slots as a SET. The real
    ``_claim`` / ``_unclaim`` call exactly these names; everything else of the old stub carries over unchanged."""
    base = ing.x

    class X:
        def __init__(self):
            self.ckpt, self.experts = base.ckpt, base.experts
            self.li, self.g2l = base.li, base.g2l
            self.claimed = set()
            self.n_claim = 0
            self.n_release = 0

        def claim_slot(self, L, slot):
            self.n_claim += 1
            self.claimed.add((int(L), int(slot)))

        def release_slot(self, L, slot):
            self.n_release += 1
            self.claimed.discard((int(L), int(slot)))

    ing.x = X()
    return ing.x


class TestClaimFollowsOccupant(unittest.TestCase):
    """v3 (S5b) x formhp-v100landnosync-1110: the arena's claim follows the occupant THROUGH the job. The deferred LAND claims its
    slot inside the open job and keeps it claimed until the answer; a refused answer gives the slot back with the release; a
    checkpoint re-land claims it again -- one more claim than release for a held slot, and the old synchronous path stays as it was."""

    def setUp(self):
        self.env = mock.patch.dict(os.environ, {JOB_ENV: "1", TBLE: "1"})
        self.env.start()

    def tearDown(self):
        self.env.stop()

    def test_a_deferred_land_claims_in_the_job_and_stays_claimed_after_end_job(self):
        ck = _Ckpt()
        ing, rec = _prepared(ck)
        x = _tracked_x(ing)
        with _streams():
            ing.begin_job(21)
            ing.ingest_native(0, 2, ck.experts[(0, 2)], slot=1)                    # deferred: the check stays on the card
            self.assertIn((0, 1), x.claimed)                                       # claimed AT the LAND, inside the job
            self.assertEqual(int(ing.state[0][1]), G.LANDED)
            ing.end_job()
        self.assertIn((0, 1), x.claimed)                                           # the job answered: the held slot stays claimed
        self.assertEqual((x.n_claim, x.n_release), (1, 0))                         # one claim, no give-back for a held slot

    def test_a_check_failure_at_the_job_end_frees_the_slot_and_unclaims_it(self):
        ck = _Ckpt()
        ing, rec = _prepared(ck, bad={4: torch.ones(5, dtype=torch.bool)})
        x = _tracked_x(ing)
        with _streams():
            ing.begin_job(22)
            ing.ingest_native(0, 3, ck.experts[(0, 3)], slot=4)
            self.assertIn((0, 4), x.claimed)                                       # claimed with the deferred entry, before any verdict
            with self.assertRaises(G.V100IngestError) as cm:
                ing.end_job()
        self.assertIn("layer 0 expert 3", str(cm.exception))                       # named in the old wording
        self.assertEqual(int(ing.state[0][4]), G.FREE)
        self.assertNotIn((0, 4), x.claimed)                                        # refused = not held: the claim went back too
        self.assertEqual((x.n_claim, x.n_release), (1, 1))

    def test_the_checkpoint_reland_reclaims_the_same_slot_once(self):
        ck = _Ckpt()
        peer = _peer([_payload(ck.experts[(0, 5)])])                               # expert 5's bytes, named as expert 2 -> guard miss
        ing, rec = _prepared(ck)
        x = _tracked_x(ing)
        io = G.OneCatArenaIO(ing)
        with _streams():
            io.begin_job(23)
            io.land_run(peer, [(0, 0, 2, 3)])                                      # the host names slot 3
            io.end_job(23)
        self.assertEqual(ing.local_of(0, 2), 3)                                    # answered into the SAME host-named slot
        self.assertIn((0, 3), x.claimed)                                           # the re-land claimed it again after the give-back
        self.assertEqual(x.n_claim, x.n_release + 1)                               # deferred claim + re-claim against ONE give-back between

    def test_a_sync_land_outside_a_job_unclaims_on_a_failing_check(self):
        ck = _Ckpt()
        ing, rec = _prepared(ck, bad={2: torch.ones(5, dtype=torch.bool)})
        x = _tracked_x(ing)
        with _streams():
            with self.assertRaises(G.V100IngestError):
                ing.ingest_native(0, 6, ck.experts[(0, 6)], slot=2)                # no job: the old path checks here and now
        self.assertEqual(int(ing.state[0][2]), G.FREE)
        self.assertNotIn((0, 2), x.claimed)                                        # the finally-path gave the claim back: unchanged
        self.assertEqual((x.n_claim, x.n_release), (1, 1))


if __name__ == "__main__":
    unittest.main()
