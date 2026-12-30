# SPDX-License-Identifier: Apache-2.0
"""formhp-z2r5-1116 (Z2R-5): the V100 LAND BLOCK.

Z2V2 ``land n=155 ms=1115.6`` = 7.2 ms an expert on v100b while the link share of that is ~0.8 ms: ~175 torch / driver calls per expert (the exact-pair decision, the Marlin ->
checkpoint gather, ``_write_slot``, ``_check_slot``, one slot claim + one ring event + one log line, one slot-list sync). ``OneCatArenaIO.land_run`` now lands a run in blocks of G experts
of one layer: ONE copy of the block's mailbox rows, the batched pair / gather / write / check, ONE claim (``V100Experts.claim_slots``), ONE slot-list sync, one flag row in the job queue.

What is pinned here (CPU only, the card's 1Cat ops are stand-ins that are pure functions of their input -- the device evidence is the boot's ``V100-LAND-BLOCK-SELFTEST``):

  (1) BIT EQUALITY: the same experts landed expert by expert (``FLLIPER_FORMHP_V100_LAND_BLOCK=0``) and in blocks leave the SAME arena bytes (all six fields), owners, states, job book and
      the same end-of-job answer -- for a run with a free-row choice (the host names a slot that is not free), a bf16-only payload (table pair), a payload with its own exact pair and an expert
      whose scale code is unusable (the check flag + the NACK text are the same);
  (2) the block path IS used (blocks counted, ``ingest_payload`` never called) and does less: ONE expansion-op run per block (not 4 per expert), ONE claim per block, ONE slot-list sync, ONE host
      sync per job; the 8 prepare calls an expert stay (the CUDA op is not batched);
  (3) a block that raises something that is not a named refusal is given back and its experts land the old way, LOUDLY (``V100-LAND-BLOCK FALLBACK``); three in a row switch the path off by name;
      a refused backing refuses the block like the old path, with no claim left behind;
  (4) the instruments: ONE ``V100-LAND-SPLIT`` line per job on BOTH paths and ``V100-LAND-BLOCK n= ms= blocks=`` on the block path;
  (5) ``V100Experts.claim_slots``: ONE account event for the block, per-slot reference counts (a release of those slots counts down exactly as per-slot claims);
  (6) the plan books the block buffer + temporaries (the same figure in the arena module, ``formhp_plan`` and ``vram_plan``) and the temporaries of ONE expert stay under the booked figure;
  (7) MUTANTS the comparison must see: a block path that converts to other bytes, a block path that is not taken.
"""
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

import contextlib
import importlib.util
import os
import sys
import types
import unittest
from unittest import mock

import numpy as np
import torch

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
MOE = os.path.join(ROOT, "python", "flliper", "srt", "layers", "moe")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def _load(name: str, fn: str):
    spec = importlib.util.spec_from_file_location(name, os.path.join(MOE, fn))
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


G = _load("formhp_arena_1cat_t1116", "formhp_arena_1cat.py")
from flliper.srt.layers.moe import formhp_v100_experts as FX  # noqa: E402

H, I, NE, NSH, IS = 2560, 640, 8, 4, 160
SW = "FLLIPER_FORMHP_V100_LAND_BLOCK"
SWN = "FLLIPER_FORMHP_V100_LAND_BLOCK_N"
TBLE = "FLLIPER_FORMHP_V100_EXACT_TABLE"
CODES = torch.arange(0x08, 0x7E, dtype=torch.uint8)


@contextlib.contextmanager
def _streams():
    class _Ev:
        def record(self, *a, **k):
            pass

    with contextlib.ExitStack() as stack:
        stack.enter_context(mock.patch.object(torch.cuda, "current_stream", lambda *a, **k: None))
        stack.enter_context(mock.patch.object(torch.cuda, "stream", lambda s=None: contextlib.nullcontext()))
        stack.enter_context(mock.patch.object(torch.cuda, "Event", _Ev))
        yield


def _expert(seed: int, g13: float, g2: float, bad_code: bool = False):
    g = torch.Generator().manual_seed(seed)

    def proj(r, c):
        w = torch.randint(0, 256, (r, c // 2), generator=g, dtype=torch.int64).to(torch.uint8)
        s = CODES[torch.randint(0, CODES.numel(), (r, c // 16), generator=g)].clone()
        if bad_code:
            s[3, 5] = 0x00          # exponent 0: the raw fast path cannot carry it (check flag 0)
        return w, s.view(torch.float8_e4m3fn)

    gw, gs = proj(I, H)
    uw, us = proj(I, H)
    dw, ds = proj(H, I)
    return {"gate_proj": {"weight": gw, "weight_scale": gs, "weight_scale_2": torch.tensor(g13, dtype=torch.float32)},
            "up_proj": {"weight": uw, "weight_scale": us, "weight_scale_2": torch.tensor(g13, dtype=torch.float32)},
            "down_proj": {"weight": dw, "weight_scale": ds, "weight_scale_2": torch.tensor(g2, dtype=torch.float32)}}


class _Ckpt:
    def __init__(self, bad=()):
        self.experts = {(0, e): _expert(100 + e, 0.0011 + 0.0003 * e, 0.0007 + 0.0002 * e, bad_code=e in bad) for e in range(NE)}
        self.calls = []

    def load_layer_raw(self, ckpt, layer, experts, parts=("weight", "weight_scale", "weight_scale_2")):
        self.calls.append((int(layer), tuple(experts), tuple(parts)))
        return {e: {p: {s: self.experts[(int(layer), e)][p][s] for s in parts} for p in G.PROJ} for e in experts}


class _Ops:
    """Stand-ins for the two 1Cat ops: pure functions of their input, shaped like the real ones (``nvfp4_sm70_prepare`` -> (packed int32, prepared fp16 scales, meta);
    ``nvfp4_expand_raw_scales_sm70_out`` -> the fp16 expansion of the raw codes x globals, x16384 for the decode flavour). Calls are counted."""

    def __init__(self):
        self.prepare = 0
        self.expand = 0
        self.mutant_expand = False

    def nvfp4_sm70_prepare(self, codes, scales, gs, interleaved):
        self.prepare += 1
        packed = (codes[:, 0::2] | (codes[:, 1::2] << 4)).contiguous().view(torch.int32)
        return packed, scales.contiguous().clone(), torch.zeros(2, dtype=torch.int64)

    def nvfp4_expand_raw_scales_sm70_out(self, ws, c, g, interleaved, fast):
        self.expand += 1
        with torch.profiler.record_function("FAKEOP"):      # the stand-in's own fp32 temporaries (a CPU double of an in-place CUDA op) are outside the figure the memory test measures
            self._expand(ws, c, g, interleaved, fast)

    def _expand(self, ws, c, g, interleaved, fast):
        f = c.view(torch.float8_e4m3fn).float()
        if g.shape[1] == 2:
            gcol = torch.where((torch.arange(f.shape[-1]) < IS)[None, :], g[:, 0:1], g[:, 1:2])
            out = (f * gcol[:, None, :]).half()
        else:
            out = (f * g[:, :, None]).half()
        if fast:
            out = (out.float() * 16384.0).half()
        if self.mutant_expand:
            out = out + 1
        ws.copy_(out)


def _card(ck, cap=NE):
    """A CPU V100Ingest with the REAL ``_write_slot`` / ``_check_slot`` / ``ingest_marlin`` / ``end_job`` / block LAND over a small arena and the stand-in ops."""
    ing = G.V100Ingest.__new__(G.V100Ingest)
    ops = _Ops()
    rows = cap * NSH
    arena = dict(w13=torch.zeros(rows, 2560, 40, dtype=torch.int32), w2=torch.zeros(rows, 160, 320, dtype=torch.int32), c13=torch.zeros(rows, 160, 320, dtype=torch.uint8),
                 c2=torch.zeros(rows, 10, 2560, dtype=torch.uint8), g13=torch.zeros(rows, 2), g2=torch.zeros(rows, 1))
    claims = []
    x = types.SimpleNamespace(ckpt="/ckpt", experts={0: []}, li={0: 0}, g2l=torch.full((1, NE), -1, dtype=torch.int32), ops=ops, interleaved=False,
                              perm13=torch.arange(160 * 320), perm2=torch.arange(10 * 2560), gcol_gate=torch.arange(320) < IS, layers=[0], view=lambda L: arena, claims=claims)
    x.claim_slot = lambda L, s: claims.append(("one", int(L), int(s)))
    x.claim_slots = lambda L, ss: claims.append(("many", int(L), tuple(int(s) for s in ss)))
    x.release_slot = lambda L, s: claims.append(("rel1", int(L), int(s)))
    x.release_slots = lambda L, ss, f=None: claims.append(("rel", int(L), tuple(int(s) for s in ss)))
    ing.x = x
    ing.X = types.SimpleNamespace(NSH=NSH, IS=IS, H=H, E=NE, MAX_EXPERTS_PER_LAYER=128, _bad_codes=FX._bad_codes, V100ExpertsError=RuntimeError, load_layer_raw=ck.load_layer_raw)
    ing.ops, ing.dev, ing.grouped = ops, torch.device("cpu"), False
    ing.H, ing.I, ing.E = H, I, NE
    ing.cap, ing.owner, ing.state = {0: cap}, {0: np.full(cap, -1, np.int32)}, {0: np.full(cap, G.FREE, np.int8)}
    ing._fence, ing._dev_tables, ing._jobq = {}, {}, None
    ing.stats = {"ingest": 0, "release": 0, "publish": 0, "export": 0, "ingest_ms": [], "check_fail": 0, "staged": 0, "stage_commit": 0, "stage_drop": 0}
    ing.logs = []
    ing.log = ing.logs.append
    ing._ws = (torch.zeros(512, 160, 320, dtype=torch.float16), torch.zeros(512, 10, 2560, dtype=torch.float16), "private 512 sub-slots (the op refused 4)")
    ing._ws_src = (torch.zeros(512, 160, 320, dtype=torch.uint8), torch.zeros(512, 2), torch.zeros(512, 10, 2560, dtype=torch.uint8), torch.zeros(512, 1))
    ing._ws_src_lock = __import__("threading").Lock()
    ing.arena = arena
    ing.prewarm_exact()
    return ing


def _payload(raw, exact_nan=True):
    fields, exact = G.checkpoint_to_marlin(raw)
    if exact_nan:
        exact = torch.full((2,), float("nan"), dtype=torch.float32)
    return G.marlin_to_payload(fields, exact)


class _Mailbox:
    def __init__(self, payloads):
        self.codec = types.SimpleNamespace(for_layer=lambda L: types.SimpleNamespace(nbytes=int(G.marlin_codec(H, I).nbytes)))
        self.nb = int(G.marlin_codec(H, I).nbytes)
        self.stride = G._align(64 + self.nb, 4096)
        self.t = torch.zeros(len(payloads) * self.stride, dtype=torch.uint8)
        for k, p in enumerate(payloads):
            self.t[k * self.stride + 64:k * self.stride + 64 + self.nb] = p[:self.nb]

    def rows(self, seat, direction, k0, n):
        return self.t[k0 * self.stride:(k0 + n) * self.stride].view(n, self.stride)


def _peer(payloads):
    return types.SimpleNamespace(mailbox=_Mailbox(payloads), seat=0, tier_map=types.SimpleNamespace(tier_of=np.full((1, NE), 9, np.int64)), my_tier=1, pair_cells=set())


def _io(ing):
    nb = int(G.marlin_codec(H, I).nbytes)
    return G.OneCatArenaIO(ing, stream=None, mb_mode="payload", fmt="nvfp4", buf_down=torch.zeros(nb, dtype=torch.uint8), buf_up=torch.zeros(nb, dtype=torch.uint8), errors=(G.V100IngestError,))


def _land(env, ck, experts, slots, exact_nan, *, n_block=3, job=5, mutate=None, pays=None):
    """One LAND job of ``experts`` (checkpoint ids) into the host-named ``slots`` on a fresh card; returns (ing, io, result of end_job or the exception)."""
    with mock.patch.dict(os.environ, dict(env, **{TBLE: "1", "FLLIPER_FORMHP_V100_LAND_NOSYNC": "1", SWN: str(n_block)})), _streams():
        ing = _card(ck)
        if pays is None:
            pays = [_payload(ck.experts[(0, e)], exact_nan[i] if isinstance(exact_nan, (list, tuple)) else exact_nan) for i, e in enumerate(experts)]
        peer = _peer(pays)
        io = _io(ing)
        if mutate:
            mutate(ing, io)
        run = [(k, 0, e, s) for k, (e, s) in enumerate(zip(experts, slots))]
        out = None
        io.begin_job(job)
        try:
            moved, _dev = io.land_run(peer, run)
            io.end_job(job)
            out = moved
        except Exception as exc:  # noqa: BLE001
            out = exc
        return ing, io, out


def _same_arena(a, b):
    for k in a.arena:
        if not torch.equal(a.arena[k], b.arena[k]):
            return k
    return None


class TestBitEquality(unittest.TestCase):
    EXPERTS = [3, 0, 5, 1, 6, 2, 7]
    SLOTS = [0, 1, 2, 5, 4, 5, 6]            # the host names slot 5 twice: the second one is not free -> the first FREE row (the old path's choice)

    def _both(self, exact_nan, experts=None, slots=None, **kw):
        ck = _Ckpt(**kw)
        experts = experts or self.EXPERTS
        slots = slots or self.SLOTS
        old = _land({SW: "0"}, ck, experts, slots, exact_nan)
        new = _land({SW: "1"}, ck, experts, slots, exact_nan)
        return old, new

    def test_the_arena_is_the_same_bytes_with_the_table_pair_and_with_the_payloads_own_pair(self):
        for exact_nan in (True, [False, True, False, True, False, True, False]):
            (o, oio, oo), (n, nio, nn) = self._both(exact_nan)
            self.assertIsInstance(oo, int, oo)
            self.assertIsInstance(nn, int, nn)
            self.assertEqual(oo, nn)                                               # the same bytes moved
            self.assertIsNone(_same_arena(o, n), "arena bytes differ")
            self.assertEqual([int(v) for v in o.owner[0]], [int(v) for v in n.owner[0]])
            self.assertEqual([int(v) for v in o.state[0]], [int(v) for v in n.state[0]])
            self.assertEqual(oio._job, nio._job)
            self.assertEqual(oio.stats["landed"], nio.stats["landed"])
            self.assertEqual(getattr(o, "_exact_hits", 0), getattr(n, "_exact_hits", 0))
            self.assertEqual([int(v) for v in n.owner[0][:7]], [3, 0, 5, 6, 1, 2, 7] if False else [int(v) for v in o.owner[0][:7]])
            self.assertTrue(any(int(v) == 3 for v in n.owner[0]))                  # something was landed at all
            self.assertGreater(int(n.arena["w13"].abs().sum()), 0)

    def test_an_unusable_scale_code_gives_the_same_flag_and_the_same_refusal_text(self):
        (o, oio, oo), (n, nio, nn) = self._both(True, bad=(5,))
        self.assertIsInstance(oo, Exception)
        self.assertIsInstance(nn, Exception)
        self.assertIs(type(oo), type(nn))
        self.assertEqual(str(oo), str(nn))
        self.assertIn("layer 0 expert 5", str(nn))
        self.assertIn("raw fast path cannot carry it", str(nn))
        self.assertEqual([int(v) for v in o.state[0]], [int(v) for v in n.state[0]])      # the bad expert's slot is FREE again in both
        self.assertEqual([int(v) for v in o.owner[0]], [int(v) for v in n.owner[0]])
        self.assertEqual(o.stats["check_fail"], n.stats["check_fail"])

    def test_a_payload_without_a_usable_pair_is_flagged_the_same_way(self):
        ck = _Ckpt()
        pays = [_payload(ck.experts[(0, 4)]), _payload(ck.experts[(0, 1)])]               # payloads of the intact checkpoint, bf16 globals only (exact pair NaN) ...
        for p in ("gate_proj", "up_proj"):
            ck.experts[(0, 4)][p]["weight_scale_2"] = torch.tensor(float("nan"))        # ... the checkpoint's table then has NO pair for expert 4
        res = []
        for sw in ("0", "1"):
            ing, io, out = _land({SW: sw}, ck, [4, 1], [0, 1], True, pays=pays)
            res.append((type(out).__name__, str(out)[:300], [int(v) for v in ing.state[0]], [int(v) for v in ing.owner[0]]))
        self.assertEqual(res[0], res[1])
        self.assertNotEqual(res[0][0], "int", "the unusable pair must not land silently")


class TestWhatTheBlockSaves(unittest.TestCase):
    def test_one_op_run_one_claim_one_sync_per_block_and_the_old_counts_per_expert(self):
        ck = _Ckpt()
        experts, slots = [0, 1, 2, 3, 4, 5], [0, 1, 2, 3, 4, 5]
        o, oio, _ = _land({SW: "0"}, ck, experts, slots, True)
        n, nio, _ = _land({SW: "1"}, ck, experts, slots, True, n_block=3)
        self.assertEqual(o.ops.expand, 4 * 6)                                       # old: two flavours x two ops, per expert
        self.assertEqual(n.ops.expand, 4 * 2)                                       # block: per block of 3
        self.assertEqual(o.ops.prepare, n.ops.prepare)                              # the CUDA op is NOT batched: 8 per expert in both
        self.assertEqual(o.ops.prepare, 8 * 6)
        self.assertEqual([c[0] for c in o.x.claims], ["one"] * 6)
        self.assertEqual([c[0] for c in n.x.claims], ["many"] * 2)
        self.assertEqual(sorted(s for c in n.x.claims for s in c[2]), slots)
        self.assertEqual(nio._split["blocks"], 2)
        self.assertEqual(nio._split["block_n"], 6)
        self.assertEqual(nio._split["each_n"], 0)
        self.assertEqual(oio._split["blocks"], 0)
        self.assertEqual(oio._split["each_n"], 6)

    def test_the_block_path_does_not_go_through_ingest_payload(self):
        ck = _Ckpt()
        with mock.patch.object(G.V100Ingest, "ingest_payload", side_effect=AssertionError("expert-by-expert path taken")):
            ing, io, out = _land({SW: "1"}, ck, [0, 1, 2], [0, 1, 2], True, n_block=4)
        self.assertIsInstance(out, int, out)
        self.assertEqual(io._split["block_n"], 3)

    def test_one_host_sync_per_job(self):
        ck = _Ckpt()
        counts = {"cpu": 0}
        orig = torch.Tensor.cpu

        def cpu(self_, *a, **k):
            counts["cpu"] += 1
            return orig(self_, *a, **k)

        for n_exp in (2, 6):
            counts["cpu"] = 0
            ex = list(range(n_exp))
            with mock.patch.object(torch.Tensor, "cpu", cpu):
                ing, io, out = _land({SW: "1"}, ck, ex, ex, True, n_block=3)
            self.assertIsInstance(out, int, out)
            # prewarm_exact reads the layer's table (host side, before the job) -> measured outside; the job itself: begin_job .. end_job
            self.assertGreaterEqual(counts["cpu"], 1)
        with mock.patch.dict(os.environ, {SW: "1", TBLE: "1", SWN: "3"}), _streams():
            ing = _card(ck)
            pays = [_payload(ck.experts[(0, e)]) for e in range(6)]
            peer = _peer(pays)
            io = _io(ing)
            counts["cpu"] = 0
            with mock.patch.object(torch.Tensor, "cpu", cpu):
                io.begin_job(1)
                io.land_run(peer, [(k, 0, k, k) for k in range(6)])
                during = counts["cpu"]
                io.end_job(1)
            self.assertEqual(during, 0)                                             # no host read while landing
            self.assertEqual(counts["cpu"], 1)                                      # the job's ONE flag read

    def test_the_block_makes_no_host_to_card_index_copy(self):
        """``torch.tensor(list, device=card)`` is a pageable host->card copy that waits for the stream (a host sync on the swap thread). The block's index tensors are slices of one
        on-card ``arange`` instead -- no ``torch.tensor(..., device=...)`` anywhere in a block LAND."""
        ck = _Ckpt()
        seen = []
        real = torch.tensor

        def spy(*a, **k):
            if k.get("device") is not None:
                seen.append((a[0] if a else None, k["device"]))
            return real(*a, **k)

        patch = mock.patch.object(torch, "tensor", spy)

        def arm(ing, io):
            patch.start()

        try:
            ing, io, out = _land({SW: "1"}, ck, [0, 1, 2, 3], [0, 1, 2, 3], True, n_block=2, mutate=arm)
        finally:
            patch.stop()
        self.assertIsInstance(out, int, out)
        self.assertEqual(seen, [])

    def test_n_one_is_the_old_path_in_a_block_of_one(self):
        ck = _Ckpt()
        o, oio, oo = _land({SW: "0"}, ck, [2, 4], [1, 3], True)
        n, nio, nn = _land({SW: "1"}, ck, [2, 4], [1, 3], True, n_block=1)
        self.assertIsNone(_same_arena(o, n))
        self.assertEqual(nio._split["blocks"], 2)


class TestFallbackAndRefusal(unittest.TestCase):
    def test_an_unexpected_error_in_the_block_lands_the_experts_the_old_way_and_says_so(self):
        ck = _Ckpt()
        o, oio, _ = _land({SW: "0"}, ck, [0, 1, 2], [0, 1, 2], True)

        def boom(ing, io):
            ing._block_convert = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("shape mismatch in the batched gather"))

        n, nio, out = _land({SW: "1"}, ck, [0, 1, 2], [0, 1, 2], True, n_block=3, mutate=boom)
        self.assertIsInstance(out, int, out)
        self.assertIsNone(_same_arena(o, n))
        self.assertEqual([int(v) for v in n.state[0]], [int(v) for v in o.state[0]])
        said = [s for s in n.logs if "V100-LAND-BLOCK FALLBACK" in s]
        self.assertEqual(len(said), 1, n.logs)
        self.assertIn("RuntimeError", said[0])
        self.assertEqual(nio._split["fallbacks"], 1)
        self.assertEqual(nio._split["each_n"], 3)
        # the block's claim was given back before the old way claimed again: nothing left over (3 slots released once, then claimed one by one)
        self.assertEqual([c for c in n.x.claims if c[0] == "rel"], [("rel", 0, (0, 1, 2))])
        self.assertEqual(sorted(c[2] for c in n.x.claims if c[0] == "one"), [0, 1, 2])

    def test_three_failed_blocks_in_a_row_switch_the_path_off_by_name(self):
        ck = _Ckpt()

        def boom(ing, io):
            ing._block_convert = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("x"))

        with mock.patch.dict(os.environ, {SW: "1", TBLE: "1", SWN: "1"}), _streams():
            ing = _card(ck)
            boom(ing, None)
            pays = [_payload(ck.experts[(0, e)]) for e in range(5)]
            peer = _peer(pays)
            io = _io(ing)
            io.begin_job(1)
            io.land_run(peer, [(k, 0, k, k) for k in range(5)])
            io.end_job(1)
        self.assertTrue(getattr(io, "_block_off", "").startswith("3 block failures in a row"), getattr(io, "_block_off", None))
        self.assertEqual(len([s for s in ing.logs if "FALLBACK" in s]), 3)                       # not a 4th and 5th: after the third the path is off
        self.assertTrue(any("V100-LAND-BLOCK OFF" in s for s in ing.logs))
        self.assertEqual(sum(1 for v in ing.state[0] if v == G.LANDED), 5)

    def test_a_refused_backing_refuses_the_block_by_name_and_leaves_no_claim(self):
        ck = _Ckpt()

        def refuse(ing, io):
            def claim_slots(L, ss):
                raise MemoryError("cuMemCreate: out of memory")

            ing.x.claim_slots = claim_slots

        n, nio, out = _land({SW: "1"}, ck, [0, 1], [0, 1], True, n_block=2, mutate=refuse)
        self.assertIsInstance(out, G.ArenaRefused, out)
        self.assertIn("could not be backed", str(out))
        self.assertIn("layer 0 expert", str(out))
        self.assertEqual([int(v) for v in n.state[0]], [G.FREE] * NE)
        self.assertEqual(n.stats["ingest"], 0)

    def test_a_pair_cell_without_a_free_row_stays_on_the_old_staging_path_in_the_runs_order(self):
        ck = _Ckpt()
        with mock.patch.dict(os.environ, {SW: "1", TBLE: "1", SWN: "4"}), _streams():
            ing = _card(ck, cap=3)
            pays = [_payload(ck.experts[(0, e)]) for e in range(5)]
            peer = _peer(pays)
            io = _io(ing)
            staged = []
            io._stage_item = lambda peer_, layer, expert, buf: staged.append(expert)
            io._stage_wanted = lambda: True
            peer.pair_cells = {(0, 3)}
            io.begin_job(1)
            io.land_run(peer, [(0, 0, 0, 0), (1, 0, 1, 1), (2, 0, 2, 2), (3, 0, 3, 0)])    # rows 0..2 fill the layer; the PAIR cell 3 finds no free row -> STAGE
            io.end_job(1)
        self.assertEqual(staged, [3])
        self.assertEqual(io._split["block_n"], 3)


class TestAnyNumberOfV100Seats(unittest.TestCase):
    """Rule 16.11.: THIS SOFTWARE MUST WORK WITH X CARDS (2..8), not only 3 or 5. The LAND block holds no card count, seat number, rank or card name: every V100 seat owns its own
    ``V100Ingest`` + ``OneCatArenaIO`` (buffer, books, counters), and nothing is shared between seats but pure caches. 1, 2 and 4 seats land the same experts at the same time (jobs open
    side by side, runs interleaved) and every seat ends with the same bytes as a lone expert-by-expert seat; a world with NO V100 seat has no block path and no error."""

    def test_1_2_and_4_seats_side_by_side_land_the_same_bytes_with_their_own_books(self):
        ck = _Ckpt()
        ref, _, _ = _land({SW: "0"}, ck, [0, 1, 2, 3, 4], [0, 1, 2, 3, 4], True)
        for n_seats in (1, 2, 4):
            with mock.patch.dict(os.environ, {SW: "1", TBLE: "1", "FLLIPER_FORMHP_V100_LAND_NOSYNC": "1", SWN: "2"}), _streams():
                cards = [_card(ck) for _ in range(n_seats)]
                pays = [_payload(ck.experts[(0, e)]) for e in range(5)]
                peers = [_peer(pays) for _ in range(n_seats)]
                ios = [_io(c) for c in cards]
                for i, io in enumerate(ios):
                    io.begin_job(100 + i)                                                  # every seat's job is open at the same time
                run = [(k, 0, k, k) for k in range(5)]
                for io, peer in zip(ios, peers):
                    io.land_run(peer, run[:2])                                             # interleaved: first half on every seat, then the rest
                for io, peer in zip(ios, peers):
                    io.land_run(peer, run[2:])
                for i, io in enumerate(ios):
                    io.end_job(100 + i)
            for i, (c, io) in enumerate(zip(cards, ios)):
                self.assertIsNone(_same_arena(ref, c), f"seat {i} of {n_seats}")
                self.assertEqual(io._split["block_n"], 5, f"seat {i} of {n_seats}")
                self.assertEqual(len([s for s in c.logs if s.startswith("V100-LAND-SPLIT")]), 1)
                self.assertIn(f"job={100 + i}", [s for s in c.logs if s.startswith("V100-LAND-SPLIT")][0])
                self.assertEqual(len(c.x.claims), 3)                                       # blocks of 2 + 2 + 1: no claim of another seat in this book

    def test_a_world_without_a_v100_seat_has_no_block_path_and_no_error(self):
        from flliper.srt import formhp_plan as fp

        with mock.patch.dict(os.environ, {SW: "1"}):
            self.assertEqual(fp.v100_member_posts_mib(None, 64).get(fp.V100_LAND_BLOCK_ITEM), float(int(-(-fp.v100_land_block_mib() // 1))))   # a post exists only where a member card asks (formhp_vram_ledger books it per foreign card)
        ck = _Ckpt()
        # the arena hook is only ever built for a V100 seat: without one there is no OneCatArenaIO at all; its switch-off form (a plain old path) must work on its own
        ing, io, out = _land({SW: "0"}, ck, [0, 1], [0, 1], True)
        self.assertIsInstance(out, int, out)
        self.assertEqual(io._split["blocks"], 0)


class TestBar1Lane(unittest.TestCase):
    """The BAR1 lane's DOWN rows (written into THIS card's VRAM by the 5090: no host copy, no block buffer) land in blocks too: the stretch of consecutive lane rows is handed to
    ``ingest_block`` as the lane's own view."""

    def _land_bar(self, sw, experts, slots, ks):
        ck = _Ckpt()
        with mock.patch.dict(os.environ, {SW: sw, TBLE: "1", "FLLIPER_FORMHP_V100_LAND_NOSYNC": "1", SWN: "3"}), _streams():
            ing = _card(ck)
            pays = [_payload(ck.experts[(0, e)]) for e in range(NE)]
            peer = _peer(pays)
            mb = peer.mailbox
            bar = types.SimpleNamespace(rows=lambda seat, d, k, n: mb.rows(seat, d, k, n), verify_row=lambda k: None)
            io = _io(ing)
            io.begin_job(7)
            io.land_bar(peer, [(k, 0, e, s) for k, e, s in zip(ks, experts, slots)], bar)
            io.end_job(7)
            return ing, io

    def test_the_lane_lands_the_same_bytes_in_blocks_and_one_by_one(self):
        args = ([2, 3, 4, 6, 7], [0, 1, 2, 5, 4], [2, 3, 4, 6, 7])         # lane rows 2,3,4 consecutive, then 6,7
        o, oio = self._land_bar("0", *args)
        n, nio = self._land_bar("1", *args)
        self.assertIsNone(_same_arena(o, n))
        self.assertEqual([int(v) for v in o.owner[0]], [int(v) for v in n.owner[0]])
        self.assertEqual(oio._job, nio._job)
        self.assertEqual(nio._split["block_n"], 5)
        self.assertEqual(nio._split["blocks"], 2)        # stretches 2..4 and 6..7
        self.assertEqual(nio._blk is not None, True)


class TestInstruments(unittest.TestCase):
    def test_one_split_line_per_job_on_both_paths(self):
        ck = _Ckpt()
        for sw in ("0", "1"):
            ing, io, out = _land({SW: sw}, ck, [0, 1, 2], [0, 1, 2], True)
            lines = [s for s in ing.logs if s.startswith("V100-LAND-SPLIT")]
            self.assertEqual(len(lines), 1, ing.logs)
            for key in ("job=5", "n=3", "stage_ms=", "claim_ms=", "ingest_ms=", "sync_ms=", "endjob_ms=", "gpu_ms=", "path="):
                self.assertIn(key, lines[0])
            self.assertIn("path=" + ("block" if sw == "1" else "each"), lines[0])
            blk = [s for s in ing.logs if s.startswith("V100-LAND-BLOCK job=")]
            self.assertEqual(len(blk), 1 if sw == "1" else 0, ing.logs)
            if sw == "1":
                for key in ("n=3", "ms=", "blocks=1", "fallbacks=0"):
                    self.assertIn(key, blk[0])

    def test_the_switch_default_is_on_and_zero_is_off(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertTrue(G.land_block_on())
            self.assertEqual(G.land_block_n(), G.LAND_BLOCK_DEFAULT_N)
        for v in ("0", "false", "off", "no"):
            with mock.patch.dict(os.environ, {SW: v}):
                self.assertFalse(G.land_block_on())
                self.assertEqual(G.land_block_book_mib(), 0.0)
        with mock.patch.dict(os.environ, {SWN: "99"}):
            self.assertEqual(G.land_block_n(), G.LAND_BLOCK_MAX_N)


class TestMutants(unittest.TestCase):
    """The comparison above must be able to FAIL: a block path that converts to other bytes, and a block path that is not taken."""

    def test_a_block_path_with_other_bytes_is_seen_by_the_arena_comparison(self):
        ck = _Ckpt()
        o, _, _ = _land({SW: "0"}, ck, [0, 1, 2], [0, 1, 2], True)
        orig = G.V100Ingest._block_convert

        def mutant(self_, blk, base, codec, g):
            w13, s13, w2, s2 = orig(self_, blk, base, codec, g)
            w13 = w13.clone()
            w13[0, 7, 11] ^= 0x10                       # one flipped nibble in the first expert's gate rows
            return w13, s13, w2, s2

        with mock.patch.object(G.V100Ingest, "_block_convert", mutant):
            n, _, _ = _land({SW: "1"}, ck, [0, 1, 2], [0, 1, 2], True, n_block=3)
        self.assertIsNotNone(_same_arena(o, n), "the comparison cannot see a block path that writes other bytes")

    def test_a_check_that_flags_nothing_is_seen_by_the_bad_code_comparison(self):
        ck = _Ckpt(bad=(1,))
        with mock.patch.object(G.V100Ingest, "_block_check", lambda self_, L, slots, idx, p13, p2, gl_bad, g: torch.zeros(g, 5, dtype=torch.bool)):
            n, nio, out = _land({SW: "1"}, ck, [0, 1, 2], [0, 1, 2], True, n_block=3)
        self.assertIsInstance(out, int, out)                   # the mutant lands the unusable expert silently ...
        o, oio, oo = _land({SW: "0"}, ck, [0, 1, 2], [0, 1, 2], True)
        self.assertIsInstance(oo, Exception)                    # ... the real old path refuses it: the equality test above (an unusable scale code) is red on this mutant

    def test_a_block_path_that_is_not_taken_shows_in_the_counters(self):
        ck = _Ckpt()
        with mock.patch.object(G.OneCatArenaIO, "_block_wanted", lambda self_: "mutant: never"):
            n, nio, out = _land({SW: "1"}, ck, [0, 1, 2], [0, 1, 2], True, n_block=3)
        self.assertEqual(nio._split["blocks"], 0)               # the assertions of TestWhatTheBlockSaves (blocks == 2, one claim per block) are red on this
        self.assertEqual(nio._split["each_n"], 3)


# ---- (5) V100Experts.claim_slots over the real ledger on the fake driver ----------------------------------------------------------------------------------------
class TestClaimSlots(unittest.TestCase):
    def setUp(self):
        from v100lend_fakes import FakeDriver, _fake_torch
        import flliper.srt.mem_cache.kv_vmm_backing as backing
        from flliper.srt.layers.moe import formhp_arena_vmm as VM

        self.VM = VM
        self.drv = FakeDriver()
        self.patch = mock.patch.multiple(backing, _driver=lambda: self.drv, torch=_fake_torch())
        self.patch.start()
        self.addCleanup(self.patch.stop)

    def _x(self):
        o = object.__new__(FX.V100Experts)
        o.off, o.cap, o.layers = {0: 0, 1: 8 * FX.NSH}, {0: 8, 1: 8}, [0, 1]
        n = 16 * FX.NSH
        events = []
        o.vmm, _vt, o.vmm_why = self.VM.alloc_arena_fields(
            torch.device("cpu"), n, {"w13": ((2560, 40), torch.int32), "w2": ((160, 320), torch.int32), "c13": ((160, 320), torch.uint8), "c2": ((10, 2560), torch.uint8)},
            lambda s: events.append(s), tensor_of=lambda f, off, nb, dt, sh: torch.zeros(sh, dtype=dt))
        self.assertIsNotNone(o.vmm, o.vmm_why)
        if o.vmm.ledger is not None:
            o.vmm.ledger.zero = None
        return o, events

    def test_one_event_for_the_block_and_the_same_physical_bytes_as_per_slot_claims(self):
        a, ev_a = self._x()
        b, ev_b = self._x()
        base = self.drv.physical()
        got_one = sum(a.claim_slot(0, s) for s in (0, 1, 2, 4))
        phys_one = self.drv.physical() - base
        n_ev_one = sum(1 for s in ev_a if "ev=land" in s)
        got_blk = b.claim_slots(0, [0, 1, 2, 4])
        n_ev_blk = sum(1 for s in ev_b if "ev=land" in s)
        self.assertEqual(got_one, got_blk)
        self.assertEqual(self.drv.physical() - base, 2 * phys_one)                          # the second arena backed the same bytes again
        self.assertEqual(n_ev_one, 4)
        self.assertEqual(n_ev_blk, 1)
        self.assertEqual(b.vmm.ledger.experts_bytes(), a.vmm.ledger.experts_bytes())
        self.assertEqual(dict(b.vmm.ledger.ref), dict(a.vmm.ledger.ref))                 # reference counts PER SLOT, identical
        # a release of two of those slots counts down exactly as it does for per-slot claims
        self.assertEqual(a.release_slots(0, [1, 2]), b.release_slots(0, [1, 2]))
        self.assertEqual(dict(b.vmm.ledger.ref), dict(a.vmm.ledger.ref))
        self.assertEqual(b.release_slots(0, [0, 4]), a.release_slots(0, [0, 4]))
        self.assertEqual(b.vmm.ledger.committed_bytes(), a.vmm.ledger.committed_bytes())

    def test_a_refused_backing_rolls_the_whole_group_back(self):
        b, ev = self._x()
        real = b.vmm.arena.commit_span
        calls = {"n": 0}

        def flaky(off, lo, hi):
            calls["n"] += 1
            if calls["n"] > 3:
                raise MemoryError("cuMemCreate: out of memory")
            return real(off, lo, hi)

        b.vmm.arena.commit_span = flaky
        with self.assertRaises(Exception):
            b.claim_slots(0, [0, 1, 2, 3])
        self.assertEqual(b.vmm.ledger.experts_bytes(), 0)
        self.assertEqual(b.vmm.ledger.ref, {})
        self.assertTrue(any("ev=land_nack" in s for s in ev))


# ---- (6) the booking ----------------------------------------------------------------------------------------------------------------------------------------
class TestBooking(unittest.TestCase):
    def test_the_same_figure_in_the_arena_the_plan_and_the_members_own_bill(self):
        from flliper.srt import formhp_plan as fp

        with mock.patch.dict(os.environ, {SW: "1", SWN: "2"}):
            mib = G.land_block_book_mib()
            self.assertAlmostEqual(mib, 2 * (G.LAND_BLOCK_ROW_MIB + G.LAND_BLOCK_TRANSIENT_MIB_PER_EXPERT))
            self.assertAlmostEqual(fp.v100_land_block_mib(), mib)
            self.assertIn(fp.V100_LAND_BLOCK_ITEM, fp.v100_member_posts_mib("v100a", 64))
            self.assertAlmostEqual(fp.v100_member_posts_mib("v100a", 64)[fp.V100_LAND_BLOCK_ITEM], float(int(-(-mib // 1))))
            asg = {0: list(range(8)), 1: list(range(8))}
            pl = FX.vram_plan(asg, decode_ladder=list(range(1, 65)))
            self.assertAlmostEqual(pl["land_block"] / 2**20, mib, delta=0.6)
            self.assertEqual(pl["land_block"], FX.land_block_bytes())
            self.assertIn(pl["land_block"], (pl["total"] - pl["outside"] - sum(pl[k] for k in ("arena", "workspace", "prefill", "decode", "decode_grouped", "xid_named", "ptr_dummy", "tables")),))
        with mock.patch.dict(os.environ, {SW: "0"}):
            self.assertEqual(G.land_block_book_mib(), 0.0)
            self.assertEqual(fp.v100_land_block_mib(), 0.0)
            self.assertNotIn(fp.V100_LAND_BLOCK_ITEM, fp.v100_member_posts_mib("v100a", 64))
            self.assertEqual(FX.vram_plan({0: list(range(8))}, decode_ladder=[1, 2])["land_block"], 0)

    def test_the_plan_scales_with_the_number_of_V100_members_1_2_4_and_none(self):
        """No card count, seat number or card name is built in: the post is booked PER V100 world member (``FLLIPER_FOREIGN_RANKS`` names them), whatever their number (0..n)."""
        import json

        from flliper.srt import formhp_plan as fp
        from flliper.srt import formhp_vram_ledger as vl

        per = float(int(-(-fp.v100_land_block_mib() // 1)))
        self.assertGreater(per, 0.0)
        for n in (0, 1, 2, 4):
            totals = (32607, 20480, 20480) + (16384,) * n
            roles = ("host", "peer", "peer") + ("peer",) * n
            names = ("5090", "3080a", "3080b") + tuple(f"member{i}" for i in range(n))
            with mock.patch.dict(os.environ, {"FLLIPER_FOREIGN_RANKS": json.dumps([{"tp_rank": 3 + i} for i in range(n)]), SW: "1", SWN: "2"}):
                pl = vl.plan_ledger(key=f"k/{n}", totals_mib=totals, user_reserve_mib=(0,) * len(totals), roles=roles, path=None, boot="b", names=names, peer_ladder_rungs=64)
            got = [pl.card(i).side_mib.get(fp.V100_LAND_BLOCK_ITEM, 0) for i in range(len(totals))]
            self.assertEqual(got[:3], [0, 0, 0], got)                           # the 5090 and the 3080s book none
            self.assertEqual(got[3:], [per] * n, got)                           # every V100 member the same figure
            self.assertEqual(sum(got), per * n)                                 # the plan's sum scales with the number of members
        # the arena side has no card list at all: one selftest / claim / block per ingest instance, any number of instances
        a, b, c = (_card(_Ckpt()) for _ in range(3))
        self.assertTrue(all(x.block_why_not() for x in (a, b, c)))             # (no job open: each says so by name, none shares state)

    def _peak_mib(self, n_exp: int) -> float:
        """Peak of the LIVE torch temporaries (CPU allocator events of the profiler: an op's own allocation = ``self_cpu_memory_usage`` of its event, a free = the ``[memory]`` event, in time
        order) while ONE block of ``n_exp`` experts is converted, written and checked. The block buffer (a boot allocation) and the arena are outside the window."""
        ck = _Ckpt()
        with mock.patch.dict(os.environ, {SW: "1", TBLE: "1", SWN: str(n_exp)}), _streams():
            ing = _card(ck)
            pays = [_payload(ck.experts[(0, e)]) for e in range(n_exp + 1)]
            peer = _peer(pays)
            io = _io(ing)
            io.begin_job(1)
            io.land_run(peer, [(n_exp, 0, n_exp, n_exp)])        # warm-up block: the gather tables are built ONCE per card (``warm`` before serving), not part of a block's temporaries
            from torch.profiler import ProfilerActivity, profile

            with profile(activities=[ProfilerActivity.CPU], profile_memory=True) as prof:
                io.land_run(peer, [(k, 0, k, k) for k in range(n_exp)])
            io.end_job(1)
        self.assertEqual(io._split["blocks"], 2)                # the warm-up block + the measured one
        fake = [(ev.time_range.start, ev.time_range.end) for ev in prof.events() if ev.name == "FAKEOP"]
        moves = sorted(((ev.time_range.start, int(ev.cpu_memory_usage if ev.name == "[memory]" else ev.self_cpu_memory_usage)) for ev in prof.events()
                        if not any(a <= ev.time_range.start <= b for a, b in fake)), key=lambda t: t[0])
        live = peak = 0
        for _t, d in moves:
            live += d
            peak = max(peak, live)
        return peak / 2**20

    def test_the_temporaries_of_a_block_stay_under_the_booked_figure(self):
        """The booked MiB per expert is a measured bound: the peak of live temporaries of ONE block of 1 and of 2 experts (what the default G books) against G x the booked figure; and the
        measurement is not blind (a block of 2 holds more than a block of 1)."""
        p1, p2 = self._peak_mib(1), self._peak_mib(2)
        print(f"LAND-BLOCK-TRANSIENT-PEAK block of 1: {p1:.2f} MiB, block of 2: {p2:.2f} MiB of live torch temporaries (booked per expert: {G.LAND_BLOCK_TRANSIENT_MIB_PER_EXPERT} MiB)")
        self.assertGreater(p1, 1.0, "the measurement sees nothing: a dead instrument")
        self.assertGreater(p2, p1)
        self.assertLessEqual(p1, 1 * G.LAND_BLOCK_TRANSIENT_MIB_PER_EXPERT)
        self.assertLessEqual(p2, 2 * G.LAND_BLOCK_TRANSIENT_MIB_PER_EXPERT)

if __name__ == "__main__":
    unittest.main()
