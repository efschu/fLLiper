# SPDX-License-Identifier: Apache-2.0
"""formhp-formstore-1117: CPU-tier experts on their way up take their Marlin fields from the MARLIN FORM COPY
(``form_marlin_stacked`` / ``CascadeSwapDriver._cpu_marlin``) instead of the ggml -> Marlin conversion on the card.

Pinned: (1) the stacked fields + exact scales out of the records equal the fields the records were packed from (bit for bit, every field, the run's
order); (2) a run with ONE expert the store cannot serve converts as a whole (all or nothing per run) and gives the ring slots back; (3) no store = the
conversion, counted; (4) mutant: a store that hands out a neighbour's record is caught by (1)."""
from __future__ import annotations

import os
import sys
import tempfile
import types
import unittest
import zlib

import torch

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_formhp_v100_land_block_1116 as LB  # noqa: E402

G = LB.G
FS = LB._load("formhp_formstore_t1117b", "formhp_formstore.py")
from flliper.srt.layers.moe import formhp_swap_cascade as SC  # noqa: E402

import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def _form_copies_of_before(monkeypatch):
    """formhp-hostram-onecopy-1128 (315): these tests pin the Marlin form copies as the hand-back's source -- the way behind the switch; the default
    (one copy of a CPU-tier expert in host RAM: its CPU row) is pinned by test_formhp_hostram_onecopy_1128."""
    monkeypatch.setenv("FLLIPER_FORMHP_HOSTRAM_ONE_COPY", "0")

NE = 6


def _fields(seed):
    g = torch.Generator().manual_seed(seed)
    codec = G.marlin_codec(LB.H, LB.I)
    out = {}
    for f in codec.fields:
        shape, dt = codec.shapes[f]
        raw = torch.randint(0, 256, (int(torch.tensor(shape).prod()) * torch.empty((), dtype=dt).element_size(),), generator=g, dtype=torch.int64).to(torch.uint8)
        out[f] = raw.view(dt).reshape((1,) + tuple(shape))
    return out, (0.001 + seed * 1e-4, 0.002 + seed * 1e-4)


def _build(path, bad=()):
    codec = G.marlin_codec(LB.H, LB.I)
    nb = int(codec.nbytes)
    table, rb, stride = FS.record_layout({"payload": ((nb,), torch.uint8)})
    hdr = FS.make_header(FS.FORM_MARLIN, {"payload_bytes": nb}, table, rb, stride, 1, NE, "fp")
    fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o644)
    os.ftruncate(fd, int(hdr["data_off"]) + NE * stride)
    FS.write_header(fd, hdr)
    src = {}
    crc = []
    for e in range(NE):
        f, ex = _fields(e)
        buf = torch.zeros(stride, dtype=torch.uint8)
        codec.pack(f, ex, buf[:nb])
        raw = buf.numpy().tobytes()
        crc.append(zlib.crc32(raw[:rb]) & 0xFFFFFFFF)
        os.pwrite(fd, raw, int(hdr["data_off"]) + e * stride)
        src[e] = (f, ex)
    import array

    os.pwrite(fd, array.array("I", crc).tobytes(), int(hdr["crc_off"]))
    hdr["bad"] = [[0, int(e)] for e in bad]
    hdr["complete"] = True
    FS.write_header(fd, hdr)
    os.close(fd)
    st = FS.FormStore(path, 32, form=FS.FORM_MARLIN, geometry={"payload_bytes": nb}, fields=table, fingerprint="fp", readers=2, log=lambda s: None)
    return st, src, codec


class _Mover:
    def __init__(self):
        self.device = torch.device("cpu")
        self.calls = []

    def cpu_to_marlin_stacked(self, rows):
        self.calls.append(len(rows))
        return {"conv": torch.zeros(len(rows))}, torch.zeros(len(rows), 2)


def _driver(store, codec):
    d = SC.CascadeSwapDriver.__new__(SC.CascadeSwapDriver)
    d.form_marlin = store
    d.mailbox = types.SimpleNamespace(codec=codec)
    return d


class TestFormMarlinStacked(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.tmp.name, "m.bin")

    def tearDown(self):
        self.tmp.cleanup()

    def test_fields_equal_the_packed_ones(self):
        st, src, codec = _build(self.path)
        keys = [(0, 4), (0, 1), (0, 3)]
        fields, exact = SC.form_marlin_stacked(st, keys, codec, "cpu")
        for i, (_l, e) in enumerate(keys):
            for f in codec.fields:
                self.assertTrue(torch.equal(fields[f][i].reshape(-1).view(torch.uint8), src[e][0][f].reshape(-1).view(torch.uint8)), (e, f))
            self.assertEqual(tuple(float(x) for x in exact[i]), tuple(torch.tensor(src[e][1], dtype=torch.float32).tolist()))
        self.assertEqual(st.handed_out(), 0, "every ring slot handed back")

    def test_driver_takes_the_form_copy(self):
        st, _src, codec = _build(self.path)
        mv = _Mover()
        f0 = dict(SC.FORM_UP)
        fields, _ex = _driver(st, codec)._cpu_marlin(mv, [None, None], [(0, 0), (0, 2)])
        self.assertEqual(mv.calls, [])
        self.assertIn("w13", fields)
        self.assertEqual(SC.FORM_UP["form"] - f0["form"], 2)

    def test_one_missing_record_converts_the_run(self):
        st, _src, codec = _build(self.path, bad=(2,))
        mv = _Mover()
        f0 = dict(SC.FORM_UP)
        fields, _ex = _driver(st, codec)._cpu_marlin(mv, [None, None, None], [(0, 0), (0, 2), (0, 5)])
        self.assertEqual(mv.calls, [3])
        self.assertIn("conv", fields)
        self.assertEqual(SC.FORM_UP["conv"] - f0["conv"], 3)
        self.assertEqual(st.handed_out(), 0)

    def test_no_store_converts(self):
        codec = G.marlin_codec(LB.H, LB.I)
        mv = _Mover()
        _driver(None, codec)._cpu_marlin(mv, [None], [(0, 1)])
        self.assertEqual(mv.calls, [1])

    def test_mutant_neighbour_record(self):
        st, src, codec = _build(self.path)
        orig = st.get_many
        st.get_many = lambda keys: orig([(l, (e + 1) % NE) for l, e in keys])
        fields, _ex = SC.form_marlin_stacked(st, [(0, 1)], codec, "cpu")
        self.assertFalse(torch.equal(fields["w13"][0].reshape(-1).view(torch.uint8), src[1][0]["w13"].reshape(-1).view(torch.uint8)))


# ------------------------------------------------------------------------------------------------- the home fill FROM BELOW (one path, every card)
import numpy as np  # noqa: E402

T3080, TV16, TV4 = 1, 4, 5


def _fill_world(free=None):
    sc = SC
    sc._srcq_reset_for_tests()
    d = object.__new__(sc.CascadeSwapDriver)
    E = 10
    tier = np.full((1, E), sc.TIER_HOST, np.int8)
    tier[0, 0:2] = T3080
    tier[0, 2:4] = TV16
    tier[0, 4:7] = TV4
    tier[0, 7:10] = sc.TIER_CPU
    slot = np.arange(E, dtype=np.int32).reshape(1, E)
    cpu_row = np.full((1, E), -1, np.int32)
    cpu_row[0, 7:10] = [0, 1, 2]
    heat = np.zeros((1, E))
    heat[0, 6], heat[0, 9], heat[0, 5], heat[0, 8], heat[0, 3] = 90, 80, 70, 60, 50
    d.executor = types.SimpleNamespace(tables=types.SimpleNamespace(tier_of=tier, slot_of=slot, cpu_row=cpu_row), heat=heat, cfg=types.SimpleNamespace(pinned={}))
    d.seat_of_tier = {T3080: 0, TV16: 2, TV4: 3}
    d.external_seats = (2, 3)
    d._spares = lambda l, u: [100 + u]
    fr = free if free is not None else {(0, T3080): 1, (0, TV16): 1, (0, TV4): 1}
    pc = {"order": [T3080, TV16, TV4], "free": dict(fr), "raw": dict(fr), "held": None, "homes_used": set()}
    return d, pc


class _Admit:
    def __init__(self, deny=()):
        self.calls, self.undos, self.deny = [], [], set(deny)

    def __call__(self, seat):
        self.calls.append(seat)
        return seat not in self.deny

    def undo(self, seat):
        self.undos.append(seat)


class TestFillFromBelow(unittest.TestCase):
    def setUp(self):   # formhp-fillbuf-1117: these worlds have ONE free V100 home per layer -- they test the chain, not the buffer row
        self._old_buf = os.environ.get("FLLIPER_FORMHP_FILL_V100_BUFFER_ROWS")
        os.environ["FLLIPER_FORMHP_FILL_V100_BUFFER_ROWS"] = "0"

    def tearDown(self):
        if self._old_buf is None:
            os.environ.pop("FLLIPER_FORMHP_FILL_V100_BUFFER_ROWS", None)
        else:
            os.environ["FLLIPER_FORMHP_FILL_V100_BUFFER_ROWS"] = self._old_buf

    def test_the_v100_buffer_row_stays_free(self):
        os.environ["FLLIPER_FORMHP_FILL_V100_BUFFER_ROWS"] = "1"
        d, pc = _fill_world(free={(0, T3080): 1, (0, TV16): 1, (0, TV4): 2})
        out, _up, _f = self._run(d, pc)
        dst = [m[4] for m in out]
        self.assertEqual(dst.count(TV16), 0, out)   # its one free home is the buffer
        self.assertEqual(dst.count(TV4), 1, out)    # two free: one filled, one buffer
        self.assertEqual(dst.count(T3080), 1, out)  # a 3080 keeps no buffer row

    def _run(self, d, pc, up=None, fill=None):
        out, notes = [], []
        up = up or _Admit()
        fill = fill or _Admit()
        SC.CascadeSwapDriver._ring_fill(d, pc, fill, d.executor.heat, d.executor.cfg.pinned, 1, out, notes, admit_up=up)
        return out, up, fill

    def test_the_chain_fills_each_home_from_a_lower_stage(self):
        d, pc = _fill_world()
        out, up, _fill = self._run(d, pc)
        got = {(m[4], m[1], m[2]) for m in out}
        # 3080 home <- the hottest below it (V100 x4 expert 6, heat 90); V100 x16 home <- the hottest of V100 x4 / CPU left (CPU 9, 80);
        # V100 x4 home <- the CPU only (CPU 8, 60)
        self.assertEqual(got, {(T3080, 6, TV4), (TV16, 9, SC.TIER_CPU), (TV4, 8, SC.TIER_CPU)})
        self.assertEqual(up.calls, [3], "the V100 source books its UP share")
        src = {m[1]: m[3] for m in out}
        self.assertEqual(src[6], 6)          # a V100 source: its live slot
        self.assertEqual(src[9], 2)          # a CPU source: its CPU row

    def test_never_from_the_same_or_a_higher_stage(self):
        d, pc = _fill_world(free={(0, TV4): 2})
        out, _up, _f = self._run(d, pc)
        self.assertTrue(all(m[2] == SC.TIER_CPU for m in out), out)

    def test_refused_destination_gives_the_up_share_back(self):
        d, pc = _fill_world(free={(0, T3080): 1})
        out, up, _f = self._run(d, pc, fill=_Admit(deny={0}))
        self.assertEqual(out, [])
        self.assertEqual(up.undos, [3])

    def _with_cap(self, cap, fn):
        old = os.environ.get("FLLIPER_FORMHP_FILL_BELOW_V100_PER_JOB")
        os.environ["FLLIPER_FORMHP_FILL_BELOW_V100_PER_JOB"] = str(cap)
        try:
            return fn()
        finally:
            if old is None:
                os.environ.pop("FLLIPER_FORMHP_FILL_BELOW_V100_PER_JOB", None)
            else:
                os.environ["FLLIPER_FORMHP_FILL_BELOW_V100_PER_JOB"] = old

    def test_v100_sources_are_capped_per_job(self):
        # formhp-fillcap-1117: P2B2 -- uncapped, every ring job carried dozens of V100 legs and the prefill's room waited for them
        d, pc = _fill_world(free={(0, T3080): 2, (0, TV16): 1, (0, TV4): 1})
        d.executor.heat[0, 5], d.executor.heat[0, 3] = 85, 82   # two V100 experts hotter than every CPU one
        c0 = SC.RING_FILL_BELOW["v100_capped"]
        out, up, _f = self._with_cap(1, lambda: self._run(d, pc))
        v100 = [m for m in out if m[2] != SC.TIER_CPU]
        self.assertEqual(len(v100), 1, out)
        self.assertEqual(len(up.calls), 1, "only the one V100 source books its UP share")
        self.assertGreater(SC.RING_FILL_BELOW["v100_capped"], c0)
        self.assertGreaterEqual(len(out), 3, "the homes the cap leaves are filled from the CPU")

    def test_cap_zero_is_cpu_only(self):
        d, pc = _fill_world()
        out, up, _f = self._with_cap(0, lambda: self._run(d, pc))
        self.assertTrue(out and all(m[2] == SC.TIER_CPU for m in out), out)
        self.assertEqual(up.calls, [])

    def test_mutant_without_the_cap_moves_more_v100(self):
        d, pc = _fill_world(free={(0, T3080): 2, (0, TV16): 1, (0, TV4): 1})
        d.executor.heat[0, 5], d.executor.heat[0, 3] = 85, 82   # two V100 experts hotter than every CPU one
        out, _up, _f = self._with_cap(99, lambda: self._run(d, pc))
        self.assertGreater(len([m for m in out if m[2] != SC.TIER_CPU]), 1, "the cap is what limits it")

    def _with_seat_wait(self, waiting, fn):
        vh = types.SimpleNamespace(BOSS=types.SimpleNamespace(seat_waiting=lambda: waiting), boss_on=lambda: True)
        old = sys.modules.get("flliper.srt.formhp_vram_haus")
        sys.modules["flliper.srt.formhp_vram_haus"] = vh
        try:
            return fn()
        finally:
            if old is None:
                sys.modules.pop("flliper.srt.formhp_vram_haus", None)
            else:
                sys.modules["flliper.srt.formhp_vram_haus"] = old

    def test_a_waiting_seat_stops_the_v100_ascent(self):
        # formhp-fillseat-1117: P2B3 bs8 phase -- 44x "8 seats wanted, 2 granted"; the 5090 must step down into the partners' free homes
        d, pc = _fill_world()
        c0 = SC.RING_FILL_BELOW["seat_wait"]
        out, up, _f = self._with_seat_wait(True, lambda: self._run(d, pc))
        self.assertTrue(out and all(m[2] == SC.TIER_CPU for m in out), out)
        self.assertEqual(up.calls, [])
        self.assertEqual(SC.RING_FILL_BELOW["seat_wait"], c0 + 1)

    def test_no_waiting_seat_fills_from_below(self):
        d, pc = _fill_world()
        out, up, _f = self._with_seat_wait(False, lambda: self._run(d, pc))
        self.assertTrue(any(m[2] != SC.TIER_CPU for m in out), out)

    def test_lent_experts_stay_the_handbacks_both_fills(self):
        # formhp-fillbeside-1117: P2B5 -- the lend ledger never empty under load, fill_runs=0, 436 CPU experts with soll 0
        for below in ("1", "0"):
            d, pc = _fill_world()
            old = os.environ.get("FLLIPER_FORMHP_FILL_FROM_BELOW")
            os.environ["FLLIPER_FORMHP_FILL_FROM_BELOW"] = below
            try:
                out, fill = [], _Admit()
                SC.CascadeSwapDriver._ring_fill(d, pc, fill, d.executor.heat, d.executor.cfg.pinned, 1, out, [], admit_up=_Admit(),
                                                lent_skip={0: frozenset({9})})
            finally:
                if old is None:
                    os.environ.pop("FLLIPER_FORMHP_FILL_FROM_BELOW", None)
                else:
                    os.environ["FLLIPER_FORMHP_FILL_FROM_BELOW"] = old
            moved = {m[1] for m in out}
            self.assertNotIn(9, moved, (below, out))      # lent: the hand-back brings it
            self.assertTrue(moved & {7, 8}, (below, out))  # the other CPU experts climb

    def test_the_gate_fills_beside_an_open_lend(self):
        d, pc = _fill_world()
        d.lent_any = lambda: True
        d.lent_keys = lambda: {0: frozenset({9})}
        self.assertEqual(SC._ring_lent_keys(d), {0: frozenset({9})})
        self.assertTrue(SC.fill_beside_lend_on())
        old = os.environ.get("FLLIPER_FORMHP_FILL_BESIDE_LEND")
        os.environ["FLLIPER_FORMHP_FILL_BESIDE_LEND"] = "0"
        try:
            self.assertFalse(SC.fill_beside_lend_on())
        finally:
            if old is None:
                os.environ.pop("FLLIPER_FORMHP_FILL_BESIDE_LEND", None)
            else:
                os.environ["FLLIPER_FORMHP_FILL_BESIDE_LEND"] = old

    def test_switch_off_is_the_cpu_only_fill(self):
        d, pc = _fill_world()
        old = os.environ.get("FLLIPER_FORMHP_FILL_FROM_BELOW")
        os.environ["FLLIPER_FORMHP_FILL_FROM_BELOW"] = "0"
        try:
            out, _up, _f = self._run(d, pc)
        finally:
            if old is None:
                os.environ.pop("FLLIPER_FORMHP_FILL_FROM_BELOW", None)
            else:
                os.environ["FLLIPER_FORMHP_FILL_FROM_BELOW"] = old
        self.assertTrue(out and all(m[2] == SC.TIER_CPU for m in out))


if __name__ == "__main__":
    unittest.main()


# ------------------------------------------------------------------------------------------------- formhp-formmail-1117: record -> mailbox, no 5090 staging asked
class TestFormMailStageAsk(unittest.TestCase):
    def _drv(self, store):
        d = object.__new__(SC.CascadeSwapDriver)
        d.form_marlin = store
        d._shadow_home_mib = lambda: 2.0
        d._stage_cap_mib = lambda: 0.0
        return d

    def _job(self):
        return types.SimpleNamespace(down=[(2, 0, 1, 5, SC.TIER_CPU, 3), (2, 1, 1, 6, SC.TIER_CPU, 4), (0, 2, 1, 7, SC.TIER_HOST, 9)],
                                     bdown=[], up=[], bup=[], local=[], dev_land=[])

    def test_cpu_sourced_down_items_ask_no_staging(self):
        self.assertEqual(self._drv(object())._stage_ask_mib(self._job()), 2.0)   # only the host-sourced item

    def test_without_a_store_they_ask_as_before(self):
        self.assertEqual(self._drv(None)._stage_ask_mib(self._job()), 6.0)

    def test_switch_off_asks_as_before(self):
        old = os.environ.get("FLLIPER_FORMHP_FORM_MAIL_DIRECT")
        os.environ["FLLIPER_FORMHP_FORM_MAIL_DIRECT"] = "0"
        try:
            self.assertEqual(self._drv(object())._stage_ask_mib(self._job()), 6.0)
        finally:
            if old is None:
                os.environ.pop("FLLIPER_FORMHP_FORM_MAIL_DIRECT", None)
            else:
                os.environ["FLLIPER_FORMHP_FORM_MAIL_DIRECT"] = old


class TestFormMailUnits(unittest.TestCase):
    """formhp-formmail-1117 P2B8 (FORMHP-SWAP DISABLED: NameError 'cpu_form_mail'): the dispatch in ``_stage_down_units`` RUNS the record unit for every
    CPU-sourced DOWN item when a form store stands -- executed here, not only planned."""

    def _drv(self, store):
        d = object.__new__(SC.CascadeSwapDriver)
        d.form_marlin = store
        d.store = types.SimpleNamespace(host=types.SimpleNamespace(blocks={}), cpu={}, mover=types.SimpleNamespace())
        d.mailbox = types.SimpleNamespace(bar=None)
        d.settings = types.SimpleNamespace(cpu_bulk=False)
        d.external_seats = (2, 3)
        d._batches = lambda xs: [xs]
        d._timed = lambda route, est, fn, job, *a, **k: fn
        return d

    def _run(self, store):
        d = self._drv(store)
        job = types.SimpleNamespace(id=7, flip=True, down=[(2, 0, 1, 5, SC.TIER_CPU, 3), (3, 1, 1, 6, SC.TIER_CPU, 4)], local=[], bdown=[], up=[], bup=[],
                                    path={}, vseats=None)
        cpu_to_mail = list(job.down)
        lanes, calls = {}, {"form": [], "bundle": [], "mail": []}
        SC.CascadeSwapDriver._stage_down_units(
            d, job, lanes, [], cpu_to_mail, [], {}, lambda r: 0, lambda r: calls["mail"].append(r) or 0, lambda b: 0, lambda b: 0, None,
            cpu_bundle=lambda b: calls["bundle"].append(b) or 0, cpu_form_mail=lambda r: calls["form"].append(r) or 0)
        for units in lanes.values():
            for u in units:
                u()
        return calls

    def test_the_record_unit_runs_for_every_cpu_item(self):
        calls = self._run(object())
        self.assertEqual(sorted(it[0] for r in calls["form"] for it in r), [2, 3])
        self.assertEqual(calls["bundle"], [])

    def test_without_a_store_the_bundle_runs(self):
        calls = self._run(None)
        self.assertEqual(calls["form"], [])
        self.assertTrue(calls["bundle"] or calls["mail"])


class TestRingTakeTrim(unittest.TestCase):
    """formhp-ringtrim-1117 (P2B9: "aux ring moves refused at the take (layer 46: 3:6 is no free home now)" dropped rings of hundreds of moves): the take keeps
    the layers whose moves still pass."""

    def _drv(self, free):
        d = object.__new__(SC.CascadeSwapDriver)
        d.seat_of_tier = {T3080: 0, TV16: 2, TV4: 3}
        d.seats_off = ()
        d._spares = lambda l, t: list(free.get((l, t), ()))
        d._v100_held = lambda l, t: False
        d.executor = types.SimpleNamespace(cfg=types.SimpleNamespace(tier_class=None))
        d.external_seats = (2, 3)
        return d

    def test_only_the_failing_layer_is_dropped(self):
        d = self._drv({(0, TV4): [10, 11], (1, TV4): [20], (2, TV4): [30]})
        moves = [(0, 7, SC.TIER_CPU, 0, TV4, 10), (0, 8, SC.TIER_CPU, 1, TV4, 11), (1, 9, SC.TIER_CPU, 2, TV4, 99), (2, 5, SC.TIER_CPU, 3, TV4, 30)]
        self.assertIsNotNone(SC.CascadeSwapDriver._aux_check_moves(d, moves))   # the old take: the WHOLE ring refused
        kept, bad = SC.CascadeSwapDriver._aux_ring_trim(d, moves)
        self.assertEqual(bad, [1])
        self.assertEqual([m[1] for m in kept], [7, 8, 5])

    def test_all_good_keeps_all(self):
        d = self._drv({(0, TV4): [10]})
        kept, bad = SC.CascadeSwapDriver._aux_ring_trim(d, [(0, 7, SC.TIER_CPU, 0, TV4, 10)])
        self.assertEqual((len(kept), bad), (1, []))

    def test_switch(self):
        self.assertTrue(SC.ring_take_trim_on())


class TestOwedToChain(unittest.TestCase):
    """formhp-owedchain-1117: only an OPEN hand-back owns its lent experts; a closed one's owed rest is the fill's ({}); unwired / unreadable = None (old gate)."""

    def test_unwired_is_none(self):
        d = object.__new__(SC.CascadeSwapDriver)
        self.assertIsNone(SC._ring_lent_keys(d))

    def test_empty_ownership_is_an_empty_dict(self):
        d = object.__new__(SC.CascadeSwapDriver)
        d.lent_keys = lambda: {}
        self.assertEqual(SC._ring_lent_keys(d), {})

    def test_the_kv_elastic_switch(self):
        from flliper.srt import formhp_kv_elastic as KE
        self.assertTrue(KE.owed_to_chain_on())


class TestHandbackForm(unittest.TestCase):
    """formhp-formfill-hb-1117: the hand-back's fill batch takes the form copy through the cascade driver's _cpu_marlin; no driver / no store -> the conversion."""

    def _ex(self, drv):
        from flliper.srt import formhp_kv_elastic as KE
        ex = object.__new__(KE.HostKvElastic)
        ex.store = types.SimpleNamespace(cpu={0: {3: "row3", 4: "row4"}})
        if drv is not None:
            ex.v100_room = drv
        return ex

    def test_the_driver_form_path_is_used(self):
        seen = {}
        drv = types.SimpleNamespace(form_marlin=object(), _cpu_marlin=lambda mv, rows, keys: seen.setdefault("k", (rows, keys)) and ({"w13": 1}, 2))
        mv = _Mover()
        out = self._ex(drv)._fill_marlin(mv, 0, [(7, 3, 0), (9, 4, 1)])
        self.assertEqual(seen["k"], (["row3", "row4"], [(0, 7), (0, 9)]))
        self.assertEqual(mv.calls, [])
        self.assertEqual(out[0], {"w13": 1})

    def test_without_a_driver_the_mover_converts(self):
        mv = _Mover()
        self._ex(None)._fill_marlin(mv, 0, [(7, 3, 0)])
        self.assertEqual(mv.calls, [1])


class TestFormDirect(unittest.TestCase):
    """formhp-formdirect-1117: form_land_rows lands the records straight into the host slots -- byte-equal to form_marlin_stacked + block_write_rows (every field,
    the sidecar exact scales), the ring slots given back; a field that does not match the record layout -> None, nothing written."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.tmp.name, "m.bin")

    def tearDown(self):
        self.tmp.cleanup()

    @staticmethod
    def _block(codec, slots=8):
        b = types.SimpleNamespace()
        for f in codec.fields:
            shape, dt = codec.shapes[f]
            setattr(b, f, torch.zeros((slots,) + tuple(shape), dtype=dt))
        b.gs13_f32 = torch.full((slots,), 7.0)
        b.gs2_f32 = torch.full((slots,), 9.0)
        b.fields = lambda: tuple(codec.fields)
        return b

    def test_equal_to_the_stacked_path(self):
        st, _src, codec = _build(self.path)
        keys, addrs = [(0, 4), (0, 1), (0, 3)], [5, 0, 2]
        a, b = self._block(codec), self._block(codec)
        n = SC.form_land_rows(st, a, addrs, keys, codec)
        self.assertEqual(n, 3 * sum(int(codec.offsets[f][1]) for f in codec.fields))
        fields, exact = SC.form_marlin_stacked(st, keys, codec, "cpu")
        self.assertTrue(SC.block_write_rows(b, addrs, fields, exact))
        for f in list(codec.fields) + ["gs13_f32", "gs2_f32"]:
            self.assertTrue(torch.equal(getattr(a, f).view(torch.uint8) if getattr(a, f).dtype != torch.float32 else getattr(a, f),
                                        getattr(b, f).view(torch.uint8) if getattr(b, f).dtype != torch.float32 else getattr(b, f)), f)
        self.assertEqual(st.handed_out(), 0, "every ring slot handed back")

    def test_layout_mismatch_writes_nothing(self):
        st, _src, codec = _build(self.path)
        a = self._block(codec)
        f0 = codec.fields[0]
        setattr(a, f0, torch.zeros((8, 3), dtype=torch.uint8))   # a slot of another size than the record's field
        self.assertIsNone(SC.form_land_rows(st, a, [0], [(0, 1)], codec))
        self.assertEqual(float(a.gs13_f32[0]), 7.0)

    def test_switch(self):
        self.assertTrue(SC.form_direct_on())
        os.environ["FLLIPER_FORMHP_FORM_DIRECT"] = "0"
        try:
            self.assertFalse(SC.form_direct_on())
        finally:
            del os.environ["FLLIPER_FORMHP_FORM_DIRECT"]
