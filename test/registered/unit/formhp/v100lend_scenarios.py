# SPDX-License-Identifier: Apache-2.0
"""Scenarios of the v100lend-peer-1110 tests: plain functions over the MODULES under test (``KV`` = kv_vmm_backing, ``PR`` = formhp_peer_rows, ``ING`` = formhp_arena_1cat), so the
SAME scenario runs on the real modules (test_formhp_v100lend_lend_1110) and on a mutant copy of one of them (test_formhp_v100lend_mutants_1110: it must raise AssertionError).
Not a test file."""

import ast
import os
import random
import types
from unittest import mock

import numpy as np

from v100lend_fakes import G, MIB, FakeDriver, _fake_torch

NSH = 4
CAP = 40
PER_SUB = {"w13": 64 << 10, "w2": 32 << 10}      # bytes of one sub-row per VMM field (a toy V100: an expert = 4 x 96 KiB)
TIER = 4


class patched:
    """``with patched(KV) as drv``: the driver / torch of ``kv_vmm_backing`` replaced by the fakes."""

    def __init__(self, KV, drv=None):
        self.KV, self.drv = KV, drv or FakeDriver()

    def __enter__(self):
        self.p = mock.patch.multiple(self.KV, _driver=lambda: self.drv, torch=_fake_torch())
        self.p.start()
        return self.drv

    def __exit__(self, *a):
        self.p.stop()
        return False


class Mini:
    """A toy V100: ``layers`` layers of ``cap`` expert slots on one VMM region per field (the layout of the NVFP4 arena: layer L at sub-row ``L x cap x NSH``), a real
    ``KvVmmArena`` (with the replacement page) over the fake driver, the real ``ReleaseBackend`` / ``ReleaseLend`` and a bare ``V100Ingest`` slot table. ``n_live`` experts per
    layer are LIVE (slots 0 .. n_live-1), the rest FREE."""

    def __init__(self, KV, PR, ING, drv, layers=3, cap=CAP, n_live=0, per_sub=None, retain=False):
        self.KV, self.PR, self.ING, self.drv = KV, PR, ING, drv
        self.per = dict(per_sub or PER_SUB)
        self.layers_n, self.cap = layers, cap
        sizes = {f: layers * cap * NSH * p for f, p in self.per.items()}
        self.offsets, o = {}, 0
        for f, n in sizes.items():
            self.offsets[f] = o
            o += -(-n // G) * G
        self.arena = KV.KvVmmArena(0, reserve_bytes=o, commit_chunk_bytes=1, retain_handles=retain, with_pool=False, sink=True)
        for f, n in sizes.items():
            self.arena.commit_range(self.offsets[f], n)
        self.base = self.arena.base
        self.rows = {L: {f: (self.base + self.offsets[f] + L * cap * NSH * p, NSH * p, cap) for f, p in self.per.items()} for L in range(layers)}
        self.backend = PR.ReleaseBackend(self.arena, {f: (self.base + self.offsets[f], self.offsets[f], sizes[f]) for f in sizes})
        ing = object.__new__(ING.V100Ingest)
        ing.cap = {L: cap for L in range(layers)}
        ing.owner = {L: np.arange(cap, dtype=np.int32) for L in range(layers)}
        ing.state = {L: np.array([ING.LIVE] * n_live + [ING.FREE] * (cap - n_live), dtype=np.int8) for L in range(layers)}
        for L in range(layers):
            ing.owner[L][n_live:] = -1
        ing.E, ing.dev = 512, "cpu"
        self.ing = ing
        self.lines = []
        self.layer_info = {L: (L * cap * NSH, cap) for L in range(layers)}
        self.lend = PR.ReleaseLend(self.backend, {L: (0, PR.SimpleLayout(r)) for L, r in self.rows.items()}, TIER, ing, layers=self.layer_info, nsh=NSH,
                                   per_sub_vmm=self.per, logf=self.lines.append)

    def cells(self, kept_by_layer, tier=TIER):
        return self.PR.rows_cells(tier, kept_by_layer)

    def lend_job(self, k=1):
        return self.PR.OP_LEND | (k << 2)

    def return_job(self, k=1):
        return self.PR.OP_RETURN | (k << 2)

    def covered(self):
        """Every granule of every field is mapped (real memory or the replacement page)."""
        return all(self.drv.mapped(self.base + self.offsets[f] + i * G) is not None
                   for f, p in self.per.items() for i in range(-(-(self.layers_n * self.cap * NSH * p) // G)))

    def predicted(self, kept_by_layer):
        return self.PR.plan_yield(self.layer_info, kept_by_layer, NSH, self.per, G)


# ---------------------------------------------------------------------------------------------------------------------------------------------
# scenarios (each raises AssertionError when the property is violated)
# ---------------------------------------------------------------------------------------------------------------------------------------------
def scn_roundtrip_and_prediction(KV, PR, ING, seed=7, cases=25):
    """Predicted yield == bytes really un-mapped, for random tails; RETURN gives every handle back; the VA never changes (Adressaenderung unter Graph); nothing ever un-mapped (Streuzugriff)."""
    rnd = random.Random(seed)
    with patched(KV) as drv:
        m = Mini(KV, PR, ING, drv)
        h0, p0, mp0, rs0 = len(drv.handles), drv.physical(), len(drv.maps), dict(drv.reserved)
        rows0 = {L: dict(r) for L, r in m.rows.items()}
        for _ in range(cases):
            kept = {L: rnd.randint(0, 20) for L in range(m.layers_n)}
            res = m.lend.apply(m.cells(kept), m.lend_job())
            assert res.nack is None, res.nack
            want = m.predicted(kept)
            assert m.arena.sunk_bytes == want, (kept, m.arena.sunk_bytes, want)
            assert int(round(res.released_mib * MIB)) == want
            assert drv.physical() == p0 - want, "NVML-free must rise by exactly the predicted yield"
            assert m.covered(), "a VA chunk was left un-mapped"
            assert m.lend.status()["lend_state"] == "lent"
            res = m.lend.apply(m.cells(kept), m.return_job())
            assert res.nack is None, res.nack
            assert (len(drv.handles), drv.physical(), len(drv.maps)) == (h0, p0, mp0), "a handle / mapping stayed after RETURN (Leck nach Episode)"
            assert m.arena.sunk_bytes == 0 and m.lend.lent == {} and m.lend.state == "idle"
            assert set(drv.reserved) == set(rs0), "a VA was reserved or freed during the operation"
            assert all(int(s) in (ING.FREE, ING.LIVE) for L in m.ing.state for s in m.ing.state[L]), "a slot stayed LENT after RETURN"
        assert m.rows == rows0 and m.arena.base == m.base
        return m


def scn_sink_covers_every_chunk(KV, PR, ING):
    with patched(KV) as drv:
        m = Mini(KV, PR, ING, drv)
        res = m.lend.apply(m.cells({0: 0, 1: 5, 2: 20}), m.lend_job())
        assert res.nack is None and m.arena.sunk_bytes > 0
        assert m.covered(), "every VA chunk must stay mapped (real memory or the replacement page)"


def scn_physical_memory_is_given_back(KV, PR, ING):
    with patched(KV) as drv:
        m = Mini(KV, PR, ING, drv)
        p0 = drv.physical()
        m.lend.apply(m.cells({0: 0, 1: 0, 2: 0}), m.lend_job())
        assert drv.physical() < p0 - 3 * MIB, "the lent chunks must be released to the driver (NVML-free rises)"


def scn_no_address_free(KV, PR, ING):
    with patched(KV) as drv:
        m = Mini(KV, PR, ING, drv)
        reserved0 = dict(drv.reserved)
        m.lend.apply(m.cells({0: 3}), m.lend_job())
        m.lend.apply(m.cells({0: 3}), m.return_job())
        assert drv.reserved == reserved0 and not drv.log_of("cuMemAddressFree"), "an episode must never free / re-reserve address space"


def scn_return_is_complete(KV, PR, ING):
    with patched(KV) as drv:
        m = Mini(KV, PR, ING, drv)
        h0 = len(drv.handles)
        m.lend.apply(m.cells({0: 2, 1: 2, 2: 2}), m.lend_job())
        res = m.lend.apply(m.cells({0: 2, 1: 2, 2: 2}), m.return_job())
        assert res.nack is None and len(drv.handles) == h0 and m.arena.sunk_bytes == 0, "RETURN must map every chunk again"


def scn_live_expert_in_tail_is_a_nack(KV, PR, ING):
    with patched(KV) as drv:
        m = Mini(KV, PR, ING, drv, n_live=30)
        res = m.lend.apply(m.cells({1: 25}), m.lend_job())
        assert res.nack is not None and "expert 25 lives in local slot 25" in res.nack, res.nack
        assert res.detail == (1, 25, 25, 25)
        assert m.arena.sunk_bytes == 0 and m.lend.state == "idle" and not any(int(s) == ING.LENT for L in m.ing.state for s in m.ing.state[L])


def scn_landed_slot_in_tail_is_slot_state(KV, PR, ING):
    with patched(KV) as drv:
        m = Mini(KV, PR, ING, drv, n_live=10)
        m.ing.state[2][33] = ING.LANDED
        m.ing.owner[2][33] = 101
        res = m.lend.apply(m.cells({2: 30}), m.lend_job())
        assert res.nack is not None and res.detail == (2, PR.NACK_SLOT_STATE, 33, ING.LANDED), res
        assert m.arena.sunk_bytes == 0


def scn_boot_ban_only_for_the_boot_codes(KV, PR, ING):
    for c in (0xF001, 0xF002, 0xF004):
        assert PR.is_boot_code(c), hex(c)
    for c in (0xF003, 0xF010, 0xF011, 0xF012, 0xF013, 0xF014, 0xF015, 0xF020, 0xF021, 0, 25, 511):
        assert not PR.is_boot_code(c), f"{c:#x} must be an episode's refusal, never a boot ban"
    with patched(KV) as drv:
        m = Mini(KV, PR, ING, drv)
        res = m.lend.apply(m.cells({9: 3}), m.lend_job())             # a layer the geometry does not know
        assert res.detail[1] == PR.NACK_LAYER_UNKNOWN and PR.is_boot_code(res.detail[1])
        res = m.lend.apply(PR.rows_cells(TIER, {0: 3}, {0: 2}), m.lend_job())   # dense rows
        assert res.detail[1] == PR.NACK_DENSE_ROWS and not PR.is_boot_code(res.detail[1])
        m.ing.state[0][35] = ING.LIVE
        m.ing.owner[0][35] = 35
        res = m.lend.apply(m.cells({0: 30}), m.lend_job())
        assert res.detail[1] == 35 and not PR.is_boot_code(res.detail[1]), "an expert id is an episode's code"


def scn_decommit_failure_rolls_back(KV, PR, ING):
    # page by page: a run the driver refuses goes page by page, and then nothing fails here (test_formhp_vmm_back_runs_1229)
    with mock.patch.dict(os.environ, {"FLLIPER_FORMHP_VMM_BACK_RUNS": "0"}), patched(KV) as drv:
        m = Mini(KV, PR, ING, drv)
        h0, p0 = len(drv.handles), drv.physical()
        drv.fail_on("cuMemMap", 4)
        res = m.lend.apply(m.cells({0: 0, 1: 0, 2: 0}), m.lend_job())
        assert res.nack is not None and res.detail[1] == PR.NACK_DECOMMIT_FAILED and not PR.is_boot_code(res.detail[1]), res
        assert res.detail[3] == 1, "the CUDA code (INVALID_VALUE = 1) rides in b"
        assert m.covered() and len(drv.handles) == h0 and drv.physical() == p0 and m.arena.sunk_bytes == 0
        assert m.lend.state == "idle" and m.lend.lent == {}
        assert all(int(s) in (ING.FREE, ING.LIVE) for L in m.ing.state for s in m.ing.state[L]), "the slots marked LENT are FREE again"


def scn_reback_oom_keeps_the_rest_lent(KV, PR, ING):
    with patched(KV) as drv:
        m = Mini(KV, PR, ING, drv)
        m.lend.apply(m.cells({0: 0, 1: 0, 2: 0}), m.lend_job())
        sunk = m.arena.sunk_bytes
        drv.oom_after_creates = drv.creates + 3                       # the decode side took the memory meanwhile: the third re-create fails
        res = m.lend.apply(m.cells({0: 0, 1: 0, 2: 0}), m.return_job())
        assert res.nack is not None and res.detail[1] == PR.NACK_REBACK_OOM and res.detail[3] >= 0 and not PR.is_boot_code(res.detail[1]), res
        assert m.lend.state == "lent" and m.lend.lent, "the layers that could not come back stay lent"
        assert m.covered() and 0 < m.arena.sunk_bytes < sunk, "some chunks came back, the rest is still under the replacement page"
        assert set(m.lend.lent) == {0, 1, 2} and all(any(int(s) == ING.LENT for s in m.ing.state[L]) for L in (0, 1, 2)), "no slot is freed before its layer is back"
        drv.oom_after_creates = None
        res = m.lend.apply(m.cells({0: 0, 1: 0, 2: 0}), m.return_job())
        assert res.nack is None and m.arena.sunk_bytes == 0 and m.lend.lent == {} and m.lend.state == "idle"
        assert all(int(s) in (ING.FREE, ING.LIVE) for L in m.ing.state for s in m.ing.state[L])


def scn_lent_slots_take_no_land_and_hold_no_expert(KV, PR, ING):
    with patched(KV) as drv:
        m = Mini(KV, PR, ING, drv, n_live=10)
        m.lend.apply(m.cells({0: 12}), m.lend_job())
        lent = [l for l in range(CAP) if int(m.ing.state[0][l]) == ING.LENT]
        assert lent == list(range(12, CAP))
        assert m.ing.free_slots(0) == [10, 11], "a LENT slot is never offered to a LAND"
        assert m.ing.holds(0) == list(range(10)) and -1 not in m.ing.holds(0)
        try:
            m.ing.ingest_native(0, 400, {}, slot=15)
        except ING.V100IngestError as exc:
            assert "LENT" in str(exc), str(exc)
        else:
            raise AssertionError("a LAND into a LENT slot must be refused by name")


def scn_no_flliper_import(src_text):
    for node in ast.walk(ast.parse(src_text)):
        if isinstance(node, ast.ImportFrom) and node.level == 0 and (node.module or "").split(".")[0] == "flliper":
            raise AssertionError(f"absolute flliper import at line {node.lineno}")
        if isinstance(node, ast.Import) and any(a.name.split(".")[0] == "flliper" for a in node.names):
            raise AssertionError(f"flliper import at line {node.lineno}")


def scn_vmmfields_release_physical(VM, KV):
    """The V100 arena's carrier must hand un-mapped chunks to the driver (retain_handles=False): a parked handle would make a lend worth 0 MiB of NVML-free."""
    import torch
    with patched(KV) as drv:
        bufs = {}

        def tensor_of(field, off, nb, dtype, shape):
            buf = bufs.setdefault(field, torch.zeros(1 << 22, dtype=torch.uint8))
            return buf[off:off + nb].view(dtype).view(tuple(shape))

        vf = VM.VmmFields(torch.device("cpu"), {"w13": 8 * G}, kv=KV, tensor_of=tensor_of, log=lambda s: None, demand=False)     # the release backend of the v2 arena (a demand arena commits nothing at the boot)
        p0 = drv.physical()
        assert vf.arena.decommit_span(vf.offsets["w13"], 2 * G, 8 * G) == 6 * G
        assert drv.physical() == p0 - 6 * G, "the lent chunks were parked, not released: NVML-free would not rise"
