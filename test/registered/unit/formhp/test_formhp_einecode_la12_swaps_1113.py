# SPDX-License-Identifier: Apache-2.0
"""formhp-einecode LA12 (plan E9; CPU only): the V100 member takes the heat swaps as a RANK -- PeerSwapData over its arena behind the card profile's hook, the V100's COMMIT steps as
``PeerControl.commit_hooks`` (R3b port), the row -> id table the graphs read refreshed IN PLACE.

What stays UNTESTED here (no card): the real V100Ingest kernels (warm / selftest / sync_g2l / release on sm70), the driver stream, the ordering of a COMMIT copy against the captured rounds.
"""
from __future__ import annotations

import os
import types
from types import SimpleNamespace

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import pytest
import torch

from flliper.srt import formhp_card_profile as cp
from flliper.srt import formhp_construct as fc
from flliper.srt.layers.moe import formhp_onecat_tier as ot
from flliper.srt.layers.moe.formhp_control import FormhpControlError
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="base-a-test-cpu")


# ---------------------------------------------------------------------------------------------------------------- the switch
def test_member_swaps_are_on_by_default_and_the_la11_state_is_the_named_switch():
    assert ot.member_swaps_on({}) is True
    for off in ("0", "false", "off", "no"):
        assert ot.member_swaps_on({ot.SWAPS_ENV: off}) is False
    assert ot.member_swaps_on({ot.SWAPS_ENV: "1"}) is True


# ---------------------------------------------------------------------------------------------------------------- refresh_ids: in place
class _Lib:
    def __init__(self, rows):
        self.experts = {i: list(range(n)) for i, n in enumerate(rows)}
        self.dev = torch.device("cpu")


def test_refresh_ids_rewrites_the_table_the_graphs_read_in_place():
    ad = ot.OneCatTierExperts(_Lib([4, 3]), decode_max_tokens=8)
    t0 = ad._id_table[0]
    ptr = t0.data_ptr()
    ad.refresh_ids([0], {0: np.array([7, 1, -1, 5], np.int32)})
    assert ad._id_table[0] is t0 and t0.data_ptr() == ptr, "the same tensor, the same address (a captured graph baked it)"
    assert t0.tolist() == [7, 1, -1, 5]
    assert ad._id_table[1].tolist() == [0, 1, 2], "a layer not named stays as it was"
    slots = torch.tensor([[3, 2, 0, -1]], dtype=torch.int32)
    assert ad.ids_of(0, slots).tolist() == [[5, -1, 7, -1]], "host slots translate through the NEW table; a free row (-1) stays foreign"


def test_refresh_ids_pads_a_shorter_owner_and_refuses_an_owned_row_beyond_the_table():
    ad = ot.OneCatTierExperts(_Lib([4]), decode_max_tokens=8)
    ad.refresh_ids([0], {0: np.array([9, 8], np.int32)})
    assert ad._id_table[0].tolist() == [9, 8, -1, -1]
    ad.refresh_ids([0], {0: np.array([9, 8, -1, -1, -1, -1], np.int32)})   # free rows beyond the table are fine
    with pytest.raises(ot.OneCatTierError, match="owns an expert in row >= 4"):
        ad.refresh_ids([0], {0: np.array([1, 2, 3, 4, 5], np.int32)})


# ---------------------------------------------------------------------------------------------------------------- the commit hooks
class _TMap:
    def __init__(self, tier_of):
        self.tier_of = torch.tensor(tier_of, dtype=torch.uint8)
        self.slot_of = torch.zeros_like(self.tier_of, dtype=torch.int16)
        self.cpu_row = torch.full(self.tier_of.shape, -1, dtype=torch.int32)
        self.num_layers, self.num_experts = self.tier_of.shape


class _Ing:
    dev = torch.device("cpu")

    def __init__(self, held):
        self.owner = {0: np.array(held, np.int32)}
        self.state = {0: np.array([2 if e >= 0 else 0 for e in held], np.int8)}
        self.cap = {0: len(held)}
        self.calls = []

    def local_of(self, L, e):
        w = np.nonzero(self.owner[L] == e)[0]
        return int(w[0]) if len(w) else None

    def sync_g2l(self, layers, tier_of, tier, stream=None):
        self.calls.append(("sync", list(layers), int(tier)))

    def release(self, L, e, stream=None):
        l = self.local_of(L, e)
        self.owner[L][l] = -1
        self.state[L][l] = 0
        self.calls.append(("release", L, e))


class _Data:
    def __init__(self, ing, raises=None):
        self.io = SimpleNamespace(ing=ing)
        self.raises = raises
        self.committed = []

    def commit(self, cells, job):
        if self.raises is not None:
            raise self.raises
        self.committed.append((np.asarray(cells).tolist(), int(job)))
        for L, e, _t, slot, _r in np.asarray(cells).tolist():        # what the real one does: the bytes land in the named row (nemochonk-422b-1223: post_cells asks for them)
            assert self.io.ing.owner[L][slot] == -1
            self.io.ing.owner[L][slot], self.io.ing.state[L][slot] = e, 1


def _hooks(held=(10, 11, 12, -1), tier_of=None, raises=None, tier=4):
    ing = _Ing(list(held))
    tm = _TMap(tier_of if tier_of is not None else [[tier if e in (10, 11, 12) else 1 for e in range(16)]])
    for row, e in enumerate(held):
        if e >= 0:
            tm.slot_of[0, e] = row
    data = _Data(ing, raises)
    ad = ot.OneCatTierExperts(_Lib([4]), decode_max_tokens=8)
    return ot.OneCatCommitHooks(data, ad, tm, tier), ing, data, ad, tm


def _cells(*rows):
    return np.asarray(rows, np.int32).reshape(-1, 5)   # layer, expert, tier, slot, cpu_row


def test_a_commit_that_brings_an_expert_in_commits_its_bytes_and_post_cells_moves_the_tables():
    h, ing, data, ad, tm = _hooks()
    # expert 4 (tier 1) enters this tier (4, the first V100; tier 3 is the CPU tier); expert 11 (held, tier 4) leaves for tier 1
    cells = _cells((0, 4, 4, 3, -1), (0, 11, 1, 0, -1))
    assert h.pre_commit(5, cells, 77) is None
    assert data.committed == [([[0, 4, 4, 3, -1]], 77)], "only the incoming expert the card does not hold goes through PeerSwapData.commit"
    tm.tier_of[0, 4], tm.tier_of[0, 11], tm.slot_of[0, 4] = 4, 1, 3   # what apply_cells does between the two hooks
    h.post_cells(5, cells, 77)
    assert ing.calls == [("sync", [0], 4), ("release", 0, 11)]
    assert ad._id_table[0].tolist() == [10, -1, 12, 4], "the id table follows the arena's owner rows after the release"
    assert h.stats == {"committed_in": 1, "released": 1, "refused": 0}          # nobody of the layer is missing


def test_an_expert_already_held_needs_no_bytes_and_a_commit_without_incoming_never_calls_commit():
    h, ing, data, ad, tm = _hooks(held=(10, 11, 12, 4))
    assert h.pre_commit(1, _cells((0, 4, 4, 3, -1)), 9) is None   # landed by an earlier LAND of the job: a table flip only
    assert data.committed == []


def test_a_refusal_of_the_swap_data_is_the_whole_records_nack_and_a_defect_raises():
    exc = FormhpControlError("slot 2 holds a live expert")
    exc.detail = (0, 4, 4, 3)
    h, ing, data, ad, tm = _hooks(raises=exc)
    got = h.pre_commit(6, _cells((0, 4, 4, 0, -1)), 8)
    assert got is not None and "table record 6 (COMMIT job 8)" in got[0] and got[1] == (0, 4, 4, 3)
    assert h._plan is None and h.stats["refused"] == 1
    h2, *_ = _hooks(raises=RuntimeError("cuda: illegal memory access"))
    with pytest.raises(RuntimeError, match="illegal memory access"):
        h2.pre_commit(6, _cells((0, 4, 4, 0, -1)), 8)


def test_post_cells_without_its_plan_is_a_named_error():
    h, *_ = _hooks()
    with pytest.raises(ot.OneCatTierError, match="post_cells without its pre_commit plan"):
        h.post_cells(3, _cells((0, 4, 4, 0, -1)), 1)


# ---------------------------------------------------------------------------------------------------------------- the data plane build
def test_the_swap_data_plane_is_built_in_the_order_of_the_v100_peer_with_the_profile_hook():
    order = []

    class Ing:
        def __init__(self, lib, log=None):
            order.append("ingest")

        def warm(self):
            order.append("warm")

        def selftest(self, buf_down=None, buf_up=None, stream=None):
            order.append(("selftest", int(buf_down.numel()), int(buf_up.numel()), stream))

    class Prof:
        name = "sm70"

        def arena_io(self, **kw):
            order.append(("arena_io", kw["mb_mode"], kw["fmt"], kw["stream"], kw["errors"]))
            return SimpleNamespace(ing=kw["ingest"])

    class SD:
        def __init__(self, mb, arenas, tier, seat, tmap, arena_io=None):
            order.append(("swapdata", tier, seat, arena_io is not None, arenas.blocks))
            self.io = arena_io

    class IM:
        V100Ingest = Ing

        class V100IngestError(RuntimeError):
            pass

    sent = object()
    mb = SimpleNamespace(codec=SimpleNamespace(nbytes=4096))
    data = ot.build_onecat_swap_data(_Lib([2]), mb, 4, 3, object(), profile=Prof(), ingest_module=IM, stream_factory=lambda dev: sent, swap_data_cls=SD)
    assert order[:4] == ["ingest", "warm", ("selftest", 4096, 4096, sent), ("arena_io", "payload", "nvfp4", sent, (IM.V100IngestError,))]
    assert order[4] == ("swapdata", 4, 3, True, {}) and data.io.ing is not None


# ---------------------------------------------------------------------------------------------------------------- construct_peer wiring
def _peer_stubs(monkeypatch, experts, mailbox, built):
    seen = {}

    class _Ctl:
        def __init__(self, ex, tmap, cells, data=None):
            seen["data"] = data
            seen["ctl"] = self

    class _Rt:
        def __init__(self, *a, **k):
            seen["control"] = k.get("control")

    monkeypatch.setattr(fc, "PeerControl", _Ctl)
    monkeypatch.setattr(fc.fw, "FormhpPeerRuntime", _Rt)
    monkeypatch.setattr(ot, "build_onecat_swap_data", lambda lib, mb, tier, seat, tmap, profile=None, **kw: built.update(lib=lib, mb=mb, tier=tier, seat=seat) or "DATA")
    monkeypatch.setattr(ot, "OneCatCommitHooks", lambda data, ad, tmap, tier: ("HOOKS", data, tier))
    monkeypatch.setattr(fc, "process_profile", lambda: cp.SM70)
    ex = SimpleNamespace(rank=3, geometry=SimpleNamespace(seat_of=lambda r: r - 1))
    boot = SimpleNamespace(tier_map=lambda *a, **k: object())
    fc.construct_peer(boot, "peer3", experts, ex, tier_map=object(), swap_mailbox=mailbox)
    return seen


def test_a_swapping_1cat_member_gets_its_data_plane_and_the_commit_hooks(monkeypatch):
    built = {}
    lib = object()
    seen = _peer_stubs(monkeypatch, SimpleNamespace(swap_static=False, lib=lib), "MB", built)
    assert seen["data"] == "DATA" and built["lib"] is lib and built["mb"] == "MB" and built["seat"] == 2
    assert seen["ctl"].commit_hooks == ("HOOKS", "DATA", fc.TIER_OF_ROLE["peer3"]), "PeerControl's COMMIT runs the V100's hooks"


def test_the_commit_hooks_are_set_on_the_control_the_runtime_gets():
    src = open(fc.__file__).read()
    a = src.index("onecat_hooks = _OT.OneCatCommitHooks(")
    b = src.index("control.commit_hooks = onecat_hooks")
    assert a < b and "control = PeerControl(" in src[a:b], "the hooks are created in the 1cat branch and set on the control right after it is built"


def test_a_static_member_still_gets_no_data_plane(monkeypatch):
    built = {}
    seen = _peer_stubs(monkeypatch, SimpleNamespace(swap_static=True, lib=object()), "MB", built)
    assert seen["data"] is None and built == {} and getattr(seen["ctl"], "commit_hooks", None) is None


# ---------------------------------------------------------------------------------------------------------------- the ledger of rank 3 / 4
def test_the_members_ledger_card_is_inside_the_plan_so_arm_does_not_return_early():
    from flliper.srt import formhp_vram_ledger as fvl

    assert fvl.card_of_role("peer3", 3) == 3 and fvl.card_of_role("peer4", 4) == 4
    src = open(fc.__file__).read()
    a = src.index("_fvl.arm(boot, role, rank=int(getattr(model_runner, \"tp_rank\", 0) or 0)")
    assert "if role" not in src[a - 300:a], "the ledger is armed for EVERY rank that runs formhp_prepare_process, members included"
