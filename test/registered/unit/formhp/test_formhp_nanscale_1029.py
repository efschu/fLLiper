# SPDX-License-Identifier: Apache-2.0
"""formhp-nanscale-1029: a NaN exact sidecar entry means "no exact scale" -- the processed bf16 field -- on EVERY Marlin -> ggml / native
conversion, also the 5090's slot conversion (``slots_into_rows`` / ``slots_to_cpu_groups``, native and torch). CPU only (the engine's CPU
build, the layout kernels in the Triton interpreter).

Boot formb197 (32f1abd94, 29.10., coherence gate red 2/2): job 1 moved peer1>cpu=96 peer2>cpu=96 over the stage-2c direct leg
(a4be9f805: ``DirectLanes.read_fields`` reads the 3080's slots into a scratch on the 5090 whose exact sidecars are NaN where the 3080
carries none -- a 3080's arena is ``MarlinExpertBlock.from_layer``, it never carries one -- then ``slots_into_rows`` converts the scratch
into the spare CPU rows). ``_slots_codes_native`` and ``_global_scales`` took a block's sidecar "as is", so all 192 rows were committed
with sg = su = sd = NaN: the CPU tier computed NaN for every token routed to them (garbage answers), and job 2's move of one of them back
raised ``FormhpControlError: CPU expert has gate/up global scales nan != nan`` (FORMHP-SWAP DISABLED, placement kept).

Pinned: the 3080 -> CPU direct leg lands the same scales as the mailbox leg (the mailbox row's exact NaN -> the processed field), with
and without the deferred landing (H2C_NOWAIT), native and torch; a block whose sidecar mixes finite and NaN / inf entries gives the
finite ones as is and the processed field for the rest; the landed rows go back to Marlin without the gate/up error.
"""

from __future__ import annotations

import functools
import math
import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")
sys.path.insert(0, os.path.dirname(__file__))

import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt.layers.moe import formhp_cpu_nvfp4_avx2 as k  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_cascade as sc  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_direct as sd  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_engine as se  # noqa: E402
from flliper.srt.layers.quantization import nvfp4_expert_layouts as nl  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

E, N_FF, HID = 9, 128, 128


@pytest.fixture(autouse=True)
def _engine(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_CPP_ENGINE", "1")
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_H2C_NATIVE", "1")
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_DIRECT_NATIVE", "1")
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_MOVES", "1")
    monkeypatch.setattr(sc, "p2p_check_every", lambda: 0)
    se.prepare(["cpu"], wait=True)
    assert ("cpu", -1) in se._ENGINES, se._FAILED
    yield


def _ggml_experts(n, seed):
    g = torch.Generator().manual_seed(seed)
    out = []
    for _ in range(n):
        gu = torch.randint(0, 256, (2 * N_FF, HID // 64, 36), dtype=torch.uint8, generator=g)
        dn = torch.randint(0, 256, (HID, N_FF // 64, 36), dtype=torch.uint8, generator=g)
        s = float(torch.rand(1, generator=g)) * 3 + 1e-3
        out.append(k.ExpertGGML(gu, dn, s, s, float(torch.rand(1, generator=g)) * 2 + 1e-4))
    return out


@functools.lru_cache(maxsize=32)
def _converted(seed):
    """E experts as a card holds them. The converting kernel runs in the interpreter here and takes most of the time of every file that builds blocks: once a seed and process."""
    fields, exact = sc.ExpertLayoutMover("cpu", mode="gpu").cpu_to_marlin_stacked(_ggml_experts(E, seed))
    return {n: t.contiguous() for n, t in fields.items()}, exact


def _block(seed, side=None):
    """A real Marlin block of E experts, the caller's own bytes. ``side``: None = no sidecar (a 3080's arena: ``from_layer``), "nan" = a sidecar of NaN only
    (the direct read's scratch of a 3080 without one), "mixed" = finite entries (differing from the processed field) beside NaN / inf."""
    fields, exact = _converted(seed)
    f = {n: t.clone() for n, t in fields.items()}
    s13 = s2 = None
    if side == "nan":
        s13 = torch.full((E,), float("nan"), dtype=torch.float32)
        s2 = torch.full((E,), float("nan"), dtype=torch.float32)
    elif side == "mixed":
        s13, s2 = exact[:, 0] * 1.0009765625, exact[:, 1] * 0.9990234375
        for i, v in ((0, float("nan")), (3, float("inf")), (5, float("nan")), (7, float("-inf"))):
            s13[i] = v
            s2[(i + 1) % E] = v
        s13, s2 = s13.contiguous(), s2.contiguous()
    return nl.MarlinExpertBlock(f["w13"], f["w2"], f["s13"], f["s2"], f["gs13"].reshape(E, 1), f["gs2"].reshape(E, 1), s13, s2)


def _row():
    return k.ExpertGGML(torch.full((2 * N_FF, HID // 64, 36), 0x5A, dtype=torch.uint8),
                        torch.full((HID, N_FF // 64, 36), 0x5A, dtype=torch.uint8), 1.0, 1.0, 1.0)


def _proc(blk, i):
    """The processed bf16 field of slot ``i`` as fp32 -- what the mailbox leg lands for an exact NaN (``rows_into_rows``)."""
    return (float(nl.global_scale_marlin_to_f32(blk.gs13[i]).float()), float(nl.global_scale_marlin_to_f32(blk.gs2[i]).float()))


def _want(blk, i):
    g13, g2 = _proc(blk, i)
    if blk.gs13_f32 is not None and math.isfinite(float(blk.gs13_f32[i])):
        g13 = float(blk.gs13_f32[i])
    if blk.gs2_f32 is not None and math.isfinite(float(blk.gs2_f32[i])):
        g2 = float(blk.gs2_f32[i])
    return g13, g13, g2


def _land(groups, dsts, defer):
    got = sc.ExpertLayoutMover("cpu", mode="gpu").slots_into_rows(groups, dsts, defer=defer)
    return [sc._row_scales(x) for x in got]


@pytest.mark.parametrize("native", [True, False])
@pytest.mark.parametrize("defer", [True, False])
@pytest.mark.parametrize("engine", [True, False])
def test_repro_formb197_direct_leg_lands_the_mailbox_scales_not_nan(monkeypatch, native, defer, engine):
    """formb197 job 1: peer>cpu over the 2c direct leg -- the 3080 carries no sidecar, the scratch's sidecar is NaN, the CPU rows got NaN."""
    peers = {s: {l: _block(100 + 10 * s + l) for l in range(2)} for s in range(2)}  # 3080 arenas: no sidecar (from_layer)
    lanes = sd.DirectLanes.in_process(peers)
    assert not any(nm in lanes._layout(1, 0) for nm in sd.SIDECARS)
    if not engine:
        monkeypatch.setattr(se, "run_moves", lambda *a, **kw: None)  # the lanes' Python reads
    items = [(0, 11, 3, 0), (0, 12, 4, 1), (1, 13, 0, 2), (1, 14, 8, 3)]  # (layer, expert, 3080 slot, scratch row)
    blk = lanes.read_fields(1, 5, items, _block(1, side="mixed"))
    assert torch.isnan(blk.gs13_f32).all()  # pinned by moves_1029: the scratch's NaN = the mailbox row's exact
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_H2C_NATIVE", "1" if native else "0")
    rows = [_row() for _ in items]
    got = _land([(blk, list(range(len(items))))], rows, defer)
    for (l, _e, s_, _i), sc3 in zip(items, got):
        assert all(math.isfinite(v) for v in sc3), sc3
        g13, g2 = _proc(peers[1][l], s_)
        assert sc3 == (g13, g13, g2)  # the mailbox leg's scales (rows_into_rows: exact NaN -> the processed field)
    # job 2 of formb197: one of these rows back to Marlin -- no "gate/up global scales nan != nan"
    for r, (sg, su, sd_) in zip(rows, got):
        r.sg, r.su, r.sd = sg, su, sd_
    fields, exact = sc.ExpertLayoutMover("cpu", mode="gpu").cpu_to_marlin_stacked(rows)
    assert torch.isfinite(exact).all()


@pytest.mark.parametrize("native", [True, False])
@pytest.mark.parametrize("defer", [True, False])
def test_mixed_sidecar_finite_as_is_nonfinite_the_processed_field(monkeypatch, native, defer):
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_H2C_NATIVE", "1" if native else "0")
    b_mixed, b_nan, b_none = _block(7, side="mixed"), _block(8, side="nan"), _block(9)
    groups = [(b_mixed, [0, 3, 5, 7, 1, 4, 8]), (b_nan, [2, 6]), (b_none, [1])]
    rows = [_row() for _ in range(10)]
    got = _land(groups, rows, defer)
    want = [_want(b, i) for b, ids in groups for i in ids]
    assert got == want
    assert all(math.isfinite(v) for t in got for v in t)


def test_bulk_landing_and_reference_converter_follow_the_same_rule(monkeypatch):
    b = _block(11, side="mixed")
    ids = [0, 1, 3, 4, 5, 7, 8]
    want = [_want(b, i) for i in ids]
    for native in ("1", "0"):
        monkeypatch.setenv("FLLIPER_FORMHP_SWAP_H2C_NATIVE", native)
        got = sc.ExpertLayoutMover("cpu", mode="gpu").slots_to_cpu_groups([(b, ids)])
        assert [(e.sg, e.su, e.sd) for e in got] == want, native
    nat = nl.marlin_to_native(b, ids)
    assert torch.isfinite(nat.gs13).all() and torch.isfinite(nat.gs2).all()
    assert nat.gs13.tolist() == [w[0] for w in want] and nat.gs2.tolist() == [w[2] for w in want]


# ------------------------------------------------------------------------------------------------------------------------------
# Q1 SOLL-1 (defence in depth): a non-finite scale never goes live -- the landing / the commit drops the job by name
# ------------------------------------------------------------------------------------------------------------------------------
def _poisoned(seed=21, slot=4):
    """A block whose slot ``slot`` has NO finite global scale at all (sidecar NaN AND processed field NaN): no rule can rescue it."""
    b = _block(seed, side="nan")
    b.gs13[slot] = float("nan")
    return b


@pytest.mark.parametrize("native", [True, False])
def test_gate_landing_raises_named_instead_of_handing_back_nan(monkeypatch, native):
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_H2C_NATIVE", "1" if native else "0")
    mv = sc.ExpertLayoutMover("cpu", mode="gpu")
    with pytest.raises(sc.FormhpControlError, match="non-finite global scales"):
        mv.slots_into_rows([(_poisoned(), [2, 4, 6])], [_row() for _ in range(3)], defer=False)
    assert mv.scale_nonfinite == 1
    # the CPU converters' landing (mode cpu: _copy_rows_into) too
    cm = sc.ExpertLayoutMover("cpu", mode="cpu")
    bad = _ggml_experts(2, 5)
    # formhp-nanscale-1102: ``ExpertGGML`` refuses a non-finite scale at the setter now -- the landing gate is the second line of defence,
    # pinned with the object forced past the setter
    object.__setattr__(bad[1], "sd", float("inf"))
    with pytest.raises(sc.FormhpControlError, match="copy_rows_into"):
        cm._copy_rows_into(bad, [_row(), _row()])
    assert cm.scale_nonfinite == 1


class _Store:
    """A foreign store: records every scale write (the commit must write none for a gated job)."""

    def __init__(self, rows):
        self.cpu = {0: rows}
        self.door_register = None
        self.writes = []

    def _finish_cpu_row(self, l, r, sg, su, sd):
        self.writes.append((l, r, sg, su, sd))


def _flip_driver(flip_cpu, moves):
    from types import SimpleNamespace

    job = SimpleNamespace(id=2, flip_cpu=flip_cpu, moves=moves, ring=False, programs=[])
    drv = SimpleNamespace(job=job, store=_Store([_row() for _ in range(8)]), skips={},
                          control=SimpleNamespace(acked=lambda: True))
    drv._flip_cpu_scales = lambda j: sc.CascadeSwapDriver._flip_cpu_scales(drv, j)
    # 25.11.: the drop path of a non-finite job hands the staging claim back (``self._stage_claim_clear("_nonfinite_drop")``, review F7) -- this double predates it, and
    # every test that drives the drop through it died on the AttributeError (test_formhp_e1fix_1103: three failures and one test that hung behind them). Counted.
    drv.claim_clears = []
    drv._stage_claim_clear = lambda why="": drv.claim_clears.append(str(why))
    return drv


def test_gate_commit_flip_drops_a_deferred_nan_row_before_any_scale_or_table_edit(monkeypatch, caplog):
    """formb197 path: the deferred landing (H2C_NOWAIT) hands back lazy scales, read only at the flip -- the gate sits there."""
    monkeypatch.setitem(sc._P2P_FORCE, "left", 0)   # formhp-e1fix-1103 F3: the drop forces every-expert checks -- restored after
    mv = sc.ExpertLayoutMover("cpu", mode="gpu")
    lazy = mv.slots_into_rows([(_poisoned(), [2, 4])], [_row(), _row()], defer=True)
    assert isinstance(lazy, sc._LazyScales)  # no gate at the landing: nothing was read yet
    flip_cpu = [(0, 5, 17, lazy[0]), (0, 6, 18, lazy[1])]
    moves = [(0, 17, sc.TIER_PEER1, 3, sc.TIER_CPU, 5), (0, 18, sc.TIER_PEER2, 9, sc.TIER_CPU, 6)]
    drv = _flip_driver(flip_cpu, moves)
    with caplog.at_level("ERROR"):
        # formhp-e1fix-1103: the job is DROPPED by name (experts quarantined, the cascade goes on) -- no longer raised into
        # FORMHP-SWAP DISABLED; the switch-off / consecutive-limit raise is pinned in test_formhp_e1fix_1103.py
        sc.CascadeSwapDriver._commit_flip(drv)
    assert drv.job is None and drv.skips.get("nonfinite_drop") == 1
    assert any("layer=0 expert=18 row=6 way=peer2>cpu" in r.getMessage() for r in caplog.records)
    assert drv.store.writes == []  # nothing went live: no scale written, no table edit (no _in_commit either)
    assert not getattr(drv, "_in_commit", False)
    assert drv.scale_nonfinite == 1
    assert any("FORMHP-SWAP SCALE-NONFINITE" in r.getMessage() for r in caplog.records)


def test_gate_commit_flip_passes_finite_rows_unchanged():
    drv = _flip_driver([(0, 5, 17, (1.5, 1.5, 0.25))], [(0, 17, sc.TIER_HOST, 3, sc.TIER_CPU, 5)])
    assert sc.CascadeSwapDriver._flip_cpu_scales(drv, drv.job) == [(1.5, 1.5, 0.25)]
    assert int(getattr(drv, "scale_nonfinite", 0)) == 0
