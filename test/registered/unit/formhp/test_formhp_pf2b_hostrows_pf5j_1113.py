# SPDX-License-Identifier: Apache-2.0
"""formhp-pf2b-pf5j-1113 (PF5j): the place swap takes only host rows with memory behind them, and no PF2b attempt starts on a boot warm-up request.

Boot PF5F (81d545a1a5), D log boot_weg2_dkrnfnvfp4bbar1sw311132240_81d545a1a5_1113_224113.D.log (the 3080 BAR1 regions were ready long before: Z.1342 "barlink-BAR1: adopted regions 'formhp-arena' open ... byte check passed",
Z.1345 "SWAP-P2P-DIRECT selftest ... read back bit-exact"):
  Z.9641 the episode runs on ``rid=formhp-cxxwarm-rec-grow-0-2`` -- a boot WARM-UP request (Uvicorn up, no READY yet): the queue sum of the warm phases passed the 6144-row gate.
  Z.9767 forced #1 PLANNED EARLY ... tokens=14336; booking only cards 1 and 2: "karten_nachher={0:f2483/r1520,...}" = the 5090's chunk room holds 1520 MiB LENT (host expert rows unmapped by torch_memory_saver, formhp_chunk_fit "host expert slots give N MiB");
  Z.9798 SWAPBUILD ... host_rows=1478 ... host_row_cap=- (no grant on card 0 -> no cap: formhp_pf2b_swapbuild.build), host_free_rows = every row of the host experts tensor no expert of the live map points at -- the lent rows are among them;
  then "SWAPCPP JOB FAILED direct_read on cuda:0 (code -1003): copy: invalid argument", the Python re-run faulted (PF5i names that refusal now).
UNBELEGT: which single address it was (the stack carries no arguments); the lent-rows reading fits the log (room held at the booking, 1478 free rows against 1520 MiB lent) but is not proven by an address.
  H1  filter_mapped_rows drops the rows whose first or last byte of any field row the driver does not know; keeps the others; a failing probe (-1) drops nothing; the switch off keeps all
  H2  build() logs the dropped count; a layer left with no row makes plan_xfer refuse by name (not covered here: the planner's own refusal)
  W1  a forward carrying a formhp-cxxwarm request starts no attempt (no run, no refusal, the episode stays); a real request's forward does; the switch restores the old behaviour
MUTANTS: the filter keeping every row, the warm-up check removed."""

from __future__ import annotations

import importlib.util
import os
import pathlib
import sys
import types

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402
import torch  # noqa: E402

import test_formhp_pf2b_exec_1109 as E  # noqa: E402

from flliper.srt import formhp_pf2b_book as B  # noqa: E402
from flliper.srt import formhp_pf2b_boot as BT  # noqa: E402
from flliper.srt import formhp_pf2b_exec as EX  # noqa: E402
from flliper.srt import formhp_pf2b_regions as RG  # noqa: E402
from flliper.srt import formhp_pf2b_swapbuild as SB  # noqa: E402
from flliper.srt.layers.moe import formhp_control as FC  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_direct as SD  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

SRT = pathlib.Path(EX.__file__).parent
CAUGHT = (AssertionError, pytest.fail.Exception, AttributeError)
_N = [0]
STAGES = [("5090", 0, 3), ("3080a", 3, 8)]


def _mutant(path: pathlib.Path, old: str, new: str, tag: str):
    src = path.read_text()
    assert src.count(old) == 1, (path.name, old)
    _N[0] += 1
    name = f"_mutant_pf5j_{tag}_{_N[0]}"
    spec = importlib.util.spec_from_loader(name, loader=None)
    m = importlib.util.module_from_spec(spec)
    m.__file__ = str(path)
    sys.modules[name] = m
    exec(compile(src.replace(old, new), str(path), "exec"), m.__dict__)
    return m


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    for k in (SB.HOSTROWS_ENV, EX.WARM_SKIP_ENV):
        monkeypatch.delenv(k, raising=False)
    EX.reset_for_tests()
    B._HOST_EXTRA["mib"] = 0.0
    monkeypatch.setattr(FC, "tier_map_digest", lambda m, prefer_host=False: b"fp000000")
    monkeypatch.setattr(RG, "plan_regions", lambda ms, segs, ho, **kw: types.SimpleNamespace(routes=E._all_routes(segs), regions={}))
    monkeypatch.setattr(BT, "fits", lambda rp, specs: None)
    yield
    EX.reset_for_tests()


class _Blk:
    """A host block with the four Marlin fields as [E, bytes] tensors (one 'row' = one expert's bytes)."""

    def __init__(self, rows=6, per=16):
        for f, _p in SD._field_params():
            setattr(self, f, torch.zeros(rows, per, dtype=torch.uint8))


def _unmapped(blk, bad_rows):
    """A probe that says 'unknown' for the first / last byte of the given rows of the FIRST field (the lent rows)."""
    f0 = SD._fields()[0]
    t = getattr(blk, f0)
    spans = [(int(t[r].data_ptr()), int(t[r].numel())) for r in bad_rows]
    return lambda x: not any(a <= x < a + n for a, n in spans)


def scenario_filter(mod=SB):
    blk = _Blk()
    free = {0: [0, 1, 2, 3, 4, 5], 1: [0, 1]}
    out, kept, dropped = mod.filter_mapped_rows(free, {0: blk, 1: _Blk(2)}, probe=_unmapped(blk, [2, 3]))
    assert out[0] == [0, 1, 4, 5] and out[1] == [0, 1] and kept == 6 and dropped == 2, (out, kept, dropped)
    out2, kept2, dropped2 = mod.filter_mapped_rows(free, {0: blk, 1: _Blk(2)}, probe=lambda x: True)
    assert out2 == free and dropped2 == 0


def test_h1_unmapped_rows_are_dropped_mapped_ones_kept():
    scenario_filter()


def test_mutant_h1_the_filter_keeping_every_row_is_caught():
    mut = _mutant(SRT / "formhp_pf2b_swapbuild.py", "                if not (probe(base) and probe(base + n - 1)):", "                if False:", "h1")
    with pytest.raises(CAUGHT):
        scenario_filter(mut)


def test_h1_the_real_probe_and_the_switch(monkeypatch):
    blk = _Blk()
    from flliper.srt.pdflip import weight_exchange_bounce as WB

    monkeypatch.setattr(WB, "ptr_attrs", lambda a: (-1, -1, -1))          # a probe that itself fails never drops a row
    out, kept, dropped = SB.filter_mapped_rows({0: [0, 1, 2]}, {0: blk})
    assert out == {0: [0, 1, 2]} and dropped == 0
    monkeypatch.setattr(WB, "ptr_attrs", lambda a: (1, 0, -1))            # rc 1: no context knows the address
    out, kept, dropped = SB.filter_mapped_rows({0: [0, 1, 2]}, {0: blk})
    assert out == {0: []} and dropped == 3
    monkeypatch.setenv(SB.HOSTROWS_ENV, "0")
    out, kept, dropped = SB.filter_mapped_rows({0: [0, 1, 2]}, {0: blk})
    assert out == {0: [0, 1, 2]} and dropped == 0


def test_h2_build_uses_the_filter_before_the_plan():
    src = (SRT / "formhp_pf2b_swapbuild.py").read_text()
    i = src.index("    free = host_free_rows(live_map, host_tier, rows_of, range(L), cap=cap)")
    assert src.index("filter_mapped_rows(free,", i) < src.index("xplan = X.plan_xfer(", i)


# ---------------------------------------------------------------------------------------------------------------------------------------------- W1
class _Rq:
    def __init__(self, rid):
        self.rid = rid


def _warm_run(mod=EX, rids=("formhp-cxxwarm-rec-grow-0-2",)):
    E.X = mod
    try:
        ex, ep, ctl, holder, finals, haus = E.make(STAGES, swap=E.FakeSwap())
        fb = E.batch([12, 6])
        fb.reqs = [_Rq(r) for r in rids]
        out = ex.on_forward(E.MR, fb)
    finally:
        E.X = EX
    return ex, out


def scenario_warm(mod=EX):
    ex, out = _warm_run(mod)
    assert out is None and ex.run is None and ex.n_episodes == 0, "a warm-up request must start no attempt"
    ex2, out2 = _warm_run(mod, rids=("a-real-request",))
    assert ex2.run is not None and ex2.n_episodes == 1


def test_w1_a_warm_up_forward_starts_no_attempt_a_real_one_does():
    scenario_warm()


def test_mutant_w1_the_warm_up_check_removed_is_caught():
    mut = _mutant(SRT / "formhp_pf2b_exec.py", "        if run is None and not self.closing and warm_batch(forward_batch):", "        if False:", "w1")
    with pytest.raises(CAUGHT):
        scenario_warm(mut)


def test_w1_the_switch_restores_the_old_behaviour(monkeypatch):
    monkeypatch.setenv(EX.WARM_SKIP_ENV, "0")
    ex, out = _warm_run()
    assert ex.run is not None, "switch off: the warm-up forward starts an attempt as before"
