# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1221 (k48 S2, CPU only): the Mistral host's arena-only row lattice and the exchange driver's cut at the rows that HAVE pages.

Why the cut is load-bearing (formhp_swap_cascade.CascadeSwapDriver._cap): the 5090's capacity is the block's rows (``w13.shape[0]``, with the S1
headroom ``slots + H``), cut at ``slot_bound`` -- set only by the K/V ladder's construction until now. A Mistral host born with headroom but without
the cut would hand the spare rule H rows WITHOUT pages: an expert placed there is a write into unmapped memory.
"""

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

import logging
import types

import pytest
import torch

from flliper.srt import formhp_construct as fc
from flliper.srt import formhp_lend_rows as LR

MIB = 1 << 20


def _module(rows=158, va=183):
    m = torch.nn.Module()
    m.w13_weight_packed = torch.nn.Parameter(torch.empty(rows + va, 2, dtype=torch.uint8), requires_grad=False)
    m._formhp_va_rows = va
    return m


def _blocks(n=3, rows=158, va=183):
    return [(i, types.SimpleNamespace(experts=_module(rows, va))) for i in range(n)]


class _Arena:
    def __init__(self, elastic=True, rows_boot=158, k_max=158 + 183, row_mib=3.2, layers=3):
        self.elastic = elastic
        self.slots_boot = rows_boot
        self.k_max = k_max
        self.rows_on = rows_boot
        self.plan_gen = 0
        self.layer_va = {l: k_max - rows_boot for l in range(layers)}
        self.tensors = [types.SimpleNamespace(elastic=elastic, layer=l, geom=types.SimpleNamespace(row_bytes=int(row_mib * MIB))) for l in range(layers)]

    def mapped_rows(self, l):
        return self.rows_on

    def rows_of(self, l, k):
        return self.slots_boot + max(0, int(k) - self.slots_boot)

    def census(self):
        return "w13 of layer 0: not the start of its own saver allocation"


def _parts():
    return types.SimpleNamespace(host=types.SimpleNamespace(driver=types.SimpleNamespace(slot_bound=None, slot_bound_gen=None)))


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    LR.reset_for_tests()
    from flliper.srt import formhp_vram_ledger as V

    monkeypatch.setattr(V, "pass_post_booked_mib", lambda: 3058.0)
    yield
    LR.reset_for_tests()


def test_the_cut_follows_the_lattice_when_it_took(caplog):
    """MUTANT (no cut): ``slot_bound`` None -> the driver sees 158 + 183 rows a layer, 183 of them without pages."""
    parts, arena = _parts(), _Arena()
    with caplog.at_level(logging.INFO, logger=LR.__name__):
        fc._lend_rows_wire(parts, _blocks(), arena)
    drv = parts.host.driver
    assert drv.slot_bound is not None and drv.slot_bound(1) == 158
    arena.rows_on = 192
    arena.plan_gen = 1
    assert drv.slot_bound(1) == 192 and drv.slot_bound_gen() == (192, 0, 1)    # a mapped level moves the bound and its key (k, draining, plan_gen)
    assert LR.installed() is not None
    line = [r.getMessage() for r in caplog.records if "FORMHP-LEND-ROWS READY" in r.getMessage()]
    # one level = one row of every field (3 layers x 3.2 MiB here): the pass post carries 3058 / 9.6 = 318 levels, bounded by the 183 virtual rows
    assert line and "levels_lendable=183" in line[0] and "rows_boot=158" in line[0]


def test_a_lattice_that_did_not_take_cuts_at_the_rows_born_mapped(caplog):
    parts = _parts()
    with caplog.at_level(logging.WARNING, logger=LR.__name__):
        fc._lend_rows_wire(parts, _blocks(rows=158, va=183), _Arena(elastic=False))
    assert parts.host.driver.slot_bound(2) == 158 and LR.installed() is None
    assert any("FORMHP-LEND-ROWS OFF" in r.getMessage() and "saver allocation" in r.getMessage() for r in caplog.records)


def test_no_headroom_no_cut_and_a_missing_driver_refuses_the_boot():
    parts = _parts()
    fc._lend_rows_wire(parts, _blocks(va=0), None)
    assert parts.host.driver.slot_bound is None                          # born as booked: nothing to cut (the old path)
    with pytest.raises(fc.FormhpConstructError):
        fc._lend_rows_wire(types.SimpleNamespace(host=types.SimpleNamespace(driver=None)), _blocks(), None)


def test_levels_for_and_the_ready_line_name_the_lendable_rows():
    lend = LR.LendRows(_Arena(layers=28, row_mib=3.2), pass_post_mib=3058.0)
    assert lend.level_bytes == 28 * int(3.2 * MIB)
    assert lend.levels_for(3058.0) == 34                                 # the device's numbers: 3058 MiB / 89.6 MiB a level -> +34 rows a layer
    assert "levels_lendable=34" in lend.line() and "+34 rows in EVERY layer" in lend.line() and "158 -> 192" in lend.line()
