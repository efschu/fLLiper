# SPDX-License-Identifier: Apache-2.0
"""formhp-pf2b-pf5c-1113 (PF5c): the V100 seats' BOOT CAPTURE no longer refuses at the first contact with the device.

Boot PX2B5 (4266353684, D log boot_weg2_..._4266353684_1113_211612.D.log): the host's boot spec reached the peers for the first time
  ``[v100peer ] FORMHP-PF2B BOOT-SPEC rank 4: from the host offer, layers=[0, 1]``
and BOTH seats refused the capture
  ``[v100stage ] PF2B-V100-STAGE BOOT-CAPTURE refused: StageRefused: bulk part of 1 B holds no lane 0 (34637888 B per lane) ...`` (rank 4; rank 3 the same).
Cause (formhp_pf2b_compute_1cat.boot_capture): the default throw-away view of every remote region was ONE zero element; since S4 the bulk lane is the card's own bulk part (``spec.bulk_window``) and
``V100Stage.open_windows`` refuses a part with no room for its lane. No test ran the capture with a spec that carries ``bulk_window`` (the stage tests' spec_dict has none).

  P1  boot_capture with a spec that carries bulk_window captures (the bulk view holds the lane); the other refs stay one-element throw-aways
  P2  the REAL boot spec the host writes (formhp_pf2b_bootspec) opens its windows on the boot capture's views (the very step that refused on the device)
  P3  an episode's own regions still replace the throw-away views (acquire(regions=...)) -- unchanged

MUTANT: the old one-element default for every ref -> P1 / P2 fail with the device's refusal text."""

from __future__ import annotations

import importlib.util
import os
import pathlib
import sys
import types

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import test_formhp_pf2b_compute_1cat_1110 as T  # noqa: E402
import test_formhp_pf2b_compute_1cat_boot_1110 as B  # noqa: E402
import test_formhp_pf2b_compute_1cat_owner_1110 as O  # noqa: E402

from flliper.srt import formhp_pf2b_bootspec as BS  # noqa: E402
from flliper.srt import formhp_pf2b_compute_1cat as C1  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

SRC = pathlib.Path(C1.__file__)
CAUGHT = (AssertionError, pytest.fail.Exception, AttributeError)
BULK = {"window": ["bulk", 3]}
_N = [0]


def _mutant(old: str, new: str):
    src = SRC.read_text()
    assert src.count(old) == 1, old
    _N[0] += 1
    name = f"_mutant_pf5c_{_N[0]}"
    spec = importlib.util.spec_from_loader(name, loader=None)
    m = importlib.util.module_from_spec(spec)
    m.__file__ = str(SRC)
    sys.modules[name] = m
    exec(compile(src.replace(old, new), str(SRC), "exec"), m.__dict__)
    return m


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for k in (BS.FIXED_CUT_ENV, BS.FIXED_W_ENV, BS.FIXED_REQS_ENV, BS.FIXED_PREFIX_ENV, BS.FIXED_V100_FREE_ENV):
        monkeypatch.delenv(k, raising=False)
    BS.reset_for_tests()
    C1._BOOT.update(boot=None, why="boot capture has not run", spec=None)
    yield
    BS.reset_for_tests()
    C1._BOOT.update(boot=None, why="boot capture has not run", spec=None)


def _capture(mod=C1, **spec_kw):
    ops = B.SpyOps()
    ad = B.FakeAdapter(ops)
    ops.adapter = ad
    ops.gpool = 160 << 20
    logs = []
    bs = mod.boot_capture(None, T.spec_dict(**spec_kw), adapter=ad, vmm=lambda: (True, ""), ops=ops, factory=lambda sp, slot: T.ToyParts(ops), dev=torch.device("cpu"), logf=logs.append)
    return bs, logs


def scenario_capture_with_bulk_window(mod=C1):
    bs, logs = _capture(mod, bulk_window=BULK)
    assert bs is not None and bs.stage.state == "warm", logs
    assert any("BOOT-CAPTURE ok" in l for l in logs) and not any("holds no lane" in l for l in logs), logs
    sp = bs.stage.spec
    view = mod.boot_throwaway_regions(sp) if hasattr(mod, "boot_throwaway_regions") else None
    assert view is not None and view(sp.bulk_window).t.numel() >= mod.lane_size()
    assert view({"name": "down"}).t.numel() == 1, "every other ref stays the one-element throw-away"


def test_p1_a_boot_spec_with_a_bulk_window_captures():
    scenario_capture_with_bulk_window()


def test_mutant_p1_the_one_element_default_for_every_ref_is_caught():
    mut = _mutant("regions=regions or boot_throwaway_regions(sp)", "regions=regions or (lambda spec_: types.SimpleNamespace(t=torch.zeros(1)))")
    with pytest.raises(CAUGHT):
        scenario_capture_with_bulk_window(mut)


def scenario_real_boot_spec_opens_its_windows(mod=C1):
    os.environ[BS.FIXED_CUT_ENV] = "v100a:16-19,v100b:20-23"
    try:
        spec, why = BS.boot_spec_for_rank(O._geometry(), 3)
    finally:
        del os.environ[BS.FIXED_CUT_ENV]
    assert why == "" and spec.get("bulk_window"), (why, spec and spec.get("bulk_window"))
    sp = mod.StageSpec.from_dict(spec)
    ops = T.FakeOps()
    regions = mod.boot_throwaway_regions(sp) if hasattr(mod, "boot_throwaway_regions") else (lambda r: types.SimpleNamespace(t=torch.zeros(1)))
    st = mod.V100Stage(sp, ops, T.ToyParts(ops), regions=regions, dev=torch.device("cpu"), logf=lambda s: None,
                       windows=lambda n: types.SimpleNamespace(t=torch.zeros(int(n), dtype=torch.uint8), size=int(n)))
    st.open_windows()                  # the step that refused on the device: "bulk part of 1 B holds no lane 0"
    assert st.bulk_off == 0


def test_p2_the_real_boot_spec_opens_its_windows_on_the_boot_views():
    scenario_real_boot_spec_opens_its_windows()


def test_mutant_p2_the_one_element_default_is_the_devices_refusal():
    mut = _mutant("regions=regions or boot_throwaway_regions(sp)", "regions=regions or (lambda spec_: types.SimpleNamespace(t=torch.zeros(1)))")

    def old_default(sp):
        return lambda r: types.SimpleNamespace(t=torch.zeros(1))

    mut.boot_throwaway_regions = old_default
    with pytest.raises(Exception, match="holds no lane 0"):
        scenario_real_boot_spec_opens_its_windows(mut)


def test_p3_an_episodes_own_regions_replace_the_boot_views():
    bs, _ = _capture(bulk_window=BULK)
    regs = {"down": types.SimpleNamespace(t=torch.zeros(1 << 20, dtype=torch.uint8))}
    seen = []

    def resolver(ref):
        seen.append(ref)
        if ref == BULK:
            return types.SimpleNamespace(t=torch.zeros(C1.lane_size() * 3, dtype=torch.uint8), size=C1.lane_size() * 3)
        return regs["down"]

    st = bs.acquire(T.VS.StageSpec.from_dict(T.spec_dict(episode=4, bulk_window=BULK)), 0, regions=resolver,
                    windows=lambda n: types.SimpleNamespace(t=torch.zeros(int(n), dtype=torch.uint8), size=int(n), reply={"kind": "test"}))
    st.open_windows()
    assert BULK in seen and st.bulk_off == 0
