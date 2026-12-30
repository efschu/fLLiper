# SPDX-License-Identifier: Apache-2.0
"""formhp-pf2b-z1b29-1115: a V100 WORLD MEMBER opens its episode region through its card profile's driver (PinDriver: cuMemAlloc + BAR1 pin), not the dma-buf one.

Boot Z1B28 (eb0e68ab36, D log boot_weg2_..._1116_054412.D.log Z.39442): the members answered owner-only, the household granted the regions (``LEASE episode=7 ... grants_mib=...3:322.6,4:322.6``), then on TP3 and TP4
``LEND refused: Bar1Unavailable: NV_ESC_EXPORT_TO_DMABUF_FD failed: ... status=0x00000056`` (NV_ERR_NOT_SUPPORTED: the 580 module's dma-buf export is a stub, kernel-v-barlink/nvidia/nv-dmabuf.c:27-32).
Cause: ``formhp_pf2b_boot.boot_open`` builds the config of every TP rank without a ``driver_factory`` -> :class:`CudaDriver` (VMM + dma-buf export); the V100 SEAT (``install_seat``) has always passed its
profile's driver (sm70: ``region_driver="pin"``). barlink_host (the host-shm transport) is a COLLECTIVE transport, no window path: nothing there to attach.

  P1  ``member_region_driver``: a member's config gets the profile's PinDriver (own BDF), once; a second LEND keeps it; the line ``region transport=bar1 driver=pin rank=N`` names it; the switch off / no profile = untouched
  P2  the layout pads a member rank's region to the pin granule (grant = pinned size), the other ranks byte for byte as before; the switch off = as before
  P3  ``_lend`` of a member runs the peer's region through that driver; a refused pin (PinError) is a named NACK (the breaker of Z1B28 then ends the member's owner role, the server lives)
  P4  V100 <-> V100: the other member's region is tried and, when the RM refuses it, skipped by name; a 3080's / the host's refusal still raises

MUTANTS: no driver set in ``_lend``, no padding, no skip (each must fail on its own)."""

from __future__ import annotations

import importlib.util
import json
import logging
import os
import pathlib
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt import formhp_card_profile as CP  # noqa: E402
from flliper.srt import formhp_pf2b_boot as BT  # noqa: E402
from flliper.srt import formhp_pf2b_epreg as EPR  # noqa: E402
from flliper.srt import formhp_pf2b_stagesvc as SS  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

SRT = pathlib.Path(SS.__file__).parent
CAUGHT = (AssertionError, pytest.fail.Exception, AttributeError, KeyError, TypeError, ValueError)
BDF = {0: "0000:01:00.0", 1: "0000:41:00.0", 2: "0000:42:00.0", 3: "0000:81:00.0", 4: "0000:82:00.0"}
_N = [0]


def _mutant(fname, old, new, tag):
    path = SRT / fname
    src = path.read_text()
    assert src.count(old) == 1, old
    _N[0] += 1
    name = f"_mutant_z1b29_{tag}_{_N[0]}"
    spec = importlib.util.spec_from_loader(name, loader=None)
    m = importlib.util.module_from_spec(spec)
    m.__file__ = str(path)
    sys.modules[name] = m
    exec(compile(src.replace(old, new), str(path), "exec"), m.__dict__)
    return m


@pytest.fixture(autouse=True)
def _env(monkeypatch, tmp_path):
    monkeypatch.setenv("FLLIPER_FOREIGN_RANKS", json.dumps([{"tp_rank": 3, "mode": "scheduler"}, {"tp_rank": 4, "mode": "scheduler"}]))
    monkeypatch.delenv(EPR.MEMBER_PIN_ENV, raising=False)
    monkeypatch.setenv("FLLIPER_FORMHP_SHM_DIR", str(tmp_path))
    yield


def _cfg():
    return EPR.EpisodeConfig(rank=3, tp_world=5, host_rank=0, ms=None, capacity=None, device=None, bdfs=dict(BDF))


def _svc(rank=3, prof=CP.SM70):
    svc = object.__new__(SS.WorkerStageService)
    svc.rank, svc.card, svc.member_prof = rank, f"rank{rank}", prof
    svc.rt = types.SimpleNamespace(device=None)
    return svc


# ------------------------------------------------------------------------------------------------------------------------------------------------ P1
def scenario_driver(mod=SS, caplog=None):
    cfg, svc = _cfg(), _svc()
    assert isinstance(cfg.driver(), EPR.CudaDriver) is True         # before: the dma-buf driver (the boot of Z1B28)
    cfg = _cfg()
    with caplog.at_level(logging.INFO):
        assert mod.member_region_driver(svc, cfg) == "pin"
        d = cfg.driver()
        assert isinstance(d, EPR.PinDriver) and d.bdf(None) == BDF[3], type(d)
        assert mod.member_region_driver(svc, cfg) == "pin" and cfg.driver() is d      # once: the same driver at the next LEND (and at the END)
    lines = [r.getMessage() for r in caplog.records if "region transport=" in r.getMessage()]
    assert len(lines) == 1 and "transport=bar1 driver=pin" in lines[0] and "rank=3" in lines[0], lines


@pytest.fixture(autouse=True)
def _no_refusal_from_another_test():
    """(225a) the refusals a boot remembers are module state: every test starts as a fresh boot."""
    from flliper.srt import formhp_pf2b_epreg as _ER

    _ER._V100_MAP_REFUSED.clear()
    yield
    _ER._V100_MAP_REFUSED.clear()


def test_p1_a_member_gets_the_profiles_pin_driver_once(caplog):
    scenario_driver(caplog=caplog)


def test_p1_no_profile_or_the_switch_off_leave_the_config_alone(monkeypatch):
    cfg = _cfg()
    assert SS.member_region_driver(_svc(prof=None), cfg) == "vmm" and isinstance(cfg.driver(), EPR.CudaDriver)
    monkeypatch.setenv(EPR.MEMBER_PIN_ENV, "0")
    cfg = _cfg()
    assert SS.member_region_driver(_svc(), cfg) == "vmm" and isinstance(cfg.driver(), EPR.CudaDriver)


def test_p1_a_3080_profile_keeps_the_vmm_driver():
    cfg = _cfg()
    assert SS.member_region_driver(_svc(prof=CP.SM86), cfg) == "vmm" and isinstance(cfg.driver(), EPR.CudaDriver)


# ------------------------------------------------------------------------------------------------------------------------------------------------ P2
def _plan(owners=(0, 1, 2, 3, 4)):
    from flliper.srt import formhp_pf2b_regions as RG

    sz = {"req": (0, 300001, 300001, 200001, 200001), "part": (200001, 0, 0, 0, 0), "hand": (0, 500001, 70001, 0, 0), "kv": (90001, 0, 0, 0, 0), "state": (0, 120001, 0, 0, 0)}
    return types.SimpleNamespace(regions={k: RG.RegionSpec(RG.REGION[k], v, ()) for k, v in sz.items()}, world=len(owners), owners=tuple(owners), tp_world=5)


def scenario_layout(mod=EPR):
    lay = mod.layout(_plan(), manifest_bytes=64 << 10, credit_bytes=4096)
    for r in (3, 4):
        assert lay.total(r) > 0 and lay.total(r) % mod.PIN_ALIGN == 0, (r, lay.total(r))      # grant = pinned size: PinDriver.alloc takes the EXACT bytes
    return lay


def test_p2_a_members_region_ends_on_the_pin_granule_and_the_others_stay():
    lay = scenario_layout()
    os.environ[EPR.MEMBER_PIN_ENV] = "0"
    try:
        old = EPR.layout(_plan(), manifest_bytes=64 << 10, credit_bytes=4096)
    finally:
        del os.environ[EPR.MEMBER_PIN_ENV]
    assert all(lay.total(r) == old.total(r) for r in (0, 1, 2))                   # the 3080 / 5090 ranks byte for byte
    assert any(old.total(r) % EPR.PIN_ALIGN for r in (3, 4))                        # the boot's number was NOT aligned (PinDriver would refuse it by name)
    assert all(0 <= lay.total(r) - old.total(r) < EPR.PIN_ALIGN for r in (3, 4))    # grown by less than one granule


def test_mutant_p2_no_padding_is_caught():
    mut = _mutant("formhp_pf2b_epreg.py", "(r >= tp or r in pins)", "(r >= tp)", "p2")
    with pytest.raises(CAUGHT):
        scenario_layout(mut)


# ------------------------------------------------------------------------------------------------------------------------------------------------ P3
def _lend_env(monkeypatch, svc, cfg, mod=SS):
    monkeypatch.setattr(BT, "get", lambda: cfg)
    seen = {}

    def fake_open(c, lend, me):
        seen["driver"] = c.driver()
        return types.SimpleNamespace(nbytes=EPR.PIN_ALIGN * 5, hold_ms=1.0, offsets={0: 4096}), {0: object()}

    monkeypatch.setattr(EPR, "peer_open", fake_open)
    svc.close_fut, svc.lent = None, None
    svc._end2_reset = lambda ep: None
    return seen


def scenario_lend(monkeypatch, mod=SS):
    svc, cfg = _svc(), _cfg()
    cfg.per_episode = True
    seen = _lend_env(monkeypatch, svc, cfg, mod)
    assert mod.WorkerStageService._lend(svc, object(), 7) is None
    assert isinstance(seen["driver"], EPR.PinDriver), type(seen["driver"])


def test_p3_the_lend_of_a_member_opens_its_region_through_the_pin_driver(monkeypatch):
    scenario_lend(monkeypatch)


def test_mutant_p3_no_driver_set_in_the_lend_is_caught(monkeypatch):
    mut = _mutant("formhp_pf2b_stagesvc.py", "            member_region_driver(self, cfg)      # z1b29", "            pass      # z1b29", "p3")
    with pytest.raises(CAUGHT):
        scenario_lend(monkeypatch, mut)


def test_p3_a_refused_pin_is_a_named_nack_and_trips_the_members_breaker(monkeypatch, caplog):
    svc, cfg = _svc(), _cfg()
    cfg.per_episode = True
    monkeypatch.setattr(BT, "get", lambda: cfg)

    def boom(c, lend, me):
        raise EPR.PinError("NV_ESC_NVV_BAR1_PIN status 51")

    monkeypatch.setattr(EPR, "peer_open", boom)
    svc.close_fut, svc.lent, svc._end2_reset = None, None, (lambda ep: None)
    svc.member_owner, svc.vram, svc.vramask, svc.seatless, svc.card = True, {}, None, "v100a", "v100a"
    r = SS.WorkerStageService._lend(svc, object(), 7)
    assert r and "BAR1_PIN" in r, r
    with caplog.at_level(logging.ERROR):
        SS.member_owner_failed(svc, "LEND of episode 7", r)
    assert svc.member_owner is False and any("MEMBER OWNER-ONLY FAILED" in x.getMessage() and "BAR1_PIN" in x.getMessage() for x in caplog.records)


# ------------------------------------------------------------------------------------------------------------------------------------------------ P4
class _Drv:
    def __init__(self, refuse=()):
        self.refuse, self.mapped = set(refuse), []
        self.alias = None

    def map(self, bdf, off, size):
        if bdf in self.refuse:
            raise RuntimeError(f"cuMemHostRegister(bar1 {bdf}): CUresult 801 (not supported)")
        self.mapped.append(bdf)
        return types.SimpleNamespace(dev_ptr=0x1000 + len(self.mapped) * 0x100000, tensor=torch.zeros(int(size), dtype=torch.uint8), bdf=bdf)


def scenario_windows(refuse, mod=EPR):
    lay = EPR.layout(_plan(), manifest_bytes=64 << 10, credit_bytes=4096)
    parts = [types.SimpleNamespace(code=c, owner=o, offset=off, size=n) for c, o, off, n in EPR.part_cells(lay)]
    regs = {(o, 3): types.SimpleNamespace(bar1_offset=4096 * (o + 1), size=lay.total(o)) for o in range(5) if o != 3}
    order = types.SimpleNamespace(parts=parts, owners=(), region=lambda o, me: regs.get((o, me)), bdf=lambda o: BDF[o])
    drv = _Drv(refuse)
    cfg = types.SimpleNamespace(tp_world=5, host_rank=0, capacity=None, ms_full=None, ms=None, bdfs=dict(BDF), device=None, driver=lambda: drv)
    own = types.SimpleNamespace(nbytes=lay.total(3), tensor=torch.zeros(lay.total(3), dtype=torch.uint8))
    maps = {0: drv.map(BDF[0], 0, 8)}
    mod.peer_windows(cfg, order, me=3, own=own, maps=maps)
    return drv, maps


def test_p4_the_other_v100s_region_is_tried_and_skipped_by_name_when_refused(caplog):
    with caplog.at_level(logging.WARNING):
        drv, maps = scenario_windows({BDF[4]})
    assert sorted(maps) == [0, 1, 2] and BDF[4] not in drv.mapped
    assert any("V100<->V100 BAR1 map of rank 4 REFUSED" in r.getMessage() for r in caplog.records)


def test_p4_when_the_rm_allows_it_the_other_member_is_mapped_like_any_owner():
    drv, maps = scenario_windows(set())
    assert sorted(maps) == [0, 1, 2, 4] and BDF[4] in drv.mapped


def test_p4_a_refused_3080_region_still_raises():
    with pytest.raises(RuntimeError, match="CUresult 801"):
        scenario_windows({BDF[1]})


def test_mutant_p4_no_skip_is_caught():
    mut = _mutant("formhp_pf2b_epreg.py", "            except Exception as exc:  # noqa: BLE001\n                logger.warning(\"%s rank=%d V100<->V100", "            except ZeroDivisionError as exc:  # noqa: BLE001\n                logger.warning(\"%s rank=%d V100<->V100", "p4")
    with pytest.raises(CAUGHT + (RuntimeError,)):
        scenario_windows({BDF[4]}, mut)


def test_225a_a_refused_v100_to_v100_map_is_not_tried_again_this_boot(monkeypatch):
    """Z1D24-Z1D27: every episode both V100 tried the other V100's BAR1 and were refused (PinError) inside the ~2 s their ARM takes. The driver's answer does not
    change with the episode: tried once a boot, then skipped; FLLIPER_FORMHP_PF2B_V100_MAP_RETRY=1 = every episode, as before."""
    from flliper.srt import formhp_pf2b_epreg as ER

    ER._V100_MAP_REFUSED.clear()
    monkeypatch.delenv(ER.V100_MAP_RETRY_ENV, raising=False)
    assert ER._v100_map_retry() is False
    ER._V100_MAP_REFUSED.add((3, 4))
    assert (3, 4) in ER._V100_MAP_REFUSED and (4, 3) not in ER._V100_MAP_REFUSED          # per direction: each member asks its own driver
    monkeypatch.setenv(ER.V100_MAP_RETRY_ENV, "1")
    assert ER._v100_map_retry() is True
    ER._V100_MAP_REFUSED.clear()
