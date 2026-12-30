# SPDX-License-Identifier: Apache-2.0
"""FORMHP-LIVE-AUDIT without a packed store (``FLLIPER_FORMHP_CPU_STORE_DIR=off``, as every start script has it): the live experts are held against the checkpoint, repacked as the store's are. And the
log says once what the audit holds them against, or that it does not run and why.

Real are the experts (NVFP4, made up), their way into a card's slots and back into a row, the source and the audit; the cards are the processor."""
from __future__ import annotations

import os
import sys
import threading
import time
from types import SimpleNamespace as NS

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest

np = pytest.importorskip("numpy")
import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from flliper.srt import formhp_construct as fc  # noqa: E402
from flliper.srt import formhp_room_copy as rcm  # noqa: E402
from flliper.srt.layers.moe import formhp_live_audit as LA  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_cascade as sc  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_direct as sd  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_engine as se  # noqa: E402
from flliper.srt.layers.quantization import nvfp4_expert_layouts as nl  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

import test_formhp_construct_nvfp4_wp11b as W  # noqa: E402  (the made-up checkpoint)

register_cpu_ci(est_time=30, suite="base-a-test-cpu")
pytestmark = pytest.mark.skipif(not W.k.cpu_has_avx2(), reason="NOT RUN: the experts of the CPU tier need AVX2")

class Checkpoint(W.SyntheticNvfp4Source):
    """Its global scales are 32-bit numbers, as a checkpoint's tensors are."""

    def _proj(self, n, kk, seed, gs):
        return super()._proj(n, kk, seed, float(np.float32(gs)))


TIERS = [0, 0, 0, 1, 1, 2, 2, 3, 3]                              # 3 homes on the host card, 2 on each partner, 2 on the processor; the slot has the expert's number


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for n in ("", "_S", "_N", "_SWEEP_MIN", "_SLICE"):
        monkeypatch.delenv("FLLIPER_FORMHP_LIVE_AUDIT" + n, raising=False)
    monkeypatch.setenv("FLLIPER_FORMHP_LIVE_AUDIT_BOOT_N", "9")
    monkeypatch.setattr(sc, "_AUDIT", {"source": None, "why": ""})
    monkeypatch.setattr(LA, "_SAID", {"line": None, "first": None})
    se.prepare(["cpu"], wait=True)


def driver(ckpt, wrong=()):
    """``wrong``: {expert: whose bytes stand in its home instead}"""
    wrong = dict(wrong)
    natives = [ckpt.native_expert(0, wrong.get(e, e)) for e in range(len(TIERS))]
    block = lambda: nl.native_to_marlin(fc._native_block(natives))  # noqa: E731
    tier_of, n = np.array([TIERS]), len(TIERS)
    rows = [rcm._ef_cur().ggml_from_native(x.gate, x.up, x.down) for x in natives[7:]]
    tables = NS(tier_of=tier_of, slot_of=np.where(tier_of == 3, -1, np.arange(n)), cpu_row=np.where(tier_of == 3, np.arange(n) - 7, -1))
    lanes = sd.DirectLanes.in_process({0: {0: block()}, 1: {0: block()}})
    drv = NS(executor=NS(tables=tables), store=NS(cpu={0: rows}, host=NS(blocks={0: block()})), mover=sc.ExpertLayoutMover("cpu", mode="gpu"), mailbox=NS(bar=lanes), live_map=NS(version=0),
             state="idle", IDLE="idle", disabled=None, _done=threading.Event())
    drv._done.set()
    return drv


def audited(drv, src):
    aud = LA.LiveAudit(drv, src)
    assert aud.maybe_start(now=100.0, background=False)
    return aud.last


def test_every_home_is_equal_to_the_checkpoints_expert_and_a_wrong_expert_is_found(caplog):
    """The bytes of ANOTHER expert are whole and finite: nothing else in the server sees them."""
    ckpt = Checkpoint()
    source = rcm.RowSource(None, ckpt, write_through=False)
    got = audited(driver(ckpt), source)
    assert got["findings"] == [] and {n: r["checked"] for n, r in got["res"].items()} == {"host": 3, "peer1": 2, "peer2": 2, "cpu": 2}, got
    got = audited(driver(ckpt, {1: 2, 4: 3, 8: 7}), source)
    assert sorted(f.split(" home=")[0] for f in got["findings"]) == ["cpu layer=0 expert=8", "host layer=0 expert=1", "peer1 layer=0 expert=4"], got
    # one flipped bit of a slot
    drv = driver(ckpt)
    drv.store.host.blocks[0].w13[2].view(torch.uint8).reshape(-1)[5] ^= 1
    assert [f.split(" home=")[0] for f in audited(drv, source)["findings"]] == ["host layer=0 expert=2"]


def test_what_differs_from_the_checkpoint_is_named_and_not_replaced(caplog, monkeypatch):
    """A confirmed finding opens an incident: the exchange stops, the expert is replaced or the server halts. That takes the store's record; and a scale that is no number needs no reference."""
    from flliper.srt.layers.moe import formhp_nan_response as nr

    ckpt = Checkpoint()
    source = rcm.RowSource(None, ckpt, write_through=False)
    stored = NS(store=object(), reference=source.reference)
    for src, scale, acted in ((source, None, []), (stored, None, [1]), (source, float("nan"), [1])):
        monkeypatch.setattr(nr, "_CONFIRMED", type(nr._CONFIRMED)(maxlen=256))
        caplog.clear()
        drv = driver(ckpt, {} if scale else {1: 2})
        if scale:
            blk = drv.store.host.blocks[0]
            blk.gs13[1] = scale
            if blk.gs13_f32 is not None:
                blk.gs13_f32[1] = scale
        aud = LA.LiveAudit(drv, src)
        with caplog.at_level("INFO"):
            for now in (100.0, 200.0):                           # the second look confirms
                monkeypatch.setenv("FLLIPER_FORMHP_LIVE_AUDIT_N", "9")
                assert aud.maybe_start(now=now, background=False)
        assert sorted({x[1] for x in nr._CONFIRMED}) == acted, (scale, aud.last)
        assert bool([r for r in caplog.records if "named only" in r.getMessage()]) == (not acted)


def test_the_checkpoint_is_asked_a_quarter_as_often():
    """An expert repacked from it takes the audit's thread ten times as long as one of the store."""
    assert [LA.homes_an_audit(0, 6000, False, s) for s in (1, LA.CKPT_SLOWER)] == [100, 25]
    for src, slow in ((rcm.RowSource(None, Checkpoint()), True), (rcm.RowSource(NS(), None), False), (object(), False)):
        aud = LA.LiveAudit(driver(Checkpoint()), src)
        assert aud.from_ckpt() is slow


def ex():
    return NS(mirror=NS(tier_of=np.array([TIERS])))


@pytest.fixture
def host_storage(monkeypatch):
    """What ``build_for_host`` finds: no store, a checkpoint."""
    from flliper.srt.layers.moe import formhp_cpu_store as cs

    monkeypatch.setattr(cs, "store_from_env", lambda *a: (None, "disabled"))
    monkeypatch.setattr(cs, "ThreadShardSource", lambda d: Checkpoint())
    monkeypatch.setattr(rcm, "room_ram_copy_on", lambda: True)
    monkeypatch.setattr(sc, "_RESCUE", {"source": None})
    return monkeypatch


def lines(caplog):
    return [r.getMessage() for r in caplog.records if r.getMessage().startswith(LA.MARK + " O")]


def test_without_a_store_the_audit_runs_against_the_checkpoint_and_says_so(host_storage, caplog):
    drv = driver(Checkpoint())
    with caplog.at_level("INFO"):
        rcm.build_for_host(ex(), "/models/x")
        for _ in range(3):
            LA.tick(drv)
    assert sc._AUDIT["source"].store is None and drv._live_audit.from_ckpt()
    (line,) = lines(caplog)
    assert " ON: the live experts of host, peer1, peer2, cpu are held against the checkpoint" in line
    drv._live_audit._work.put("end")
    got = audited(driver(Checkpoint(), {1: 2}), sc._AUDIT["source"])
    assert got["res"]["host"] == {"checked": 3, "differ": 1, "skipped": 0}, "the source that is handed over is the one that reads"


@pytest.mark.parametrize("how,why", [("format", "experts of format mxfp4 are not held against the checkpoint"), ("room", "FLLIPER_FORMHP_ROOM_RAM_COPY=0"), ("switch", "FLLIPER_FORMHP_LIVE_AUDIT=0"),
                                     ("nobody", "nobody opened the experts' host storage")])
def test_an_audit_that_does_not_run_says_why_once(host_storage, monkeypatch, caplog, how, why):
    drv, clock = driver(Checkpoint()), [1000.0]
    monkeypatch.setattr(LA.time, "monotonic", lambda: clock[0])
    if how == "format":
        monkeypatch.setattr(rcm, "_ef_cur", lambda: NS(name="mxfp4"))
    if how == "room":
        monkeypatch.setattr(rcm, "room_ram_copy_on", lambda: False)
    if how == "switch":
        monkeypatch.setenv("FLLIPER_FORMHP_LIVE_AUDIT", "0")
    with caplog.at_level("INFO"):
        if how != "nobody":
            rcm.build_for_host(ex(), "/models/x")
        for _ in range(3):
            LA.tick(drv)
        early = lines(caplog)
        clock[0] += LA.SOURCE_LATE_S
        LA.tick(drv)
    assert bool(early) == (how != "nobody"), "during the start the source may still come"
    (line,) = lines(caplog)
    assert " OFF" in line and why in line and [r.levelname for r in caplog.records if r.getMessage() == line] == ["WARNING"]
    assert getattr(drv, "_live_audit", None) is None


def test_a_store_goes_before_the_checkpoint(host_storage):
    from flliper.srt.layers.moe import formhp_cpu_store as cs

    store = NS(dir="/store")
    host_storage.setattr(cs, "store_from_env", lambda *a: (store, ""))
    rcm.build_for_host(ex(), "/models/x")
    src = sc._AUDIT["source"]
    assert src.store is store and src.ckpt is None
    src._from_store = lambda row, l, e: ("the store's", l, e)
    assert src.reference(None, 0, 3) == ("the store's", 0, 3)
