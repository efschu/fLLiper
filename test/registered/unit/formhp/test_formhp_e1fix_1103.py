# SPDX-License-Identifier: Apache-2.0
"""formhp-e1fix-1103: boot 230bc (959850371, 03.11.) -- ``FORMHP-SWAP SCALE-NONFINITE job 448: 1 of 10 spare CPU row(s) carry
non-finite global scales ... layer=45 expert=481 row=30 way=peer2>cpu (nan, nan, nan)`` -> ``FORMHP-SWAP DISABLED``: every expert move off
for the rest of the boot, bs6 rounds broke in. The same line came on 01.11. (bd2ba59fd job 3658 peer2>cpu (nan, nan, nan); fdcc95b4b
job 2545 peer1>cpu (0.0, 0.0, nan)) -- before CpuWarm E1 existed -- always the 3080 -> CPU direct leg.

Pinned:
  * ROBUSTNESS: one non-finite spare row DROPS its flip job (experts quarantined, nothing edited, no scale written, the cascade NOT
    disabled, the next job runs); only ``FLLIPER_FORMHP_SWAP_NONFINITE_DROP_MAX`` consecutive drops disable it by name; switch off =
    the old raise;
  * PRECISION: a dropped job writes no scale and no table -- no row with a non-finite scale goes live;
  * the direct leg's scratch starts its processed global-scale words as NaN: a word the read leaves unwritten lands as NaN (caught by
    the flip's gate), never as a finite garbage scale;
  * F1 (review e1fix): the host scale bytes of the native 5090 -> CPU landing (``hs``: pinned ring slot or pageable fallback, read
    lazily at the flip) start as NaN too -- a stale finite ring value never becomes a live scale;
  * F2: a drop first re-reads every item's SOURCE and re-lands it, bit-exact against what landed (FORMHP-SWAP NONFINITE-DIAG); a
    source that is itself non-finite is live-corrupt -> no drop, the cascade is disabled by name;
  * F3: after a drop every direct-read expert is checked bit-exact (p2p_check_every = 1) for ``_NONFINITE_CHECK_JOBS`` committed jobs
    (default: the rest of the boot);
  * review v3: F4-1 any exception of the rescue's flip before ``send`` is undone (host map back), F4-2 diag_ms / rescue_ms / source
    in the lines, F4-3 the preflight before any row is written; N1 a second independent read separates a transport fault from a
    live-corrupt slot; N2 the diagnosis compares the live source with host storage, and the live-slot audit samples live homes
    per tier against host storage (FEATURE-EFFECT live-slot-audit); 230bf: the DOWN landing's source scales are gated before the
    first byte reaches a 3080 (``_down_scale_gate``), a staging-time finding drops the job;
  * F4: a live-corrupt expert does not compute from its corrupt slot one round longer -- it is re-homed on the CPU tier from host
    storage in ONE commit (host map + peers' record), computes bit-identically to the reference there, and its move back to a 3080
    lands checked bit-exact; without a host-storage source the cascade is disabled by name (as before).
CPU only, one file, plain pytest (never -n).
"""

from __future__ import annotations

import math
import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np  # noqa: E402
import threading  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt import formhp_quarantine as fq  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_cascade as sc  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_direct as sd  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_engine as se  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

import test_formhp_nanscale_1029 as nz  # noqa: E402  (the blocks / rows / foreign store of the nanscale tests)

register_cpu_ci(est_time=40, suite="base-a-test-cpu")

_REAL_P2P_EVERY = sc.p2p_check_every   # before the autouse fixture stubs it


@pytest.fixture(autouse=True)
def _engine(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_CPP_ENGINE", "1")
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_H2C_NATIVE", "1")
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_DIRECT_NATIVE", "1")
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_MOVES", "1")
    monkeypatch.setattr(sc, "p2p_check_every", lambda: 0)
    se.prepare(["cpu"], wait=True)
    fq.QUARANTINE.clear()
    force = getattr(sc, "_P2P_FORCE", {})   # absent before F3: each test fails on its own assertion, not in the fixture
    force["left"] = 0
    rescue = getattr(sc, "_RESCUE", {})
    rescue["source"] = None
    audit = getattr(sc, "_AUDIT", {})
    audit["source"] = None
    yield
    fq.QUARANTINE.clear()
    force["left"] = 0
    rescue["source"] = None
    audit["source"] = None


def _job_with_one_nan_row(job_id=448):
    """A flip job of three spare CPU rows over the deferred landing (H2C_NOWAIT, live default), the middle one NaN (230bc job 448)."""
    flip_cpu = [(45, 28, 470, (1.5, 1.5, 0.25)), (45, 30, 481, (float("nan"),) * 3), (45, 31, 490, (0.5, 0.5, 0.125))]
    moves = [(45, 470, sc.TIER_PEER1, 3, sc.TIER_CPU, 28), (45, 481, sc.TIER_PEER2, 9, sc.TIER_CPU, 30),
             (45, 490, sc.TIER_HOST, 2, sc.TIER_CPU, 31)]
    drv = nz._flip_driver(flip_cpu, moves)
    drv.job.id = job_id
    drv.state = "staging_up"
    drv._cancel = True
    return drv


def test_one_nonfinite_row_drops_the_job_not_the_cascade(monkeypatch, caplog):
    """Red before the fix: ``_commit_flip`` raised FormhpControlError -> the staging error path -> FORMHP-SWAP DISABLED (230bc)."""
    monkeypatch.delenv("FLLIPER_FORMHP_SWAP_NONFINITE_DROP", raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_SWAP_NONFINITE_DROP_MAX", raising=False)
    drv = _job_with_one_nan_row()
    with caplog.at_level("ERROR"):
        sc.CascadeSwapDriver._commit_flip(drv)   # no raise
    assert drv.job is None and drv.state == "idle" and drv._cancel is False   # dropped, the cascade idles for the next job
    assert drv.store.writes == [] and not getattr(drv, "_in_commit", False)   # PRECISION: nothing went live, no scale written
    assert drv.skips["nonfinite_drop"] == 1 and drv._nonfinite_run == 1 and drv.scale_nonfinite == 1
    assert (45, 481) in fq.QUARANTINE and (45, 470) not in fq.QUARANTINE   # only the bad expert leaves the planners' reach
    msgs = [r.getMessage() for r in caplog.records]
    assert any("FORMHP-SWAP SCALE-NONFINITE job 448" in m and "way=peer2>cpu" in m for m in msgs)
    assert any("FORMHP-SWAP job=448 DROPPED by SCALE-NONFINITE" in m and "the swap goes on" in m for m in msgs)


def test_consecutive_drops_beyond_the_limit_disable_by_name(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_NONFINITE_DROP_MAX", "2")
    drv = _job_with_one_nan_row()
    run = 0
    for jid in (1, 2):
        d = _job_with_one_nan_row(jid)
        d._nonfinite_run = run
        sc.CascadeSwapDriver._commit_flip(d)
        assert d.job is None
        run = d._nonfinite_run
    drv._nonfinite_run = run
    with pytest.raises(sc.ScaleNonfiniteError, match="layer=45 expert=481 row=30 way=peer2>cpu"):
        sc.CascadeSwapDriver._commit_flip(drv)   # the third in a row: the old error path (FORMHP-SWAP DISABLED by name)
    assert drv.store.writes == []
    assert issubclass(sc.ScaleNonfiniteError, sc.FormhpControlError)


def test_switch_off_keeps_the_old_raise(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_NONFINITE_DROP", "0")
    drv = _job_with_one_nan_row()
    with pytest.raises(sc.FormhpControlError):
        sc.CascadeSwapDriver._commit_flip(drv)
    assert drv.store.writes == []


def test_direct_leg_unwritten_scale_word_lands_nan_not_garbage(monkeypatch):
    """The 3080 -> CPU direct leg reads the 3080's slots into a scratch; a processed global-scale word the read leaves unwritten was
    whatever torch.empty handed out (finite garbage would go live silently). Now it is NaN -> the landing hands back NaN -> the gate."""
    peers = {s: {l: nz._block(100 + 10 * s + l) for l in range(2)} for s in range(2)}
    lanes = sd.DirectLanes.in_process(peers)
    monkeypatch.setattr(se, "run_moves", lambda *a, **kw: None)   # the lanes' Python reads (field by field)
    real = lanes._read

    def lossy(seat, layer, f, slot, dst):   # the read of slot 4's two processed scale words never lands
        if f in ("gs13", "gs2") and int(slot) == 4:
            return None
        return real(seat, layer, f, slot, dst)

    lanes._read = lossy
    junk = torch.full((1 << 16,), 0.75, dtype=torch.bfloat16)   # the allocator's recent bytes: finite, plausible scales
    del junk
    items = [(0, 11, 3, 0), (0, 12, 4, 1), (1, 13, 0, 2)]
    blk = lanes.read_fields(1, 5, items, nz._block(1, side="mixed"))
    assert torch.isnan(blk.gs13[1].float()).all() and torch.isnan(blk.gs2[1].float()).all()
    assert torch.isfinite(blk.gs13[0].float()).all() and torch.isfinite(blk.gs13[2].float()).all()
    got = nz._land([(blk, list(range(len(items))))], [nz._row() for _ in items], defer=True)
    assert all(math.isnan(v) for v in got[1])                # the unwritten row: NaN, the flip's gate drops its job
    assert all(math.isfinite(v) for i in (0, 2) for v in got[i])


# -- F1 ---------------------------------------------------------------------------------------------------------------------
def test_f1_unwritten_host_scale_bytes_read_nan_not_a_stale_ring_value(monkeypatch):
    """The native landing's gather leaves the scale words unwritten (the ops of 2 / 4 bytes dropped); ``hs`` is handed out holding a
    stale finite pattern (a reused pinned ring slot). Red before F1: the lazy scales read 0.75-ish finite values -> live."""
    blk = nz._block(3)
    real_submit = sc._swapcpp.submit_copies

    def lossy(dev, host, ops, what):
        if what == "h2c_gather":
            ops = ops[ops["width"] > 4]
        return real_submit(dev, host, ops, what)

    monkeypatch.setattr(sc._swapcpp, "submit_copies", lossy)
    real_empty = torch.empty

    def stale_empty(*a, **kw):
        t = real_empty(*a, **kw)
        if kw.get("dtype") is torch.uint8 and t.dim() == 1:
            t.fill_(0x3F)   # bf16 0x3F3F ~ 0.746, fp32 0x3F3F3F3F ~ 0.747: plausible scales
        return t

    monkeypatch.setattr(torch, "empty", stale_empty)
    ids = [1, 4]
    got = nz._land([(blk, ids)], [nz._row() for _ in ids], defer=True)
    monkeypatch.setattr(torch, "empty", real_empty)
    for sc3 in got:
        assert all(math.isnan(v) for v in sc3), sc3


def test_f1_prefill_layout():
    n = 3
    hs = torch.zeros(12 * n, dtype=torch.uint8)
    sc._nan_prefill_scales(hs, n)
    h = hs.numpy()
    assert (h[:8 * n].view("<u4") == 0x7FC00000).all() and (h[8 * n:].view("<u2") == 0xFFFF).all()


# -- F2 ---------------------------------------------------------------------------------------------------------------------
def _diag_driver(poison_src=False, poison_landed=True):
    """A flip job of three 3080 -> CPU items over the direct lanes, landed for real (read_fields + slots_into_rows); the middle
    row's landed scale replaced by NaN (a transport fault) and / or the 3080 source slot's processed gs13 NaN (live corrupt)."""
    from types import SimpleNamespace

    peers = {s: {l: nz._block(100 + 10 * s + l) for l in range(2)} for s in range(2)}
    lanes = sd.DirectLanes.in_process(peers)
    host = {l: nz._block(1) for l in range(2)}
    rows = [nz._row() for _ in range(8)]
    mv = sc.ExpertLayoutMover("cpu", mode="gpu")
    items = [(0, 11, sc.TIER_PEER2, 3, 5), (0, 12, sc.TIER_PEER2, 4, 6), (0, 13, sc.TIER_PEER1, 0, 7)]
    flip_cpu, moves = [], []
    for l, e, tier, slot, r in items:
        blk = lanes.read_fields(tier - 1, 9, [(l, e, slot, 0)], host[l])
        (sg, su, sd_), = [sc._row_scales(x) for x in mv.slots_into_rows([(blk, [0])], [rows[r]], defer=False)]
        flip_cpu.append((l, r, e, (sg, su, sd_)))
        moves.append((l, e, tier, slot, sc.TIER_CPU, r))
    if poison_landed:
        l, r, e, _s = flip_cpu[1]
        flip_cpu[1] = (l, r, e, (float("nan"),) * 3)
    if poison_src:
        peers[1][0].gs13[4] = float("nan")
    drv = nz._flip_driver(flip_cpu, moves)
    drv.store.cpu = {0: rows}
    drv.store.host = SimpleNamespace(blocks=host)
    drv.mover = mv
    drv.mailbox = SimpleNamespace(bar=lanes)
    drv.state, drv._cancel = "staging_up", True
    return drv


def test_f2_drop_diagnoses_every_item_against_its_source(caplog):
    drv = _diag_driver()
    with caplog.at_level("ERROR"):
        sc.CascadeSwapDriver._commit_flip(drv)
    assert drv.job is None and drv.skips["nonfinite_drop"] == 1
    diag = [r.getMessage() for r in caplog.records if "NONFINITE-DIAG" in r.getMessage()]
    assert diag and "checked=3 equal=2 differ=1 src_nonfinite=0 transport=0 unchecked=0 diag_ms=" in diag[0], diag
    assert "layer=0 expert=12 row=6 src=peer2:4" in diag[0]
    assert drv.store.writes == []


def test_f2_live_corrupt_source_without_a_rescue_source_disables_by_name(caplog):
    """Red before F2: the drop swallowed it -- the corrupt 3080 slot kept routing tokens while the cascade moved on around it.
    Without a host-storage source (room RAM copy off) F4 cannot re-home it: the cascade is disabled by name, as before."""
    drv = _diag_driver(poison_src=True)
    with caplog.at_level("ERROR"):
        with pytest.raises(sc.ScaleNonfiniteError):
            sc.CascadeSwapDriver._commit_flip(drv)
    msgs = [r.getMessage() for r in caplog.records]
    assert any("LIVE-CORRUPT source" in m and "expert=12" in m for m in msgs)
    assert any("LIVE-CORRUPT rescue FAILED" in m for m in msgs)
    assert not drv.skips.get("nonfinite_drop") and drv.store.writes == []


# -- F3 ---------------------------------------------------------------------------------------------------------------------
def test_f3_after_a_drop_every_direct_expert_is_checked(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_NONFINITE_CHECK_JOBS", "2")
    drv = _diag_driver()   # landed under the fixture's stub (no sampled checks while building the job)
    monkeypatch.setattr(sc, "p2p_check_every", _REAL_P2P_EVERY)   # the real rule from here on
    base = sc.p2p_check_every()
    assert base != 1
    sc.CascadeSwapDriver._commit_flip(drv)
    assert drv.job is None and sc.p2p_check_every() == 1
    lanes = sd.DirectLanes.in_process({0: {0: nz._block(5)}})
    assert len(lanes._native_checks(list(range(7)), 7)) == 7   # every expert of the direct read checked
    sc._p2p_force_job_done()
    assert sc.p2p_check_every() == 1
    sc._p2p_force_job_done()
    assert sc.p2p_check_every() == base   # N committed jobs later: the sampled rule again
    src = open(sc.__file__).read()
    body = src[src.index("    def _commit_flip(self)"):]
    body = body[: body.index("\n    def ", 10)]
    assert body.index("scales = self._flip_cpu_scales(job)") < body.index("_p2p_force_job_done()") < body.index("self._in_commit = True")


def test_f3_default_is_the_rest_of_the_boot(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_SWAP_NONFINITE_CHECK_JOBS", raising=False)
    drv = _diag_driver()
    sc.CascadeSwapDriver._commit_flip(drv)
    assert sc._P2P_FORCE["left"] == -1
    for _ in range(100):
        sc._p2p_force_job_done()
    assert sc._P2P_FORCE["left"] == -1


# -- F4 ---------------------------------------------------------------------------------------------------------------------
class _StoreSource:
    """``RowSource.fill`` of a host store holding the expert's correct ggml copy (bytes + scales)."""

    def __init__(self, ref, scales):
        self.ref, self.scales, self.reads = ref, scales, 0
        self.stats = {"store": 0, "ckpt": 0}

    def fill(self, row, l, e):
        self.reads += 1
        self.stats["store"] += 1
        row.gu.copy_(self.ref.gu)
        row.down.copy_(self.ref.down)
        return self.scales


def _rescue_driver():
    """The F2 job with the 3080 source of expert 12 (layer 0, peer2 slot 4) corrupt, the host map / live map / control wired."""
    from types import SimpleNamespace

    from flliper.srt.layers.moe.formhp_tier_map import ExpertTierMap

    drv = _diag_driver(poison_src=False)
    ref_row = drv.store.cpu[0][6]
    ref = type(ref_row)(ref_row.gu.clone(), ref_row.down.clone(), 1.0, 1.0, 1.0)
    l, r, e, ref_sc = 0, 6, 12, None
    lanes = drv.mailbox.bar
    blk = lanes.read_fields(1, 9, [(0, 12, 4, 0)], drv.store.host.blocks[0])
    (ref_sc,) = [sc._row_scales(x) for x in drv.mover.slots_into_rows([(blk, [0])], [ref], defer=False)]
    ref.sg, ref.su, ref.sd = ref_sc
    lanes.peer_blocks[1][0].gs13[4] = float("nan")   # the 3080's live slot of expert 12 is corrupt now
    drv.store.cpu[0][6].gu.fill_(0x11)              # what the job landed there from it (garbage)
    E = 16
    tier_of = np.full((1, E), sc.TIER_HOST, np.int64)
    slot_of = np.arange(E, dtype=np.int64).reshape(1, E)
    cpu_row = np.full((1, E), -1, np.int64)
    tier_of[0, 11], tier_of[0, 12], tier_of[0, 13] = sc.TIER_PEER2, sc.TIER_PEER2, sc.TIER_PEER1
    slot_of[0, 11], slot_of[0, 12], slot_of[0, 13] = 3, 4, 0
    drv.executor = SimpleNamespace(tables=SimpleNamespace(tier_of=tier_of, slot_of=slot_of, cpu_row=cpu_row))
    drv.live_map = ExpertTierMap(torch.from_numpy(tier_of.copy()).to(torch.uint8), torch.from_numpy(slot_of.copy()).to(torch.int16),
                                 torch.from_numpy(cpu_row.copy()).to(torch.int32))
    sent = []
    drv.control = SimpleNamespace(acked=lambda: True, send=lambda cells, fp, kind=None, job=None: sent.append((np.asarray(cells), kind)))
    drv._events_ok = lambda: False
    drv._commit_pending = None
    drv._note_record = lambda: None
    drv.holder = {}
    return drv, ref, ref_sc, sent


def test_f4_live_corrupt_expert_is_rehomed_from_host_storage_and_computes_bit_identically(caplog):
    """Red before F4: LIVE-CORRUPT disabled the cascade and expert 12 went on computing from its corrupt peer2 slot."""
    from flliper.srt.layers.moe import formhp_cpu_tier as T

    drv, ref, ref_sc, sent = _rescue_driver()
    src = _StoreSource(ref, ref_sc)
    sc.set_rescue_source(src)
    fq.add(0, 12, "test: quarantined by the gate")
    with caplog.at_level("ERROR"):
        sc.CascadeSwapDriver._commit_flip(drv)   # no raise: rescued + the rest of the job dropped
    msgs = [r.getMessage() for r in caplog.records]
    assert any("LIVE-CORRUPT RESCUED 1 expert(s)" in m and "layer=0 expert=12 peer2:4 -> cpu:6" in m and "source=store" in m
               and "rescue_ms=" in m for m in msgs), msgs
    assert any("NONFINITE-DIAG" in m and "src_nonfinite=1" in m and "diag_ms=" in m for m in msgs)
    tt = drv.executor.tables
    assert (int(tt.tier_of[0, 12]), int(tt.slot_of[0, 12]), int(tt.cpu_row[0, 12])) == (sc.TIER_CPU, -1, 6)
    assert (int(drv.live_map.tier_of[0, 12]), int(drv.live_map.cpu_row[0, 12])) == (sc.TIER_CPU, 6)   # the next lookup: CPU
    assert len(sent) == 1 and sent[0][0].reshape(-1, 5).tolist() == [[0, 12, sc.TIER_CPU, -1, 6]]     # the peers' record
    assert int(tt.tier_of[0, 11]) == sc.TIER_PEER2 and int(tt.tier_of[0, 13]) == sc.TIER_PEER1          # the rest: not committed
    assert src.reads == 2 and drv.store.writes == [(0, 6) + tuple(ref_sc)]
    assert drv.holder[0][6] == 12 and (0, 12) not in fq.QUARANTINE and drv.job is None
    row = drv.store.cpu[0][6]
    assert torch.equal(row.gu, ref.gu) and torch.equal(row.down, ref.down)
    # the next lookup computes with the host copy: bit-identical to the reference expert
    live = type(row)(row.gu, row.down, *drv.store.writes[0][2:])
    c = tuple(sorted(os.sched_getaffinity(0))[:2])
    x = torch.randn(3, nz.HID, generator=torch.Generator().manual_seed(7))
    with T.CpuTier(ccds=[T.Ccd(0, c, c)], knobs=dict(hugepages=0)) as tier:
        a, b = tier.run([(live, x), (ref, x)])
    assert torch.equal(a.view(torch.int32), b.view(torch.int32))
    assert torch.isfinite(a).all()


def test_f4_move_back_to_the_3080_lands_checked_bit_exact(monkeypatch):
    """After the rescue the expert may go back to a card: its landing into the (formerly corrupt) peer2 slot runs with EVERY expert
    checked bit-exact (F3) and the slot holds finite, identical bytes before any map routes to it again."""
    from flliper.srt.layers.quantization import nvfp4_expert_layouts as nl

    drv, ref, ref_sc, _sent = _rescue_driver()
    sc.set_rescue_source(_StoreSource(ref, ref_sc))
    sc.CascadeSwapDriver._commit_flip(drv)
    monkeypatch.setattr(sc, "p2p_check_every", _REAL_P2P_EVERY)
    assert sc.p2p_check_every() == 1
    fields, _exact = drv.mover.cpu_to_marlin_stacked([ref])
    f = {n: t.contiguous() for n, t in fields.items()}
    blk = nl.MarlinExpertBlock(f["w13"], f["w2"], f["s13"], f["s2"], f["gs13"].reshape(1, 1), f["gs2"].reshape(1, 1), None, None)
    lanes = drv.mailbox.bar
    c0 = lanes.check["down_checked"]
    lanes.write_runs(1, 10, [(0, 12, 0, 4)], {0: blk})
    assert lanes.check["down_checked"] == c0 + 1 and lanes.check["mismatch"] == 0
    peer = lanes.peer_blocks[1][0]
    for name in ("w13", "w2", "s13", "s2", "gs13", "gs2"):
        a, b = getattr(peer, name)[4].contiguous(), getattr(blk, name)[0].contiguous()
        assert torch.equal(a.view(torch.uint8), b.view(torch.uint8)), name   # bytes (fp8 block scales may hold NaN codes)
    assert torch.isfinite(peer.gs13[4].float()).all()


# -- review v3: F4-1 / F4-3 -------------------------------------------------------------------------------------------------
def test_f4_1_an_exception_before_send_restores_the_host_map(monkeypatch):
    """Red before F4-1: apply_cells raising after the host tables flipped left the host map rescued and the peers not (ranks diverge)."""
    drv, ref, ref_sc, sent = _rescue_driver()
    sc.set_rescue_source(_StoreSource(ref, ref_sc))

    def boom(*a, **kw):
        raise RuntimeError("apply_cells failed")

    monkeypatch.setattr(sc, "apply_cells", boom)
    with pytest.raises(RuntimeError, match="apply_cells failed"):
        sc.CascadeSwapDriver._commit_flip(drv)
    tt = drv.executor.tables
    assert (int(tt.tier_of[0, 12]), int(tt.slot_of[0, 12]), int(tt.cpu_row[0, 12])) == (sc.TIER_PEER2, 4, -1)   # undone
    assert sent == []


def test_f4_3_preflight_refusal_writes_no_row():
    drv, ref, ref_sc, sent = _rescue_driver()
    src = _StoreSource(ref, ref_sc)
    sc.set_rescue_source(src)
    calls = [0]

    def preflight(n):   # the commit entry's own preflight passes, the rescue's is refused
        calls[0] += 1
        return None if calls[0] == 1 else "capacity"

    drv.control.preflight = preflight
    drv.skips["publish_busy"] = 0
    with pytest.raises(sc.ScaleNonfiniteError):
        sc.CascadeSwapDriver._commit_flip(drv)
    assert src.reads == 0 and drv.store.writes == [] and sent == []   # nothing filled, finished or registered


# -- N1 ---------------------------------------------------------------------------------------------------------------------
def test_n1_a_transport_fault_is_not_named_live_corrupt(caplog):
    """The slot is fine; the diagnosis' first read (the moves job into the NaN-prefilled scratch) hands back NaN scale words. The
    second, independent field read is finite -> ``transport``, the job is dropped, no rescue, no disable."""
    drv = _diag_driver()
    lanes = drv.mailbox.bar
    real = lanes.read_fields

    def lossy(seat, job, items, like, rec=None):
        blk = real(seat, job, items, like)
        if any(int(it[2]) == 4 for it in items):
            blk.gs13.fill_(float("nan"))
        return blk

    lanes.read_fields = lossy
    with caplog.at_level("ERROR"):
        sc.CascadeSwapDriver._commit_flip(drv)
    msgs = [r.getMessage() for r in caplog.records]
    diag = [m for m in msgs if "NONFINITE-DIAG" in m]
    assert diag and "src_nonfinite=0 transport=1" in diag[0], diag
    assert drv.job is None and drv.skips["nonfinite_drop"] == 1
    assert not any("LIVE-CORRUPT" in m for m in msgs)


# -- N2: the diagnosis against host storage ---------------------------------------------------------------------------------
class _AuditSource:
    """``RowSource._from_store`` of a store with the correct copies {(l, e): (row, scales)}."""

    def __init__(self, refs):
        self.refs = refs

    def _from_store(self, row, l, e):
        got = self.refs.get((int(l), int(e)))
        if got is None:
            return None
        ref, scs = got
        row.gu.copy_(ref.gu)
        row.down.copy_(ref.down)
        return scs


def _reland(mv, blk, slot):
    row = nz._row()
    (scs,) = [sc._row_scales(x) for x in mv.slots_into_rows([(blk, [slot])], [row], defer=False)]
    return row, tuple(scs)


def test_n2_diag_finds_finite_garbage_in_the_live_source_against_host_storage(caplog):
    """Expert 11's live peer2 slot holds a finite garbage byte in w13 BEFORE the job landed it: the landed row and the re-landed source
    agree (both garbage) -- only host storage tells. Red before N2: ``equal`` for expert 11."""
    from types import SimpleNamespace

    peers_probe = sd.DirectLanes.in_process({1: {0: nz._block(110)}})
    mv = sc.ExpertLayoutMover("cpu", mode="gpu")
    good = {(0, 11): _reland(mv, peers_probe.read_fields(1, 1, [(0, 11, 3, 0)], nz._block(1)), 0)}
    orig = nz._block

    def corrupt_block(seed, side=None):
        b = orig(seed, side)
        if seed == 110:
            b.w13[3].view(torch.uint8).reshape(-1)[17] ^= 0x10   # finite garbage in expert 11's live slot (peer2 slot 3)
        return b

    nz._block = corrupt_block
    try:
        drv = _diag_driver()
    finally:
        nz._block = orig
    sc.set_audit_source(_AuditSource(good))
    with caplog.at_level("ERROR"):
        with pytest.raises(sc.ScaleNonfiniteError):   # live corrupt, no rescue source wired -> disabled by name
            sc.CascadeSwapDriver._commit_flip(drv)
    diag = [r.getMessage() for r in caplog.records if "NONFINITE-DIAG" in r.getMessage()]
    assert diag and "layer=0 expert=11 row=5 src=peer2:3 differs from host storage" in diag[0], diag


# -- 230bf: the DOWN landing's source gate ----------------------------------------------------------------------------------
def test_down_landed_gate_refuses_a_nonfinite_scale_in_a_written_3080_slot():
    """Red before the gate: a DOWN staging that left a non-finite scale word in a 3080 spare slot went to the commit, and the flip
    routed tokens to it (230bf: 20 min of garbage in layer 47). The slots' words are read back (ONE engine job of raw addresses)."""
    peers = {0: {0: nz._block(100)}, 1: {0: nz._block(110)}}
    lanes = sd.DirectLanes.in_process(peers)
    peers[0][0].gs13[6] = float("nan")   # what the write left in seat 0's slot 6 (expert 33)
    with pytest.raises(sc.ScaleNonfiniteError, match="layer=0 expert=33 -> seat0:6"):
        sd.landed_scale_gate(lanes, [(0, 0, 31, 5), (0, 0, 33, 6), (1, 0, 35, 2)], torch.bfloat16, torch.device("cpu"), 7)
    assert (0, 33) in fq.QUARANTINE and (0, 31) not in fq.QUARANTINE
    assert sd.landed_scale_gate(lanes, [(0, 0, 31, 5), (1, 0, 35, 2)], torch.bfloat16, torch.device("cpu"), 8) == 4


def test_down_landed_gate_runs_at_the_end_of_the_down_staging():
    """The cascade's hook: the flip job's direct 3080 destinations (5090 -> 3080 ``bdown`` and CPU -> 3080 ``cdirect``) are gated."""
    from types import SimpleNamespace

    peers = {0: {0: nz._block(100)}, 1: {0: nz._block(110)}}
    lanes = sd.DirectLanes.in_process(peers)
    peers[1][0].gs2[3] = float("inf")
    job = SimpleNamespace(id=12, flip=True, bdown=[(0, 0, 0, 21, 0, 4, 0, 0)], cdirect={(0, 22)},
                          flip_dst={(0, 21): (sc.TIER_PEER1, 5), (0, 22): (sc.TIER_PEER2, 3)}, step=lambda *a: None)
    drv = SimpleNamespace(mailbox=SimpleNamespace(bar=lanes), store=SimpleNamespace(host=SimpleNamespace(blocks={0: nz._block(1)})))
    with pytest.raises(sc.ScaleNonfiniteError, match="layer=0 expert=22 -> seat1:3"):
        sc.CascadeSwapDriver._down_landed_gate(drv, job)
    peers[1][0].gs2[3] = 1.0
    sc.CascadeSwapDriver._down_landed_gate(drv, job)
    assert drv.landed_gate_words == 4


def test_staging_scale_finding_drops_the_job_in_tick(monkeypatch):
    """The DOWN gate raises in the staging; the boundary's tick drops the job (nothing committed) instead of disabling the cascade."""
    import threading
    from types import SimpleNamespace


    drv = _job_with_one_nan_row(77)
    d = object.__new__(sc.CascadeSwapDriver)
    d.__dict__.update(drv.__dict__)
    d.ticks, d._tick_ev, d.recorder, d.disabled = 0, threading.Event(), None, None
    d.executor = type("Ex", (), {"tuner": None})()
    d.host = type("H", (), {"next_layer": 0})()
    d._oom_log_flush = lambda: None
    d._summary = lambda: None
    d._in_commit = False
    disabled = []
    d._disable = lambda exc: disabled.append(exc)

    def adv():
        raise sc.ScaleNonfiniteError("DOWN landing seat 0 job 77: 1 source(s) carry non-finite global scales")

    d._advance = adv
    sc.CascadeSwapDriver.tick(d)
    assert disabled == [] and d.job is None and d.skips["nonfinite_drop"] == 1


# -- N2: the live-slot audit ------------------------------------------------------------------------------------------------
def _audit_driver():
    from types import SimpleNamespace

    from flliper.srt.layers.moe import formhp_live_audit as la

    peers = {0: {0: nz._block(100)}, 1: {0: nz._block(110)}}
    lanes = sd.DirectLanes.in_process(peers)
    host = {0: nz._block(1)}
    mv = sc.ExpertLayoutMover("cpu", mode="gpu")
    E = 9
    tier_of = np.zeros((1, E), np.int64)
    slot_of = np.arange(E, dtype=np.int64).reshape(1, E)
    cpu_row = np.full((1, E), -1, np.int64)
    refs = {}
    for e in range(3):                       # host slots 0-2
        refs[(0, e)] = _reland(mv, host[0], e)
    for e, seat in ((3, 0), (4, 0), (5, 1), (6, 1)):   # 3080 slots
        tier_of[0, e] = seat + 1
        refs[(0, e)] = _reland(mv, peers[seat][0], e)
    rows = [nz._row() for _ in range(4)]
    for e, r in ((7, 0), (8, 1)):            # CPU rows
        tier_of[0, e], slot_of[0, e], cpu_row[0, e] = 3, -1, r
        row, scs = _reland(mv, host[0], e)
        rows[r].gu.copy_(row.gu)
        rows[r].down.copy_(row.down)
        rows[r].sg, rows[r].su, rows[r].sd = scs
        refs[(0, e)] = (row, scs)
    drv = SimpleNamespace(executor=SimpleNamespace(tables=SimpleNamespace(tier_of=tier_of, slot_of=slot_of, cpu_row=cpu_row)),
                          store=SimpleNamespace(cpu={0: rows}, host=SimpleNamespace(blocks=host)), mover=mv,
                          mailbox=SimpleNamespace(bar=lanes), live_map=SimpleNamespace(version=0), state="idle", IDLE="idle",
                          disabled=None, _done=threading.Event())
    drv._done.set()
    return drv, la.LiveAudit(drv, _AuditSource(refs)), peers


def test_n2_live_audit_finds_a_corrupt_3080_slot_against_host_storage(monkeypatch, caplog):
    """Red before N2: nothing compared a LIVE home with host storage (230bf: 20 min of a corrupt peer1 slot)."""
    from flliper.srt import feature_effect as fe
    from flliper.srt.layers.moe import formhp_live_audit as la

    monkeypatch.setenv("FLLIPER_FORMHP_LIVE_AUDIT_BOOT_N", "9")
    drv, aud, peers = _audit_driver()
    peers[0][0].w13[4].view(torch.uint8).reshape(-1)[5] ^= 0x01   # finite garbage in peer1's live slot of expert 4
    with caplog.at_level("INFO"):
        assert aud.maybe_start(now=100.0, background=False)
    r = aud.last["res"]
    assert r["host"] == {"checked": 3, "differ": 0, "skipped": 0} and r["cpu"] == {"checked": 2, "differ": 0, "skipped": 0}
    assert r["peer1"] == {"checked": 2, "differ": 1, "skipped": 0} and r["peer2"]["differ"] == 0
    msgs = [x.getMessage() for x in caplog.records]
    assert any("FORMHP-LIVE-AUDIT FINDING peer1 layer=0 expert=4 home=4 differ" in m for m in msgs)
    assert not aud.busy and drv._audit_busy is False
    f = fe._FEATURES[la.FE_NAME]
    line = fe.line_for(f, 60.0)
    assert "name=live-slot-audit" in line and "verdict=HARM" in line and "peer1_differ=1" in line and "host_checked=3" in line
    f.clear()
    assert not aud.maybe_start(now=110.0, background=False)   # the period (30 s) has not passed
    drv.state = "staging_down"
    assert not aud.maybe_start(now=200.0, background=False)   # never beside a staged job


def test_n2_live_audit_discards_results_when_the_map_moved(monkeypatch):
    drv, aud, _peers = _audit_driver()
    monkeypatch.setenv("FLLIPER_FORMHP_LIVE_AUDIT_BOOT_N", "1")
    real = aud._compare

    def moving(*a):
        drv.live_map.version += 1   # a KV-elastic grow edits the map during the audit
        return real(*a)

    aud._compare = moving
    aud.maybe_start(now=100.0, background=False)
    assert aud.last["map_moved"] is True


# == v5a (review e1fix v4): every landing way gated ==========================================================================
def _packed_rows(n=2, poison=None, field="gs13"):
    blk = nz._block(1)
    codec = sc.MarlinPayloadCodec.from_block(blk)
    rows = torch.zeros((n, codec.nbytes), dtype=torch.uint8)
    for i in range(n):
        f = {k_: getattr(blk, k_)[i:i + 1] for k_ in sc.block_fields(blk)}
        codec.pack(f, (float("nan"), float("nan")), rows[i])
    if poison is not None:
        a, nb = codec.offsets[field]
        rows[poison, a:a + nb].view(codec.shapes[field][1]).fill_(float("nan"))
    return codec, rows


def _with_hdr(rows):
    """formhp-hdrgap-1111 (A3): a mailbox row is [header _HDR_BYTES | payload]; ``_packed_rows`` builds payload-only rows."""
    return torch.cat([torch.zeros((rows.shape[0], sc._HDR_BYTES), dtype=torch.uint8), rows], dim=1)



def test_v5_mailbox_rows_gate_catches_a_nonfinite_scale_in_host_memory():
    codec, rows = _packed_rows(3, poison=1, field="gs2")
    with pytest.raises(sc.ScaleNonfiniteError, match="layer=0 expert=8 gs2"):
        sc.mailbox_rows_scale_gate(codec, _with_hdr(rows), ["layer=0 expert=7", "layer=0 expert=8", "layer=0 expert=9"], "DOWN mailbox")
    assert (0, 8) in fq.QUARANTINE
    codec, rows = _packed_rows(3)
    sc.mailbox_rows_scale_gate(codec, _with_hdr(rows), ["a", "b", "c"], "ok")


def test_v5_mailbox_down_gate_before_land_and_before_a_non_flip_commit():
    """Red before v5: the mailbox DOWN leg (live after a P2P mismatch) reached LAND / COMMIT with no scale check."""
    from types import SimpleNamespace

    codec, rows = _packed_rows(2, poison=0)
    rows = _with_hdr(rows)
    mb = SimpleNamespace(codec=codec, rows=lambda s_, d_, k, n: rows[k:k + n])
    job = SimpleNamespace(id=5, flip=True, land_sent=False, down=[(0, 0, 3, 44, 0, 1), (0, 1, 3, 45, 0, 2)], bdown=[])
    drv = SimpleNamespace(mailbox=mb, job=job)
    with pytest.raises(sc.ScaleNonfiniteError, match="layer=3 expert=44"):
        sc.CascadeSwapDriver._send_land(drv)
    job2 = SimpleNamespace(id=6, flip=False, down=job.down, commit_parts=None)
    drv2 = SimpleNamespace(mailbox=mb, job=job2, state="staging_up", COMMITTING="committing", _map_bound_drop=lambda j: False)
    drv2._commit_body = lambda: sc.CascadeSwapDriver._commit_body(drv2)   # ``_commit`` is a wrapper around ``_commit_body`` since p1-cascade (commit_first_now booking)
    with pytest.raises(sc.ScaleNonfiniteError):
        sc.CascadeSwapDriver._commit(drv2)


def test_v5_cpu_source_rows_even_sequence_and_finite_scales():
    from types import SimpleNamespace

    rows = [SimpleNamespace(sg=1.0, su=1.0, sd=1.0) for _ in range(3)]   # ExpertGGML refuses a NaN scale in its setter
    seq = {(2, 0): 4, (2, 1): 7, (2, 2): 2}
    st = SimpleNamespace(cpu={2: rows}, row_seq=lambda l, r: seq[(l, r)])
    with pytest.raises(sc.ScaleNonfiniteError, match="cpu_row=1 seq=7"):
        sc.down_source_rows_gate(st, [(2, 0, 10), (2, 1, 11)], "DOWN")
    rows[2].sd = float("nan")
    with pytest.raises(sc.ScaleNonfiniteError, match="cpu_row=2 scales"):
        sc.down_source_rows_gate(st, [(2, 2, 12)], "DOWN")
    seqs = sc.down_source_rows_gate(st, [(2, 0, 10)], "DOWN")
    seq[(2, 0)] = 6   # a writer stepped the row while it was converted
    with pytest.raises(sc.ScaleNonfiniteError, match="torn"):
        sc.down_source_rows_recheck(st, [(2, 0, 10)], seqs, "DOWN")


def test_v5_converted_cpu_experts_and_5090_destinations_gated():
    from types import SimpleNamespace

    fields, _exact = sc.ExpertLayoutMover("cpu", mode="gpu").cpu_to_marlin_stacked(nz._ggml_experts(3, 9))
    f = {k_: t.contiguous().clone() for k_, t in fields.items()}
    assert sc._converted_gate(f, [(1, 0, 20), (1, 1, 21), (1, 2, 22)], "conv") == 6
    f["gs13"].view(-1)[2] = float("inf")
    with pytest.raises(sc.ScaleNonfiniteError, match="layer=1 expert=22 cpu_row=2 gs13"):
        sc._converted_gate(f, [(1, 0, 20), (1, 1, 21), (1, 2, 22)], "conv")
    host = {0: nz._block(1)}
    job = SimpleNamespace(id=3, flip=True, flip_dst={(0, 30): (sc.TIER_HOST, 5), (0, 31): (sc.TIER_PEER1, 2)}, step=lambda *a: None)
    drv = SimpleNamespace(store=SimpleNamespace(host=SimpleNamespace(blocks=host)))
    sc.CascadeSwapDriver._host_landed_gate(drv, job)
    host[0].gs2[5] = float("nan")
    with pytest.raises(sc.ScaleNonfiniteError, match="layer=0 expert=30 host_slot=5 gs2"):
        sc.CascadeSwapDriver._host_landed_gate(drv, job)


def test_v5_down_checks_every_expert(monkeypatch):
    monkeypatch.setattr(sc, "p2p_check_every", lambda: 16)
    monkeypatch.delenv("FLLIPER_FORMHP_SWAP_P2P_CHECK_DOWN_EVERY", raising=False)
    assert sc.p2p_check_every_down() == 1
    lanes = sd.DirectLanes.in_process({0: {0: nz._block(5)}})
    assert len(lanes._native_checks(list(range(8)), 8, down=True)) == 8
    assert len(lanes._native_checks(list(range(8)), 8)) < 8          # UP keeps the sampled rule
    monkeypatch.setattr(sc, "p2p_check_every", lambda: 0)
    assert sc.p2p_check_every_down() == 0                              # the base switch still turns every check off


def test_v5_pageable_scale_buffer_takes_the_torch_path():
    src = open(sc.__file__).read()
    i = src.index("hs = pin_ring().alloc((12 * n,), torch.uint8)")
    body = src[i:i + 900]
    assert "if dev.type == \"cuda\" and not _is_pinned_gated(hs, \"slots_codes_native\"):" in body and "return None" in body
    dsrc = open(sd.__file__).read()
    assert 'gated_pin_if(bool(getattr(dev, "type", "cpu") == "cuda"' in dsrc


def test_v5_fa1_the_sequence_recheck_runs_after_the_conversion_completed(monkeypatch):
    """F-a1 (review e1fix v5): the recheck of the CPU source rows' sequences comes AFTER the wait that completes the conversion's
    non-blocking H2D (``_converted_gate``'s engine read + stream wait; without global scales an explicit stream wait), at all three
    conversion sites. Mutant (recheck before the gate) red: the order below and the source check."""
    from types import SimpleNamespace

    order = []
    monkeypatch.setattr(sc, "_converted_gate", lambda f, k, w: order.append("gate") or 0)
    monkeypatch.setattr(sc, "_sync", lambda dev: order.append("sync"))
    monkeypatch.setattr(sc, "down_source_rows_recheck", lambda st, k, q, w: order.append("recheck"))
    sc._converted_recheck(SimpleNamespace(), {"w13": torch.zeros(1)}, [(0, 1, 2)], [4], "DOWN")
    assert order == ["gate", "sync", "recheck"]
    order.clear()
    monkeypatch.setattr(sc, "_converted_gate", lambda f, k, w: order.append("gate") or 6)
    sc._converted_recheck(SimpleNamespace(), {"w13": torch.zeros(1)}, [(0, 1, 2)], [4], "DOWN")
    assert order == ["gate", "recheck"]   # the gate's own stream wait completed the copy
    src = open(sc.__file__).read()
    i = src.index("    def _stage_down(self")
    body = src[i:src.index("    def _stage_up(", i)]
    sites = [j for j in range(len(body)) if body.startswith("fields, exact = self._cpu_marlin(", j)]     # (the form records, else mv.cpu_to_marlin_stacked)
    assert "cpu_to_marlin_stacked(" not in body, "a conversion beside _cpu_marlin: is it checked, too?"
    assert len(sites) == 3
    for j in sites:
        tail = body[j:j + 400]
        assert "_converted_recheck(" in tail and "down_source_rows_recheck(" not in tail, tail


# == v5b (review e1fix v4): the nan-guard and the audit ACT -- rescue or halt =================================================
@pytest.fixture
def nr():
    from flliper.srt.layers.moe import formhp_nan_response as m

    m._reset_for_tests()
    yield m
    m._reset_for_tests()


def test_v5b_nan_guard_hit_reaches_the_response(nr):
    from flliper.srt.layers import nan_guard as ng

    ng._record_hit("mlp_out", 46, -1, 100, "EXTEND", 3, 1, lagged=True)
    assert len(nr._HITS) == 0, "unarmed (a test / peer process): no hit is recorded"
    nr.arm(object())
    ng._record_hit("mlp_out", 47, -1, 100, "EXTEND", 3, 1, lagged=True)
    assert list(nr._HITS)[-1][0] == 47


def _nan_driver():
    """_rescue_driver's job context without a job: expert 12 of layer 0 lives in peer2 slot 4 whose scale words are NaN."""
    from collections import deque

    drv, ref, ref_sc, sent = _rescue_driver()
    tt = drv.executor.tables
    for e in (9, 10, 14, 15):                  # the block holds 9 slots: the other experts live in CPU rows 0..3
        tt.tier_of[0, e], tt.slot_of[0, e], tt.cpu_row[0, e] = sc.TIER_CPU, -1, (9, 10, 14, 15).index(e)
    drv.job = None
    drv._spares = lambda l, tier, taken=None: [4]
    drv._recent_moves = deque([(0, 12, sc.TIER_PEER2, 4, 1199)])
    return drv, ref, ref_sc, sent


def test_v5b_nan_incident_finds_the_corrupt_slot_and_rescues_it(nr, caplog):
    """Red before v5b: 230bf -- the guard logged, the corrupt peer1 slot computed on for 20 min. Now: the next boundary assigns
    (layer 0, recent commits first), reads the scale words back, rescues (47, 296)'s analogue from host storage."""
    drv, ref, ref_sc, sent = _nan_driver()
    sc.set_rescue_source(_StoreSource(ref, ref_sc))
    halted = []
    nr._halt = lambda why: halted.append(why)
    nr.arm(drv)
    nr.note_hit(0, "mlp_out")
    with caplog.at_level("ERROR"):
        nr.tick(drv, now=1000.0)
    msgs = [r.getMessage() for r in caplog.records]
    assert any("FORMHP-NAN-RESPONSE OPEN nan-guard mlp_out layer 0" in m for m in msgs)
    assert any("FORMHP-NAN-RESPONSE RESOLVED" in m and "expert=12" in m for m in msgs), msgs
    tt = drv.executor.tables
    assert (int(tt.tier_of[0, 12]), int(tt.cpu_row[0, 12])) == (sc.TIER_CPU, 4) and len(sent) == 1
    assert halted == [] and drv._nan_incident is None and drv._nan_incident_busy is False


def test_v5b_nothing_confirmed_within_the_deadline_halts_by_name(nr, caplog, monkeypatch):
    drv, ref, ref_sc, _sent = _nan_driver()
    drv.mailbox.bar.peer_blocks[1][0].gs13[4] = 0.5   # every scale finite: no culprit by the scale pass
    drv._live_audit = None
    halted = []
    monkeypatch.setattr(nr, "_halt", lambda why: halted.append(why))
    nr.arm(drv)
    nr.note_hit(0, "mlp_out")
    nr.tick(drv, now=1000.0)
    assert halted == [] and drv._nan_incident is not None and drv._nan_incident_busy
    nr.tick(drv, now=1000.0 + nr.deadline_s() + 0.1)   # the wall-clock deadline passed, but only 2 boundaries (MIN_TICKS 3)
    assert halted == [], "a long prefill pass must not cut the incident to one / two boundaries"
    with caplog.at_level("ERROR"):
        nr.tick(drv, now=1000.0 + nr.deadline_s() + 0.2)
    assert len(halted) == 1 and "nothing confirmed and rescued" in halted[0]
    assert any("FORMHP-NAN-RESPONSE HALT" in r.getMessage() for r in caplog.records)


def test_v5b_confirmed_audit_finding_is_rescued(nr):
    drv, ref, ref_sc, sent = _nan_driver()
    sc.set_rescue_source(_StoreSource(ref, ref_sc))
    nr._halt = lambda why: (_ for _ in ()).throw(AssertionError(why))
    nr.arm(drv)
    nr.confirmed(0, 12, sc.TIER_PEER2, 4, "audit differ")
    nr.tick(drv, now=5.0)
    assert int(drv.executor.tables.tier_of[0, 12]) == sc.TIER_CPU and len(sent) == 1


def test_v5b_audit_confirms_at_the_second_finding_and_skips_rows_being_written(monkeypatch, nr):
    monkeypatch.setenv("FLLIPER_FORMHP_LIVE_AUDIT_BOOT_N", "9")
    monkeypatch.setenv("FLLIPER_FORMHP_LIVE_AUDIT_N", "9")
    drv, aud, peers = _audit_driver()
    peers[0][0].w13[4].view(torch.uint8).reshape(-1)[5] ^= 0x01
    nr.arm(drv)
    aud.maybe_start(now=100.0, background=False)
    assert len(nr._CONFIRMED) == 0                       # one finding: named, not yet confirmed
    aud.maybe_start(now=200.0, background=False)
    assert [(c[0], c[1], c[2], c[3]) for c in nr._CONFIRMED] == [(0, 4, 1, 4)]
    seq = {(0, 0): 3, (0, 1): 2}
    drv.store.row_seq = lambda l, r: seq[(l, r)]
    v, why = aud._compare(3, 0, 7, 0)
    assert v == "skipped" and "odd" in why
    v, _why = aud._compare(3, 0, 8, 1)
    assert v == "equal"


def test_v5b_every_live_map_edit_bumps_the_version():
    """The audit discards its results when the map moved; that needs EVERY writer to bump the version -- the KV elastic's grows /
    chunk-room lends edit the live map only through ``apply_cells`` (``note_cells`` bumps it)."""
    import re

    from flliper.srt.layers.moe.formhp_control import apply_cells
    from flliper.srt.layers.moe.formhp_tier_map import ExpertTierMap

    m = ExpertTierMap(torch.zeros((1, 4), dtype=torch.uint8), torch.arange(4, dtype=torch.int16).reshape(1, 4),
                      torch.full((1, 4), -1, dtype=torch.int32), device="cpu")
    v0 = m.version
    apply_cells(m, np.asarray([[0, 2, sc.TIER_CPU, -1, 0]], np.int32))
    assert m.version > v0
    from flliper.srt import formhp_kv_elastic as ke

    src = open(ke.__file__).read()
    assert not re.search(r"live_map\.(tier_of|slot_of|cpu_row)\s*\[[^\]]*\]\s*=", src), "a direct live-map write bypasses the version"


def test_v5b_open_incident_blocks_planning():
    src = open(sc.__file__).read()
    i = src.index("    def _advance(self) -> None:")
    body = src[i:src.index("\n    def ", i + 10)]
    assert body.index("_nan_incident_busy") < body.index("if self.state == self.IDLE:\n")



# -- v5b review (F-b1 / F-b2) ----------------------------------------------------------------------------------------------
def test_v5b_fb1_the_halt_says_host_exit_quits_the_parent_and_exits_without_a_core(monkeypatch, nr):
    """F-b1 (review e1fix v5): SIGQUIT to the scheduler child itself is a core dump without ``finally`` (spawn children have no
    handler): the peers never hear it, the launcher lives on, Docker does not restart. The halt is host_exit(error) on the detach
    board, SIGQUIT to the PARENT, os._exit(1). Red before F-b1 (os.kill(getpid, SIGQUIT))."""
    import os as _os
    import signal as _signal
    from types import SimpleNamespace

    from flliper.srt import formhp_detach as fd

    calls = []
    monkeypatch.setattr(fd, "host_outcome", lambda: SimpleNamespace(host_exit=lambda why, error=False: calls.append(("host_exit", error))))
    monkeypatch.setattr(_os, "getppid", lambda: 4242)
    monkeypatch.setattr(_os, "kill", lambda pid, sig: calls.append(("kill", pid, sig)))

    class _Exit(Exception):
        pass

    def fake_exit(code):
        calls.append(("_exit", code))
        raise _Exit()

    monkeypatch.setattr(_os, "_exit", fake_exit)
    with pytest.raises(_Exit):
        nr._default_halt("test")
    assert calls == [("host_exit", True), ("kill", 4242, _signal.SIGQUIT), ("_exit", 1)]
    assert nr._halt is nr._default_halt or True


def test_v5b_fb2_no_kv_page_reaches_l3_after_an_incident(nr):
    """F-b2 (review e1fix v5): KV computed with the corrupt expert must not survive the restart -- from the first incident on, every
    L3 KV writer (write-behind, claim room, park demote) gets an empty allowed set from the pair gate. Red before F-b2."""
    from types import SimpleNamespace

    from flliper.srt.mem_cache import hicache_storage as hs

    drv, ref, ref_sc, _sent = _nan_driver()
    sc.set_rescue_source(_StoreSource(ref, ref_sc))
    nr._halt = lambda why: None
    assert not nr.kv_l3_blocked()
    nr.arm(drv)
    nr.note_hit(0, "mlp_out")
    nr.tick(drv, now=10.0)
    assert nr.kv_l3_blocked()
    allowed, cnt = hs.HiCacheFile._l3_pair_gate(SimpleNamespace(), None, ["a", "b", "c"], "test")
    assert allowed == set() and cnt["nan_blocked"] == 3 and nr._POISON["blocked"] == 3


# -- v5b2 (review e1fix v5 Nachtrag): the write-behind really stands; resolved -> orderly restart at the first idle -----------
def _l3t():
    import importlib

    d = os.path.join(os.path.dirname(__file__), "..", "mem_cache")
    if d not in sys.path:
        sys.path.insert(0, d)
    return importlib.import_module("test_l3_qsa_pair_writers_0930")


def test_v5b2_write_behind_writes_no_page_after_an_incident(tmp_path, monkeypatch, nr):
    """BLOCKER of the v5b review: the gate returned an empty allowed set, but the write-behind filtered only on unpaired / waiting
    and wrote every KV page anyway. Through ``l3_write_behind_pass`` itself: no KV page, no QSA index on disk. Red on v5b1."""
    l3t = _l3t()
    from flliper.srt.mem_cache import l3_write_behind as gate

    gate._reset_for_tests()
    be = l3t._boot(tmp_path, monkeypatch, "nanblk")
    hs_ = l3t._hashes("n")
    l3t._prefill_with_gap(be, hs_)
    nr._POISON["since"] = 1.0          # an incident of this boot
    tot = be.l3_write_behind_pass()
    kv, _alone = l3t._pairs_on_disk(be, hs_)
    assert kv == 0 and tot["written"] == 0 and tot["paused"] == "nan-incident", tot
    assert not any(l3t._on_disk(be, be._get_suffixed_key(f"{h}.{l3t.PoolName.QSA_INDEXER}")) for h in hs_)
    gate._reset_for_tests()


def test_v5b2_a_blocked_gate_filters_the_write_behind_even_past_the_pass_check(tmp_path, monkeypatch, nr):
    """Defence in depth: with the pass-level stop bypassed, the blocked pair gate still keeps every KV page off the disk (the
    write-behind filters on ``nan_blocked`` now). Mutant (filter on unpaired / waiting only) red."""
    l3t = _l3t()
    from flliper.srt.mem_cache import hicache_storage as hs
    from flliper.srt.mem_cache import l3_write_behind as gate

    gate._reset_for_tests()
    be = l3t._boot(tmp_path, monkeypatch, "nanflt")
    hs_ = l3t._hashes("m")
    l3t._prefill_with_gap(be, hs_)
    nr._POISON["since"] = 1.0
    monkeypatch.setattr(hs, "_nan_l3_blocked", lambda: False)
    tot = be.l3_write_behind_pass()
    kv, _alone = l3t._pairs_on_disk(be, hs_)
    assert kv == 0 and tot.get("nan_blocked", 0) > 0, tot
    gate._reset_for_tests()


def test_v5b2_resolved_incident_restarts_at_the_first_idle(nr, monkeypatch):
    from types import SimpleNamespace

    drv, ref, ref_sc, _sent = _nan_driver()
    sc.set_rescue_source(_StoreSource(ref, ref_sc))
    nr._halt = lambda why: (_ for _ in ()).throw(AssertionError(why))
    restarts = []
    monkeypatch.setattr(nr, "_halt_restart", lambda why: restarts.append(why))
    nr.arm(drv)
    nr.note_hit(0, "mlp_out")
    nr.tick(drv, now=1.0)
    assert drv._nan_incident is None and drv._nan_restart_due        # rescued, the restart is due
    import time as _time

    drv._nan_restart_t = _time.monotonic()                             # the test's tick ran on a synthetic clock
    drv.idle_tick = lambda running: False
    monkeypatch.setattr(sc, "_INSTALLED", drv)
    sc.scheduler_idle_tick(SimpleNamespace(running_batch=SimpleNamespace(reqs=[1]), waiting_queue=[]))
    sc.scheduler_idle_tick(SimpleNamespace(running_batch=None, waiting_queue=["req"]))
    assert restarts == []                                               # never beside a running or waiting request
    sc.scheduler_idle_tick(SimpleNamespace(running_batch=None, waiting_queue=[]))
    assert len(restarts) == 1 and "rescued" in restarts[0] and drv._nan_restart_due is None


def test_v5b2_restart_is_the_halt_path_without_error(monkeypatch, nr):
    import os as _os
    from types import SimpleNamespace

    from flliper.srt import formhp_detach as fd

    calls = []
    monkeypatch.setattr(fd, "host_outcome", lambda: SimpleNamespace(host_exit=lambda why, error=False: calls.append(("host_exit", error))))
    monkeypatch.setattr(_os, "getppid", lambda: 7)
    monkeypatch.setattr(_os, "kill", lambda pid, sig: calls.append(("kill", pid)))

    class _Exit(Exception):
        pass

    monkeypatch.setattr(_os, "_exit", lambda code: (_ for _ in ()).throw(_Exit()))
    with pytest.raises(_Exit):
        nr._default_halt("resolved", error=False)
    assert calls == [("host_exit", False), ("kill", 7)]


def test_v5b2_blocked_line_once_per_minute(nr, caplog):
    nr._POISON["since"] = 0.0
    nr.note_l3_blocked(5)
    with caplog.at_level("WARNING"):
        nr._blocked_line(10.0, None)
        nr._blocked_line(20.0, None)
        nr.note_l3_blocked(3)
        nr._blocked_line(75.0, "x")
    lines = [r.getMessage() for r in caplog.records if "L3-BLOCKED" in r.getMessage()]
    assert len(lines) == 2 and "nan_blocked=5 (+5" in lines[0] and "nan_blocked=8 (+3" in lines[1] and "restart=x" in lines[1]


# -- v5b3 (review): the restart waits for the scheduler's FULL idle; drain deadline; fourth L3 writer ---------------------------
def _fake_sched(**over):
    """An object with exactly the attributes ``Scheduler.is_fully_idle`` reads, the real method bound to it."""
    import types as _types
    from types import SimpleNamespace

    from flliper.srt.managers.scheduler import DisaggregationMode, Scheduler

    s = SimpleNamespace(
        running_batch=SimpleNamespace(is_empty=lambda: True), chunked_req=None, anchor_tails=None,
        dllm_manager=SimpleNamespace(any_staging_reqs=lambda: False), last_batch=None, enable_overlap=False, result_queue=[],
        _pp_microbatches_drained=lambda: True, kv_session_offload=None, waiting_queue=[], _pdflip_vision_inflight=None,
        grammar_manager=SimpleNamespace(grammar_queue=[]), disaggregation_mode=DisaggregationMode.NULL, enable_hisparse=False,
        enable_hierarchical_cache=False)
    for k_, v in over.items():
        setattr(s, k_, v)
    s.is_fully_idle = _types.MethodType(Scheduler.is_fully_idle, s)
    return s


def test_v5b3_restart_waits_for_the_full_idle_chunked_req_and_overlap(nr, monkeypatch):
    """Red on v5b2: its idle test looked at running_batch + waiting_queue only -- a chunked prefill in flight or an overlap batch
    whose result is still queued looked idle, and the restart would have cut them."""
    from types import SimpleNamespace

    drv, ref, ref_sc, _sent = _nan_driver()
    restarts = []
    monkeypatch.setattr(nr, "_halt_restart", lambda why: restarts.append(why))
    nr.arm(drv)
    drv._nan_restart_due, drv._nan_restart_t = "test: 1 rescued", 0.0
    drv.idle_tick = lambda running: False
    monkeypatch.setattr(sc, "_INSTALLED", drv)
    sc.scheduler_idle_tick(_fake_sched(chunked_req=object()))
    sc.scheduler_idle_tick(_fake_sched(enable_overlap=True, last_batch=SimpleNamespace(is_empty=lambda: False), result_queue=[1]))
    sc.scheduler_idle_tick(_fake_sched(grammar_manager=SimpleNamespace(grammar_queue=[1])))
    assert restarts == []
    sc.scheduler_idle_tick(_fake_sched())
    assert len(restarts) == 1


def test_v5b4_endless_load_is_overdue_but_never_restarts_beside_a_request(nr, monkeypatch, caplog, tmp_path):
    """v5b4 (review): without an admission gate a restart at the end of a drain would cut running requests
    -- after 600 s without a full idle: ONE OVERDUE line + FEATURE-EFFECT nan-response HARM, the
    restart still only at the first full idle. Red on v5b3 (it restarted at the drain's end)."""
    from flliper.srt import feature_effect as fe

    drv, _ref, _ref_sc, _sent = _nan_driver()
    restarts = []
    monkeypatch.setattr(nr, "_halt_restart", lambda why: restarts.append(why))
    monkeypatch.setenv("FLLIPER_FORMHP_NAN_RESTART_COUNT_FILE", str(tmp_path / "count"))
    nr.arm(drv)
    drv._nan_restart_due, drv._nan_restart_t = "test", 100.0
    assert not nr.idle_restart(drv, now=100.0 + 599, idle=False)
    with caplog.at_level("ERROR"):
        for t in (601, 800, 2000, 100000):
            assert not nr.idle_restart(drv, now=100.0 + t, idle=False)    # never beside a request, however late
    msgs = [r.getMessage() for r in caplog.records]
    assert sum("OVERDUE" in m for m in msgs) == 1 and drv._nan_draining is True and restarts == []
    line = fe.line_for(fe._FEATURES["nan-response"], 60.0)
    assert "verdict=HARM" in line and "overdue" in line
    fe._FEATURES["nan-response"].clear()
    with caplog.at_level("ERROR"):
        assert nr.idle_restart(drv, now=100.0 + 100001, idle=True)         # the first full idle
    assert len(restarts) == 1 and any("planned_restart_count=1" in r.getMessage() for r in caplog.records)


def test_v5b4_the_restart_counter_lies_on_the_bind_mount():
    from flliper.srt.layers.moe import formhp_nan_response as m

    src = open(m.__file__).read()
    assert '"/var/lib/htsglang/arb/formhp-nan-restarts.count"' in src


def test_v5b3_fourth_l3_writer_batch_set_each_refuses_after_an_incident(nr, monkeypatch, tmp_path):
    """HiCacheFile._batch_set_each writes refused / arena-less extents straight to the disk store -- after an incident: False, no
    file. Red on v5b2."""
    from flliper.srt.mem_cache import hicache_storage as hs

    l3t = _l3t()
    be = l3t._boot(tmp_path, monkeypatch, "bse")
    monkeypatch.setattr(be, "_arena_dir", lambda: None)   # no arena: every extent takes the disk path
    keys = l3t._hashes("w")[:3]
    vals = [torch.full((l3t.KV_TOTAL,), 7, dtype=torch.uint8) for _ in keys]
    nr._POISON["since"] = 1.0
    res = be._batch_set_each(keys, vals)
    assert not any(res) and not any(l3t._on_disk(be, be._get_suffixed_key(k_)) for k_ in keys)
    assert nr._POISON["blocked"] >= 1



# -- formhp-auditfix-1104 (230bh): the audit compares scales in the LIVE format -------------------------------------------------
def test_auditfix_bf16_live_scale_against_fp32_store_with_equal_bytes_is_no_finding(monkeypatch, nr):
    """230bh: every sampled home a FINDING -- ``bytes_equal=True scales=(0.00019359588623046875, ..) store=(0.00019327799964230508,
    ..)``: the slot carries the processed bf16 global scale, the store the exact fp32. Same bytes -> no finding; a real difference of
    the scale still is one. Red before the fix (exact compare)."""
    from flliper.srt.layers.moe import formhp_live_audit as la

    store = (0.00019327799964230508, 0.00019327799964230508, 7.338751311181113e-05)
    live = tuple(la.live_form(x) for x in store)
    assert live[0] == 0.00019359588623046875 and live != store
    assert la.scales_match(live, store) and la.scales_match(store, store)
    assert not la.scales_match((live[0] * 1.01, live[1], live[2]), store)
    assert not la.scales_match((float("nan"), live[1], live[2]), store)
    # the audit itself: every sampled home carries the bf16 landing form, the store the exact fp32 one (the next fp32 above it:
    # its bf16 path is the live value) -- no home is a finding, nothing is confirmed
    import numpy as _np

    def store_of(live_x):
        c = float(_np.nextafter(_np.float32(live_x), _np.float32(_np.inf)))
        assert la.live_form(c) == live_x and c != live_x
        return c

    monkeypatch.setenv("FLLIPER_FORMHP_LIVE_AUDIT_BOOT_N", "9")
    drv, aud, _peers = _audit_driver()
    aud.src.refs = {k_: (row, tuple(store_of(x) for x in scs)) for k_, (row, scs) in aud.src.refs.items()}
    nr.arm(drv)
    for t in (100.0, 200.0):
        aud.maybe_start(now=t, background=False)
        r = aud.last["res"]
        assert all(v["differ"] == 0 for v in r.values()) and sum(v["checked"] for v in r.values()) >= 8, r
    assert len(nr._CONFIRMED) == 0



def test_auditfix_the_audit_waits_while_a_graph_is_recorded(monkeypatch):
    """230bh: ``cudaErrorStreamCaptureInvalidated`` -- device calls of foreign threads beside a recording. The audit thread
    reads the slots, re-lands and syncs only as a READER of the capture gate: while a graph is recorded it waits. Red before the fix
    (the audit finished beside the held capture)."""
    import time as _time

    from flliper.srt.formhp_capture_gate import CAPTURE_GATE

    monkeypatch.setenv("FLLIPER_FORMHP_LIVE_AUDIT_BOOT_N", "1")
    monkeypatch.setenv("FLLIPER_FORMHP_LIVE_AUDIT_SLICE", "0")    # the whole audit in one go (in slices: test_formhp_live_audit_slices_1224)
    drv, aud, _peers = _audit_driver()
    with CAPTURE_GATE.capture():
        assert aud.maybe_start(now=100.0, background=True)
        _time.sleep(0.5)
        assert aud.busy and not aud.last, "the audit ran beside the recording"
        assert any(w == "live_audit" for w, _t, _c, _ms in CAPTURE_GATE.named()), CAPTURE_GATE.named()   # it waits BY NAME
    aud._thread.join(30.0)
    assert not aud.busy and aud.last and aud.last["res"]["host"]["checked"] == 1
