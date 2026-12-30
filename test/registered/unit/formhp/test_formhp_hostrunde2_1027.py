# SPDX-License-Identifier: Apache-2.0
"""formhp-hostrunde2-1027: the early draft on a paged KV and the swap commit without stream syncs. CPU only.

(1) Early draft on Form B (page_size 64):
* the page-aligned compact length is ``W + ((len - W) mod 64)`` (len >= W) and moves with round N's accept -- the reason the
  early draft was refused on a paged KV;
* with the unaligned window (``min(len, W)``) the compact length is W for every length the accept can produce once the
  lower bound is >= W, so ``early_draft_window_exact`` may say yes; a lower bound < W, or one above the reservation bound,
  still keeps the wait;
* the window mask makes the two views attend to the same absolute positions (reference attention with FlashInfer's
  ``window_left`` rule, aligned vs unaligned view, equal outputs) -- the draft is unchanged, the verify decides every token;
* ``draft_compact_unaligned_ok`` admits only the per-token FlashInfer backend with every draft window <= W - 1;
* the worker uses page 1 for every compact computation when admitted, and the early-draft round waits at the verify belt
  with the prewait hooks in front.

(2) The commit's two stream syncs on the captured decode path:
* sync 1 waits on the last replay's event, sync 2 becomes an event; the order of the recorded calls is checked: the event
  wait, the landing writes, the table edit, the event record, the COMMIT; the host fence on that event comes first in the
  next ``_advance`` (and in ``yield_to_kv`` / ``close``), the sources stay referenced until then;
* every other path (eager tick, idle push, switch off, eager windows since the last replay) keeps the stream syncs;
* the COMMIT digest from the map's host copy equals the device digest, through edits, and the guard re-reads a drifted copy.
"""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import dataclasses
import functools
import pathlib
import re
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from flliper.srt.formhp_placement import TIER_CPU, TIER_HOST, TIER_PEER1, TIER_PEER2
from flliper.srt.layers.moe import formhp_control as ctl
from flliper.srt.layers.moe import formhp_swap_cascade as sc
from flliper.srt.layers.moe.formhp_tier_map import ExpertTierMap
from flliper.srt.layers.radix_attention import RadixAttention
from flliper.srt.managers.pdflip_d_hostgap import PendingSeqLensCpu, early_draft_window_exact
from flliper.srt.speculative import dflash_worker_v2 as dw
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

W, PAGE = 2048, 64


# ---------------------------------------------------------------------------------------------------------------------
# (1) the compact length
# ---------------------------------------------------------------------------------------------------------------------
def _compact(lens, page):
    out = torch.empty(len(lens), dtype=torch.int32)
    dw.compact_draft_lens_exact_host(torch.tensor(lens, dtype=torch.int64), W, page, out)
    return out.tolist()


def test_aligned_compact_length_is_w_plus_len_minus_w_mod_page():
    lens = [1, 100, W - 1, W, W + 1, W + 63, W + 64, W + 65, 130_000, 130_007, 471_616]
    want = [n if n < W else W + ((n - W) % PAGE) for n in lens]
    assert _compact(lens, PAGE) == want
    assert _compact(lens, 1) == [min(n, W) for n in lens]


@pytest.mark.parametrize("lo", [W, W + 5, W + 60, 130_000, 471_616])
def test_length_after_accept_other_than_assumed(lo):
    """Round N commits 1..8 tokens (block 8): the length the draft must plan for is lo+1 .. lo+8, unknown before the wait."""
    after = [lo + c for c in range(1, 9)]
    aligned = set(_compact(after, PAGE))
    unaligned = set(_compact(after, 1))
    assert unaligned == {W}  # known without the wait
    # the aligned length moves with the accept (or wraps at a page edge) -- what made the early draft unsafe there
    assert len(aligned) > 1 or (lo - W) % PAGE + 8 >= PAGE
    pending = PendingSeqLensCpu.__new__(PendingSeqLensCpu)
    pending.lower_bound = torch.tensor([lo, lo + 3], dtype=torch.int64)
    ready = functools.partial(pending.complete, None)
    assert early_draft_window_exact(ready, 2, W, 1)  # what the worker passes when the window is unaligned
    assert not early_draft_window_exact(ready, 2, W, PAGE)  # the aligned window keeps the wait, as before
    up = torch.tensor([lo + 8, lo + 11], dtype=torch.int32)
    assert early_draft_window_exact(ready, 2, W, 1, up)
    assert not early_draft_window_exact(ready, 2, W, 1, torch.tensor([lo - 1, lo + 11]))  # a "lower" bound above the
    # reservation bound is no lower bound: the wait stays


def test_lower_bound_below_the_window_keeps_the_wait():
    pending = PendingSeqLensCpu.__new__(PendingSeqLensCpu)
    pending.lower_bound = torch.tensor([W - 1, 9000], dtype=torch.int64)
    ready = functools.partial(pending.complete, None)
    assert not early_draft_window_exact(ready, 2, W, 1)


def _ref_window_attention(q, k, v, window_left):
    """FlashInfer's rule: query i of a block of qo rows sits at kv position kv_len - qo + i and sees kv j >= pos - window_left
    (non-causal: no right edge)."""
    kv, qo = k.shape[0], q.shape[0]
    out = torch.empty_like(q)
    for i in range(qo):
        pos = kv - qo + i
        lo = max(0, pos - window_left)
        s = (q[i] @ k[lo:].T) / k.shape[1] ** 0.5
        out[i] = torch.softmax(s, dim=-1) @ v[lo:]
    return out


@pytest.mark.parametrize("n", [W + 1, W + 37, W + 63, W + 64, W + 200])
def test_window_mask_makes_aligned_and_unaligned_views_attend_alike(n):
    g = torch.Generator().manual_seed(n)
    d, blk = 16, 8
    keys = torch.randn(n + blk, d, generator=g, dtype=torch.float64)
    vals = torch.randn(n + blk, d, generator=g, dtype=torch.float64)
    q = torch.randn(blk, d, generator=g, dtype=torch.float64)
    a = _compact([n], PAGE)[0]
    u = _compact([n], 1)[0]
    assert u == W and a >= W
    ka, va = keys[n - a:], vals[n - a:]  # aligned view: compact prefix + block
    ku, vu = keys[n - u:], vals[n - u:]
    oa = _ref_window_attention(q, ka, va, W - 1)
    ou = _ref_window_attention(q, ku, vu, W - 1)
    assert torch.equal(oa, ou)
    # a full-attention layer (window -1 -> everything) would see the extra tokens: there the alignment must stay
    if a > u:
        assert not torch.allclose(_ref_window_attention(q, ka, va, 10**9), _ref_window_attention(q, ku, vu, 10**9))


class FlashInferAttnBackend:  # the admitted backend is recognised by its class name (no flashinfer import on the CPU)
    uneven_dcp = False


class _Other:
    pass


def _attn(window):
    m = RadixAttention.__new__(RadixAttention)
    torch.nn.Module.__init__(m)
    m.sliding_window_size = window
    return m


def _draft(*wins):
    root = torch.nn.Module()
    for i, w in enumerate(wins):
        root.add_module(f"a{i}", _attn(w))
    return root


@pytest.mark.parametrize("wins,backend,ok", [
    ((W - 1,) * 5, FlashInferAttnBackend(), True),
    ((W - 1, 511), FlashInferAttnBackend(), True),
    ((W - 1, -1), FlashInferAttnBackend(), False),  # a full-attention layer sees the extra tokens
    ((W, W - 1), FlashInferAttnBackend(), False),  # a window wider than the compact view
    ((W - 1,), _Other(), False),
    ((), FlashInferAttnBackend(), False),
])
def test_unaligned_admission(wins, backend, ok):
    got, why = dw.draft_compact_unaligned_ok(backend, _draft(*wins), W)
    assert got is ok, why


def test_unaligned_admission_hybrid_wrapper_dcp_and_switch(monkeypatch):
    hyb = SimpleNamespace(full_attn_backend=FlashInferAttnBackend())
    assert dw.draft_compact_unaligned_ok(hyb, _draft(W - 1), W)[0]
    dcp = FlashInferAttnBackend()
    dcp.uneven_dcp = True
    assert not dw.draft_compact_unaligned_ok(dcp, _draft(W - 1), W)[0]
    assert not dw.draft_compact_unaligned_ok(FlashInferAttnBackend(), _draft(W - 1), None)[0]
    monkeypatch.setenv("FLLIPER_DFLASH_COMPACT_UNALIGNED", "0")
    assert not dw.draft_compact_unaligned_ok(FlashInferAttnBackend(), _draft(W - 1), W)[0]


def _bare_worker(backend, draft):
    w = object.__new__(dw.DFlashWorkerV2)
    w._target_worker = SimpleNamespace()
    w._compact_unaligned_state = None
    w.page_size = PAGE
    w.draft_window_size = W
    w.device = torch.device("cpu")
    w.draft_model_runner = SimpleNamespace(attn_backend=backend)
    w.draft_model = draft
    w._plan_sync_free = True
    w.use_compact_draft_cache = True
    return w


def test_worker_uses_page_one_everywhere_when_admitted(caplog):
    w = _bare_worker(FlashInferAttnBackend(), _draft(W - 1, W - 1))
    caplog.set_level("INFO", logger=dw.logger.name)
    lens = torch.tensor([W + 37, 100, W + 64], dtype=torch.int64)
    assert w._draft_compact_page() == 1
    assert w._compute_compact_draft_seq_lens(lens).tolist() == [W, 100, W]
    out = torch.empty(3, dtype=torch.int32)
    w._compute_compact_draft_seq_lens_host(lens, out)
    assert out.tolist() == [W, 100, W]  # the envelope is exact now (no +page)
    assert w._compact_draft_host_lens_exact()
    assert w._compact_draft_lens_from_mirror(lens, out) and out.tolist() == [W, 100, W]
    assert sum("DFLASH-COMPACT-UNALIGNED on" in r.getMessage() for r in caplog.records) == 1
    w._draft_compact_page()
    assert sum("DFLASH-COMPACT-UNALIGNED" in r.getMessage() for r in caplog.records) == 1  # decided once per backend


def test_worker_keeps_the_aligned_window_when_not_admitted():
    w = _bare_worker(FlashInferAttnBackend(), _draft(W - 1, -1))
    lens = torch.tensor([W + 37], dtype=torch.int64)
    assert w._draft_compact_page() == PAGE
    assert w._compute_compact_draft_seq_lens(lens).tolist() == [W + 37]
    assert not w._compact_draft_host_lens_exact()


def test_early_draft_round_waits_at_the_belt_with_the_hooks_in_front():
    src = pathlib.Path(dw.__file__).read_text()
    m = re.search(r"if _early_draft:\n\s*# formhp-hostrunde2-1027[^\n]*\n[^\n]*\n\s*_prewait\.run\(\)\n\s*_dstep\.mark\(\"d_pw\"\)\n"
                  r"\s*seq_lens_cpu_ready\(\)\n\s*_dstep\.mark\(\"d_wait\"\)", src)
    assert m, "the early-draft belt wait lost its hooks / marks"
    assert "_early_draft = False  # formhp-hostrunde2-1027" in src
    assert "_compact_page(self),  # formhp-hostrunde2-1027" in src


# ---------------------------------------------------------------------------------------------------------------------
# (2) the commit part's order
# ---------------------------------------------------------------------------------------------------------------------
class _Rec:
    def __init__(self):
        self.calls = []


@pytest.fixture
def fake_cuda(monkeypatch):
    rec = _Rec()

    class _Stream:
        def synchronize(self):
            rec.calls.append("stream.synchronize")

    class _Event:
        n = 0

        def __init__(self):
            _Event.n += 1
            self.id = _Event.n

        def record(self):
            rec.calls.append(f"event{self.id}.record")

        def synchronize(self):
            rec.calls.append(f"event{self.id}.synchronize")

    # formhp-bs1-1027: these tests pin the commit's event / fence ORDER part by part; the record cadence of the captured
    # path (FORMHP-COMMIT-CADENCE) is tested in test_formhp_bs1_postwait_1027 -- here one part per boundary as before
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_COMMIT_EVERY", "1")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a, **k: _Stream())
    monkeypatch.setattr(torch.cuda, "Event", _Event)
    # formhp-bs1-1027: the captured path edits the map with ONE non-blocking H2D ("apply_cells:nb"), the eager path as before
    monkeypatch.setattr(sc, "apply_cells", lambda m, cells, non_blocking=False: rec.calls.append(
        "apply_cells:nb" if non_blocking else "apply_cells"))
    monkeypatch.setattr(sc, "cells_of_programs", lambda progs: np.zeros((len(progs), 5), np.int32))
    monkeypatch.setattr(sc, "tier_map_digest",
                        lambda m, prefer_host=False: (rec.calls.append("digest:host" if prefer_host else "digest"), b"\0" * 8)[1])
    return rec, _Event


def _commit_driver(rec, *, replay_event=True, parts=3):
    d = object.__new__(sc.CascadeSwapDriver)
    d.control = SimpleNamespace(acked=lambda: True,
                                send=lambda cells, dig, kind=None, job=None: rec.calls.append(f"send:{kind}"))
    d.settings = dataclasses.replace(sc.CascadeSettings(background=False, summary_every_s=0.0, tune_every_s=0.0))
    d._idle = False
    d._flush = False
    d.hold = None
    d.seat_of_tier = {TIER_PEER1: 0, TIER_PEER2: 1}
    d.commit_lane_items = lambda: 1
    d.live_map = SimpleNamespace(tier_of=SimpleNamespace(device=SimpleNamespace(type="cuda")))
    d.store = SimpleNamespace(write=lambda dst, l, a, st: rec.calls.append(f"store.write:{l}:{a}"))
    d.executor = SimpleNamespace(apply_edits=lambda progs: rec.calls.append("executor.apply_edits"), tuner=None)
    d._land_rate = 0.0
    d._part_fixed_s = 0.0  # formhp-fenster-1027 COMMIT-AMORTISE: the part's measured fixed cost
    d.state = d.STAGING_UP
    d._replay_tick = False
    d._commit_pending = []
    d.commit_ev_stats = {"ev1": 0, "sync1": 0, "ev2": 0, "sync2": 0, "fences": 0, "fence_ms": 0.0}
    if replay_event:
        d.host = SimpleNamespace(replay_done_event=torch.cuda.Event())  # event1 under the fixture
    else:
        d.host = SimpleNamespace(replay_done_event=None)
    progs = [SimpleNamespace(layer=l) for l in range(parts)]
    job = sc._Job(7, progs, {}, 0, 0)
    job.commit_parts = [([l], [(l, 5, TIER_CPU, 3, TIER_HOST, 10 + l)]) for l in range(parts)]
    job.staged = [(TIER_HOST, l, 10 + l, ({"w13": torch.zeros(4)}, (1.0, 1.0))) for l in range(parts)]
    d.job = job
    return d, job


def test_captured_commit_fences_on_events_in_order(fake_cuda):
    rec, _Ev = fake_cuda
    d, job = _commit_driver(rec)
    rec.calls.clear()
    d._replay_tick = True  # what tick_deferred sets around the tick
    d._commit_part()
    d._replay_tick = False
    assert rec.calls == ["event1.synchronize", "store.write:0:10", "executor.apply_edits", "apply_cells:nb",
                         "event2.record", "digest:host", "send:%d" % sc.KIND_COMMIT]
    assert "stream.synchronize" not in rec.calls
    assert d.state == d.COMMITTING and len(d._commit_pending) == 1
    ev, keep = d._commit_pending[0]
    assert keep[1] is not job.staged and len(keep[1]) == 3  # the consumed staging list is held until the fence
    assert d.commit_ev_stats["ev1"] == 1 and d.commit_ev_stats["ev2"] == 1
    # the next tick: the fence on the commit's event comes BEFORE anything else of the state machine
    rec.calls.clear()
    d._replay_tick = True
    d._advance()  # COMMITTING -> the next part
    d._replay_tick = False
    assert rec.calls[0] == "event2.synchronize", rec.calls
    assert rec.calls[1:] == ["event1.synchronize", "store.write:1:11", "executor.apply_edits", "apply_cells:nb",
                             "event3.record", "digest:host", "send:%d" % sc.KIND_COMMIT]
    assert d.commit_ev_stats["fences"] == 1


def test_eager_tick_keeps_both_stream_syncs(fake_cuda):
    rec, _Ev = fake_cuda
    d, _job = _commit_driver(rec)
    rec.calls.clear()
    d._commit_part()  # not inside tick_deferred: an eager round boundary / idle push
    assert rec.calls == ["stream.synchronize", "store.write:0:10", "executor.apply_edits", "apply_cells",
                         "stream.synchronize", "digest", "send:%d" % sc.KIND_COMMIT]  # the device digest, as before
    assert not d._commit_pending


def test_eager_windows_since_the_last_replay_sync_the_stream_for_sync_one(fake_cuda):
    rec, _Ev = fake_cuda
    d, _job = _commit_driver(rec, replay_event=False)
    rec.calls.clear()
    d._replay_tick = True
    d._commit_part()
    assert rec.calls[0] == "stream.synchronize" and rec.calls[4].endswith(".record")
    assert d.commit_ev_stats["sync1"] == 1 and d.commit_ev_stats["ev2"] == 1


def test_switch_off_keeps_both_stream_syncs(fake_cuda, monkeypatch):
    rec, _Ev = fake_cuda
    monkeypatch.setenv("FLLIPER_FORMHP_COMMIT_EVENTS", "0")
    d, _job = _commit_driver(rec)
    rec.calls.clear()
    d._replay_tick = True
    d._commit_part()
    assert rec.calls.count("stream.synchronize") == 2 and not d._commit_pending


def test_yield_to_kv_and_close_fence_first(fake_cuda):
    rec, _Ev = fake_cuda
    d, _job = _commit_driver(rec)
    d._replay_tick = True
    d._commit_part()
    d._replay_tick = False
    d.state = d.IDLE
    d.disabled = None
    rec.calls.clear()
    assert d.yield_to_kv() is None
    assert rec.calls == ["event2.synchronize"] and not d._commit_pending
    d._replay_tick = True
    d.state = d.STAGING_UP
    d._commit_part()
    d._thread = None
    rec.calls.clear()
    d.close()
    assert rec.calls == ["event3.synchronize"] and not d._commit_pending


def test_tick_deferred_marks_the_replay_tick_only_inside():
    d = object.__new__(sc.CascadeSwapDriver)
    seen = []
    d.tick = lambda grant=True: seen.append((grant, d._replay_tick))
    d._replay_tick = False
    d.tick_deferred()
    assert seen == [(False, True)] and d._replay_tick is False


# ---------------------------------------------------------------------------------------------------------------------
# (2) the digest from the map's host copy
# ---------------------------------------------------------------------------------------------------------------------
def _map(L=3, E=8):
    rng = np.random.default_rng(0)
    tier = torch.from_numpy(rng.choice([TIER_HOST, TIER_PEER1, TIER_PEER2, TIER_CPU], size=(L, E)).astype(np.uint8))
    slot = torch.from_numpy(rng.integers(0, 20, size=(L, E)).astype(np.int16))
    row = torch.from_numpy(rng.integers(-1, 20, size=(L, E)).astype(np.int32))
    return ExpertTierMap(tier, slot, row, device="cpu")


def _device_digest(m):
    import hashlib

    h = hashlib.sha256()
    for t in (m.tier_of, m.slot_of, m.cpu_row):
        h.update(str(tuple(t.shape)).encode())
        h.update(t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return h.digest()[:8]


def test_host_digest_equals_the_device_digest_through_edits():
    m = _map()
    assert ctl.tier_map_digest(m, prefer_host=True) == _device_digest(m)
    for i in range(5):
        cells = np.array([[i % 3, i, TIER_CPU, -1, 30 + i], [(i + 1) % 3, 7 - i, TIER_HOST, 40 + i, -1]], np.int32)
        ctl.apply_cells(m, cells)
        assert ctl.tier_map_digest(m, prefer_host=True) == _device_digest(m), i
        assert ctl.tier_map_digest(m) == _device_digest(m), i
    assert m.verify_host_tables() == 0


def test_host_copy_guard_rereads_a_drifted_copy(monkeypatch, caplog):
    m = _map()
    m.tier_of[0, 0] = TIER_PEER2 if int(m.tier_of[0, 0]) != TIER_PEER2 else TIER_HOST  # a writer that bypasses apply_cells
    assert ctl.tier_map_digest(m, prefer_host=True) != _device_digest(m)
    assert ctl.tier_map_digest(m) == _device_digest(m)  # the default (the peers' acks) reads the device: divergence stays visible
    caplog.set_level("ERROR")
    m.verify_host_rows()  # the existing guard moment checks the copy too
    assert any("HOST-TABLES RESYNC" in r.getMessage() for r in caplog.records)
    assert ctl.tier_map_digest(m, prefer_host=True) == _device_digest(m)
    m.tier_of[1, 1] = TIER_CPU if int(m.tier_of[1, 1]) != TIER_CPU else TIER_HOST
    monkeypatch.setenv("FLLIPER_FORMHP_TIERMAP_HOST_DIGEST", "0")
    assert ctl.tier_map_digest(m, prefer_host=True) == _device_digest(m)  # switch off: the device tables as before


def test_host_copy_built_lazily_for_a_device_map():
    m = _map()
    m._host_tabs = None  # as a map built from device tensors starts
    assert ctl.tier_map_digest(m, prefer_host=True) == _device_digest(m)
    assert m._host_tabs is not None
    ctl.apply_cells(m, np.array([[2, 3, TIER_PEER1, 4, -1]], np.int32))
    assert ctl.tier_map_digest(m, prefer_host=True) == _device_digest(m)
