# SPDX-License-Identifier: Apache-2.0
"""Two watchers over recurrent states (nemochonk-1224). Both drop a doubtful state by name and stop nothing.

FORMHP-TRACK-ROW, at the hand-over: the row a round wrote the tracked state into against the row the host calls the newest. 24.12. (Qwen,
15d) a RUN crossed two track points with one static row; the host turned twice and gave the tree the other row: 72 wrong marks of 96.
FORMHP-STATE-TWICE, before the disk: the very bytes of another text's state under this key. Same day: 11 of 803 states written."""
from __future__ import annotations

import logging
import os
import shutil
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(__file__))

import pytest  # noqa: E402
import torch  # noqa: E402

import test_l3_state_finite_1102 as fin  # noqa: E402
from flliper.srt.managers import schedule_batch as sb  # noqa: E402
from flliper.srt.managers.scheduler_components import batch_result_processor as brp  # noqa: E402
from flliper.srt.mem_cache import hicache_storage as hs  # noqa: E402
from flliper.srt.mem_cache import state_twice as tw  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402
from test_l3wb_anchor_first_540 import A_TOTAL, _awake_gate, _backend, _no_quiet, _put  # noqa: E402,F401

register_cpu_ci(est_time=10, suite="base-a-test-cpu")
needs_gcc = pytest.mark.skipif(shutil.which("gcc") is None, reason="needs gcc")
I = 256


# --------------------------------------------------------------------------------------------------------------- the hand-over
class _Pool:
    """The ping-pong rows of two requests, as HybridReqToTokenPool keeps them."""
    req_index_to_mamba_ping_pong_track_buffer_mapping = torch.tensor([[10, 11], [12, 13]])

    @staticmethod
    def get_mamba_ping_pong_other_idx(i):
        return 1 - i


@pytest.fixture
def hand(monkeypatch):
    monkeypatch.setattr(brp, "get_server_args", lambda: types.SimpleNamespace(
        enable_mamba_extra_buffer_lazy=lambda: False, mamba_track_interval=I))
    monkeypatch.setattr(sb, "_gated_pin", lambda fn, *a, what=None, **k: fn(*a, **{x: y for x, y in k.items() if x != "pin_memory"}))
    monkeypatch.setattr(brp.SchedulerBatchResultProcessor, "_track_row_mismatch_n", 0, raising=False)
    reqs = [types.SimpleNamespace(rid="r%d" % i, mamba_next_track_idx=0, mamba_last_track_seqlen=None, seqlen=0,
                                  mamba_ping_pong_track_buffer=torch.tensor([10, 11]), origin_input_ids=[0] * 8, output_ids=[]) for i in range(2)]
    batch = types.SimpleNamespace(reqs=reqs, req_to_token_pool=_Pool(), req_pool_indices=torch.tensor([0, 1]),
                                  spec_algorithm=types.SimpleNamespace(is_none=lambda: False))
    proc = object.__new__(brp.SchedulerBatchResultProcessor)

    def round_to(req, at, n=8):
        """One verify round of ``n`` tokens that leaves ``req`` with ``at`` tokens on the host."""
        req.seqlen = at + 1
        res = types.SimpleNamespace(num_correct_drafts_per_req_cpu=[n - 1] * 2, num_retained_per_req_cpu=None)
        proc._mamba_prefix_cache_update(req, batch, res, reqs.index(req))

    return batch, reqs, round_to


def test_a_batch_prepared_between_two_points_never_trips_the_watcher(hand, caplog):
    batch, (r, other), round_to = hand
    with caplog.at_level(logging.ERROR):
        for k in range(1, 7):
            sb.set_mamba_track_indices_from_reqs(batch)
            assert batch.mamba_track_rows_cpu == [r.mamba_next_track_idx, 0]
            assert batch.mamba_track_indices.tolist() == [10 + r.mamba_next_track_idx, 12]
            wrote = r.mamba_next_track_idx
            round_to(r, k * I + 3)
            assert r.mamba_last_track_seqlen == k * I and r.mamba_next_track_idx == 1 - wrote       # the row it wrote is the one handed on
    assert not caplog.records and other.mamba_next_track_idx == 0


def test_two_points_with_one_static_row_drop_the_state_and_name_both_rows(hand, caplog):
    """The first state error itself: one RUN, one row, two crossings. Before: last=point 2 with the row of nobody."""
    batch, (r, _), round_to = hand
    sb.set_mamba_track_indices_from_reqs(batch)
    round_to(r, I + 3)
    assert (r.mamba_last_track_seqlen, r.mamba_next_track_idx) == (I, 1)
    with caplog.at_level(logging.ERROR):
        round_to(r, 2 * I + 3)                              # the same batch object: the RUN's static still names row 0
    assert r.mamba_last_track_seqlen is None, "a state nobody wrote would be handed to the tree"
    assert r.mamba_next_track_idx == 1
    said, = [m.getMessage() for m in caplog.records]
    assert "FORMHP-TRACK-ROW MISMATCH" in said and "rid=r0" in said and "point=%d written_row=0 host_row=1" % (2 * I) in said, said
    sb.set_mamba_track_indices_from_reqs(batch)             # the next round is prepared anew: the request tracks again
    round_to(r, 3 * I + 3)
    assert (r.mamba_last_track_seqlen, r.mamba_next_track_idx) == (3 * I, 0) and len(caplog.records) == 1


def test_a_batch_that_never_named_its_rows_is_as_before(hand, caplog):
    batch, (r, _), round_to = hand
    round_to(r, I + 3)
    batch.mamba_track_rows_cpu = None
    round_to(r, 2 * I + 3)
    assert (r.mamba_last_track_seqlen, r.mamba_next_track_idx) == (2 * I, 0) and not caplog.records


def test_the_rows_travel_with_the_copy_and_leave_with_the_tensors():
    import inspect

    src = inspect.getsource(sb.ScheduleBatch.copy)
    assert "mamba_track_rows_cpu=self.mamba_track_rows_cpu" in src
    b = types.SimpleNamespace(mamba_track_mask_cpu=[1], mamba_track_seqlens_cpu=[1], mamba_track_rows_cpu=[1])
    sb._clear_mamba_track_cpu_mirrors(b)
    assert b.mamba_track_rows_cpu is None


# --------------------------------------------------------------------------------------------------------------- before the disk
@pytest.fixture
def book(monkeypatch):
    b = tw.StateTwice()
    monkeypatch.setattr(tw, "BOOK", b)
    return b


def test_the_text_decides_not_the_key(book):
    tail = list(range(64))
    book.note_text("aa", 208640, tail)
    book.note_text("bb", 208192, tail)                      # another depth
    book.note_text("cc", 208640, [(t, t + 1) for t in tail])       # the same text, another token behind the page: another key, the same state
    book.note_text("dd", 208640, tail[:-1] + [7])           # as long, another text
    assert book.ask(1, 9, "aa", 0) is None and book.ask(1, 9, "aa", 3) is None
    assert book.ask(1, 9, "cc", 1) is None and book.same_text == 1
    old = book.ask(1, 9, "bb", 2)
    assert old is not None and old.page == "aa" and old.text[0] == 208640
    assert book.ask(1, 9, "dd", 2) is not None
    assert book.ask(1, 9, "nobody-noted-it", 2) is None and book.unknown == 1
    assert book.ask(2, 9, "bb", 2) is None and book.refused == 2
    assert book.bad_of(["aa.mamba_M", "bb.mamba_M", "dd.mamba_M"]) == {1, 2}
    book.note_text("bb", 208192, tail)                      # ordered anew
    assert book.bad_of(["bb.mamba_M"]) == set()


@needs_gcc
def test_another_texts_state_leaves_the_cache_without_a_file(book, tmp_path, monkeypatch, caplog):
    fake, root, ev = fin._store(tmp_path, monkeypatch)
    arena = fin._Arena([fin._blob(1), fin._blob(1), fin._blob(2)])
    arena._stems = {(1, 1): "aa.mamba_M", (2, 2): "bb.mamba_M", (3, 3): "cc.mamba_M"}
    for page, depth in (("aa", 208640), ("bb", 208192), ("cc", 192064)):
        book.note_text(page, depth, [depth])
    with caplog.at_level(logging.INFO):
        out = hs.HiCacheFile.arena_secure_to_disk(fake, arena, [(k, k + 1, k + 1, fin.TOTAL) for k in range(3)], writer="test")
    assert (root / "aa.mamba_M.bin").exists() and (root / "cc.mamba_M.bin").exists() and not (root / "bb.mamba_M.bin").exists()
    assert ev.committed == ["aa.mamba_M", "cc.mamba_M"] and ev.aborted == ["bb.mamba_M"]
    assert (out["written"], out["lost"], out["nonfinite"]) == (2, 1, 0)
    said, = [m.getMessage() for m in caplog.records if "STATE-TWICE" in m.getMessage()]
    assert "depth=208192 slot=1" in said and "depth=208640 slot=0" in said and "NOT written" in said, said


@needs_gcc
def test_the_write_behind_leaves_it_out_and_does_not_read_it_again(book, tmp_path, monkeypatch, caplog):
    be, _kv, an = _backend(tmp_path, monkeypatch)
    monkeypatch.setattr(hs, "L3_CSUM_MIN_BYTES", 1)
    summed = []
    real = hs._crc32_of
    monkeypatch.setattr(hs, "_crc32_of", lambda v: (summed.append(len(v)), real(v))[1])
    stems = [be._get_suffixed_key(f"{k}" + "f" * 60 + ".mamba") for k in range(3)]
    for k, st in enumerate(stems):
        _put(an, st, A_TOTAL, 9 if k < 2 else 30)           # 0 and 1 hold the same bytes
        book.note_text(tw.page_of(st), 1000 * (k + 1), [k])
    with caplog.at_level(logging.ERROR):
        tot = be.l3_write_behind_pass(budget_bytes=1 << 40, quiet=_no_quiet, cont=False, slice_s=0)
    there = [be._stem_exists(s) for s in stems]
    assert sorted(there) == [False, True, True] and there[2] and tot["state_twice"] == 1, (there, tot.get("state_twice"))
    assert len([m for m in caplog.records if "STATE-TWICE" in m.getMessage()]) == 1
    n = len([x for x in summed if x == A_TOTAL])
    tot = be.l3_write_behind_pass(budget_bytes=1 << 40, quiet=_no_quiet, cont=False, slice_s=0)
    assert [be._stem_exists(s) for s in stems] == there
    assert len([x for x in summed if x == A_TOTAL]) == n, "the refused state is read and summed on every pass"
