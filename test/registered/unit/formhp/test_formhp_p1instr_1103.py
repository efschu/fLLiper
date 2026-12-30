# SPDX-License-Identifier: Apache-2.0
"""formhp-p1instr-1103 (package 1, 1-I): the P1 instrument measures U/n (unique cells over the sequence cells) and the
compaction's card ms SEPARATELY for the calls with L >= n (L = m x cells_per_row: a big chunk, K4, the buffer is the whole sequence) and L < n (a short turn, K3).
The review (B1) found that U/n 0.03-0.10 came only from L < n calls; for L >= n it was never measured, and no rule may be written before it is. CPU only."""

from __future__ import annotations

import inspect
import os
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt import feature_effect as fe  # noqa: E402
from flliper.srt import formhp_kvstream as ks  # noqa: E402


class Ev:
    """A completed count event."""

    def query(self):
        return True


class Pending:
    """An event that has not completed: ``query()`` is False, the value must not count."""

    def query(self):
        return False


class T0:
    def query(self):
        return True

    def elapsed_time(self, other):
        return other.ms


class T1:
    def __init__(self, ms, done=True):
        self.ms, self.done = ms, done

    def query(self):
        return self.done


def _cnt(u, ev=None):
    return (torch.tensor([u], dtype=torch.int64), ev if ev is not None else Ev())


@pytest.fixture(autouse=True)
def _clean():
    fe.reset_for_tests()
    ks.note_geometry(512)
    ks.reset_holders_for_tests()
    ks.take_attn_stage(emit=False)
    yield
    ks.note_geometry(0)
    ks.take_attn_stage(emit=False)
    ks.reset_holders_for_tests()
    fe.reset_for_tests()


def test_two_synthetic_calls_land_in_their_lane_sets_with_their_own_u_over_n_and_ms():
    ks.note_topk_cells(2051)
    # a short turn: 182 rows x 2051 lanes = 373282 < n = 406124; 20000 unique cells (U/n 0.0492); 6.5 ms
    ks.note_attn_stage(406_124, 182, 373_282 << 10, 0.4, 0.9, eligible=True, compacted=True)
    ks.note_compact(406_124, 373_282, _cnt(20_000), lanes=182 * 2051, scratch=13 << 20, cev=(T0(), T1(6.5)))
    # a big chunk: 2287 rows x 2051 = 4690637 >= n = 351407; 140000 unique (U/n 0.3984); 21.25 ms
    ks.note_attn_stage(351_407, 2287, 351_407 << 10, 0.4, 0.9, eligible=True, compacted=True)
    ks.note_compact(351_407, 351_407, _cnt(140_000), lanes=2287 * 2051, scratch=28 << 20, cev=(T0(), T1(21.25)))
    assert (ks._ATT["cmp_ge"], ks._ATT["cmp_lt"], ks._ATT["n_ge"], ks._ATT["n_lt"]) == (1, 1, 351_407, 406_124)
    line = ks.take_attn_stage()
    assert (" ge=1/0.398/21.2/21.25 " in line or " ge=1/0.398/21.3/21.25 " in line), line     # calls / U/n / the round's SUM of ms / ms per resolved call (G5)
    assert " lt=1/0.049/6.5/6.50 " in line and " cmp_scratch_mib=28" in line, line
    now = time.monotonic()
    fe._STATE["t0"] = now
    lines = [ln for ln in fe.tick(now + 61) if " name=attn-stage-compact " in ln]
    assert lines, lines
    ln = lines[0]
    assert "cmp_calls_ge=1" in ln and "cmp_calls_lt=1" in ln, ln
    assert "uniq_over_n_ge_p50=0.40" in ln and "uniq_over_n_lt_p50=0.05" in ln, ln          # (the FEATURE-EFFECT line rounds to 2 digits, the round line shows 3)
    assert "compact_ms_sum_ge_p50=21.2" in ln and "compact_ms_sum_lt_p50=6.50" in ln and "scratch_mib_p50=28.0" in ln, ln
    assert "compact_ms_call_ge_p50=21.2" in ln and "compact_ms_call_lt_p50=6.50" in ln, ln
    ks.take_attn_stage(emit=False)
    assert ks._ATT["cmp_ge"] == ks._ATT["cmp_lt"] == 0 and ks._ATT["cnt_ge"] == [] and ks._ATT["cev_lt"] == []   # zeroed at the take


def test_the_set_is_chosen_by_lanes_against_n_with_the_boundary_in_ge():
    ks.note_compact(1000, 1000, _cnt(10), lanes=1000)      # L == n: the buffer is the whole sequence
    ks.note_compact(1000, 999, _cnt(10), lanes=999)
    ks.note_compact(1000, 1000, _cnt(10), lanes=5000)
    assert (ks._ATT["cmp_ge"], ks._ATT["cmp_lt"]) == (2, 1)


def test_without_lanes_the_set_is_read_from_the_buffer_which_is_min_n_lanes():
    ks.note_compact(1000, 1000, _cnt(10))                   # buffer == n  <=>  lanes >= n
    ks.note_compact(1000, 300, _cnt(10))                    # buffer < n   <=>  lanes < n
    assert (ks._ATT["cmp_ge"], ks._ATT["cmp_lt"]) == (1, 1)


def test_an_unresolved_event_never_counts_undercount_allowed_overcount_never():
    ks.note_topk_cells(2051)
    ks.note_attn_stage(1000, 1, 1 << 10, 0.1, 0.1, eligible=True, compacted=True)
    ks.note_attn_stage(1000, 1, 1 << 10, 0.1, 0.1, eligible=True, compacted=True)
    ks.note_attn_stage(1000, 1, 1 << 10, 0.1, 0.1, eligible=True, compacted=True)
    # ge: two calls, only the first count + time resolved; lt: one call, nothing resolved
    ks.note_compact(1000, 1000, _cnt(100), lanes=4000, cev=(T0(), T1(4.0)))
    ks.note_compact(1000, 1000, _cnt(900, Pending()), lanes=4000, cev=(T0(), T1(50.0, done=False)))
    ks.note_compact(1000, 100, _cnt(60, Pending()), lanes=100, cev=(T0(), T1(9.0, done=False)))
    line = ks.take_attn_stage()
    assert " ge=2/0.100/4.0/4.00 " in line, line               # U/n over the RESOLVED call only (100/1000), not (100+900)/2000, and 4.0 ms not 54
    assert " lt=1/-/-/- " in line, line                      # nothing resolved: a dash, never a zero
    now = time.monotonic()
    fe._STATE["t0"] = now
    ln = [x for x in fe.tick(now + 61) if " name=attn-stage-compact " in x][0]
    assert "uniq_over_n_lt_p50=- " in ln and "compact_ms_sum_lt_p50=- " in ln and "compact_ms_call_lt_p50=- " in ln, ln              # nothing resolved: a dash, never a zero that reads as a measurement
    assert "uniq_over_n_ge_p50=0.10 " in ln and "compact_ms_sum_ge_p50=4.00 " in ln, ln


def test_the_events_around_compact_cells_exist_only_with_cuda_and_never_wait():
    assert ks.compact_events(torch.zeros(1)) is None        # a CPU tensor: no events, the pass is not touched
    ks.ev_record(None, 0)                                   # and recording into None is a no-op


def test_the_backend_records_the_events_around_the_compaction_and_hands_lanes_scratch_and_events_to_the_instrument():
    from flliper.srt.layers.attention import qwen_sparse_attn_backend as qb

    src = inspect.getsource(qb.QwenSparseAttnBackend._forward_streamed_prefix_extend)
    i0 = src.index("_cev = _kvstream.compact_events(q)")
    i1 = src.index("compact_cells(ti, n, n_buf)")
    i2 = src.index("_kvstream.ev_record(_cev, 1)")
    assert i0 < src.index("_kvstream.ev_record(_cev, 0)") < i1 < i2
    assert "_kvstream.note_compact(n, n_stage, _cnt, lanes=m * cpr, scratch=_scr, cev=_cev)" in src
    assert "ti_k, _cnt, _cev = ti, None, None" in src        # no events when the call does not compact


def test_the_round_line_keeps_the_old_fields_and_the_old_note_compact_signature_works():
    ks.note_topk_cells(2048)
    ks.note_attn_stage(525000, 64, 128 << 20, 0.4, 0.9)
    ks.note_compact(525000, 131072, _cnt(9000))             # the pre-1-I call shape (no lanes / scratch / events)
    line = ks.take_attn_stage()
    assert "attn_compact=1/1" in line and "attn_buf_cells=131072/525000" in line and "attn_uniq=9000/1" in line and " lt=1/0.017/-/- " in line, line
