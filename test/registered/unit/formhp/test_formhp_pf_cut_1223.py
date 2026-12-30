# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1223: where a prompt pass is cut into its two ranges. While the partners compute range B, the 5090 prepares range A's next layer -- a long A and a short B are a wait for every layer's first
request. Device, run 10 of 23.12. (7e4238c96b), passes around 14 000 rows: cut at 6 144 rows 129 ms of it a pass (20 passes), at 8 192 264 ms (5 passes: 14 464 rows, a last sub-chunk of 128)."""
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import pytest  # noqa: E402

import test_formhp_pfovl_1026 as OV  # noqa: E402
from flliper.srt import formhp_layerpf as lpf  # noqa: E402
from flliper.srt import formhp_pf2b_switches as sw  # noqa: E402
from flliper.srt import formhp_pf_overlap as pfo  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=20, suite="base-a-test-cpu")
SUB, DEPTH, ENV, SHORT = 2048, 4, "FLLIPER_FORMHP_PF_OVERLAP_A_CHUNKS", "FLLIPER_FORMHP_PF_OVERLAP_SHORT_A"


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.delenv(ENV, raising=False)
    monkeypatch.delenv(SHORT, raising=False)
    monkeypatch.setattr(pfo, "_RANGE_POLICY", pfo.RangePolicy(probe_every=0))


@pytest.mark.parametrize("rows, cut", [(14464, 6144), (14400, 6144), (14336, 6144), (13888, 6144), (13696, 6144), (16384, 8192), (15000, 6144), (12288, 6144), (8192, 4096), (8200, 4096)])
def test_the_passes_of_the_log(monkeypatch, rows, cut):
    monkeypatch.setenv(SHORT, "1")
    assert pfo.range_cuts(rows, SUB, DEPTH, min_rows=SUB) == [cut]
    assert lpf.largest_range_rows(rows, 2, SUB, DEPTH) == max(cut, rows - cut)


def test_a_is_never_the_longer_one_and_the_ranges_are_whole_pieces(monkeypatch):
    monkeypatch.setenv(SHORT, "1")
    for rows in range(2 * SUB, 8 * SUB + 1, 37):
        a, = pfo.range_cuts(rows, SUB, DEPTH)
        assert a % SUB == 0 and 0 < a <= rows - a or a == SUB, (rows, a)


def test_the_running_server_can_be_told_where(monkeypatch):
    monkeypatch.setenv(SHORT, "1")
    for want, cut in (("2", 4096), ("3", 6144), ("4", 8192), ("0", 6144)):
        monkeypatch.setenv(ENV, want)
        assert pfo.range_cuts(14464, SUB, DEPTH, min_rows=SUB) == [cut]
    assert ENV in sw.NAMES


# ---- qwen-1224: the cut nearest the middle, the default since 26.12. ------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("rows, cut", [(16384, 8192), (16320, 8192), (16192, 8192), (14464, 8192), (14336, 6144), (13888, 6144), (12096, 6144), (10382, 6144), (9728, 4096), (8000, 4096), (7040, 4096),
                                       (6144, 2048), (5504, 2048), (4096, 2048)])
def test_the_passes_of_the_log_cut_in_the_middle(monkeypatch, rows, cut):
    """The widths FORMHP-CHUNK-EVEN makes end just below a full sub-chunk: 16 192 rows ran 3 + 5, 8 000 rows 1 + 3 (31 passes of 24.12.), 12 096 rows 2 + 4 (30). Nobody has to ask for it."""
    assert pfo.range_cuts(rows, SUB, DEPTH, min_rows=SUB) == [cut]
    assert lpf.largest_range_rows(rows, 2, SUB, DEPTH) == max(cut, rows - cut)


def test_no_other_boundary_is_nearer_the_middle_and_no_range_longer_than_the_window(monkeypatch):
    monkeypatch.setenv(SHORT, "0")
    for rows in range(SUB + 1, 8 * SUB + 1):
        a, = pfo.range_cuts(rows, SUB, DEPTH)
        assert a % SUB == 0 and min(abs(k * SUB - rows / 2) for k in range(1, 8)) == abs(a - rows / 2), (rows, a)
        assert a <= DEPTH * SUB and rows - a <= DEPTH * SUB, (rows, a)


def test_a_number_goes_before_the_rule_and_the_rule_turns_in_the_running_server(monkeypatch):
    seen = []
    for short, number in (("1", "0"), ("0", "0"), ("0", "3"), ("1", "4"), ("1", "0")):
        monkeypatch.setenv(SHORT, short), monkeypatch.setenv(ENV, number)
        seen += pfo.range_cuts(16192, SUB, DEPTH, min_rows=SUB)
    assert seen == [6144, 8192, 6144, 8192, 6144] and SHORT in sw.NAMES


rig_factory = OV.rig_factory


@pytest.mark.parametrize("short", ["1", "0"])
def test_the_host_runtime_cuts_there(monkeypatch, rig_factory, short):
    monkeypatch.setenv(SHORT, short)
    r = rig_factory()
    g = r.host.exchange.geometry
    sub, depth = g.prefill_sub_chunk_rows, g.buffer_depth
    for rows in range(2 * sub, 8 * sub + 1):
        a = r.host.a_rows(rows)
        assert a == pfo.a_chunks(-(-rows // sub), depth, rows, sub) * sub and (a <= rows - a or a == sub or short == "0" and 2 * a - rows < sub), rows
    r.close()
