# SPDX-License-Identifier: Apache-2.0
"""formhp-seqscale-1028. CPU only, plain pytest (never -n).

Defect (review r_qh2 B1/B2 on 87c7239b8, Stand b23e310d5): the CPU-row seqlock (``HostSwapStore.row_seq``,
FLLIPER_FORMHP_FILL_SRC_CHECK) covered only the BYTES of a row write. ``write_cpu_rows`` closed the window before it set the
scales sg/su/sd; the split writers (post-wait helper ``write_cpu_bytes`` -> ``write_cpu_finish`` up to a tick later, the
KV-AHEAD copy-down -> ``_adopt_row``, the flip's staging into spare rows -> ``_commit_flip``) set the scales outside any window.
The fill reads bytes AND scales: a capture between bytes-end and scale-end passed as "not torn" -> new bytes + old scales on the
5090 = wrong expert weights. B2: the step was get+set (a lost step flipped the parity for good).

Pinned here:
* a reader capturing between the end of the bytes and the end of the scales is torn -- bulk (pool and torch), split
  (write_cpu_bytes / write_cpu_finish), the KV-AHEAD copy-down and ``write`` (red before);
* the scale write itself happens with the row's sequence odd, for every writer (red before);
* steps are parity-forcing and strictly increasing; concurrent steps on one row never leave it odd.
"""

from __future__ import annotations

import os
import sys
import threading
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt import formhp_kv_elastic as ke  # noqa: E402
from flliper.srt.formhp_placement import TIER_CPU  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_cascade as SC  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class _Row:
    """A CPU row whose scale write records the row's sequence at that moment (the capture of a reader that read the new bytes
    and is about to read the scales)."""

    def __init__(self, store_ref, layer, row):
        self.gu = torch.zeros(4, dtype=torch.uint8)
        self.down = torch.zeros(3, dtype=torch.uint8)
        self._sg, self.su, self.sd = 1.0, 1.0, 1.0
        self._ref, self._l, self._r = store_ref, layer, row
        self.at_scale = []

    @property
    def sg(self):
        return self._sg

    @sg.setter
    def sg(self, v):
        st = self._ref[0]
        if st is not None:
            self.at_scale.append(st.row_seq(self._l, self._r))
        self._sg = v


def _store(n=3):
    ref = [None]
    rows = [_Row(ref, 0, r) for r in range(n)]
    st = SC.HostSwapStore(types.SimpleNamespace(blocks={}), {0: rows})
    ref[0] = st
    return st, rows


def _staged(v):
    return types.SimpleNamespace(gu=torch.full((4,), v, dtype=torch.uint8), down=torch.full((3,), v, dtype=torch.uint8),
                                 sg=2.0, su=2.0, sd=3.0)


@pytest.fixture(autouse=True)
def _check_on(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_FILL_SRC_CHECK", raising=False)


def _torn(st, r, s0):
    return bool(ke._src_torn(st, [(0, r)], [s0])[0])


@pytest.mark.parametrize("pool", [True, False])
def test_repro_bulk_a_capture_between_bytes_and_scales_is_torn(pool):
    st, rows = _store()
    if pool:
        def copier(pairs):
            for dst, src in pairs:
                dst.gu.copy_(src.gu)
                dst.down.copy_(src.down)
        st.row_copier = copier
    else:
        st.row_copier = None
    st.write_cpu_rows([(0, 1, _staged(5)), (0, 2, _staged(6))])
    for r in (1, 2):
        s0 = rows[r].at_scale[-1]  # bytes complete, scales being written
        assert s0 % 2 == 1, (r, s0)
        assert _torn(st, r, s0)
        assert st.row_seq(0, r) % 2 == 0 and not _torn(st, r, st.row_seq(0, r))  # complete: a fresh capture is clean
        assert rows[r].sd == 3.0


def test_repro_split_a_capture_between_write_cpu_bytes_and_write_cpu_finish_is_torn():
    st, rows = _store()
    st.write_cpu_bytes(0, 1, _staged(7))  # the post-wait helper: bytes landed, the tick has not set the scales yet
    s0 = st.row_seq(0, 1)
    assert s0 % 2 == 1 and int(rows[1].gu[0]) == 7 and rows[1].sd == 1.0
    assert _torn(st, 1, s0)  # a reader landing before the finish rejects it
    st.write_cpu_finish(0, 1, _staged(7))
    assert rows[1].at_scale and rows[1].at_scale[-1] % 2 == 1  # the scales were set inside the window
    assert _torn(st, 1, s0)  # and one landing after it too
    s1 = st.row_seq(0, 1)
    assert s1 % 2 == 0 and not _torn(st, 1, s1)


def test_repro_kv_ahead_copy_down_stays_open_until_its_adoption():
    st, rows = _store()
    ke._copy_row_bytes(st, 0, 2, _staged(11))
    s0 = st.row_seq(0, 2)
    assert s0 % 2 == 1 and _torn(st, 2, s0)
    ke._adopt_row(st, 0, 2, (2.0, 2.0, 3.0))
    assert rows[2].at_scale and all(s % 2 == 1 for s in rows[2].at_scale)
    s1 = st.row_seq(0, 2)
    assert s1 % 2 == 0 and s1 > s0 and rows[2].sd == 3.0 and not _torn(st, 2, s1)


def test_write_and_a_scale_only_finish_set_the_scales_inside_the_window():
    st, rows = _store()
    st.write(TIER_CPU, 0, 0, _staged(4))
    assert rows[0].at_scale and rows[0].at_scale[-1] % 2 == 1 and st.row_seq(0, 0) % 2 == 0
    before = st.row_seq(0, 0)
    st._finish_cpu_row(0, 0, 5.0, 5.0, 6.0)  # the flip's commit on a row whose staging did not open it (bracketed anyway)
    assert rows[0].at_scale[-1] % 2 == 1 and st.row_seq(0, 0) % 2 == 0 and st.row_seq(0, 0) > before


def test_flip_staging_open_then_commit_scales_close():
    """The flip's staging opens the spare rows (``_seq_open``) and ``_commit_flip``'s ``_finish_cpu_row`` closes them after
    the scales -- the capture between staging and commit is torn."""
    st, rows = _store()
    SC._seq_open(st, [(0, 1)])
    rows[1].gu.copy_(torch.full((4,), 9, dtype=torch.uint8))  # the mover's bytes into the spare row
    s0 = st.row_seq(0, 1)
    assert s0 % 2 == 1 and _torn(st, 1, s0)
    st._finish_cpu_row(0, 1, 2.0, 2.0, 3.0)
    assert rows[1].at_scale[-1] % 2 == 1 and st.row_seq(0, 1) % 2 == 0 and _torn(st, 1, s0)
    SC._seq_open(types.SimpleNamespace(), [(0, 1)])  # a foreign store keeps no sequence: no-op


def test_steps_are_parity_forcing_and_strictly_increasing():
    st, _rows = _store()
    k = [(0, 0)]
    seen = [st.row_seq(0, 0)]
    for op in ("open", "open", "close", "close", "open", "close"):
        (st._row_seq_open if op == "open" else st._row_seq_close)(k)
        seen.append(st.row_seq(0, 0))
        assert seen[-1] % 2 == (1 if op == "open" else 0), (op, seen)
    assert all(b > a for a, b in zip(seen, seen[1:])), seen


def test_concurrent_steps_on_one_row_never_leave_it_odd():
    st, _rows = _store()
    k = [(0, 0)]
    old = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    try:
        def work():
            for _ in range(2000):
                st._row_seq_open(k)
                st._row_seq_close(k)

        ts = [threading.Thread(target=work) for _ in range(4)]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
    finally:
        sys.setswitchinterval(old)
    assert st.row_seq(0, 0) % 2 == 0 and st.row_seq(0, 0) >= 2 * 2000
