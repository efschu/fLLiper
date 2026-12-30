# SPDX-License-Identifier: Apache-2.0
"""review s28 M2 (+ review M1 07.11.: the target is capped at the former 64-round depth, ``topup_target``): the RUN start's mapper bound / top-up aims at the grant the lengths allow (``grant_eff``), not the maximum grant -- the
lengths are read first (230dr bs6: ~5400 retained prefix draft rows reclaimed per RUN start the RUN never takes)."""

import inspect

from flliper.srt.speculative import formhp_df_run as dfr


def test_the_lengths_come_first_and_the_top_up_target_is_the_effective_grant():
    src = inspect.getsource(dfr.DfRun.offer)
    i_len = src.index("lens = self._lengths(batch, bs, block, lag, tkey, off_static=_yr.has_static(de))")   # formhp-yarnstage-run-1108: + off_static
    i_full = src.index("full = per * (int(lens[0]) + lag + 1) + (bs * block if lead else 0)")
    i_drain = src.index("m._drain_pending()")
    i_top = src.index("why = self._mapper_boundary(m, need, top_to=top_cap if _mapper_topup_on() else 0)")
    assert i_len < i_full < i_drain < i_top
    assert "full = per * (int(self.grant) + lag + 1)" not in src
    assert src.count("lens = self._lengths(") == 1 and "grant_eff, reserve_run, lims = lens" in src
