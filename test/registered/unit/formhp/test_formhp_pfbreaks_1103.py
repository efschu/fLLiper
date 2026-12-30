# SPDX-License-Identifier: Apache-2.0
"""formhp-pfbreaks-1103: the eager breaks of the replayed prefill body report their host ms per kind (instrument, decision-free). CPU only."""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import time  # noqa: E402

from flliper.srt import formhp_pfgraph as pg  # noqa: E402


def test_timed_breaks_sum_per_kind_and_take_break_ms_resets():
    pg._BK.clear()
    assert pg.take_break_ms() == ""                                        # an eager round: no breaks, no text

    @pg._timed("gdn")
    def gdn(x):
        time.sleep(0.002)
        return x + 1

    @pg._timed("attn")
    def attn():
        return 7

    assert gdn(1) == 2 and gdn(2) == 3 and attn() == 7                      # the wrapped function returns what it did
    line = pg.take_break_ms()
    assert line.startswith("breaks=") and "attn:" in line and "gdn:" in line
    kinds = dict(p.split(":") for p in line[len("breaks="):].split(","))
    assert kinds["gdn"].endswith("/2") and float(kinds["gdn"].split("/")[0]) >= 3.5 and kinds["attn"].endswith("/1")
    assert pg.take_break_ms() == ""                                         # zeroed by the take


def test_timed_keeps_the_break_body_name_and_counts_a_raising_break():
    pg._BK.clear()

    @pg._timed("qsa")
    def body():
        raise RuntimeError("boom")

    assert body.__name__ == "body" and body.__wrapped__.__name__ == "body"  # eager_on_graph keys its wrapper by __name__
    try:
        body()
    except RuntimeError:
        pass
    assert pg.take_break_ms().startswith("breaks=qsa:") and not pg._BK


def test_the_moe_window_break_is_not_timed_and_the_hook_sits_before_the_prefillclock_line():
    import inspect

    from flliper.srt import formhp_worker_forward as fw

    assert not hasattr(pg._pf_moe_window, "__wrapped__")                     # its host ms are moe_host_ms of the same line
    src = inspect.getsource(fw)
    assert src.index("pfg.take_break_ms()") < src.index("pclk.end_window(times")
    assert hasattr(pg._pf_attention, "__wrapped__") and hasattr(pg._pf_linear_attention, "__wrapped__") and hasattr(pg._pf_qsa_topk, "__wrapped__")
