# Reviewer repro of the live OOM 230bn (boot_weg2_..._a9a62d16f9_1104_141505.D.log) -- red = the defect is present.
#
# Live state at the decision (TP0, the same second):
#   FORMHP-PFPOOL WIDEN-PEAK id=3 rows=5257 peak_mib=4376 mib_per_row=0.8325 learned_max=0.8540
#   FORMHP-PFPOOL PASS id=3 rows=5257 pool_after_mib=3890 alloc_peak_mib=2194 active_peak_mib=3422 pending_free_mib=1228
#   FORMHP-CHUNK-FIT rows=5056 need=1216 MiB avail=2287 MiB source=measured 4754 MiB at 5257 rows ... pool=4322 MiB less kept pass pool credit 3506
#   FORMHP-LAYERPF plan use=1 reason=virtual_window prompt_rows=117922 chunk_rows=4928 window_rows=12288 ranges=3 range_rows=4096 peak_mib=662
#       basis=tensors-until-measured (0.38 MiB/row ...) avail=2287 MiB sample=4754 MiB at 5257 rows (ranges 1, largest 5257) margin=0 MiB
#   FORMHP-PFPOOL WIDEN dropped the kept pass pool: wholly free 3498 MiB ... returned share 1.000
#   torch.OutOfMemoryError in the wavefront (formhp_pf_overlap._run_ranges -> qwen4_exp layer), 72 MiB asked, 1 MiB free.
# So the 12288-row K=3 window needed more than avail + the WIDEN credit (2287 + 3498 = 5785 MiB) gross, while its price was 662 MiB net.
from __future__ import annotations

import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from test_formhp_layerpf2_1031 import MIB, _reset, fit  # noqa: E402,F401
from flliper.srt import formhp_chunk_fit as cf  # noqa: E402
from flliper.srt import formhp_layerpf as LP  # noqa: E402
from flliper.srt import formhp_pfpool as pp  # noqa: E402

LEND_ROWS = 5257           # the widest pass of the lend (the kept pool's width)
MEASURED = 4754            # CHUNK-FIT "measured 4754 MiB at 5257 rows" (the sample)
RATIO = 0.8540             # WIDEN learned_max (MiB per row of a fresh pool)
CREDIT_IN, CREDIT_WIDEN = 3506, 3498
AVAIL = 2287


def _live(fit, monkeypatch):
    def raw(r):
        return int(RATIO * int(r) * MIB)            # the pool price of the chunk path: 4322 MiB at 5056 rows (ratio 0.854)

    def credit(r):
        return (CREDIT_IN if int(r) <= LEND_ROWS else CREDIT_WIDEN) * MIB

    def net(r):
        return max(0, raw(r) - credit(r))

    net.raw = raw
    monkeypatch.setattr(cf.ChunkFit, "_need_fn", lambda self, hull: net)
    monkeypatch.setattr(cf, "_pool_credit", credit)
    monkeypatch.setattr(cf, "_kv_staging", lambda rows: 399 * MIB)
    monkeypatch.setattr(pp, "on", lambda: True)
    monkeypatch.setattr(pp, "fresh_pool_pass", lambda rows: int(rows) > LEND_ROWS)
    monkeypatch.setattr(pp, "fresh_floor_bytes_at", lambda rows: int(RATIO * int(rows) * MIB), raising=False)
    monkeypatch.setattr(pp, "fresh_pool_floor_bytes", lambda rows: int(RATIO * int(rows) * MIB))
    fit.sample = (LEND_ROWS, MEASURED * MIB)
    fit.sample_ref = (LEND_ROWS, 1)                 # a sequential sample: the bootstrap basis
    fit.demand_mib_per_row = 0.38
    fit._avail = AVAIL * MIB
    fit._last = (4928, 0, 7)
    return fit.virtual_window(4928, 117922, False)


def test_rv_live_230bn_a_window_is_never_priced_under_the_measured_peak_of_a_narrower_pass(fit, monkeypatch):
    """Principle (v3): the LAYERPF price never under the measured peak of comparable width. A window WIDER than a measured
    pass (12288 > 5257 rows) is priced gross (price + the credit it subtracts) at least at that pass's measured peak (4754 MiB)."""
    w = _live(fit, monkeypatch)
    vw = getattr(fit, "_vw", None)
    if vw is None or w == 4928:
        return  # no window planned: nothing under-priced
    gross = int(vw["pred"]) + int(vw.get("credit", 0))
    assert int(vw["rows"]) < LEND_ROWS or gross >= MEASURED * MIB, (vw["rows"], vw["k"], vw["pred"] // MIB, vw.get("credit", 0) // MIB)


def test_rv_live_230bn_the_window_that_ran_out_of_memory_is_not_planned(fit, monkeypatch):
    """The live configuration itself (12288 rows, K=3, largest range 4096) needed more than avail + the WIDEN credit -- it OOMed. At these
    numbers it must not be planned."""
    w = _live(fit, monkeypatch)
    vw = getattr(fit, "_vw", None)
    assert not (vw is not None and int(vw["rows"]) == 12288 and int(vw["k"]) == 3), (w, vw and {k: (v // MIB if k in ("pred", "credit", "avail") else v) for k, v in vw.items()})
