# SPDX-License-Identifier: Apache-2.0
"""formhp-oom229d-1101: the pool price of a prefill pass names and prices what killed formb229d in the PF58 prompt -- the bimodal
outside term (OUTSIDE SEED -- removed by formhp-outtrace-1101, the outside is learned per form), a fresh width no measured fresh pass corroborates (FRESH WIDTH), the kept pool's free bytes paying the
outside (CREDIT CAP) and the QSA indexer's context-sized prefill logits (CONTEXT TERM).

NVFP4 formb229d f237eb10c2, boot_weg2_dkrnfnvfp4bbar1sw311010413_f237eb10c2_1101_041320.D.log TP0:
  l.24552/24553 WIDEN-PEAK id=1 rows=7680 net 5984 (ctx 0..7680)     PASS pool 0 -> 5750, outside 234
  l.24838/24839 WIDEN-PEAK id=2 rows=11456 net 8736 (ctx 7680..19136) PASS pool 0 -> 8328, outside 408
  l.24840 CHUNK-FIT rows=11584 need=972 MiB avail=1377 MiB ... pool=9080 MiB less kept pass pool credit 8108 MiB (a WIDEN, ctx ..30720)
  l.25027 VRAMLEDGER OOM tried 228 MiB with 59 MiB free (torch.cat at the wavefront's pass end): the pass took >= 9605 MiB net.
INT4 formb229d, boot_weg2_dkrnfint4bbar1sw311010423_f237eb10c2_1101_042407.D.log TP0:
  PASS id=1..5 sequential 3584 / 3840 / 7627 / 3778 / 3950 rows (pools 2580 / 2752 / 4782 / - / 2738, outside <= 119)
  l.23551 CHUNK-FIT rows=10752 need=7859 MiB avail=8300 MiB ... pool=7859 MiB (no credit) -> the first WAVEFRONT pass (6144/4608)
  OOM "tried 210 MiB with 159 MiB free ... kept pass pool (FORMHP-PFPOOL) 8200" -- its pool alone 8200 MiB (0.763/row).

CPU only, one file, plain pytest, never -n.
"""

from __future__ import annotations

import logging
import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

from flliper.srt import formhp_chunk_fit as cf  # noqa: E402
from flliper.srt import formhp_pfpool as pp  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

MIB = 1 << 20
NEW = ("FLLIPER_FORMHP_PFPOOL_CONTEXT_PRICE", "FLLIPER_FORMHP_PFPOOL_FRESH_CORROB", "FLLIPER_FORMHP_PFPOOL_CREDIT_CAP")
OLD_RULES = {"FLLIPER_FORMHP_PFPOOL_CONTEXT_PRICE": "0", "FLLIPER_FORMHP_PFPOOL_FRESH_CORROB": "0",
             "FLLIPER_FORMHP_PFPOOL_CREDIT_CAP": "0"}


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for k in NEW + ("FLLIPER_FORMHP_PFPOOL_WIDEN_PRICE", "FLLIPER_FORMHP_PFPOOL_LINE", "FLLIPER_FORMHP_PFPOOL_SIZE_CLASS"):
        monkeypatch.delenv(k, raising=False)
    lists = (pp._RATIO, pp._PTS, pp._OUTSIDE, pp._WIDEN, pp._WIDEN_RET, pp._FRESH, pp._FRESH_ROWS)
    dicts = (pp._KEPT, pp._LEND, pp._CREDIT_CACHE, pp.STATS, pp._CTX, pp._QSA, pp._LASTPASS, pp._OUT_FORM, pp._OUT_FORM_CLEAN)
    saved_l, saved_d = [list(x) for x in lists], [dict(x) for x in dicts]
    for x in lists:
        x.clear()
    pp._KEPT.clear()
    pp._OUT_FORM.clear()
    pp._OUT_FORM_CLEAN.clear()  # formhp-outclean-1102
    pp._LEND["rows_max"] = 0
    pp._CTX["prefix"] = 0
    pp._QSA.update(ratio=0, budget=0, block_q=1)
    pp._CREDIT_CACHE.update(key=None, free=0, whole=0)
    monkeypatch.setattr(pp, "on", lambda: True)
    monkeypatch.setattr(pp, "_eligible_rows", lambda r: int(r) > 0)
    monkeypatch.setattr(pp, "fmt_fixed_bytes", lambda r: 0)
    yield
    for x, v in zip(lists, saved_l):
        x[:] = v
    for x, v in zip(dicts, saved_d):
        x.clear()
        x.update(v)


def _qsa():
    """NF (Qwen3.8-Flash-Next): indexer_compress_ratio 4, 4 index heads (tilelang block_q 128 // 4 = 32), the 128 MiB logits budget."""
    pp.note_qsa_geometry(4, 128 * MIB, 32)


def _nvfp4_before_pass3(monkeypatch, whole_mib=8108, free_mib=8267):
    """formb229d NVFP4 at l.24840: two fresh passes learned, the kept pool of the 11456-row lend (wholly free 8108, free 8267)."""
    _qsa()
    monkeypatch.setenv("FLLIPER_FORMHP_PFPOOL_LINE", "0")  # the printed line had one comparable pass: no line price (review6)
    pp._RATIO[:] = [5750 / 7680, 8328 / 11456]             # note_pass of PASS id=1 / id=2 (booked_mib_per_row=0.7487)
    pp._OUTSIDE[:] = [234 * MIB, 408 * MIB]                # PASS outside_mib
    pp._WIDEN[:] = [5984 / 7680, 8736 / 11456]             # WIDEN-PEAK mib_per_row 0.7792 / 0.7626
    pp.note_fresh(7680, 7680, 5984)
    pp.note_fresh(11456, 19136, 8736)
    pp._KEPT["pass"] = object()
    pp._LEND["rows_max"] = 11456
    pp._WIDEN_RET[:] = [1.0]                               # "returned share 1.000"
    monkeypatch.setattr(pp, "_shared_free_bytes", lambda: free_mib * MIB)
    monkeypatch.setattr(pp, "_shared_whole_free_bytes", lambda: whole_mib * MIB)
    monkeypatch.setattr(pp, "credit_usable_on", lambda: False)  # formhp-paketr-1103: free bytes only, no segments (usable credit: test_formhp_paketr_1103)
    pp.set_pass_prefix(19136)                              # EXTENT 19136..30720


def _need(r):
    """CHUNK-FIT's pool-decided need: the pool price less the kept pool's credit (effective_need_bytes with the pool deciding)."""
    return max(0, pp.need_bytes(r) - pp.kept_credit(r))


def test_repro_nvfp4_old_price_is_the_printed_one_and_below_the_measured_cost(monkeypatch):
    _nvfp4_before_pass3(monkeypatch)
    for k, v in OLD_RULES.items():
        monkeypatch.setenv(k, v)
    assert pp.need_bytes(11584) >> 20 == 9080              # l.24840 "pool=9080 MiB"
    assert pp.kept_credit(11584) >> 20 == 8108             # "less kept pass pool credit 8108 MiB"
    assert _need(11584) >> 20 == 972                       # "need=972 MiB" against avail 1377: admitted
    assert pp.need_bytes(11584) < 9605 * MIB               # the pass took >= 9605 MiB net (OOM 59 MiB free, 228 tried)


def test_nvfp4_third_pass_price_terms_without_a_seed(monkeypatch):
    """formhp-outtrace-1101: no blanket outside seed any more. The third pass is priced by what the boot measured: the
    ctx term (+64) and the outside of the forms run so far (408) -- the high outside mode it then hit (>= 9605 MiB net) was never seen
    in this boot and stays unpriced; FORMHP-PFPOOL OUTTRACE roots it, the per-form price learns it once it ran."""
    _nvfp4_before_pass3(monkeypatch)
    p = pp.price_parts(11584)
    assert p["fresh"] == 1 and p["floor"] == 0                     # 11456 corroborates 11584: no fresh-width floor
    assert p["outside"] >> 20 == 408 and p["ctx"] >> 20 == 64
    assert p["need"] >> 20 == max(8672 + 64 + 408, 9025)
    assert p["need"] < 9605 * MIB                                  # documented: an unseen high outside mode is not priced


def _int4_before_wavefront(monkeypatch):
    """formb229d INT4 at l.23551: five sequential passes learned, no kept pool (the lend's first pass)."""
    _qsa()
    monkeypatch.setenv("FLLIPER_FORMHP_PFPOOL_LINE", "0")
    for rows, pool, out in ((3584, 2580, 0), (3840, 2752, 0), (7627, 4782, 0), (3950, 2738, 119)):
        pp.note_pass(rows, 0, pool * MIB)
        pp._LEND["rows_max"] = 0                           # each a fresh lend (pool_start 0)
        pp._OUTSIDE.append(out * MIB)
    pp._OUTSIDE.insert(3, 67 * MIB)                        # PASS id=4 (inside the 7627 pool) outside 67
    for rows, net in ((3584, 2397), (3840, 2603), (7627, 4779), (3950, 2857)):
        pp._WIDEN.append(net / rows)
        pp.note_fresh(rows, rows, net)
    pp.set_pass_prefix(0)


def test_repro_int4_old_price_is_the_printed_one_and_below_the_pool_alone(monkeypatch):
    _int4_before_wavefront(monkeypatch)
    for k, v in OLD_RULES.items():
        monkeypatch.setenv(k, v)
    assert 0 <= (pp.need_bytes(10752) >> 20) - 7859 < 32   # l.23551 "need=7859 MiB ... pool=7859 MiB" (a later rule rounds up by 9)
    assert pp.need_bytes(10752) < 8200 * MIB               # its kept pool at the OOM: 8200 MiB, outside not even counted


def test_int4_first_wavefront_pass_is_priced_by_the_fresh_width_floor(monkeypatch):
    _int4_before_wavefront(monkeypatch)
    p = pp.price_parts(10752)
    assert p["floor"] == int(pp.SEED_POOL_MIB_PER_ROW * 10752 * MIB)   # no fresh pass >= 0.75 x 10752 = 8064 rows
    assert p["need"] >= (8200 + 119) * MIB                 # its pool alone took 8200, + the boot's measured outside
    avail = 8300 * MIB
    budget = avail - cf.NEAR_OOM_MIB * MIB
    assert pp.need_bytes(10752) > budget                   # refused (the old 7859 fitted the 7900 budget with 41 MiB)
    w = cf.fit_rows(16384, avail, 64, None, need=_need)
    assert 4096 <= w < 10752 and _need(w) <= budget
    # the decided width is corroborated by the 7627-row pass (7627 >= 0.75 x w): ratio price; its real cost -- a 4096-first-range
    # wavefront pool (5750-7030 MiB at 7680-10176 rows over the 1101 boots) and the low outside mode (<= 716 MiB) -- stays under the budget
    assert pp.price_parts(w)["floor"] == 0
    assert (7030 + 716) * MIB <= budget
    # the next pass learns the width: a fresh pass of w rows corroborates up to w / 0.75
    pp.note_fresh(w, w, 0.76 * w)
    assert pp.price_parts(int(w / pp.WIDE_KEEP_FRAC))["floor"] == 0


def test_context_term_is_the_qsa_logits_class_and_bounded():
    assert pp.qsa_logits_bytes(11584, 30720) == 0          # no QSA geometry registered: no term
    _qsa()
    assert pp.qsa_logits_bytes(7680, 7680) == 64 * MIB     # 7680 x 1920 keys x 4 B = 56.25 MiB -> class 64
    assert pp.qsa_logits_bytes(11456, 19136) == 128 * MIB  # sliced to the 128 MiB budget -> class 128
    assert pp.qsa_logits_bytes(11584, 30720) == 128 * MIB
    assert pp.qsa_logits_bytes(16384, 262144) == 128 * MIB  # never above one budget class
    assert pp.qsa_logits_bytes(64, 1024) == 64 * 256 * 4    # small: exact (below the 10 MiB class floor)
    pp.set_pass_prefix(19136)
    assert pp.context_term_bytes(11584) == 128 * MIB       # nothing measured: the whole logits
    pp.note_fresh(7680, 7680, 5984)
    assert pp.context_term_bytes(11584) == 64 * MIB
    pp.note_fresh(11456, 19136, 8736)
    assert pp.context_term_bytes(11584) == 64 * MIB        # the smallest measured reference counts (conservative)
    os.environ["FLLIPER_FORMHP_PFPOOL_CONTEXT_PRICE"] = "0"
    try:
        assert pp.context_term_bytes(11584) == 0
    finally:
        del os.environ["FLLIPER_FORMHP_PFPOOL_CONTEXT_PRICE"]


def test_need_is_monotone_in_rows(monkeypatch):
    _nvfp4_before_pass3(monkeypatch)
    prev = 0
    for r in range(64, 16384 + 1, 64):
        n = pp.need_bytes(r)
        assert n >= prev, r                                # the raw price never falls with the width (fit_rows' search)
        prev = n


def test_credit_cap_keeps_the_outside_on_the_card(monkeypatch):
    _nvfp4_before_pass3(monkeypatch)
    p = pp.price_parts(9000)
    assert pp.kept_credit(9000) == p["pool"] < 8267 * MIB   # capped at the pool part
    assert _need(9000) == p["outside"]                      # the card pays exactly the outside
    monkeypatch.setenv("FLLIPER_FORMHP_PFPOOL_CREDIT_CAP", "0")
    assert pp.kept_credit(9000) == 8267 * MIB
    assert pp.kept_credit(11584) == 8108 * MIB              # a WIDEN's credit (returned to the driver) is never capped


def test_fresh_floor_only_without_a_comparable_fresh_pass(monkeypatch):
    assert pp.fresh_floor_mib(4000) == pytest.approx(pp.SEED_POOL_MIB_PER_ROW * 4000)
    pp.note_fresh(3000, 3000, 2100)
    assert pp.fresh_floor_mib(4000) == 0.0                  # 3000 >= 0.75 x 4000
    assert pp.fresh_floor_mib(4001) > 0.0
    monkeypatch.setenv("FLLIPER_FORMHP_PFPOOL_FRESH_CORROB", "0")
    assert pp.fresh_floor_mib(9999) == 0.0
    # a pass inside the kept pool is no fresh pass: no floor
    monkeypatch.delenv("FLLIPER_FORMHP_PFPOOL_FRESH_CORROB")
    pp._KEPT["pass"] = object()
    pp._LEND["rows_max"] = 12000
    pp._RATIO[:] = [0.7]
    assert pp.price_parts(9999)["floor"] == 0 and pp.price_parts(9999)["fresh"] == 0


def test_fresh_pass_records_its_context_end_and_names_it(monkeypatch, caplog):
    _qsa()
    pp.set_pass_prefix(7680)
    pp._LASTPASS.update(id=2, res_start=35176 * MIB, pool_start=0, pool_after=8328 * MIB, rows=11456, emptied=1, cache_start=0,
                        creep=0, ctx_end=7680 + 11456)
    with caplog.at_level(logging.INFO, logger=pp.__name__):
        pp.note_outside(44234 * MIB, 321 * MIB)
    assert pp._FRESH[-1][:2] == (11456, 19136) and pp._FRESH[-1][2] == pytest.approx(8736, abs=1)
    txt = caplog.text
    assert "WIDEN-PEAK id=2 rows=11456" in txt and "ctx_end=19136 qsa_logits_mib=128" in txt
    assert "PASS id=2" in txt and "ctx_end=19136" in txt


def test_price_sig_follows_the_new_inputs(monkeypatch):
    s0 = pp.price_sig()
    pp.set_pass_prefix(100)
    s1 = pp.price_sig()
    assert s1 != s0
    pp.note_fresh(5000, 5100, 3500)
    assert pp.price_sig() != s1
    s2 = pp.price_sig()
    pp.note_outside_form(9000, 1900 * MIB)                    # formhp-outtrace-1101: the per-form outside is an input
    assert pp.price_sig() != s2
    assert pp.price_sig()[-1] == pp.outside_bytes()          # outside_bytes stays the last entry


def test_price_text_names_every_term(monkeypatch):
    _nvfp4_before_pass3(monkeypatch)
    t = pp.price_text(11584)
    for part in ("ratio 8672", "ctx term 64 MiB (prefix 19136, ctx_end 30720, QSA logits 128 MiB)", "outside 408 (form k=1 rmax=11584, "
                 "learned per form; boot max 408)", "fresh=1", "credit cap on", "formhp-oom229d-1101"):
        assert part in t, (part, t)


def test_decide_hands_the_prefix_and_the_hook_forecasts_it(monkeypatch):
    from flliper.srt import formhp_scheduler_hooks as hk

    pp.set_pass_prefix(0)
    monkeypatch.setattr(cf, "uncached_rows", lambda req: 1000)
    cr = types.SimpleNamespace(prefix_indices=[0] * 19136, origin_input_ids=[0] * 53725)
    assert hk.pass_prefix_forecast(types.SimpleNamespace(chunked_req=cr, waiting_queue=[])) == 19136
    wq = [types.SimpleNamespace(origin_input_ids=[0] * 5000)]
    assert hk.pass_prefix_forecast(types.SimpleNamespace(chunked_req=None, waiting_queue=wq)) == 4000
    assert hk.pass_prefix_forecast(types.SimpleNamespace(chunked_req=None, waiting_queue=[])) == 0
    assert hk.pass_prefix_forecast(object()) == 0           # unreadable: no prefix
    # ChunkFit.decide(first_prefix=...) sets the same value before it prices (the rest of decide needs a card: stop right after)
    f = cf.ChunkFit(16384, 64)

    class _Stop(Exception):
        pass

    def _boom(*a, **k):
        raise _Stop

    monkeypatch.setattr(f, "_collect", _boom)
    with pytest.raises(_Stop):
        f.decide(1, first_rem=34589, first_prefix=19136)
    assert pp.pass_prefix() == 19136
    pp.set_pass_prefix(7)
    with pytest.raises(_Stop):
        f.decide(1)                                          # None: the hook's value stays
    assert pp.pass_prefix() == 7
