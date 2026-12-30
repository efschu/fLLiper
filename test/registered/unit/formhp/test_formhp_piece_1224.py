# SPDX-License-Identifier: Apache-2.0
"""qwen-1224 (FORMHP-PIECE): one long prompt in passes of up to 32 768 rows, switched while the server runs. The figures are run 15d's (66d275a49b, 24.12.2026): a pass's own pool 678 MiB + 0.1524 a row
over 90 passes, beside it 440; a pass of 16 384 rows is priced at 4 190.

Pinned on the real things, CPU only: who may take a wide pass; what the scheduler's hook, the width decision, the room and the household make of it on a card that is a sum -- never under the hard line; that
a wide pass teaches the old widths nothing; that the adder gives it to one prompt alone; which rows the draft gets and that its slot mapper holds them; the ranges, and that the answers of four ranges of four
pieces are those of the pass in one."""
from __future__ import annotations

import os
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "spec"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "managers"))

import pytest
import torch

import flliper.test.test_utils  # noqa: F401 -- before the files below say there is a card: it loads sgl_kernel, which then asks for one (this file alone, 24.12.)
from flliper.srt import formhp_chunk_fit as CF
from flliper.srt import formhp_pf_overlap as PO
from flliper.srt import formhp_pfpool as PP
from flliper.srt import formhp_piece as P
from flliper.srt import formhp_scheduler_hooks as H
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=60, suite="base-a-test-cpu")
MIB, BASE = 1 << 20, 16384
REAL_RAW = CF._effective_raw


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.delenv(P.ENV, raising=False)
    P.reset()
    PO.wave_reset()
    PO.note_wave_ok()
    monkeypatch.setattr(PO, "child_backends", lambda k=2: ([object()] * k, None))
    monkeypatch.setattr(PO, "prepare_children", lambda k: None)
    _nothing_from_before()
    yield
    P.reset()
    PO.wave_reset()
    CF._ACTIVE_FIT[:] = []
    _nothing_from_before()


def _nothing_from_before():
    """What the decision reads besides the scheduler it is given: another file's prefill chain and decode clock, and ours for the files behind (24.12.: 14 tests of the placer were red behind this file,
    six of this one behind others)."""
    from flliper.srt import formhp_kvstream as KS
    from flliper.srt import formhp_pdconc as PDC

    KS.set_pass(None)                                                                # (the staging's price takes the pass the hook named last: five tests of it were red behind this file)
    KS.set_pass_requests(())
    CF._CHAIN.update(open=False, t0=None, r0=None)
    PDC.reset_for_tests()
    PDC.reset_adapters_for_tests()
    PDC.reset_serial_rounds_for_tests()


# ---- who may -----------------------------------------------------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("asked,rest,want", [(None, 200000, BASE), ("0", 200000, BASE), ("16384", 200000, BASE), ("8192", 200000, BASE), ("24576", 200000, 24576), ("25000", 200000, 24576),
                                             ("32768", 200000, 32768), ("65536", 200000, 32768), ("32768", 16385, 32768), ("32768", BASE, BASE), ("32768", 700, BASE), ("32768", None, BASE), ("breit", 200000, BASE)])
def test_the_cap(monkeypatch, asked, rest, want):
    if asked is not None:
        monkeypatch.setenv(P.ENV, asked)
    assert P.cap(BASE, rest) == want


@pytest.mark.parametrize("read,want", [(0, BASE), (16384, 18432), (15000, 16384), (20000, 20480), (22528, 24576), (30720, 32768), (40000, 32768), (None, 32768)])
def test_no_wider_than_the_table_is_read(monkeypatch, caplog, read, want):
    """The four ranges come to the PLE layer within a tenth of a second: a first pass of 32 768 tokens would stand there for what is not read (16e: 240 000 to 450 000 rows a second)."""
    caplog.set_level("INFO")
    monkeypatch.setenv(P.ENV, "32768")
    assert P.cap(BASE, 200000, lambda: read) == want
    assert (f"the PLE table is read for {read} of them" in caplog.text) == (want < 32768)


def test_a_prompt_whose_rest_is_read_is_not_held_by_the_table(monkeypatch):
    monkeypatch.setenv(P.ENV, "32768")
    assert P.cap(BASE, 20000, lambda: 18000) == 32768 and P.cap(BASE, 20000, lambda: 17000) == 18432
    asked = []
    assert P.cap(BASE, 9000, lambda: asked.append(1)) == BASE and not asked                                  # a short prompt asks nobody


@pytest.mark.parametrize("why", ["never", "refused", "backend", "cublas", "off"])
def test_not_where_the_ranges_do_not_stand(monkeypatch, caplog, why):
    caplog.set_level("INFO")
    monkeypatch.setenv(P.ENV, "32768")
    if why == "never":
        PO.wave_reset()
    elif why == "refused":
        PO.fallback("field:mamba_track_mask_cpu")
    elif why == "backend":
        monkeypatch.setattr(PO, "child_backends", lambda k=2: (None, "child_backend_k4:OutOfMemoryError"))
    elif why == "cublas":
        monkeypatch.setattr(PO, "prepare_children", lambda k: "cublas_child")
    else:
        monkeypatch.setattr(PO, "enabled", lambda: False)
    assert P.cap(BASE, 72000) == BASE and f"{P.MARK} a prompt of 72000 rows is read in passes of up to 16384, not 32768:" in caplog.text
    n = len(caplog.records)
    assert P.cap(BASE, 72000) == BASE and len(caplog.records) == n                                          # said once
    monkeypatch.undo()


@pytest.mark.parametrize("asked,want,ks", [("12288", 12288, [3]), ("16384", 16384, [4]), ("32768", 16384, [4]), ("8192", 8192, []), (None, 8192, [])])
def test_a_ring_of_two_pieces_has_shorter_ranges(monkeypatch, asked, want, ks):
    """ds41-1228, DeepSeek-V4.1 (pieces of 8 192 rows, a ring of two sub-chunks for want of host RAM): 12 288 rows in three ranges, not two of 6 144; four ranges are the most, so 16 384 rows."""
    if asked is not None:
        monkeypatch.setenv(P.ENV, asked)
    monkeypatch.setattr(P, "ring", lambda: 2)
    seen = []
    monkeypatch.setattr(PO, "child_backends", lambda k=2: seen.append(k) or ([object()] * k, None))
    assert P.widest(8192) == want and P.cap(8192, 100962) == want and seen == ks
    assert P.cap(8192, 11970) == want and P.cap(8192, 8192) == 8192
    monkeypatch.setattr(PO, "max_ranges", lambda: 2)
    assert P.cap(8192, 100962) == 8192                                                                       # so many ranges do not stand


def test_a_model_with_its_own_attention_builds_no_backend_for_a_range(monkeypatch):
    monkeypatch.setenv(P.ENV, "32768")
    asked = []
    monkeypatch.setattr(PO, "child_backends", lambda k=2: asked.append(k) or (None, "no_backend_factory"))
    assert P.cap(BASE, 72000) == BASE and asked
    asked.clear()
    PO.note_wave_ok(own=True)
    assert P.cap(BASE, 72000) == 32768 and not asked
    monkeypatch.setattr(PO, "prepare_children", lambda k: "cublas_child")                                     # (its ranges run on child threads all the same)
    assert P.cap(BASE, 72000) == BASE
    PO.note_wave_ok()
    assert not PO.own_attention()


@pytest.mark.parametrize("why, cuts, want", [(None, [4096, 8192], 12288), ("routed_window", [], 8192), (None, [4096], 8192)])
def test_the_first_long_prompt_of_a_start_is_read_in_wide_pieces(monkeypatch, caplog, why, cuts, want):
    """ds41-1228: a model with its own attention asks the runtime whether so many rows are cut; nobody has to have run in ranges before. Another model waits for its first such pass, as ever."""
    from flliper.srt import formhp_worker_forward as WF

    caplog.set_level("INFO")
    monkeypatch.setenv(P.ENV, "12288")
    monkeypatch.setattr(P, "ring", lambda: 2)
    asked = []
    rt = types.SimpleNamespace(split_refusal=lambda T: asked.append(T) or why, range_cuts=lambda T: cuts)
    monkeypatch.setattr(WF, "get_formhp_host_runtime", lambda: rt)
    PO.wave_reset()
    assert P.cap(8192, 11970) == 8192 and not asked and "no pass of this boot ran in ranges yet (" in caplog.text
    P.reset()
    PO.note_own_attention()
    assert P.cap(8192, 11970) == want and asked == [12288]
    if want == 8192:
        assert f"and one of 12288 rows would not: {why or 'fewer than 3 ranges'}" in caplog.text
    PO.fallback("prefill_nosync_off")                                                                        # refused since: not before one ran again
    assert P.cap(8192, 11970) == 8192


def test_the_warm_up_says_that_the_first_long_prompt_can_be_cut(monkeypatch, caplog):
    """422b-1228: a model whose ranges take a backend of ours each. The warm-up's passes are too narrow for ranges; that nothing else speaks against a cut they do say, and the backends are built in front of the decision. The
    422B's first prompt of 14 000 tokens was read in four routed passes of 3 500 rows (nacht79)."""
    from flliper.srt import formhp_worker_forward as WF
    from flliper.srt.model_executor.forward_batch_info import ForwardMode

    caplog.set_level("INFO")
    monkeypatch.setenv(P.ENV, "12288")
    rt = types.SimpleNamespace(split_refusal=lambda T: None if T >= 4224 else "routed_window", range_cuts=lambda T: PO.range_cuts(T, 2048, 4, 1024))
    monkeypatch.setattr(WF, "get_formhp_host_runtime", lambda: rt)
    built = []
    monkeypatch.setattr(PO, "child_backends", lambda k=2: built.append(k) or ([object()] * k, None))
    batch = lambda **kw: types.SimpleNamespace(forward_mode=ForwardMode.EXTEND, batch_size=1, rids=["w"], **kw)  # noqa: E731
    PO.wave_reset()
    assert P.cap(4096, 14000) == 4096 and not PO.kind_ok() and not built
    PO.note_short("routed_window", 995, rt, batch(mamba_clear_indices=[3]))                                   # a field nobody can cut
    PO.note_short("capture", 995, rt, batch())                                                                # not cut for something else than its width
    PO.note_short("routed_window", 995, rt, types.SimpleNamespace(forward_mode=ForwardMode.DECODE, batch_size=1))
    assert not PO.kind_ok() and P.cap(4096, 14000) == 4096
    PO.note_short("routed_window", 995, rt, batch())
    assert PO.kind_ok() and P.cap(4096, 14000) == 12288 and built == [3]
    PO.fallback("capture")                                                                                    # refused for its kind since
    assert P.cap(4096, 14000) == 4096
    PO.wave_reset()
    PO.note_short("small_range", 2100, rt, batch())
    monkeypatch.setattr(rt, "split_refusal", lambda T: "routed_window")                                       # so many rows would be routed: one range, never in ranges
    assert PO.kind_ok() and P.cap(4096, 14000) == 4096 and "and one of 12288 rows would not: routed_window" in caplog.text


@pytest.mark.parametrize("first_rem, others, read, want", [(11970, "", None, 12288), (8000, "", None, 8192), (11970, "somebody writes", None, 8192), (40000, "", 9000, 10240), (None, "", None, 8192)])
def test_what_the_next_decision_will_take_is_told_ahead_of_it(monkeypatch, caplog, first_rem, others, read, want):
    """The same answer, and nothing of the asking stays: neither a line nor a state."""
    caplog.set_level("INFO")
    monkeypatch.setenv(P.ENV, "12288")
    monkeypatch.setattr(P, "ring", lambda: 2)
    monkeypatch.setattr(P, "not_ready", lambda rows: None)
    assert P.coming(8192, first_rem, lambda: read, others) == want              # before the first decision the last cap is the scheduler's size
    assert P.cap(8192, 21) == 8192
    before, lines = dict(P.STATE), len(caplog.records)
    assert P.coming(12288, first_rem, lambda: read, others) == want
    assert (P.STATE, len(caplog.records)) == (before, lines)
    assert P.cap(8192, first_rem, lambda: read, others) == want


def test_a_wide_pass_ends_with_its_prompt():
    P.STATE["base"] = BASE
    assert P.alone(32768, 72000, 64) == 32768 and P.alone(32768, 20000, 64) == 20032 and P.alone(32768, 16385, 64) == 16448
    assert P.alone(BASE, 20000, 64) == BASE and P.alone(9000, 9000, 64) == 9000 and P.alone(32768, None, 64) == 32768
    P.STATE["base"] = 0
    assert P.alone(32768, 20000, 64) == 32768


# ---- the price ---------------------------------------------------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("seen", [(), ((32768, 5000),), ((20032, 4400),), ((32768, 5000), (24576, 6100)), ((17024, 9000), (32768, 5000)), ((32768, 3000),)])
def test_the_price_never_falls_with_the_rows_and_never_below_the_old_size(seen):
    P.STATE["base"] = BASE
    for r, m in seen:
        P.TOOK.append((r, m * MIB))
    at = 4190 * MIB
    got = [P.price(r, at) for r in range(BASE + 64, 32768 + 1, 64)]
    assert all(b >= a for a, b in zip(got, got[1:])) and got[0] >= at
    for r, m in seen:
        assert P.price(r, at) >= m * MIB
    if not seen:
        assert got[-1] / MIB == pytest.approx(2 * 4190, abs=1) and got[-1] / MIB > 192 + 12 + (0.1933 + 0.0078) * 32768      # above what the passes of starts 16g2 and 16h grow to


@pytest.mark.parametrize("base, priced, fixed, row", [(16384, 4498, 192 + 12, 0.1933 + 0.0078), (4096, 4745, 1682, 0.6689), (8192, 2336, 62, 0.1949)], ids=["Qwen", "422B", "95B"])
def test_before_one_was_measured_no_model_is_booked_short(base, priced, fixed, row):
    """What a pass takes with its rows, from three logs, one of each model: the dearest measured pass of the scheduler's size lies above that line, and so does the price of every wider
    one."""
    P.STATE["base"] = base
    for wide in (base * 5 // 4, base * 3 // 2, 2 * base):
        assert P.price(wide, priced * MIB) >= (fixed + row * wide) * MIB, wide


def test_only_a_pass_like_it_replaces_the_estimate():
    P.STATE["base"], at = BASE, 4190 * MIB
    P.learn(20032, 4400 * MIB)
    assert P.price(32768, at) == 2 * at and P.price(24576, at) == int(4400 * MIB * 24576 / 20032)
    P.learn(29760, 5200 * MIB)
    assert P.price(32768, at) == int(5200 * MIB * 32768 / 29760) and P.known_rows() == 29760
    P.learn(29824, 5900 * MIB)                                                                              # two alike: the dearer one counts, at the narrower one's rows
    assert P.price(29760, at) == 5900 * MIB
    for _ in range(P.KEEP):
        P.learn(29760, 5100 * MIB)
    assert P.price(29760, at) == 5100 * MIB                                                                 # until as many cheaper ones have run


class _Streams:
    """The host runtime's cold stream as the running server has it: a count of the experts the 5090 fetched from host RAM."""

    def __init__(self, monkeypatch, n=0):
        import flliper.srt.formhp_worker_forward as WF

        self.cold_stream = types.SimpleNamespace(stats={"experts": n})
        monkeypatch.setattr(WF, "get_formhp_host_runtime", lambda: self)
        monkeypatch.setattr(CF, "ring_bytes", lambda rows: 1122 * MIB if rows > 1024 else 7 * MIB)

    def fetches(self, n):
        self.cold_stream.stats["experts"] += n


@pytest.mark.parametrize("fetched, counted", [((0, 0), (1, 1)), ((40, 0), (0, 1)), ((0, 40), (1, 0)), ((40, 3), (0, 0))], ids=["never any", "only the first", "only the second", "both"])
def test_a_pass_without_a_cold_expert_counts_with_their_ring_on_top(monkeypatch, caplog, fetched, counted):
    """Every wide pass measured so far had fetched none, the first one that did needed 1 122 MiB more than its price."""
    caplog.set_level("INFO")
    P.STATE["base"], cards = BASE, _Streams(monkeypatch)
    for n in fetched:
        cards.fetches(n)
        P.learn(24576, 4400 * MIB)
    assert [b // MIB for _r, b in P.TOOK] == [4400 + 1122 * c for c in counted]
    assert caplog.text.count("without a cold expert, counted with 1122 for their ring") == sum(counted) and P.price(24576, 0) == max(b for _r, b in P.TOOK)


def test_a_small_pass_in_between_is_asked_too(monkeypatch):
    P.STATE["base"], cards = BASE, _Streams(monkeypatch, 500)                                                 # a server that has fetched some long ago
    P.learn(24576, 4400 * MIB)
    cards.fetches(12)
    assert P.learn(900, 300 * MIB) is False                                                                   # the short pass fetched twelve ...
    P.learn(24576, 4400 * MIB)                                                                                # ... the wide one behind it none
    assert [b // MIB for _r, b in P.TOOK] == [4400, 5522]


@pytest.mark.parametrize("why", ["no cold stream", "no count", "no runtime"])
def test_where_nobody_counts_the_fetches_a_pass_counts_as_measured(monkeypatch, why):
    P.STATE["base"], cards = BASE, _Streams(monkeypatch)
    import flliper.srt.formhp_worker_forward as WF

    if why == "no cold stream":
        cards.cold_stream = None
    elif why == "no count":
        cards.cold_stream.stats.clear()
    else:
        monkeypatch.setattr(WF, "get_formhp_host_runtime", lambda: (_ for _ in ()).throw(RuntimeError("not up yet")))
    for _ in range(2):
        P.learn(24576, 4400 * MIB)
    assert [b // MIB for _r, b in P.TOOK] == [4400, 4400]


# ---- what it teaches -----------------------------------------------------------------------------------------------------------------------------------------------------------------
def _pool_pass(rows, before, after, peak, staged=0, side=0):
    """A pool pass as ``pass_scope`` and ``ChunkFit._collect`` tell it: note_pass at its end, note_outside at the next decision."""
    PP.note_pass(rows, before * MIB, (after - staged) * MIB)
    PP._LASTPASS.update(id=int(PP._LASTPASS["id"]) + 1, res_start=30000 * MIB, pool_start=before * MIB, pool_after=after * MIB, own_peak=0, rows=rows, emptied=0, cache_start=0, creep=0, ctx_end=rows, returned=0,
                        dropped=0, pass_ms=1500)
    PP.note_outside((30000 + peak) * MIB, side * MIB, staged=staged * MIB)


@pytest.fixture
def pool(monkeypatch):
    keep = {n: (list(getattr(PP, n)) if isinstance(getattr(PP, n), list) else dict(getattr(PP, n))) for n in ("_RATIO", "_PTS", "_FRESH", "_FRESH_ROWS", "_WIDEN", "_WIDEN_PTS", "_WIDEN_WIDE", "_OUTSIDE", "_LEND",
                                                                                                          "_OUT_FORM", "_OUT_FORM_CLEAN", "_LASTPASS", "_BOOT_SEED")}
    for n in keep:
        if isinstance(getattr(PP, n), list):
            getattr(PP, n).clear()
    PP._OUT_FORM.clear(), PP._OUT_FORM_CLEAN.clear()
    PP._LEND["rows_max"] = 0
    monkeypatch.setattr(PP, "on", lambda: True)
    monkeypatch.setattr(PP, "pass_peak_reserved", lambda i: None)
    yield PP
    for n, v in keep.items():
        o = getattr(PP, n)
        o.clear()
        (o.extend if isinstance(o, list) else o.update)(v)


def _known(pp):
    return [list(getattr(pp, n)) if isinstance(getattr(pp, n), list) else dict(getattr(pp, n)) for n in ("_RATIO", "_PTS", "_FRESH", "_FRESH_ROWS", "_WIDEN", "_WIDEN_PTS", "_WIDEN_WIDE", "_OUTSIDE", "_OUT_FORM", "_OUT_FORM_CLEAN")]


def test_a_wide_pass_teaches_the_old_widths_nothing(pool, caplog):
    caplog.set_level("INFO")
    P.STATE["base"] = BASE
    for rows, after in ((14336, 2854), (16384, 3258), (16000, 3316)):
        _pool_pass(rows, 0, after, after + 230)
    before, price16 = _known(pool), pool.need_bytes(BASE)
    assert price16 > 3300 * MIB
    _pool_pass(32768, 0, 5200, 5600, staged=210)
    assert _known(pool) == before and pool.need_bytes(BASE) == price16 and pool._LEND["rows_max"] == 32768     # the pool that stands serves up to its width, the prices stay
    assert list(P.TOOK) == [(32768, (5200 - 210 + 400) * MIB)] and f"{P.MARK} a pass of 32768 rows took 5390 MiB" in caplog.text and "FORMHP-PFPOOL PASS id=" in caplog.text
    P.STATE["base"] = 0                                                                                        # MUTANT: the same pass as one of the old ones -> it would lower what 16 384 rows are booked with
    for n in range(PP.RATIO_KEEP):
        _pool_pass(32768, 0, 5200, 5600, staged=210)
    assert pool.need_bytes(BASE) < price16 - 500 * MIB


def test_the_fit_keeps_it_out_and_the_soft_line_knows_it(monkeypatch):
    f = CF.ChunkFit(BASE, 64)
    f.sample = (14784, 3200 * MIB)
    P.STATE["base"] = BASE
    assert f._known_rows() == 14784 and f.cap_max == BASE                                                      # (the widest MEASURED pass; with FORMHP-SOFT-LINE-REST the line gives way up to the cap as well)
    f._last, f._ran, f.cap = (32768, 0, 5), (6, 32768), 32768
    f._decided_room, f._decided_credit, f._ran_reqs = 9000 * MIB, 0, 1
    monkeypatch.setattr(f, "_peaks", lambda *a: (5400 * MIB, 5600 * MIB))
    before = (f.sample, list(f.demand_points), f._good, f.demand_mib_per_row)
    f._collect(torch, 7)
    assert (f.sample, list(f.demand_points), f._good, f.demand_mib_per_row) == before
    P.learn(32768, 5400 * MIB)
    assert f._known_rows() == 32768 == f._soft_rows()


# ---- the decision, the room and the household on a card that is a sum ----------------------------------------------------------------------------------------------------------------
import test_formhp_soft_line_1224 as SL  # noqa: E402

_as_the_operation = SL._as_the_operation


def took(rows):
    """What a pass really takes (the upper line of the run's passes), MiB."""
    return 678.0 + 440.0 + 0.1524 * int(rows)


class World(SL.World):
    """The card of the first measurement with the REAL price above the old size and the scheduler's own hook in front."""

    def __init__(self, monkeypatch, levels, free, cache=0.0):
        super().__init__(monkeypatch, levels, free, price_of=lambda r: 1.12 * took(r) if r > 64 else 84.0, cache=cache)
        monkeypatch.setattr(CF, "_effective_raw", REAL_RAW)
        monkeypatch.setattr(CF, "_fresh_pool_need", lambda rows, base: 0)
        monkeypatch.setattr(H, "seat_for_the_short", lambda *a: None)
        monkeypatch.setattr(H, "head_match_ahead", lambda *a: None)
        monkeypatch.setattr(H, "live_decode", lambda *a: False)
        monkeypatch.setattr(H, "room_seats", lambda *a: 8)
        monkeypatch.setenv("FLLIPER_FORMHP_LAYER_PREFILL", "0")
        monkeypatch.setenv("FLLIPER_FORMHP_PF2B_FORCE_FIRST_N", "0")                 # as in operation's switch file: where another test file has loaded formhp_pf2b_exec, one forced episode is due and the first passes stay at 4 096 rows
        self.lent = 0

    def read(self, rows, queue=(), running=lambda n: 0):
        """One prompt of ``rows`` rows through ``chunk_fit_width``, pass by pass. -> the rows of each"""
        req = types.SimpleNamespace(rid="long", origin_input_ids=range(rows), prefix_indices=range(0), output_ids=[], host_hit_length=0, sampling_params=types.SimpleNamespace(max_new_tokens=8))
        s = types.SimpleNamespace(_formhp_chunk_fit=self.fit, forward_ct=0, chunked_req=req, waiting_queue=list(queue), page_size=64, running_batch=None, last_batch=None, server_args=None)
        s.get_num_allocatable_reqs = lambda bs: 8
        got = []
        while len(req.prefix_indices) < rows:
            self.n += 1
            s.forward_ct = self.n
            s.running_batch = types.SimpleNamespace(reqs=[types.SimpleNamespace(rid=f"w{i}", output_ids=[], origin_input_ids=[]) for i in range(running(len(got)))]) if running(len(got)) else None
            w = H.chunk_fit_width(s, BASE)
            n = min(w, rows - len(req.prefix_indices))
            self.lent = max(self.lent, self.ex.transient // MIB)
            low = self.card.free() + self.cache - took(n)
            self.lowest = min(self.lowest, low)
            P.learn(n, int(took(n) * MIB))
            self.fit._pend = None
            req.prefix_indices = range(len(req.prefix_indices) + n)
            got.append(n)
        self.fit.cap = BASE
        self.fit.room(BASE, 0, decode_live=False, long_queued=False)
        return got


@pytest.mark.parametrize("asked,rows,want", [(None, 72000, 5), ("24576", 72000, 3), ("32768", 72000, 3), ("32768", 20000, 1), (None, 20000, 2), ("32768", 30000, 1), ("32768", 208000, 7), (None, 208000, 13)])
def test_a_prompt_in_fewer_passes_and_never_under_the_hard_line(monkeypatch, asked, rows, want):
    w = World(monkeypatch, 124, 1500.0)
    if asked is not None:
        monkeypatch.setenv(P.ENV, asked)
    got = w.read(rows)
    assert len(got) == want and sum(got) == rows and max(got) <= int(asked or BASE), got
    assert w.lowest >= 400.0, w.lowest
    assert w.ex.transient == 0


@pytest.mark.parametrize("levels", [40, 55, 70])
def test_where_the_experts_have_little_to_give_the_pass_is_narrower_not_the_card_empty(monkeypatch, levels):
    """Many conversations open: the 5090 holds few experts, there is no room for 32 768 rows."""
    monkeypatch.setattr(SL, "PLAN", 30)
    w = World(monkeypatch, levels, 900.0)
    monkeypatch.setenv(P.ENV, "32768")
    monkeypatch.setattr(CF, "room_ceiling_bytes", lambda ex: 25 * SL.LV * MIB)
    got = w.read(100000)
    assert sum(got) == 100000 and w.lowest >= 400.0 and max(got) < 32768 and min(got[:-1]) >= 4096, (got, w.lowest)


def test_the_switch_in_the_running_server(monkeypatch):
    w = World(monkeypatch, 124, 1500.0)
    a = w.read(72000)
    monkeypatch.setenv(P.ENV, "32768")
    b = w.read(72000)
    monkeypatch.delenv(P.ENV)
    c = w.read(72000)
    assert a == c and len(a) == 5 and len(b) == 3 and P.STATE["cap"] == BASE


@pytest.mark.parametrize("running,waiting,chunked,want", [(0, 0, True, ""), (0, 1, False, ""), (1, 0, True, "somebody writes"), (2, 1, False, "somebody writes"), (0, 1, True, "somebody waits"),
                                                          (0, 2, False, "somebody waits"), (0, 0, False, "")])
def test_who_would_stand_still_for_a_wide_pass(monkeypatch, running, waiting, chunked, want):
    s = types.SimpleNamespace(running_batch=types.SimpleNamespace(reqs=[1] * running) if running else None, waiting_queue=[1] * waiting, chunked_req="long" if chunked else None)
    assert P.company(s) == want and P.company(types.SimpleNamespace()) == ""
    monkeypatch.setenv(P.ENV, "32768")
    assert P.cap(BASE, 200000, None, P.company(s)) == (BASE if want else 32768)
    monkeypatch.setenv(P.COMPANY_ENV, "1")
    assert P.company(s) == "" and P.cap(BASE, 200000, None, P.company(s)) == 32768


def test_a_long_prompt_beside_a_session_that_writes_is_read_in_the_old_passes(monkeypatch, caplog):
    """Twice the width is twice the wait of whoever is there. Once he is through the passes are wide."""
    from flliper.srt import formhp_pf2b_switches as SW

    assert P.ENV in SW.NAMES and P.COMPANY_ENV in SW.NAMES
    caplog.set_level("INFO")
    monkeypatch.setenv(P.ENV, "32768")
    w = World(monkeypatch, 124, 1500.0)
    beside = w.read(72000, running=lambda n: 1)
    assert max(beside) <= BASE and "not 32768: somebody writes" in caplog.text and w.lowest >= 400.0
    left = w.read(104000, running=lambda n: int(n < 2))
    assert max(left[:2]) <= BASE < max(left[2:]) and sum(left) == 104000 and w.lowest >= 400.0, left
    monkeypatch.setenv(P.COMPANY_ENV, "1")
    assert max(w.read(72000, running=lambda n: 1)) > BASE


# ---- the adder -----------------------------------------------------------------------------------------------------------------------------------------------------------------------
def _admit(width, rows):
    """The real PrefillAdder over a waiting list. -> the rows each request got"""
    import test_formhp_seatbundle_1108 as SB

    adder = SB._adder(rem_chunk=width)
    adder.rem_input_tokens = BASE
    P.STATE["base"] = BASE
    P.on_adder(adder, width)
    reqs = [SB._fresh(i, n) for i, n in enumerate(rows)]
    SB._admit(adder, reqs)
    return [r.extend_range.end - r.extend_range.start for r in reqs if any(r is x for x in adder.can_run_list)]


def test_the_adder_gives_the_wide_part_to_one_prompt_alone():
    assert _admit(20032, [20000, 30]) == [20000]                                                            # the page's rest is nobody's
    assert _admit(32768, [8000, 8000, 8000, 8000]) == _admit(BASE, [8000, 8000, 8000, 8000]) == [8000, 8000, 384]      # the long one was kept out by a gate: the others share an old piece, not a wide one
    assert _admit(32768, [40000, 100]) == [32768]
    assert _admit(BASE, [40000, 100]) == [BASE]


def test_what_a_long_prompt_leaves_for_small_ones_they_get():
    import test_nf_form_a_chunk_width_follow_h105f as T
    from flliper.srt.server_args import ServerArgs, set_global_server_args_for_scheduler

    set_global_server_args_for_scheduler(ServerArgs(model_path="dummy"))
    P.STATE["base"] = 512
    a = T._adder(T.HOST_FUNDABLE)
    a.rem_chunk_tokens, a.rem_input_tokens = 2048, 512
    P.on_adder(a, 2048)
    a.join_reserve = 256
    req = T._chunked_req()
    a.add_chunked_req(req)
    assert req.extend_range.end - req.extend_range.start == 2048 - 256 and a.rem_chunk_tokens == 256 and a.rem_input_tokens == 256


# ---- the draft -----------------------------------------------------------------------------------------------------------------------------------------------------------------------
def test_which_rows_the_draft_gets():
    from flliper.srt.speculative import formhp_draft_tail as DT

    W = 2048
    b = lambda *r: types.SimpleNamespace(prefix_lens=[p for p, _n, _t in r], extend_lens=[n for _p, n, _t in r], reqs=[types.SimpleNamespace(origin_input_ids=range(t)) for _p, _n, t in r])  # noqa: E731
    assert DT.span(b((0, 32768, 72000)), W) == (32768, 32768)
    assert DT.span(b((0, 20000, 20000)), W) == (20000 - 2 * W, 20000)
    assert DT.span(b((32768, 32268, 200000), (5000, 500, 5500)), W) == (32268, 32768)                       # a short one behind a long piece: its rows, none of the long one's
    assert DT.span(b((5000, 500, 5500), (0, 15884, 200000)), W) is None                                    # the first one's rows count: all of the pass, as before
    assert DT.span(b((0, 8000, 71601), (0, 6336, 71601)), W) == (14336, 14336)
    assert DT.span(b((0, 9000, 9000), (0, 300, 300)), W) == (9000 - 2 * W, 9300)
    assert DT.span(types.SimpleNamespace(prefix_lens=[0, 0], extend_lens=[1, 2], reqs=[types.SimpleNamespace(origin_input_ids=range(9))]), W) is None


@pytest.mark.parametrize("rounds", [True, False])
def test_the_slot_mapper_holds_whatever_a_wide_pass_hands_over(monkeypatch, rounds):
    import test_dflash_window_pool_long_prefill_1023 as LP
    import test_draft_tail_1223 as DTT
    from flliper.srt.speculative import dflash_worker_v2 as DW

    m, written = LP._mapper(True), []
    LP._warm_last_decode_round(m, 1800)
    finish, slots = DTT.finish_of(m, written)
    fake = finish.__closure__[1].cell_contents if isinstance(finish.__closure__[1].cell_contents, types.SimpleNamespace) else finish.__closure__[0].cell_contents
    fake.server_args = types.SimpleNamespace(chunked_prefill_size=8192)
    if not rounds:
        monkeypatch.setenv(DW.PIECE_ROUND_SPLIT_ENV, "0")
    monkeypatch.setenv("FLLIPER_FORMHP_DRAFT_TAIL", "0")                                                    # every row handed over: the worst case
    n = 30000
    b, out = DTT.batch_of(0, n, n)
    out.logits_output.hidden_states = torch.arange(0, n, dtype=torch.float32)[:, None]
    if not rounds:
        with pytest.raises(RuntimeError, match="exhausted"):
            finish(b, out)
        return
    assert finish(b, out) == "next" and written == [8192, 8192, 8192, n - 3 * 8192]
    window = torch.arange(LP._base(0) + n - LP.W, LP._base(0) + n)
    d = m.map[window].tolist()
    assert all(x > 0 for x in d) and [slots[x] for x in d] == [float(p) for p in range(n - LP.W, n)]


# ---- the ranges ----------------------------------------------------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("n,want", [(9, [3, 3, 3]), (10, [3, 3, 4]), (12, [4, 4, 4]), (14, [3, 3, 4, 4]), (16, [4, 4, 4, 4])])
def test_no_range_is_longer_than_the_ring_is_deep(monkeypatch, n, want):
    PO.reset_range_policy(0)
    P.STATE["base"] = BASE
    assert PO.range_chunks(n, 4, 0, n * 2048, 2048) == want
    cuts = PO.range_cuts(n * 2048 - 100, 2048, 4, 2048)
    b = [0] + cuts + [n * 2048 - 100]
    assert max(y - x for x, y in zip(b, b[1:])) <= P.RANGE_ROWS and len(b) - 1 == len(want)


@pytest.mark.parametrize("rows,want", [(12288, [2, 2, 2]), (11970, [2, 2, 2]), (10096, [1, 2, 2]), (16384, [2, 2, 2, 2]), (8192, [2, 2]), (8193, [1, 2, 2])])
def test_no_range_of_a_wide_pass_is_longer_than_a_ring_of_two(rows, want):
    PO.reset_range_policy(0)
    P.STATE["base"] = 8192
    assert PO.range_chunks(-(-rows // 2048), 2, 0, rows, 2048) == want


@pytest.mark.parametrize("base,ring,most", [(4096, 4, 4096), (8192, 4, 8192), (16384, 4, 8192), (8192, 2, 4096), (4096, 2, 4096)])
def test_no_range_of_a_wide_pass_is_longer_than_the_schedulers_piece(monkeypatch, base, ring, most):
    """422b-1228: the plan's post is measured on passes of the scheduler's size. The 422B (4 096 rows, a ring of four) read 11 111 rows in two ranges, one of 6 144, and held 4 078 MiB where 3 700 are booked."""
    PO.reset_range_policy(0)
    monkeypatch.setattr(P, "ring", lambda: ring)
    monkeypatch.setenv(P.ENV, "32768")
    P.STATE["base"] = base
    assert P.range_rows() == P.range_rows(ring) == P.range_rows(base=base) == most and P.widest(base) == max(base, 4 * most)
    for rows in range(base + 64, 4 * most + 1, 448):
        cuts = [0] + PO.range_cuts(rows, 2048, ring, 1024) + [rows]
        assert max(y - x for x, y in zip(cuts, cuts[1:])) <= most, (rows, cuts)
    P.STATE["base"] = 0                                                                                       # nobody named a size yet: the ring alone, as before
    assert P.range_rows(ring) == min(P.RANGE_ROWS, ring * 2048) and P.range_rows(ring, base) == most


def test_up_to_the_old_size_the_ranges_are_the_old_ones():
    """Also on a ring of two (27 tests of other files were red once, because the first form asked the ring's depth and not the pass's width)."""
    PO.reset_range_policy(0)
    P.STATE["base"] = BASE
    assert [len(PO.range_chunks(n, 2, 0, n * 2048, 2048)) for n in range(2, 9)] == [2] * 7 and len(PO.range_chunks(9, 2, 0, 9 * 512, 512)) == 2
    assert [PO.range_chunks(n, 4, 0, n * 2048, 2048) for n in range(2, 9)] == [[1, 1], [1, 2], [2, 2], [2, 3], [3, 3], [3, 4], [4, 4]]


@pytest.mark.parametrize("rest,halves", [(4544, 2304), (4547, 2304), (4624, 2368), (4647, 2368), (5600, 2816), (6144, 3072)])
def test_a_prompt_a_little_longer_than_a_piece_is_one_pass_in_two_parts(monkeypatch, rest, halves):
    """The 422B (pieces of 4 096 rows): prompts of 4 544 to 4 647 new tokens were read in two halves, each too narrow for two parts, 2.3 to 3.0 s a half -- a whole piece took 2.6."""
    monkeypatch.delenv("FLLIPER_FORMHP_PF_OVERLAP_RANGES", raising=False)
    PO.reset_range_policy(probe_every=0)
    least = PO.min_range_rows(2048)
    assert P.cap(4096, rest) == 4096 and CF.even_width(rest, 4096, 64, 256)[:2] == (halves, 2)
    assert PO.range_cuts(halves, 2048, 4, least) == ([] if halves < 2048 + least else [2048])
    monkeypatch.setenv(P.ENV, "6144")
    width = P.alone(P.cap(4096, rest), rest, 64)
    assert rest <= width < rest + 64 and PO.range_cuts(width, 2048, 4, least) == [2048]


def test_a_wide_pass_says_nothing_about_the_old_ranges(monkeypatch):
    pol = PO.reset_range_policy(0)
    P.STATE["base"] = BASE
    c = PO.OverlapClock(0, lambda line: None)
    for tokens, seen in ((16000, 1), (32768, 1)):
        c.begin(1, tokens, mode="wavefront", m=8192)
        c.ranges = [8192] * -(-tokens // 8192)
        c.end(48)
        assert sum(len(v) for v in pol.hist.values()) == seen


import test_formhp_pfovl_1026 as ovl  # noqa: E402
import test_formhp_pfpipe_1027 as PIPE  # noqa: E402

rig_factory = ovl.rig_factory


@pytest.mark.parametrize("T,cuts", [(128, [32, 64, 96]), (121, [32, 64, 96]), (96, [32, 64])])
def test_sixteen_pieces_in_four_ranges_answer_like_the_pass_in_one(rig_factory, T, cuts):
    """Twice the pieces of a pass of the old size (8 rows each here), through the real host and two partner threads."""
    PIPE.test_k_ranges_are_bit_identical_to_sequential_chunks_and_to_the_unsplit_chunk(rig_factory, T, cuts)


# ---- the small readers -------------------------------------------------------------------------------------------------------------------------------------------------------------
def test_who_else_reads_the_width(monkeypatch):
    from flliper.srt import formhp_kvfree as KF
    from flliper.srt import formhp_pf2b_switches as SW
    from flliper.srt import formhp_vram_haus as VH

    assert P.ENV in SW.NAMES
    assert [VH.width_bucket(r) for r in (64, 65, 8193, 16384, 16385, 32768)] == [64, 512, 16384, 16384, 32768, 32768]
    s = types.SimpleNamespace(server_args=types.SimpleNamespace(chunked_prefill_size=BASE), chunked_req=None)
    monkeypatch.setattr(KF, "need_max", lambda sched: 0)
    monkeypatch.setenv(P.ENV, "32768")
    rest = KF.target_tokens(s)
    s.chunked_req = object()
    assert KF.target_tokens(s) == rest + 32768 - BASE
    monkeypatch.delenv(P.ENV)
    assert KF.target_tokens(s) == rest
