# SPDX-License-Identifier: Apache-2.0
"""formhp-nanlong-1104: NaN at long context (230bn, 230bl).

Pinned:
  * the nan-guard carries the forward's request ids to the NaN response (lagged and synchronous hit);
  * an incident whose FIRST non-finite tensor is an MoE INPUT is ``kind=upstream`` (230bn incident 2: GDN / KV state carried from
    incident 1's pass, no expert to find); its requests are named, ``carried`` when they already ran in an earlier incident;
  * the 5090 scale scan reads a flagged slot a second time: both non-finite = confirmed (values + last map edit in the line);
  * a DOWN landing whose 3080 copy reads non-finite checks the expert's LIVE source: a non-finite 5090 slot is CONFIRMED for the NaN
    response (230bl: (46, 6) failed on nine 3080 slots, its 5090 slot computed for 29 s more); a finite source is not;
  * the KV-elastic fill reads back the scale words of the 5090 slots it landed before the map may point at them;
  * ``apply_cells`` records which caller placed which expert in which slot (``slot_provenance``);
  * the prefill-graph MoE break runs the guard (``mlp_in`` / ``mlp_out``) -- a replayed pass was unchecked before.
CPU only, one file, plain pytest (never -n).
"""

from __future__ import annotations

import collections
import math
import os
import sys
from types import SimpleNamespace

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt import formhp_quarantine as fq  # noqa: E402
from flliper.srt.layers import nan_guard as G  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_cascade as sc  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_engine as se  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

import test_formhp_nanscale_1029 as nz  # noqa: E402  (real Marlin blocks on the CPU)

register_cpu_ci(est_time=30, suite="base-a-test-cpu")


@pytest.fixture(autouse=True)
def _engine(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_CPP_ENGINE", "1")
    se.prepare(["cpu"], wait=True)
    fq.QUARANTINE.clear()
    yield
    fq.QUARANTINE.clear()


@pytest.fixture
def nr():
    from flliper.srt.layers.moe import formhp_nan_response as m

    m._reset_for_tests()
    yield m
    m._reset_for_tests()


class _Ev:
    def query(self):
        return True

    def synchronize(self):
        pass


# -- the guard carries the request ids ------------------------------------------------------------------------------------------
def test_lagged_hit_carries_the_rids(nr):
    nr.arm(object())
    G._reset_for_tests(True)
    G._ASYNC["q"] = collections.deque([(_Ev(), torch.tensor([False]), "mlp_in", 44, 100, "EXTEND", 238, 300846,
                                        ["f2e8044d0960", "545949f823"])])
    G._drain()
    layer, _t, tag, rids = list(nr._HITS)[-1][:4]   # formhp-nanpurge-1104: a fifth field carries the extend starts
    assert (layer, tag, set(rids)) == (44, "mlp_in", {"f2e8044d0960", "545949f823"})


def test_old_queue_entries_without_rids_still_drain(nr):
    nr.arm(object())
    G._reset_for_tests(True)
    G._ASYNC["q"] = collections.deque([(_Ev(), torch.tensor([False]), "mlp_out", 7, 100, "EXTEND", 64, 1)])
    G._drain()
    assert list(nr._HITS)[-1][0] == 7 and list(nr._HITS)[-1][3] == ()


def test_synchronous_hit_carries_the_rids(nr):
    nr.arm(object())
    G._reset_for_tests(True)
    fb = SimpleNamespace(rids=["aaaa1111", "bbbb2222"], forward_mode=None, seq_lens_cpu=torch.tensor([5]))
    assert G.check("mlp_in", torch.tensor([1.0, float("nan")]), 3, fb) is False
    assert set(list(nr._HITS)[-1][3]) == {"aaaa1111", "bbbb2222"}


# -- incident kind and carried requests -----------------------------------------------------------------------------------------
def _quiet_driver():
    """A driver whose layer has no host / peer / CPU expert to scan (every tier empty) and no audit: nothing can be confirmed."""
    E = 4
    tier_of = np.full((1, E), 9, np.int64)   # a tier no scan reads
    return SimpleNamespace(executor=SimpleNamespace(tables=SimpleNamespace(tier_of=tier_of, slot_of=np.zeros((1, E), np.int64),
                                                                           cpu_row=np.full((1, E), -1, np.int64))),
                           store=SimpleNamespace(host=SimpleNamespace(blocks={0: SimpleNamespace()}), cpu={0: []}),
                           mailbox=None, _live_audit=None, job=None, _recent_moves=())


def test_first_hit_on_the_moe_input_is_upstream_and_names_carried_requests(nr, caplog, monkeypatch):
    """230bn: incident 1 (pass 20, rid f2e8044d) then pass 24 (f2e8044d + its twin) non-finite from layer 44's MoE INPUT on --
    before: 'nothing confirmed' HALT without a word about the requests. Now: kind=upstream, carried=f2e8044d, named in the halt."""
    drv = _quiet_driver()
    halted = []
    monkeypatch.setattr(nr, "_halt", lambda why: halted.append(why))
    nr.arm(drv)
    nr._POISON["rids"] = {"f2e8044d0960404f"}            # incident 1 ran this request
    nr.note_hit(0, "mlp_in", rids=("f2e8044d0960404f", "545949f823164b1e"))
    with caplog.at_level("ERROR"):
        nr.tick(drv, now=100.0)
        nr.tick(drv, now=100.5)
        nr.tick(drv, now=100.0 + nr.deadline_s() + 0.1)
    msgs = " | ".join(r.getMessage() for r in caplog.records)
    assert "kind=upstream" in msgs and "UPSTREAM layer 0" in msgs and "carried=f2e8044d" in msgs, msgs
    assert len(halted) == 1 and "kind=upstream" in halted[0] and "carried=f2e8044d" in halted[0]


def test_an_mlp_out_first_hit_stays_kind_expert(nr, caplog, monkeypatch):
    drv = _quiet_driver()
    monkeypatch.setattr(nr, "_halt", lambda why: None)
    nr.arm(drv)
    nr.note_hit(0, "mlp_out", rids=("r1",))
    nr.note_hit(1, "mlp_in", rids=("r1",))
    with caplog.at_level("ERROR"):
        nr.tick(drv, now=1.0)
    msgs = " | ".join(r.getMessage() for r in caplog.records)
    assert "kind=expert" in msgs and "UPSTREAM" not in msgs and "carried=-" in msgs


# -- the scan reads a flagged 5090 slot twice -----------------------------------------------------------------------------------
def _host_driver(bad_slot):
    blk = nz._block(3)
    if bad_slot is not None:
        blk.gs13[bad_slot] = float("nan")
    E = int(blk.gs13.shape[0])
    tier_of = np.full((1, E), sc.TIER_HOST, np.int64)
    slot_of = np.arange(E, dtype=np.int64).reshape(1, E)
    return SimpleNamespace(executor=SimpleNamespace(tables=SimpleNamespace(tier_of=tier_of, slot_of=slot_of,
                                                                           cpu_row=np.full((1, E), -1, np.int64))),
                           store=SimpleNamespace(host=SimpleNamespace(blocks={0: blk}), cpu={0: []}), mailbox=None,
                           _recent_moves=()), blk


def test_scan_confirms_a_5090_slot_non_finite_in_two_reads(nr, caplog):
    drv, _blk = _host_driver(2)
    cands = nr._candidates(drv, 0)
    with caplog.at_level("ERROR"):
        out = nr._scan_scales(drv, 0, cands)
    assert [(c[1], c[3]) for c in out] == [(2, 2)] and "5090 slot scale non-finite" in out[0][4]
    assert any("SCAN layer=0 expert=2 home=2" in r.getMessage() and "two reads" in r.getMessage() for r in caplog.records)


def test_scan_does_not_confirm_when_the_second_read_is_finite(nr, caplog, monkeypatch):
    drv, _blk = _host_driver(None)

    def first_read_nan(rows, what, bad_out=None):
        bad_out.extend(n for _t, i, n in rows if i == 1 and n.endswith("gs13"))
        return len(rows)

    monkeypatch.setattr(sc, "tensor_rows_scale_gate", first_read_nan)
    with caplog.at_level("ERROR"):
        out = nr._scan_scales(drv, 0, nr._candidates(drv, 0))
    assert out == []
    assert any("second read finite" in r.getMessage() for r in caplog.records)


# -- DOWN landing: the live source is checked -----------------------------------------------------------------------------------
def _down_err(items, job=710):
    e = sc.ScaleNonfiniteError("DOWN landing job 710: 3080 slot(s) hold non-finite global scales")
    e.bad_slots, e.job = items, job   # slotquar's attribute (one attribute for both diffs)
    return e


def test_down_failure_with_a_corrupt_5090_source_is_confirmed(nr, caplog):
    """230bl: (46, 6) failed on seat1:13, seat0:35, seat1:40 ... -- its 5090 home was the corrupt one."""
    drv, _blk = _host_driver(6)
    with caplog.at_level("ERROR"):
        got = sc.CascadeSwapDriver._down_source_check(drv, _down_err([(1, 0, 6, 13), (0, 0, 6, 35), (1, 0, 3, 1)]))
    assert [(c[0], c[1], c[2], c[3]) for c in got] == [(0, 6, sc.TIER_HOST, 6)]
    assert [(c[0], c[1]) for c in nr._CONFIRMED] == [(0, 6)]
    line = " ".join(r.getMessage() for r in caplog.records if "DOWN-SOURCE" in r.getMessage())
    assert "checked=2 live_corrupt=1 finite=1" in line, line


def test_down_failure_with_a_finite_source_confirms_nothing(nr):
    drv, _blk = _host_driver(None)
    assert sc.CascadeSwapDriver._down_source_check(drv, _down_err([(0, 0, 5, 21)])) == []
    assert not nr._CONFIRMED


def test_down_source_check_never_raises(nr, caplog):
    drv = SimpleNamespace(executor=None)
    with caplog.at_level("ERROR"):
        assert sc.CascadeSwapDriver._down_source_check(drv, _down_err([(0, 0, 1, 1)])) == []
    assert any("DOWN-SOURCE check failed" in r.getMessage() for r in caplog.records)


def test_tick_checks_the_source_before_the_drop():
    import inspect

    src = inspect.getsource(sc.CascadeSwapDriver.tick)
    i = src.index("except ScaleNonfiniteError as exc:")
    tail = src[i:i + 900]
    assert tail.index("_down_source_check(") < tail.index("_nonfinite_drop(")


def test_down_source_check_without_bad_slots_reads_the_gate_quarantine(nr):
    """A tree without slotquar: ``landed_scale_gate`` raises without an attribute but quarantined the expert for exactly this reason
    -- the check finds it there (restricted to the job's own moves)."""
    drv, _blk = _host_driver(6)
    drv.job = SimpleNamespace(id=711, moves=[(0, 6, sc.TIER_HOST, 6, sc.TIER_PEER1, 13)])
    fq.add(0, 6, sc.DOWN_GATE_QUARANTINE_WHY)
    fq.add(0, 5, sc.DOWN_GATE_QUARANTINE_WHY)          # another job's expert: not this drop's
    got = sc.CascadeSwapDriver._down_source_check(drv, sc.ScaleNonfiniteError("DOWN landing job 711: ..."))
    assert [(c[0], c[1]) for c in got] == [(0, 6)] and "job 711" in got[0][4]


def test_landed_scale_gate_text_is_untouched_by_this_diff():
    """slotquar v2 owns the attribute on the gate's error (``bad_slots``): this diff must not edit ``landed_scale_gate`` (both diffs
    apply in either order)."""
    import inspect

    from flliper.srt.layers.moe import formhp_swap_direct as sd

    assert "nanlong" not in inspect.getsource(sd.landed_scale_gate)


# -- the KV-elastic fill's landing gate -----------------------------------------------------------------------------------------
def test_fill_scale_gate_drops_a_cell_whose_landed_slot_is_non_finite(caplog):
    from flliper.srt import formhp_kv_elastic as kv

    blk = nz._block(5)
    blk.gs2[4] = float("inf")
    rows = [nz._row() for _ in range(3)]
    store = SimpleNamespace(host=SimpleNamespace(blocks={0: blk}), cpu={0: rows}, row_seq=lambda l, r: 2)
    cells = [(0, 10, sc.TIER_HOST, 3, -1), (0, 11, sc.TIER_HOST, 4, -1), (0, 12, sc.TIER_HOST, 5, -1)]
    landed = [(0, 10, 0), (0, 11, 1), (0, 12, 2)]
    kv._reset_fill_gate_for_tests()
    with caplog.at_level("ERROR"):
        bad = kv.fill_scale_bad(store, cells, landed, "async")
    assert bad.tolist() == [False, True, False]
    # a finite source: the SLOT is locked, the healthy expert stays plannable (review nanfix 1104 MUSS-3)
    assert kv.fill_exclusions(0) == (frozenset(), frozenset({4}))
    assert (0, 11) not in fq.QUARANTINE
    assert any("FILL-SCALE-NONFINITE form=async cells=1 of 3" in r.getMessage() and "src_cpu_row=1" in r.getMessage()
               and "locked=slot" in r.getMessage() for r in caplog.records)
    kv._reset_fill_gate_for_tests()


def test_fill_scale_gate_switch_off(monkeypatch):
    from flliper.srt import formhp_kv_elastic as kv

    monkeypatch.setenv("FLLIPER_FORMHP_KV_FILL_SCALE_GATE", "0")
    blk = nz._block(5)
    blk.gs13[0] = float("nan")
    store = SimpleNamespace(host=SimpleNamespace(blocks={0: blk}), cpu={0: [nz._row()]})
    assert not kv.fill_scale_bad(store, [(0, 1, 0, 0, -1)], [(0, 1, 0)], "sync").any()


def test_both_fill_landings_run_the_gate_before_the_map_flips():
    import inspect

    from flliper.srt import formhp_kv_elastic as kv

    X = kv.HostKvElastic
    assert "fill_scale_bad(" in inspect.getsource(X._fill_checked) and "self._fill_checked(job)" in inspect.getsource(X._fill_kept_now)
    for fn, gate, flip in ((X._fill_land, "self._fill_checked(job)", "_apply_cells(arr"), (X.fill_free, "fill_scale_bad(", "_apply_cells(arr"), (X._grow, "self._fill_kept_now()", "_apply_cells(arr")):
        src = inspect.getsource(fn)
        assert src.index(gate) < src.index(flip), fn.__name__


# -- slot provenance --------------------------------------------------------------------------------------------------------------
def test_apply_cells_records_who_placed_the_expert(monkeypatch):
    from flliper.srt.layers.moe import formhp_control as fc
    from flliper.srt.layers.moe.formhp_tier_map import ExpertTierMap

    monkeypatch.setattr(fc, "_PROV", {"t": None, "who": None, "exp": None, "names": [], "ids": {}})       # (nobody's record from a test before this one)
    E = 8
    tm = ExpertTierMap(torch.zeros((2, E), dtype=torch.uint8), torch.arange(E, dtype=torch.int16).repeat(2, 1),
                       torch.full((2, E), -1, dtype=torch.int32), device="cpu")

    def _place_by_the_fill():
        fc.apply_cells(tm, np.asarray([(1, 5, 0, 7, -1)], np.int32))

    _place_by_the_fill()
    age, who, e = fc.slot_provenance(0, 1, 7)
    assert e == 5 and age >= 0.0 and "_place_by_the_fill" in who
    assert fc.slot_provenance(0, 0, 7) is None


# -- the prefill-graph MoE break runs the guard -----------------------------------------------------------------------------------
def test_graph_break_guard_records_an_input_hit(nr, monkeypatch):
    from flliper.srt import formhp_pfgraph as pg

    monkeypatch.setenv("FLLIPER_NAN_GUARD_SMALL_ROWS", "0")                  # every look, also of the one row here (which looks a short pass does without: test_formhp_small_pass_costs_1224)
    nr.arm(object())
    G._reset_for_tests(True)
    pg._nan_guard_break("mlp_in", torch.tensor([[1.0, float("nan")]]), 44, SimpleNamespace(rids=["f2e8044d"], forward_mode=None))
    assert G.hits().get(("mlp_in", 44)) == 1 and list(nr._HITS)[-1][3] == ("f2e8044d",)
    G._reset_for_tests(False)
    pg._nan_guard_break("mlp_out", torch.tensor([float("nan")]), 45, None)   # guard off: nothing
    assert G.hits() == {}


# -- question 04.11. (slotquar) -----------------------------------
def _block_with_sidecar(seed):
    """A Marlin block WITH exact fp32 sidecars (finite: the exact value of each slot's own expert)."""
    from flliper.srt.layers.quantization import nvfp4_expert_layouts as nl

    fields, exact = sc.ExpertLayoutMover("cpu", mode="gpu").cpu_to_marlin_stacked(nz._ggml_experts(nz.E, seed))
    f = {n: t.contiguous() for n, t in fields.items()}
    return nl.MarlinExpertBlock(f["w13"], f["w2"], f["s13"], f["s2"], f["gs13"].reshape(nz.E, 1), f["gs2"].reshape(nz.E, 1),
                                exact[:, 0].contiguous().clone(), exact[:, 1].contiguous().clone())


def test_latent_stale_sidecar_a_nan_exact_keeps_the_previous_owners_scale():
    """The mechanism the slotquar report names, reproduced on the CPU: slot 2 holds expert A with its exact sidecar; expert B lands
    there with a NaN exact pair (a source without sidecar, e.g. a 3080 slot); the writers' rule keeps A's sidecar; every consumer
    of ``global_scale_exact_or_marlin`` (Marlin -> ggml conversion: CPU rows, host storage, measurement) then reads A's global
    scale for B -- a FINITE wrong scale (wrong output, never NaN). Pinned as the CURRENT behaviour: a fix flips this test."""
    from flliper.srt.layers.quantization import nvfp4_expert_layouts as nl

    dst = _block_with_sidecar(11)
    src = nz._block(23)                      # a 3080-like block: no sidecar
    a_side = float(dst.gs13_f32[2])
    b_field = float(nl.global_scale_marlin_to_f32(src.gs13[5]).float())
    assert not math.isclose(a_side, b_field, rel_tol=1e-3), "the test needs two different experts' scales"
    fields = {f: getattr(src, f)[5:6] for f in sc.block_fields(src)}
    sc.block_write(dst, 2, fields, (float("nan"), float("nan")))
    got = float(nl.global_scale_exact_or_marlin(dst.gs13_f32, dst.gs13)[2])
    assert got == a_side and not math.isclose(got, b_field, rel_tol=1e-3)   # the previous owner's scale wins


def test_live_nvfp4_arena_blocks_carry_no_sidecar_so_the_stale_rule_is_not_live():
    """Why it played no part in 230bn / 230bl / 230bm: the live arenas (5090 host blocks, 3080 seats) are built by
    ``MarlinExpertBlock.from_nvfp4_layer`` -- no gs13_f32 / gs2_f32 -- so every writer's sidecar branch is skipped and every
    consumer reads the processed field the Marlin kernel computes with. And the NaN cases are NON-finite processed words, which
    the sidecar rule can never produce (it never writes a non-finite value)."""
    from flliper.srt.layers.quantization import nvfp4_expert_layouts as nl

    blk = nz._block(3)
    layer = SimpleNamespace(w13_weight=SimpleNamespace(data=blk.w13), w2_weight=SimpleNamespace(data=blk.w2),
                            w13_weight_scale=SimpleNamespace(data=blk.s13), w2_weight_scale=SimpleNamespace(data=blk.s2),
                            w13_weight_scale_2=SimpleNamespace(data=blk.gs13.reshape(-1)),
                            w2_weight_scale_2=SimpleNamespace(data=blk.gs2.reshape(-1)))
    live = nl.MarlinExpertBlock.from_nvfp4_layer(layer)
    assert live.gs13_f32 is None and live.gs2_f32 is None


# -- SLOT-SWEEP after every KV-elastic change -------------------------------------------------------------------------------------
def test_slot_sweep_confirms_a_newly_non_finite_live_5090_slot_once(nr, caplog):
    """230bo: grow 307->279 moved=410, room lent, the 2048-row pass computed with (47, 341) at host:71 --
    found only by the nan-guard afterwards. The sweep after each change finds a live slot at once and names the change before."""
    blk0, blk1 = nz._block(3), nz._block(4)
    E = int(blk0.gs13.shape[0])
    tier_of = np.full((2, E), sc.TIER_HOST, np.int64)
    tier_of[1, 0] = sc.TIER_CPU                       # expert 0 of layer 1 is not on the 5090
    slot_of = np.tile(np.arange(E, dtype=np.int64), (2, 1))
    tables = SimpleNamespace(tier_of=tier_of, slot_of=slot_of)
    blocks = {0: blk0, 1: blk1}
    assert nr.sweep_live_host_slots(tables, blocks, "kvelastic shrink") == []
    blk1.gs2[4] = float("nan")                        # a live slot
    blk1.gs13[0] = float("nan")                       # slot 0 of layer 1: no live 5090 expert there
    with caplog.at_level("ERROR"):
        got = nr.sweep_live_host_slots(tables, blocks, "kvelastic grow 307->279 moved=410 promoted=0")
    assert [(c[0], c[1], c[3]) for c in got] == [(1, 4, 4)]
    assert "the sweep after 'kvelastic shrink' was clean" in got[0][4]
    assert [(c[0], c[1]) for c in nr._CONFIRMED] == [(1, 4)]
    msgs = " | ".join(r.getMessage() for r in caplog.records)
    assert "SLOT-SWEEP after kvelastic grow 307->279" in msgs and "LAYER-WORDS layer=1" in msgs
    assert "nonfinite=1" in msgs.split("LAYER-WORDS layer=1")[1].split("gs2:")[1]
    assert nr.sweep_live_host_slots(tables, blocks, "kvelastic fill") == []   # named once


def test_slot_sweep_switch_off(nr, monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_SLOT_SWEEP", "0")
    blk = nz._block(3)
    blk.gs13[2] = float("nan")
    E = int(blk.gs13.shape[0])
    t = SimpleNamespace(tier_of=np.zeros((1, E), np.int64), slot_of=np.arange(E, dtype=np.int64).reshape(1, E))
    assert nr.sweep_live_host_slots(t, {0: blk}, "x") == []


def test_kv_elastic_done_runs_the_sweep():
    import inspect

    from flliper.srt import formhp_kv_elastic as kv

    assert "sweep_live_host_slots(" in inspect.getsource(kv.HostKvElastic._done)


def test_layer_words_line_tells_all_ones_from_garbage(nr):
    blk = nz._block(3)
    blk.gs13.view(torch.int16)[1] = -1               # 0xffff: all ones (a read that returned nothing)
    blk.gs2[2] = 3.0e12                              # finite garbage far from the layer's median
    line = nr.layer_words_line(blk, 43)
    assert "gs13: n=" in line and "nonfinite=1" in line and "1:ffff" in line
    assert "far_from_median=1" in line.split("gs2:")[1]



# -- review nanfix 1104 v2: the fill gate locks the right object ---------------------------------------------------------------
def _fill_store(seed=5):
    blk = nz._block(seed)
    rows = [nz._row() for _ in range(4)]
    return SimpleNamespace(host=SimpleNamespace(blocks={0: blk}), cpu={0: rows}, row_seq=lambda l, r: 2), blk, rows


def test_fixed_slot_defect_costs_one_slot_not_a_healthy_expert_per_attempt():
    """Danger direction 'gate blocks healthy fills / endless loop': slot 4 of layer 0 reads non-finite after EVERY landing. The fill
    plans the lent expert into the first free slot, the gate refuses, the slot is locked -- the next plan puts the SAME expert into
    another slot, which lands; no healthy expert is quarantined."""
    from flliper.srt import formhp_kv_elastic as kv

    kv._reset_fill_gate_for_tests()
    store, blk, _rows = _fill_store()
    E = int(blk.gs13.shape[0])
    tier = np.full(E, sc.TIER_CPU, np.int64)
    slot = np.full(E, -1, np.int64)
    cpu = np.arange(E, dtype=np.int64)
    for e in range(4):                                   # slots 0..3 live
        tier[e], slot[e] = sc.TIER_HOST, e
    heat = np.zeros(E)
    lent = {7: 7}
    for attempt in range(3):
        prot = kv._with_fill_exclusions({}, 1)
        plan = kv.plan_layer_restore(tier, slot, cpu, heat, 6, lent, prot.get(0))
        e, r, s_ = plan[0]
        assert e == 7
        blk.gs13[4] = float("nan")                       # the fixed defect: slot 4 always reads non-finite
        bad = kv.fill_scale_bad(store, [(0, e, 0, s_, -1)], [(0, e, r % 4)], "sync")
        if s_ == 4:
            assert bad.tolist() == [True]
            continue
        assert bad.tolist() == [False] and attempt == 1  # the second attempt lands in slot 5
        break
    assert kv.fill_exclusions(0) == (frozenset(), frozenset({4})) and not fq.QUARANTINE
    kv._reset_fill_gate_for_tests()


def test_the_same_expert_failing_in_two_slots_is_kept_out():
    from flliper.srt import formhp_kv_elastic as kv

    kv._reset_fill_gate_for_tests()
    store, blk, _rows = _fill_store()
    blk.gs2[3] = float("nan")
    blk.gs2[5] = float("nan")
    kv.fill_scale_bad(store, [(0, 7, 0, 3, -1)], [(0, 7, 1)], "sync")
    assert kv.fill_exclusions(0) == (frozenset(), frozenset({3}))
    kv.fill_scale_bad(store, [(0, 7, 0, 5, -1)], [(0, 7, 1)], "sync")
    assert kv.fill_exclusions(0) == (frozenset({7}), frozenset({3, 5})) and (0, 7) in fq.QUARANTINE
    kv._reset_fill_gate_for_tests()


def test_a_non_finite_source_row_is_confirmed_for_the_nan_response(nr):
    """Danger direction 'defect stays live' (MUSS-4): the source CPU row's scales are non-finite -- the expert computes from it NOW.
    It is confirmed (tier CPU, its row) for the rescue, quarantined and kept out of the fill; the slot is not blamed."""
    from flliper.srt import formhp_kv_elastic as kv

    kv._reset_fill_gate_for_tests()
    store, blk, rows = _fill_store()
    rows[2] = SimpleNamespace(sg=float("nan"), su=float("nan"), sd=1.0)   # past ExpertGGML's choke point (raw bytes / an ungated writer)
    blk.gs13[6] = float("nan")
    assert kv.fill_scale_bad(store, [(0, 9, 0, 6, -1)], [(0, 9, 2)], "async").tolist() == [True]
    assert [(c[0], c[1], c[2], c[3]) for c in nr._CONFIRMED] == [(0, 9, sc.TIER_CPU, 2)]
    assert kv.fill_exclusions(0) == (frozenset({9}), frozenset()) and (0, 9) in fq.QUARANTINE
    kv._reset_fill_gate_for_tests()


def test_fill_free_plans_with_the_gate_exclusions():
    import inspect

    from flliper.srt import formhp_kv_elastic as kv

    src = inspect.getsource(kv.HostKvElastic.fill_free)
    assert src.index("_with_fill_exclusions(") < src.index("plan_layer_restore(")


# -- review nanfix 1104 v2: sweep cost, lag, gate ---------------------------------------------------------------------------------
def test_sweep_cost_is_measured_and_printed_on_the_kvelastic_line(nr):
    import inspect

    from flliper.srt import formhp_kv_elastic as kv

    blk = nz._block(3)
    E = int(blk.gs13.shape[0])
    t = SimpleNamespace(tier_of=np.zeros((1, E), np.int64), slot_of=np.arange(E, dtype=np.int64).reshape(1, E))
    nr.sweep_live_host_slots(t, {0: blk}, "x")
    line = nr.sweep_stats()
    assert line.startswith("sweep_ms=") and "n=1" in line and "max=" in line
    src = inspect.getsource(kv.HostKvElastic._done)
    assert src.index("sweep_stats()") < src.index("logger.info(")


def test_sweep_enqueues_under_the_capture_gate_and_drains_lagged(nr, monkeypatch):
    """The enqueue runs under CAPTURE_GATE.foreign('slot_sweep'); a sweep whose event has not completed stays queued (no wait) and
    is evaluated at the next drain (the NaN response's tick)."""
    from flliper.srt import formhp_capture_gate as cg

    seen = []
    real = cg.CAPTURE_GATE.foreign

    def spy(what="?", max_wait_s=None):
        seen.append(what)
        return real(what, max_wait_s)

    monkeypatch.setattr(cg.CAPTURE_GATE, "foreign", spy)
    blk = nz._block(3)
    E = int(blk.gs13.shape[0])
    t = SimpleNamespace(tier_of=np.zeros((1, E), np.int64), slot_of=np.arange(E, dtype=np.int64).reshape(1, E))
    blk.gs2[1] = float("nan")
    assert [(c[1], c[3]) for c in nr.sweep_live_host_slots(t, {0: blk}, "y")] == [(1, 1)]
    assert "slot_sweep" in seen

    class _Late:
        done = False

        def query(self):
            return self.done

        def synchronize(self):
            self.done = True

    ev = _Late()
    host = torch.zeros(4, dtype=torch.bool)               # every flag "non-finite"
    tt = SimpleNamespace(tier_of=np.zeros((1, 4), np.int64), slot_of=np.arange(4, dtype=np.int64).reshape(1, 4))
    nr._SWEEP["q"].append((ev, host, 4, [(0, "gs13", 4)], tt.tier_of.copy(), tt.slot_of.copy(), tt, {0: blk}, "z", "y"))
    nr._SWEEP["seen"] = set()
    assert nr.sweep_drain() == [] and len(nr._SWEEP["q"]) == 1    # not complete: no wait, stays queued
    ev.done = True
    got = nr.sweep_drain()
    assert len(got) == 4 and not nr._SWEEP["q"]


def test_nan_guard_measures_the_host_cost_per_tag():
    G._reset_for_tests(True)
    G.check("mlp_in", torch.ones(4), 1)
    G.check("mlp_in", torch.ones(4), 2)
    G.check("mlp_out", torch.ones(4), 2)
    assert G._COST["mlp_in"][0] == 2 and G._COST["mlp_out"][0] == 1 and G._COST["mlp_in"][1] > 0
    G._reset_for_tests(False)


# == review nanfix v2 (re-review): every 5090 landing way gated, locked slots left out everywhere, sweep before the pass ==========
def _kvw():
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location("_nl_kv1026", Path(__file__).with_name("test_formhp_kv_elastic_1026.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def kvw():
    from flliper.srt import formhp_kv_elastic as ke

    ke._reset_fill_gate_for_tests()
    ke.set_boot_tokens(None)
    ke.install(None)
    yield _kvw()
    ke._reset_fill_gate_for_tests()
    ke.set_boot_tokens(None)
    ke.install(None)


def _poison_first_host_write(w, layer=0):
    """The FIRST host-slot write of ``layer`` leaves a non-finite scale word in that slot (a slot defect)."""
    from flliper.srt import formhp_kv_elastic as ke

    base = w.store.write
    hit = []

    def write(tier, l, addr, staged):
        base(tier, l, addr, staged)
        if tier == ke.TIER_HOST and l == layer and not hit:
            hit.append(int(addr))
            w.store.host.blocks[l].gs13[addr] = float("nan")

    w.store.write = write
    return hit


def _spy_cells(w):
    got = []
    real = w.ex._apply_cells

    def spy(cells, **kw):
        got.extend(tuple(int(x) for x in c) for c in np.asarray(cells).reshape(-1, 5))
        return real(cells, **kw)

    w.ex._apply_cells = spy
    return got


def _refused_one(w, hit, flipped):
    """The poisoned slot's expert: not flipped to it, still on the CPU tier, its row no standby, the slot locked."""
    from flliper.srt import formhp_kv_elastic as ke

    assert hit, "no host write happened"
    s = hit[0]
    assert not any(c[0] == 0 and c[2] == ke.TIER_HOST and c[3] == s for c in flipped), flipped
    assert not any(int(w.mirror.slot_of[0][e]) == s and int(w.mirror.tier_of[0][e]) == ke.TIER_HOST for e in range(12))
    assert int(w.live.tier_of[0].numpy().tolist().count(ke.TIER_HOST)) == 5   # one of six refused
    assert s in ke.fill_exclusions(0)[1]


def test_v3_refill_land_refuses_a_non_finite_slot_end_to_end(kvw):
    """Reviewer v2a, functional: the refill (``_stage_refill`` -> ``land``) is the third 5090 landing way."""
    w = kvw._world()
    w.ex.grow(7000)
    w.ex.shrink(1000)
    assert w.ex._refill is not None
    hit = _poison_first_host_write(w)
    flipped = _spy_cells(w)
    ch = w.ex.land()
    assert ch is not None and ch.promoted == 5
    _refused_one(w, hit, flipped)


def test_v3_refill_plan_leaves_a_locked_slot_out(kvw):
    """Reviewer v2b, functional: a slot the gate locked is never a refill destination."""
    from flliper.srt import formhp_kv_elastic as ke

    w = kvw._world()
    w.ex.grow(7000)
    free0 = [s for s in range(6) if s not in set(int(x) for x in np.asarray(w.mirror.slot_of[0])[np.asarray(w.mirror.tier_of[0]) == ke.TIER_HOST])]
    ke._FILL_GATE["slots"][0] = {3, 4}
    w.ex.shrink(1000)
    dst = {s for l, _e, _r, s in w.ex._refill["items"] if l == 0}
    assert not dst & {3, 4} and dst, (dst, free0)
    assert {s for l, _e, _r, s in w.ex._refill["items"] if l == 1} & {3, 4}   # layer 1 has no lock


@pytest.mark.parametrize("async_on", [False, True])
def test_v3_fill_refused_cell_never_reaches_apply_cells(kvw, monkeypatch, async_on):
    """Review MUSS-5 (mutants NM1 / NM2): the sync and the async fill -- a cell whose landed slot reads non-finite is NOT among the
    cells handed to ``_apply_cells``, its expert stays on the CPU tier, its CPU row is no standby, the slot is locked."""
    from flliper.srt import formhp_kv_elastic as ke

    monkeypatch.setattr(ke, "handback_async_on", lambda: async_on)
    w = kvw._card_world()
    w.ex.grow(7000)
    hit = _poison_first_host_write(w)
    flipped = _spy_cells(w)
    holders0 = {l: dict(h) for l, h in w.ex.holder.items()}
    w.ex.shrink(1000)
    for _ in range(20):                               # the async job lands at a later tick
        if not getattr(w.ex, "_fill_job", None) and not w.ex._want_fill:
            break
        w.ex.fill_free()
    assert hit
    s = hit[0]
    bad_cells = [c for c in flipped if c[0] == 0 and c[2] == ke.TIER_HOST and c[3] == s]
    assert not bad_cells, (async_on, flipped)
    assert s in ke.fill_exclusions(0)[1]
    assert sum(1 for e in range(12) if int(w.mirror.tier_of[0][e]) == ke.TIER_HOST and int(w.mirror.slot_of[0][e]) == s) == 0
    # no standby row was bound for the refused expert in the refusing landing (the holder changes only for flipped cells)
    flipped_e = {c[1] for c in flipped if c[0] == 0 and c[2] == ke.TIER_HOST}
    for r, e in w.ex.holder[0].items():
        if holders0[0].get(r) != e:
            assert e in flipped_e, (r, e)


def test_v3_grow_moves_never_land_in_a_locked_slot():
    """Grow / lend moves (5090 -> 5090) skip a locked hole; each locked hole below k costs one more victim (the layer still fits)."""
    from flliper.srt import formhp_kv_elastic as ke

    E = 12
    tier = np.full(E, ke.TIER_CPU, np.int64)
    slot = np.full(E, -1, np.int64)
    row = np.full(E, -1, np.int64)
    for e, s in ((0, 0), (2, 2), (4, 4), (5, 5), (6, 6), (7, 7)):   # slots 1, 3 free; 4 experts at >= k=4
        tier[e], slot[e] = ke.TIER_HOST, s
    holder = {r: e for r, e in enumerate((0, 2, 4, 5, 6, 7))}
    heat = np.arange(E, dtype=np.float64)
    free = ke.plan_layer_shrink(tier, slot, row, heat, 4, dict(holder), 9)
    assert sorted(d for _e, _s, d in free.move) == [0, 1, 2, 3]
    lk = ke.plan_layer_shrink(tier, slot, row, heat, 4, dict(holder), 9, locked={3})
    assert sorted(d for _e, _s, d in lk.move) == [0, 1, 2]
    assert len(lk.demote) == len(free.demote) + 1 and lk.short == 0
    lk1 = ke.plan_layer_shrink(tier, slot, row, heat, 4, dict(holder), 9, locked={1})   # a locked hole among the first ones
    assert sorted(d for _e, _s, d in lk1.move) == [0, 2, 3] and lk1.short == 0


def test_v3_cascade_spares_leave_the_locked_5090_slots_out(kvw):
    from flliper.srt import formhp_kv_elastic as ke

    E = 8
    tier = np.full((1, E), sc.TIER_CPU, np.int64)
    tier[0, :3] = sc.TIER_HOST
    d = SimpleNamespace(executor=SimpleNamespace(tables=SimpleNamespace(tier_of=tier, slot_of=np.arange(E).reshape(1, E),
                                                                        cpu_row=np.full((1, E), -1))),
                        _cap=lambda l, t: 6, store=SimpleNamespace(cpu={}), _lent_tier_code=lambda: 9)   # (no expert of this table is lent)
    assert sc.CascadeSwapDriver._spares(d, 0, sc.TIER_HOST) == [3, 4, 5]
    ke._FILL_GATE["slots"][0] = {4}
    assert sc.CascadeSwapDriver._spares(d, 0, sc.TIER_HOST) == [3, 5]


def test_v3_lock_cap_names_a_systemic_fault_and_locks_no_further_slot(kvw, monkeypatch, caplog):
    from flliper.srt import formhp_kv_elastic as ke

    monkeypatch.setenv("FLLIPER_FORMHP_KV_FILL_LOCK_MAX_LAYER", "1")
    store, blk, _rows = _fill_store()
    blk.gs13[2] = float("nan")
    blk.gs13[3] = float("nan")
    ke.fill_scale_bad(store, [(0, 7, 0, 2, -1)], [(0, 7, 1)], "sync")
    with caplog.at_level("ERROR"):
        bad = ke.fill_scale_bad(store, [(0, 8, 0, 3, -1)], [(0, 8, 1)], "sync")
    assert bad.tolist() == [True]                           # still refused: nothing non-finite goes live
    assert ke._FILL_GATE["slots"] == {0: {2}}               # no second HARD lock (the cap)
    assert ke.fill_exclusions(0)[1] == frozenset({2, 3})    # v5 (review v4 s2): slot 3 is SOFT-locked (TTL), out of the next plan
    monkeypatch.setenv("FLLIPER_FORMHP_KV_FILL_SOFT_LOCK_S", "0")
    ke._FILL_GATE["soft"][(0, 3)] = 0.0                      # expired
    assert ke.fill_exclusions(0)[1] == frozenset({2})
    assert any("SYSTEMIC" in r.getMessage() for r in caplog.records)


def test_v3_grow_sweeps_synchronously_and_the_prefill_start_acts(nr, monkeypatch):
    """Review MUSS-v2-2: a grow's sweep is read at once (``sync``), a pending sweep is waited for before a PREFILL forward and its
    finding is acted on there (the NaN response's tick); a decode round never waits."""
    import inspect

    from flliper.srt import formhp_kv_elastic as ke
    from flliper.srt import formhp_scheduler_hooks as hooks

    assert 'sync=ch.direction == "grow"' in inspect.getsource(ke.HostKvElastic._done)

    class _Ev:
        def __init__(self):
            self.done, self.synced = False, 0

        def query(self):
            return self.done

        def synchronize(self):
            self.synced += 1
            self.done = True

    blk = nz._block(3)
    tt = SimpleNamespace(tier_of=np.zeros((1, 4), np.int64), slot_of=np.arange(4, dtype=np.int64).reshape(1, 4))
    host = torch.tensor([True, False, True, True])
    ticks = []
    monkeypatch.setattr(nr, "tick", lambda drv, now=None: ticks.append(drv))
    nr._ARMED["drv"] = "D"

    def queue():
        ev = _Ev()
        nr._SWEEP["q"].append((ev, host.clone(), 4, [(0, "gs13", 4)], tt.tier_of.copy(), tt.slot_of.copy(), tt, {0: blk},
                               "kvelastic fill", "x", 0.0))
        return ev

    ev = queue()
    decode = SimpleNamespace(forward_mode=SimpleNamespace(is_extend=lambda: False))
    hooks._sweep_before_prefill(decode)
    assert ev.synced == 0 and nr.sweep_pending() == 1 and not ticks
    extend = SimpleNamespace(forward_mode=SimpleNamespace(is_extend=lambda: True, is_target_verify=lambda: False), reqs=())
    hooks._sweep_before_prefill(extend)
    assert ev.synced == 1 and nr.sweep_pending() == 0 and ticks == ["D"]
    assert [(c[1], c[3]) for c in nr._CONFIRMED] == [(1, 1)]
    assert "lag_ms_max=" in nr.sweep_stats() and "pre_prefill_waits=1/" in nr.sweep_stats()


def test_v3_graph_break_moe_window_runs_the_guard(nr, monkeypatch):
    """NM7: the replayed prefill's MoE break checks the window's input and output (a replay never ran the guard before)."""
    from flliper.srt import formhp_pfgraph as pg
    from flliper.srt import formhp_worker_forward as fw

    nr.arm(object())
    G._reset_for_tests(True)
    rt = SimpleNamespace(graph=SimpleNamespace(moe_forward=lambda layer, h, ids, w, shared_out=None: torch.full_like(h, float("nan"))))
    monkeypatch.setattr(fw, "get_formhp_host_runtime", lambda: rt)
    tok = pg._MOE_LIVE.set(True)
    try:
        h = torch.ones(3, 4)
        out = torch.empty_like(h)
        pg._pf_moe_window(h, torch.zeros(3, 2, dtype=torch.int64), torch.ones(3, 2), None, out, 44)
    finally:
        pg._MOE_LIVE.reset(tok)
    assert G.hits().get(("mlp_out", 44)) == 1 and ("mlp_in", 44) not in G.hits()
    G._reset_for_tests(False)


# == review nanfix v4 (m1 / m2 / s2), standalone (the reviewer's file needs nanpurge: test_rv_nanfix_v4_review_1104.py) ============
def test_v5_m1_the_pre_run_handback_fill_sweep_is_waited_before_the_prefill(nr, monkeypatch):
    """m1: a hand-back fill that lands inside handback_pre_run queues its sweep; the prefill launching right after waits for it."""
    from flliper.srt import formhp_kv_elastic as ke
    from flliper.srt import formhp_scheduler_hooks as hooks

    class _Ev:
        def __init__(self):
            self.done, self.synced = False, 0

        def query(self):
            return self.done

        def synchronize(self):
            self.synced += 1
            self.done = True

    evs = []
    tt = SimpleNamespace(tier_of=np.full((1, 4), 3, np.int64), slot_of=np.arange(4, dtype=np.int64).reshape(1, 4))

    class _Ex:
        _handback = {"fills": 0}

        def handback_advance(self, wait_ms=0.0, room_step=None):
            ev = _Ev()
            nr._SWEEP["q"].append((ev, torch.ones(4, dtype=torch.bool), 4, [(0, "gs13", 4)], tt.tier_of.copy(), tt.slot_of.copy(),
                                   tt, {0: None}, "kvelastic fill", "x", 0.0))
            evs.append(ev)
            return "landed"

    monkeypatch.setattr(ke, "installed", lambda: _Ex())
    monkeypatch.setattr(ke, "handback_eager_on", lambda: True)
    monkeypatch.setattr(ke, "handback_eager_wait_ms", lambda: 0.0)
    monkeypatch.setattr(hooks, "_side_pause", lambda why: False)
    extend = SimpleNamespace(forward_mode=SimpleNamespace(is_extend=lambda: True, is_target_verify=lambda: False), reqs=())
    assert hooks.handback_pre_run(SimpleNamespace(_formhp_kvelastic_broken=None), extend) == "landed"
    assert evs and evs[0].synced == 1 and nr.sweep_pending() == 0


def test_v5_m2_a_verify_round_never_waits_for_a_sweep(nr):
    from flliper.srt import formhp_scheduler_hooks as hooks
    from flliper.srt.model_executor.forward_batch_info import ForwardMode

    class _Ev:
        synced = 0

        def query(self):
            return False

        def synchronize(self):
            self.synced += 1

    ev = _Ev()
    tt = SimpleNamespace(tier_of=np.full((1, 4), 3, np.int64), slot_of=np.arange(4, dtype=np.int64).reshape(1, 4))
    nr._SWEEP["q"].append((ev, torch.ones(4, dtype=torch.bool), 4, [(0, "gs13", 4)], tt.tier_of.copy(), tt.slot_of.copy(), tt,
                           {0: None}, "kvelastic fill", "x", 0.0))
    hooks._sweep_before_prefill(SimpleNamespace(forward_mode=ForwardMode.TARGET_VERIFY))
    assert ev.synced == 0 and nr.sweep_pending() == 1


def test_v5_s2_systemic_refusal_soft_locks_the_slot_out_of_the_next_plan(monkeypatch):
    from flliper.srt import formhp_kv_elastic as ke

    monkeypatch.setenv("FLLIPER_FORMHP_KV_FILL_LOCK_MAX_LAYER", "0")
    ke._reset_fill_gate_for_tests()
    store, blk, _rows = _fill_store()
    blk.gs13[3] = float("nan")
    assert ke.fill_scale_bad(store, [(0, 8, 0, 3, -1)], [(0, 8, 1)], "async").tolist() == [True]
    assert ke._FILL_GATE["slots"] == {}                     # no hard lock past the cap
    tier = np.full(16, 3, np.int64)
    plan = ke.plan_layer_grow(tier, np.full(16, -1, np.int64), np.arange(16, dtype=np.int64), np.zeros(16), 5,
                              ke._with_fill_exclusions({}, 1).get(0))
    assert 3 not in {s for _e, _r, s in plan} and len(plan) == 4
    ke._reset_fill_gate_for_tests()



def test_v5b_the_kvelastic_line_counts_the_soft_locks():
    import inspect
    import time as _t

    from flliper.srt import formhp_kv_elastic as ke

    ke._reset_fill_gate_for_tests()
    ke._FILL_GATE["soft"][(0, 3)] = _t.monotonic() + 60.0
    ke._FILL_GATE["soft"][(0, 4)] = _t.monotonic() - 1.0
    assert ke.fill_soft_total() == 1
    assert "fill_soft={fill_soft_total()}" in inspect.getsource(ke.HostKvElastic._done)
    ke._reset_fill_gate_for_tests()


# == formhp-landeweg-1105 (230cm): one whole fill batch refused, four healthy slots locked ============================
def test_landeweg_a_failed_gate_read_is_no_refusal(monkeypatch, caplog):
    from flliper.srt import formhp_kv_elastic as ke

    ke._reset_fill_gate_for_tests()
    store, blk, _rows = _fill_store()

    def first_read_nan(rows, what, bad_out=None):
        bad_out.extend(n for _t, i, n in rows if i == 4)
        return len(rows)

    monkeypatch.setattr(sc, "tensor_rows_scale_gate", first_read_nan)
    with caplog.at_level("ERROR"):
        bad = ke.fill_scale_bad(store, [(0, 7, 0, 3, -1), (0, 8, 0, 4, -1)], [(0, 7, 0), (0, 8, 1)], "async")
    assert bad.tolist() == [False, False] and ke.fill_exclusions(0) == (frozenset(), frozenset())
    assert any("FILL-GATE READ-FAULT layer=0 slot=4" in r.getMessage() for r in caplog.records)
    ke._reset_fill_gate_for_tests()


def test_landeweg_a_whole_failed_batch_locks_no_slot_but_a_lone_failure_does(caplog):
    from flliper.srt import formhp_kv_elastic as ke

    ke._reset_fill_gate_for_tests()
    store, blk, rows = _fill_store()
    for s_ in (2, 3, 5):
        blk.gs13[s_] = float("nan")
    cells = [(0, 10, 0, 2, -1), (0, 11, 0, 3, -1), (0, 12, 0, 4, -1), (0, 13, 0, 5, -1)]
    landed = [(0, 10, 0), (0, 11, 1), (0, 12, 2), (0, 13, 3)]
    with caplog.at_level("ERROR"):
        bad = ke.fill_scale_bad(store, cells, landed, "async", batches=[0, 0, 1, 1])
    assert bad.tolist() == [True, True, False, True]          # every non-finite landing is refused (nothing goes live)
    assert ke.fill_exclusions(0)[1] == frozenset({5})          # batch 0 failed WHOLE: no slot locked; slot 5 failed alone: locked
    msg = " ".join(r.getMessage() for r in caplog.records)
    assert "landing-batch fault" in msg and "expected_bits=" in msg and "landed_bits=" in msg
    assert ke._FILL_GATE["batch_faults"] == 2
    ke._reset_fill_gate_for_tests()


def test_landeweg_the_async_land_passes_the_batch_of_every_cell():
    import inspect

    from flliper.srt import formhp_kv_elastic as ke

    src = inspect.getsource(ke.HostKvElastic._fill_checked)
    assert "batches=" in src and 'job["batches"]' in src
