"""formhp-hostplan-1026 -- the Form B plan and the pool sizing price the host card as the boot really spends it.

Evidence (formb8 / formb11, boot_weg2_dkrnfnvfp4bbar1sw3102606{27,45}_*.D.log, host rank 0):
  formb8   the draft mirror took 2.5 GiB nobody booked; the card ended with 0.001 GiB free and the corridor admission
           narrowed the first prefill chunk 4096 -> 64 tokens ("can fund -201 MiB of forward transient").
  formb11  the DFlash WINDOW pool is built at page 64 (``DFLASH small solo draft pool ACTIVE ... 6149 draft slots``), 6149
           slots x 5 layers x 8 kv heads x 256 B = 60 MiB, against ``PDFLIP-WINDOW-POOL KV charge ... 4105 draft slots ...
           draft reserve 21 MiB`` (target-scaled 5440 B/token, no chunk margin). After the pools the card showed 2.968 GiB
           free, after the attention backends / draft graph / post-capture runtime 2.146 GiB: 842 MiB that the pool budget
           (pre-load free - corridor) never left. formb11 kept 2.1 GiB only because --max-total-tokens 262144 clamped the
           pool 1.16 GiB below what the budget offered; an unclamped pool would have eaten them out of the corridor again.
"""

import os
import pathlib
from types import SimpleNamespace

import pytest
import torch

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from flliper.srt import formhp_construct as fc
from flliper.srt import formhp_plan as fp

_POST = fp.HOST_POST_POOL_ITEMS_MIB and sum(fp.HOST_POST_POOL_ITEMS_MIB.values())   # the booked post-pool items (roomoom-1110: the draft graph at 256 MiB, not 31)
from flliper.srt.model_executor import pool_configurator as pc
from flliper.srt.speculative.dflash_solo_pool import solo_pool_draft_slots
from flliper.srt.speculative.dflash_utils import scale_kv_cell_size_per_token_for_dflash
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

GIB = 1024**3
MIB = 1024**2
TARGET_CELL = 13056  # formb11: 12 full-attention layers x 2 kv heads x 256 B + the QSA index
DRAFT_CELL = 5 * 8 * (128 + 128) * 1  # 10240 B/token, 5-layer fp8 drafter ("n_layers=5, num_kv_heads=8, head_dim=128")
CONTEXT = 262144
SLOTS_FORMB11 = 6149  # "6149 draft slots" = 1 + (4096 + 2048 + 4) x 1
ROWS_FORMB11 = SLOTS_FORMB11 + 64  # + the padding page of the pool


class _Spec:
    def is_dflash_family(self):
        return True


def _sa(page_size=64, chunk=4096):
    return SimpleNamespace(speculative_draft_window_size=2048, page_size=page_size, speculative_num_draft_tokens=4,
                           max_running_requests=1, chunked_prefill_size=chunk, kv_cache_dtype="fp8_e4m3",
                           max_total_tokens=CONTEXT)


def _host(page_size=64, *, solo_host=True, geometry=(8, 128, 128), layers=5, draft=False, kv_dtype=torch.float8_e4m3fn,
          chunk=4096):
    return SimpleNamespace(
        is_draft_worker=draft, spec_algorithm=_Spec(), server_args=_sa(page_size, chunk), page_size=page_size, tp_rank=0,
        kv_cache_dtype=kv_dtype, dflash_family_draft_num_layers=layers,
        dflash_family_draft_kv_geometry=geometry, _is_solo_draft_kv_host=lambda: solo_host,
    )


@pytest.fixture
def formhp(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP", "1")
    monkeypatch.setenv(pc.DFLASH_WINDOW_POOL_ENV, "1")
    monkeypatch.delenv("FLLIPER_FORMHP_POST_POOL_RESERVE_MIB", raising=False)
    # formhp-pdconc-1029 (Q1 pdconc1b MUSS 4): the formb boots these numbers come from had no side thread -- its booked post
    # (formhp_plan.PDCONC_SIDE_ITEM, test_formhp_pdconc_fix_1030) stays out of the historical ledgers
    monkeypatch.setenv("FLLIPER_FORMHP_PDCONC_SIDE", "0")
    monkeypatch.setenv("FLLIPER_FORMHP_WIDE_ROUND", "0")        # nemochonk-1223: nor the one-request round (test_formhp_wide_round_1223 pins its item)
    monkeypatch.setenv("FLLIPER_FORMHP_PENALTY", "0")           # nemochonk-1224: nor the tables of the penalties (test_formhp_penalties_1224 pins them)


# ---------------------------------------------------------------------------------------------------------------
# 1. The window pool is priced as the worker builds it
# ---------------------------------------------------------------------------------------------------------------
def test_without_formhp_the_form_a_window_charge_is_unchanged(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP", raising=False)
    monkeypatch.setenv(pc.DFLASH_WINDOW_POOL_ENV, "1")
    mr = _host()
    scaled = scale_kv_cell_size_per_token_for_dflash(target_cell_size_per_token=TARGET_CELL, target_num_layers=12,
                                                    draft_num_layers=5)
    assert scaled == 18496  # the formb11 log's "cell 18496"
    assert pc.window_pool_draft_slots(mr.server_args, 2048) == 4105  # no chunk margin off --formhp
    assert pc.window_pool_draft_rows(mr.server_args, 2048) == 4105  # no padding page off --formhp
    cell, reserve = pc.apply_window_pool_draft_charge(mr, TARGET_CELL, scaled)
    assert cell == TARGET_CELL and reserve == 4105 * 5440 and reserve >> 20 == 21  # the old numbers, byte for byte
    assert pc.formhp_solo_draft_cell_bytes(mr) is None  # stock scaling
    assert pc.formhp_plan_draft_kv_gib(mr) is None


def test_form_b_slots_are_the_workers_count_including_the_chunk_margin(formhp):
    sa = _sa()
    assert pc.window_pool_draft_slots(sa, 2048) == SLOTS_FORMB11  # the log's 6149, not 4105
    assert solo_pool_draft_slots(2048, 4, 1, 2.0, 4096) == SLOTS_FORMB11
    assert solo_pool_draft_slots(2048, 4, 1, 2.0, 0) == 4105
    # a chunk small enough to sit under the factor margin leaves the factor formula
    assert pc.window_pool_draft_slots(_sa(chunk=1024), 2048) == 4105
    # more running requests scale the window term; the chunk is ONE prefill forward's rows, counted once
    # (formhp-drafter-1029, FLLIPER_DFLASH_WINDOW_POOL_EXACT default on) -- the legacy form counted it per request
    sa.max_running_requests = 3
    assert pc.window_pool_draft_slots(sa, 2048) == max(1 + (2048 + 4) * 3 * 2, 1 + 4096 + (2048 + 4) * 3)
    # the padding page of the pool is rows, not slots
    assert pc.window_pool_draft_rows(_sa(), 2048) == ROWS_FORMB11


def test_the_worker_allocates_with_the_same_function():
    src = (pathlib.Path(pc.__file__).parent.parent / "speculative" / "dflash_worker_v2.py").read_text()
    assert "num_draft_slots = solo_pool_draft_slots(\n            cap, block, mrr, factor, chunk, exact=(margin_form == \"exact\")" in src
    assert "chunk, margin_form = window_pool_chunk_margin(self.server_args)" in src
    assert "1 + (chunk + cap + block) * mrr" not in src  # no second copy of the formula to drift


def test_the_window_pool_is_priced_at_page_64_with_the_real_draft_bytes(formhp):
    mr = _host(page_size=64)
    assert pc.window_pool_active(mr)  # the worker builds the window pool at page 64 (review BUG-1 fixed)
    draft = pc.formhp_solo_draft_cell_bytes(mr)
    assert draft == DRAFT_CELL
    cell = scale_kv_cell_size_per_token_for_dflash(target_cell_size_per_token=TARGET_CELL, target_num_layers=12,
                                                  draft_num_layers=5, draft_cell_size_per_token=draft)
    assert cell == TARGET_CELL + DRAFT_CELL
    cell2, reserve = pc.apply_window_pool_draft_charge(mr, TARGET_CELL, cell)
    assert cell2 == TARGET_CELL  # a constant reserve, not a per-token charge
    assert reserve == ROWS_FORMB11 * DRAFT_CELL
    assert 60 <= reserve / MIB <= 61  # 60.7 MiB the pool really takes (formb11 K 0.03 + V 0.03 GB) ...
    assert reserve > 2 * 21 * MIB  # ... against the 21 MiB the old charge booked
    # the mirror it replaces would have been
    assert CONTEXT * DRAFT_CELL / GIB > 2.4


@pytest.mark.parametrize("kw", [dict(solo_host=False), dict(draft=True), dict(geometry=None), dict(layers=None)])
def test_no_explicit_cell_off_the_solo_host_target(formhp, kw):
    assert pc.formhp_solo_draft_cell_bytes(_host(**kw)) is None


def test_the_plan_post_is_rank_uniform_and_reads_the_launch_dtype(formhp):
    """The plan's slot counts must come out identical on all three ranks: the exact draft-KV post may not depend on
    ``_is_solo_draft_kv_host``; and the plan runs BEFORE load_model, i.e. before ``kv_cache_dtype`` is configured."""
    want = ROWS_FORMB11 * DRAFT_CELL / GIB
    for solo_host in (True, False):
        assert pc.formhp_plan_draft_kv_gib(_host(solo_host=solo_host)) == pytest.approx(want)
    no_dtype = _host(kv_dtype=None)
    assert pc.formhp_plan_draft_kv_gib(no_dtype) == pytest.approx(want)  # --kv-cache-dtype fp8_e4m3
    no_dtype.server_args.kv_cache_dtype = "auto"
    assert pc.formhp_plan_draft_kv_gib(no_dtype) == pytest.approx(2 * want)  # bf16 rows
    assert pc.formhp_plan_draft_kv_gib(_host(geometry=None)) is None  # the spec post stays
    assert pc.formhp_plan_draft_kv_gib(_host(draft=True)) is None


def test_without_the_window_pool_the_plan_books_the_full_mirror(formhp, monkeypatch):
    monkeypatch.setenv(pc.DFLASH_WINDOW_POOL_ENV, "0")
    gib = pc.formhp_plan_draft_kv_gib(_host())
    assert gib == pytest.approx(CONTEXT * DRAFT_CELL / GIB) and gib > 2.4


def test_configurator_passes_the_explicit_cell_and_skips_the_solo_factor():
    src = pathlib.Path(pc.__file__).read_text()
    assert "draft_cell_size_per_token=_formhp_draft_cell" in src
    assert "if _formhp_draft_cell is not None:\n            self._cell_size = _cell_before_solo_factor" in src
    assert "formhp_window_pool_buildable" not in src  # the page-1 precondition is gone: the pool is built at page 64
    mr_src = (pathlib.Path(pc.__file__).parent / "model_runner.py").read_text()
    assert "self.dflash_family_draft_kv_geometry = (" in mr_src


# ---------------------------------------------------------------------------------------------------------------
# 2. The plan: exact draft KV, named runtime items, the exchange region
# ---------------------------------------------------------------------------------------------------------------
def _boot(**kw):
    return fc.solve_boot_plan(fc.BootInputs(budgets_mib=(32607, 20480, 20480), **kw))


def test_the_plan_takes_the_exact_draft_kv_post_instead_of_the_spec_guess():
    spec = _boot()
    assert spec.plan.posts.dflash2_draft_kv_gib == pytest.approx(0.1)
    exact_gib = ROWS_FORMB11 * DRAFT_CELL / GIB
    exact = _boot(draft_kv_gib=exact_gib)
    assert exact.plan.posts.dflash2_draft_kv_gib == pytest.approx(exact_gib)
    assert "exact draft KV 60.7 MiB" in exact.plan.posts.source
    # the drafter post is weights + the exact pool; the 0.1 GiB guess over-booked it by ~40 MiB
    assert exact.plan.drafter_post_gib == pytest.approx(spec.plan.drafter_post_gib - 0.1 + exact_gib)
    assert exact.plan.fixed_gib[0] < spec.plan.fixed_gib[0]
    # peers carry no draft pool: their fixed posts do not move, and the three ranks agree on the tiers' sizes
    assert exact.plan.fixed_gib[1:] == spec.plan.fixed_gib[1:]
    assert tuple(exact.plan.slots[1:]) == tuple(spec.plan.slots[1:])
    # a full MIRROR is booked in full (2.5 GiB), the plan then sees what formb8 died of
    mirror = _boot(draft_kv_gib=CONTEXT * DRAFT_CELL / GIB)
    assert mirror.plan.fixed_gib[0] > spec.plan.fixed_gib[0] + 2.3


def test_host_runtime_lump_contains_the_named_post_pool_items_and_the_report_says_so():
    posts = fp.FormHPPosts.section_2_3(mtp_gib=2.51)
    items = fp.host_runtime_items_gib(posts)
    assert set(fp.HOST_POST_POOL_ITEMS_MIB) <= set(items)
    assert "cuda context (outside torch)" in items
    assert sum(fp.HOST_POST_POOL_ITEMS_MIB.values()) == 530 + fp.DRAFT_VERIFY_GRAPH_MIB + 281  # formb11 deltas, the draft graph at its measured capture need (roomoom-1110)
    assert sum(items.values()) < posts.host_runtime_gib  # inside the lump, with room for the prefill transient
    rep = _boot(posts=posts).plan.report()  # the spec posts' lump (the boot default is measured, formhp-slots-1026)
    assert "host runtime 4.00 GiB = named items" in rep and "attention backends + workspaces" in rep
    assert "draft verify graph" in rep and "unmeasured at a 4096-row chunk" in rep


def test_the_exchange_region_is_inside_the_peer_dispatch_buffer_and_absent_on_the_host():
    posts = fp.FormHPPosts.section_2_3(mtp_gib=2.51)
    assert fp.EXCHANGE_REGION_PEER_BYTES == 83_906_784  # FORMHP-TRANSPORT window_bytes (formb11), 80.02 MiB
    assert fp.EXCHANGE_REGION_PEER_BYTES < posts.dispatch_buffer_gib * GIB  # 0.20 GiB = 204.8 MiB
    # regr-1031: formhp-push-1026 (H1, intended) gives the host its own inbox region in the 5090's VRAM (was 0, host-staged: "own 0.0 MiB")
    assert fp.EXCHANGE_REGION_HOST_BYTES == fp.EXCHANGE_REGION_PEER_BYTES
    assert "peer dispatch buffer 204.8 MiB holds the BAR1 exchange region 80.02 MiB" in _boot(posts=posts).plan.report()
    # formhp-slots-1026: the measured posts book the exchange region itself as the dispatch post (it sat inside the
    # measured idle peer bytes, so the peer runtime post leaves it out instead of counting it twice)
    # regr-1031: the dispatch post is the exchange region PLUS the pdconc lane span (formhp-pdconc1b-lane-1029) and the swap peer post
    # (c2e7fd792 formhp-p2p: the BAR1 swap region) -- 80.0 MiB then, 183.3 MiB now; the line names the exchange region unchanged
    want = (fp.EXCHANGE_REGION_PEER_BYTES + fp.pdconc_lane_bytes() + fp.swap_peer_post_bytes()) / (1 << 20)
    assert f"peer dispatch buffer {want:.1f} MiB holds the BAR1 exchange region 80.02 MiB" in _boot().plan.report()


# ---------------------------------------------------------------------------------------------------------------
# 3. The pool budget leaves what is allocated after the pools
# ---------------------------------------------------------------------------------------------------------------
def test_host_pool_budget_leaves_the_post_pool_reserve(formhp, monkeypatch):
    # formhp-greenwf-1101 (environ.py:5924, default on): with the greenlet baton every range runs on the calling
    # thread, its handle + workspace already exists, cublas_booking_mib() returns 0 and host_post_pool_items_mib()
    # leaves the named wavefront item out (formhp_plan.py:1443-1450). Pin the child-thread form here -- it is the
    # only form whose per-child booking this test prices -- so the named booking stays checkable on both boxes.
    monkeypatch.setenv("FLLIPER_FORMHP_PF_GREENLET", "0")
    # formb11 host: pre-load free 30.62 GiB (rounded in the log), corridor 1.0 GiB -> 30329 MiB (log) / 30330 here
    base = fc.pool_budget_mib("host", 30.62)
    assert base == int((30.62 - 1.0) * 1024)
    assert fc.pool_budget_mib("host", 30.62, post_pool_reserve_mib=842) == base - 842
    # peers build no pool: the reserve is a host term, their budget does not move
    assert fc.pool_budget_mib("peer1", 19.26, post_pool_reserve_mib=842) == fc.pool_budget_mib("peer1", 19.26)
    # formhp-pfgraph-1026: the Form B prefill graph pool is a post-pool item while the prefill graphs are on (default), sized for the
    # largest bucket (formhp-placeregress-1027, measured 440-454 MiB: 512 rows x 43 x 20 KiB + 32 = 462 MiB; was 16 -> 192)
    assert fp.prefill_graph_pool_mib(512) == 462
    assert fp.host_post_pool_items_mib()["prefill graph pool"] == 462
    # formhp-cublaswf-1028 (formb137): the prefill wavefront's 4 persistent children, each cublasCreate's raw bytes (floor 56 MiB:
    # formb139 measured 52.5) + torch's workspace (32 MiB) on the 5090 -- booked here because the construction makes them AFTER
    # the pools
    # formhp-vramdiff-1028: range 0 runs on the calling thread -- 3 children for 4 ranges (352 cost formb145 144 host rows)
    assert fp.host_post_pool_items_mib()[fp.PF_WAVEFRONT_CUBLAS_ITEM] == 3 * (56 + 32)
    # formhp-cxxloop-1029 (U4b): + the C++ round engine's recordings while its stage TAIL is on (default)
    assert fp.host_post_pool_items_mib()[fp.CXXLOOP_RECORD_ITEM] == fp.cxxloop_record_pool_mib()
    # §96: + the shared decode capture pool, booked by name (sampling verify copies 136 seed + one dense chunk 48 + 8 = 192 while the geometry is not registered)
    assert fp.host_post_pool_items_mib()[fp.DECODE_CAPTURE_POOL_ITEM] == fp.decode_capture_pool_mib() == 192
    assert fp.host_post_pool_reserve_mib() == _POST + fp.cow_chunk_mib() + 462 + 264 + fp.cxxloop_record_pool_mib() + fp.decode_capture_pool_mib() + fp.draft_vocab_mib()


def test_post_pool_reserve_without_prefill_graphs(formhp, monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_PF_OVERLAP", "0")  # formhp-cublaswf-1028: no wavefront children, no cuBLAS item
    monkeypatch.setenv("FLLIPER_FORMHP_DRAFT_VOCAB", "0")  # nor the draft's list
    assert fp.PF_WAVEFRONT_CUBLAS_ITEM not in fp.host_post_pool_items_mib()
    monkeypatch.setenv("FLLIPER_FORMHP_PFGRAPH", "0")
    assert "prefill graph pool" not in fp.host_post_pool_items_mib()
    assert fp.host_post_pool_reserve_mib() == _POST + fp.cow_chunk_mib() + fp.cxxloop_record_pool_mib() + fp.decode_capture_pool_mib()  # U4b: the engine's recordings (stage TAIL on); §96 the capture pool
    monkeypatch.setenv("FLLIPER_FORMHP_CXXLOOP", "0")
    assert fp.host_post_pool_reserve_mib() == _POST + fp.cow_chunk_mib() + fp.decode_capture_pool_mib()
    monkeypatch.setenv("FLLIPER_FORMHP_PFGRAPH", "1")
    monkeypatch.setenv("FLLIPER_FORMHP_GRAPH", "0")  # no host window graph runtime: no prefill graphs, nothing booked
    assert fp.host_post_pool_reserve_mib() == _POST + fp.cow_chunk_mib() + fp.decode_capture_pool_mib()
    monkeypatch.setenv("FLLIPER_FORMHP_GRAPH", "1")
    monkeypatch.setenv("FLLIPER_FORMHP_PFGRAPH_BUCKETS", "64,128")
    assert fp.host_post_pool_items_mib()["prefill graph pool"] == fp.prefill_graph_pool_mib(128) == 210     # (140 by the line; three starts have held 210)
    assert [fp.prefill_graph_pool_mib(n) for n in (96, 192, 256, 384)] == [fp.PREFILL_GRAPH_FIXED_MIB + 81, 332, 332, 355]                  # never less than fewer rows have held


def test_prefill_graph_pool_is_its_own_host_post_and_matches_the_pool_budget(formhp, monkeypatch):
    """formhp-placeregress-1027 (formb98 d04fcaf411): the slot plan relabelled 0.188 GiB of the measured runtime lump as the prefill
    graph pool and booked 0 for it, the pool budget took 192 MiB off the KV pools, the build measured 440 MiB -> KV boot 60224 <
    65536 and the pool came out of the corridor. Now: one post, the same MiB in the slot plan and in the pool budget."""
    monkeypatch.delenv("FLLIPER_FORMHP_PFGRAPH", raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_GRAPH", raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_PFGRAPH_BUCKETS", raising=False)
    base = fp.FormHPPosts.measured_formb(mtp_gib=2.51)
    assert base.prefill_graph_pool_gib == 0.0
    booked = fp.prefill_graph_pool_posts(base)
    assert booked.prefill_graph_pool_gib * 1024 == pytest.approx(fp.host_post_pool_items_mib()["prefill graph pool"])
    assert booked.source_of("prefill_graph_pool_gib")[0] == "measured"
    assert fp.prefill_graph_pool_posts(booked) is booked  # idempotent
    # no longer listed INSIDE the lump once it is its own post (the lump's remainder is not shrunk by it)
    assert "prefill graph pool" in fp.host_runtime_items_gib(base)
    assert "prefill graph pool" not in fp.host_runtime_items_gib(booked)
    # the slot plan's host fixed part grows by exactly the post; the peers do not move
    rep_cards = [fp.FormHPCard(0, "host", 32095, "host"), fp.FormHPCard(1, "p1", 20480, "peer"),
                 fp.FormHPCard(2, "p2", 20480, "peer")]
    a = fp.solve_form_hp(rep_cards, base, fp.QWEN38_FLASH_NEXT_GEOMETRY, fp.FormHPLevers())
    b = fp.solve_form_hp(rep_cards, booked, fp.QWEN38_FLASH_NEXT_GEOMETRY, fp.FormHPLevers())
    assert b.fixed_gib[0] == pytest.approx(a.fixed_gib[0] + booked.prefill_graph_pool_gib)
    assert b.fixed_gib[1:] == a.fixed_gib[1:] and tuple(b.slots[1:]) == tuple(a.slots[1:])
    assert "prefill graph pool 0.451" in b.report()
    # prefill graphs off: nothing booked
    monkeypatch.setenv("FLLIPER_FORMHP_PFGRAPH", "0")
    assert fp.prefill_graph_pool_posts(base) is base


def test_post_pool_reserve_env_override(formhp, monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_POST_POOL_RESERVE_MIB", "300")
    assert fp.host_post_pool_reserve_mib() == 300
    monkeypatch.setenv("FLLIPER_FORMHP_POST_POOL_RESERVE_MIB", "0")
    assert fp.host_post_pool_reserve_mib() == 0


def test_formb11_host_ledger_old_vs_new_pricing(formhp, monkeypatch):
    """The formb11 host sizing line, in GiB: ``KV budget posts: weights + runtime state=23.840, mamba state pool=0.384,
    speculative intermediate state=0.022, prefill activation reserve=1.000 | rest=4.373 | measured free=6.778``
    (budget 30329 MiB = pre-load free 30.62 - corridor 1.0). The 1.0 GiB prefill activation reserve is the home of the
    forward transient (formb8: a 4096-token chunk prices at 198 MiB); the 842 MiB the host spends AFTER the pools
    (attention backends / draft graph / post-capture) were booked nowhere and came out of it. Unclamped (a larger
    --max-total-tokens than the budget buys) the card therefore ended at corridor + 0.18 GiB, with the prefill transient
    and the allocator cache growth (+0.48 GiB measured at 4 rows) eating the corridor itself."""
    monkeypatch.setenv("FLLIPER_FORMHP_PFGRAPH", "0")  # formb11 had no prefill graphs (formhp-pfgraph-1026 books their pool on top)
    monkeypatch.setenv("FLLIPER_FORMHP_PF_OVERLAP", "0")  # nor a prefill wavefront (formhp-cublaswf-1028 books its cuBLAS on top)
    monkeypatch.setenv("FLLIPER_FORMHP_CXXLOOP", "0")  # nor the C++ round engine's recordings (formhp-cxxloop-1029 books them on top)
    monkeypatch.setenv("FLLIPER_FORMHP_DRAFT_VOCAB", "0")  # nor the draft's list (FORMHP-DRAFT-VOCAB, 2 MiB on top)
    monkeypatch.setenv("FLLIPER_FORMHP_CAPTURE_POOL_BOOK", "0")  # nor a shared decode capture pool (§96 books it on top: decode_capture_pool_mib)
    budget = 30329 / 1024.0  # the log's FORMHP-POOL-BUDGET
    weights, mamba, spec, activation, measured_free = 23.840, 0.384, 0.022, 1.0, 6.778
    rest = budget - weights - activation - mamba - spec
    assert rest == pytest.approx(4.373, abs=0.01)
    window_real = ROWS_FORMB11 * DRAFT_CELL / GIB  # what the draft pool takes
    window_old = 21 / 1024.0  # what the old charge took off the budget
    post_pool = (fp.host_post_pool_reserve_mib() - (fp.DRAFT_VERIFY_GRAPH_MIB - 31) - fp.cow_chunk_mib()) / 1024.0  # 0.822: the formb11 figure (the draft graph at the 31 MiB it left after its capture; roomoom-1110 books its 256 MiB capture need on top) and the COW item (roomoom-1110, 8 MiB)
    assert post_pool == pytest.approx(2.968 - 2.146, abs=0.002)  # formb11: free after pools -> LOAD-LEDGER free

    def ready_free(kv_gib, draft_booked):
        free_after_pools = measured_free - mamba - spec - kv_gib - window_real
        return free_after_pools - post_pool

    # OLD pricing, pool unclamped: the pool takes everything the sizing offered
    kv_old = rest - window_old
    old = ready_free(kv_old, window_old)
    assert old == pytest.approx(1.14, abs=0.03)  # = corridor 1.0 + 0.14: the activation reserve already spent
    # NEW pricing, pool unclamped: the post-pool items and the exact window pool come off the budget first
    kv_new = rest - window_real - post_pool
    new = ready_free(kv_new, window_real)
    assert new == pytest.approx(2.0, abs=0.03)  # = corridor 1.0 + prefill activation reserve 1.0: both blocks intact
    assert new - old > 0.8
    # the 262144-token launch value still binds (no capacity given up): the budget buys 287k tokens at the new pricing
    assert int(kv_new * GIB // TARGET_CELL) > CONTEXT
    assert int(kv_old * GIB // TARGET_CELL) > CONTEXT


def test_mixin_hands_the_reserve_to_pool_budget_and_logs_the_items():
    src = (pathlib.Path(pc.__file__).parent / "model_runner_kv_cache_mixin.py").read_text()
    assert "post_pool_reserve_mib=_post_pool" in src
    assert "post-pool reserve %d MiB%s" in src
    construct_src = pathlib.Path(fc.__file__).read_text()
    assert "draft_kv_gib=_plan_draft_kv_gib(model_runner)" in construct_src
