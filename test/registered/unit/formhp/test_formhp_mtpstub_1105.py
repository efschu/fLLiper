"""D4-M2a-2 formhp-mtpstub-1105: with the MTP ring the EAGLE draft runner keeps a STUB draft KV pool, the planner books no MTP KV per
token and the target cell carries no draft term -- one predicate (``formhp_mtp_ring.stub_planned``). CPU only.

Danger directions pinned: (a) a leftover reader of the draft KV pool must stop by name, never index past the stub (accessors refuse,
HiCache/disaggregation/parking never get the stub, the ring must install when the stub exists); (b) FLLIPER_FORMHP_MTP_RING=0 keeps the
full pool everywhere; (c) planner, target cell and pool decide the same.
"""

import dataclasses
from types import SimpleNamespace

import pytest

from flliper.srt.speculative import formhp_mtp_ring as mr


@pytest.fixture
def formb_mtp(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP", "1")
    monkeypatch.setenv("FLLIPER_FORMHP_DRAFTER", "mtp")
    monkeypatch.setenv("FLLIPER_FORMHP_MTP_RING", "1")
    monkeypatch.setenv("FLLIPER_FORMHP_KV_FORMAT", "int8_g64")  # formhp-kvdtype-1105: the ring follows the main KV format (--kv-cache-dtype)
    from flliper.srt import formhp_kvint8 as _ki

    _ki._reset_for_tests()
    return monkeypatch


SA = SimpleNamespace(speculative_algorithm="NEXTN", speculative_eagle_topk=1)


def test_predicate_truth_table(formb_mtp):
    assert mr.stub_planned_env() and mr.stub_planned(SA)
    assert mr.stub_planned(SimpleNamespace(speculative_algorithm="EAGLE", speculative_eagle_topk=None))
    # the planner booked no MTP KV on the env half: a shape that would build the full pool is refused by name (review M2a-2 v2 MUSS)
    with pytest.raises(mr.MtpStubRefused, match="topk 4"):
        mr.stub_planned(SimpleNamespace(speculative_algorithm="NEXTN", speculative_eagle_topk=4))
    with pytest.raises(mr.MtpStubRefused, match="DFLASH"):
        mr.stub_planned(SimpleNamespace(speculative_algorithm="DFLASH", speculative_eagle_topk=None))
    assert not mr.stub_planned(SimpleNamespace(speculative_algorithm=None, speculative_eagle_topk=None))   # no draft pool at all
    formb_mtp.setenv("FLLIPER_FORMHP_MTP_RING", "0")                       # (b) the fallback keeps the full pool
    assert not mr.stub_planned_env() and not mr.stub_planned(SA)
    formb_mtp.setenv("FLLIPER_FORMHP_MTP_RING", "1")
    formb_mtp.setenv("FLLIPER_FORMHP_DRAFTER", "dflash2")
    assert not mr.stub_planned(SA)
    formb_mtp.setenv("FLLIPER_FORMHP_DRAFTER", "mtp")
    formb_mtp.setenv("FLLIPER_FORMHP", "0")
    assert not mr.stub_planned(SA)


def test_mixin_decision_only_for_the_draft_pool(formb_mtp):
    assert mr.stub_pool_rows_for(SA, True, True, 64) == 128
    assert mr.stub_pool_rows_for(SA, False, True, 64) is None              # the TARGET pool is never a stub
    assert mr.stub_pool_rows_for(SA, True, False, 64) is None
    formb_mtp.setenv("FLLIPER_FORMHP_MTP_RING", "0")
    assert mr.stub_pool_rows_for(SA, True, True, 64) is None


def test_topk2_under_the_env_stub_is_refused_at_every_decision_point(formb_mtp):
    # env stub (planner books no MTP KV) + --speculative-eagle-topk 2: before M2a-2 v3 the pool and the cell went full UNBOOKED (~1 GiB
    # at 1M on the host card) with a WARNING only. Now the pool decision, the target cell and the worker stop by name.
    from flliper.srt.model_executor.pool_configurator import draft_kv_pool_on_this_rank

    sa2 = SimpleNamespace(speculative_algorithm="EAGLE", speculative_eagle_topk=2, speculative_draft_kv_only=False)
    with pytest.raises(mr.MtpStubRefused, match="unbooked"):
        mr.stub_pool_rows_for(sa2, True, True, 64)
    with pytest.raises(mr.MtpStubRefused):
        draft_kv_pool_on_this_rank(SimpleNamespace(server_args=sa2, pp_size=1, pp_rank=0))
    assert mr.stub_pool_rows_for(sa2, False, True, 64) is None              # the target pool alone decides nothing
    formb_mtp.setenv("FLLIPER_FORMHP_MTP_RING", "0")                        # the fallback books and builds the full pool: no stop
    assert mr.stub_pool_rows_for(sa2, True, True, 64) is None
    assert draft_kv_pool_on_this_rank(SimpleNamespace(server_args=sa2, pp_size=1, pp_rank=0)) is True


class _Pool:
    def __init__(self, inner=None):
        self.full_kv_pool = inner
        self.size = 128
        self.k_buffer = ["k0", "k1"]
        self.v_buffer = ["v0", "v1"]

    def set_kv_buffer(self, *a):
        return "wrote"

    def get_key_buffer(self, layer):
        return "k"

    def get_value_buffer(self, layer):
        return "v"

    def get_kv_buffer(self, layer):
        return ("k", "v")


def test_stub_accessors_refuse_by_name():
    inner = _Pool()
    pool = _Pool(inner)
    assert not mr.is_stub_pool(pool)
    mr.guard_stub_pool(pool)
    assert mr.is_stub_pool(pool) and mr.is_stub_pool(inner)
    for obj in (pool, inner):
        for name in ("set_kv_buffer", "get_key_buffer", "get_value_buffer", "get_kv_buffer"):   # the ones _Pool has
            with pytest.raises(RuntimeError, match="stub"):
                getattr(obj, name)(0)
    assert pool.size == 128                                                  # the rest of the object is untouched


class _FullPool(_Pool):
    """Every name of STUB_REFUSED as a method (stands for the QSA pool + its inner MHA pool)."""


for _n in mr.STUB_REFUSED:
    setattr(_FullPool, _n, lambda self, *a, _n=_n, **k: _n)


def test_stub_guard_covers_every_data_access_and_outside_indexing():
    inner = _FullPool()
    pool = _FullPool(inner)
    mr.guard_stub_pool(pool)
    for obj in (pool, inner):
        for name in mr.STUB_REFUSED:                                          # index K, compressed K, prefix-valid, move, transfer infos
            with pytest.raises(RuntimeError, match=f"stub.*{name}"):
                getattr(obj, name)(0)
        with pytest.raises(RuntimeError, match=r"k_buffer\[\.\.\.\] indexed from"):
            obj.k_buffer[0]                                                   # a direct reader outside the pool modules
        with pytest.raises(RuntimeError, match="v_buffer"):
            obj.v_buffer[1] = "x"
        assert list(obj.k_buffer) == ["k0", "k1"] and len(obj.v_buffer) == 2  # iteration/len stay (sizes, vram_dial's zip)
        assert [k for k, _ in zip(obj.k_buffer, obj.v_buffer)] == ["k0", "k1"]
        assert type(obj).__name__ == "_FullPool" and isinstance(obj, _FullPool)
    # the pool's own modules keep indexing (shapes, backing): simulated by a function whose globals are memory_pool's
    own = {"__name__": "flliper.srt.mem_cache.memory_pool"}
    exec("def first(p):\n    return p.k_buffer[0]\ndef reassign(p):\n    p.k_buffer = ['n0']\n", own)
    assert own["first"](inner) == "k0"
    own["reassign"](inner)                                                    # post-capture backing re-assigns its lists
    assert own["first"](inner) == "n0"
    with pytest.raises(RuntimeError, match="k_buffer"):                       # ... and the guard follows the new list
        inner.k_buffer[0]


def test_every_public_pool_accessor_is_classified():
    # a get_/set_/move_ added to the pool classes later must be put into STUB_REFUSED or STUB_ALLOWED (danger direction (a))
    try:
        from flliper.srt.mem_cache.memory_pool import HybridLinearKVPool, KVCache, MHATokenToKVPool
        from flliper.srt.mem_cache.qsa_kv_pool import QSATokenToKVPool
        from flliper.srt.mem_cache.sparse_mqa_kv_pool import SparseMqaTokenToKVPool   # nemochonk-1220 (k33): Mistral's draft pool stub
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"pool import: {exc}")
    seen = set()
    for cls in (QSATokenToKVPool, SparseMqaTokenToKVPool, HybridLinearKVPool, MHATokenToKVPool, KVCache):
        seen |= {n for n in dir(cls) if n.startswith(("get_", "set_", "move_")) and callable(getattr(cls, n))}
    unclassified = seen - set(mr.STUB_REFUSED) - set(mr.STUB_ALLOWED)
    assert not unclassified, f"classify these stub pool accessors: {sorted(unclassified)}"
    assert not set(mr.STUB_REFUSED) & set(mr.STUB_ALLOWED)
    classes = (QSATokenToKVPool, SparseMqaTokenToKVPool, HybridLinearKVPool, MHATokenToKVPool, KVCache)
    typos = [n for n in mr.STUB_REFUSED + mr.STUB_ALLOWED if not any(callable(getattr(c, n, None)) for c in classes)]
    assert not typos, typos                                                    # every listed name exists on a pool class


def test_builder_never_hands_out_the_stub():
    from flliper.srt.mem_cache.kv_cache_builder import get_draft_kv_pool

    full, stub = _Pool(_Pool()), _Pool(_Pool())
    mr.guard_stub_pool(stub)
    algo = SimpleNamespace(is_ngram=lambda: False)
    args = SimpleNamespace(enable_multi_layer_eagle=False)
    dw = lambda p: SimpleNamespace(draft_worker=SimpleNamespace(draft_runner=SimpleNamespace(token_to_kv_pool=p)))  # noqa: E731
    assert get_draft_kv_pool(draft_worker=dw(full), spec_algorithm=algo, server_args=args) is full
    assert get_draft_kv_pool(draft_worker=dw(stub), spec_algorithm=algo, server_args=args) is None


def test_target_cell_drops_the_draft_term_only_under_the_stub(formb_mtp):
    from flliper.srt.model_executor.pool_configurator import draft_kv_pool_on_this_rank

    mr_ = SimpleNamespace(server_args=SimpleNamespace(speculative_algorithm="NEXTN", speculative_eagle_topk=1,
                                                      speculative_draft_kv_only=False), pp_size=1, pp_rank=0)
    assert draft_kv_pool_on_this_rank(mr_) is False
    formb_mtp.setenv("FLLIPER_FORMHP_MTP_RING", "0")
    assert draft_kv_pool_on_this_rank(mr_) is True


def test_planner_books_no_mtp_kv_under_the_stub(formb_mtp):
    from flliper.srt.formhp_plan import FormHPPosts

    p = dataclasses.replace(FormHPPosts.section_2_3(mtp_gib=1.0), kv_mtp_extra_bytes_per_token=1024, context_tokens=1 << 20)
    with_stub = p.kv_gib_for("mtp")
    formb_mtp.setenv("FLLIPER_FORMHP_MTP_RING", "0")
    without = p.kv_gib_for("mtp")
    assert abs((without - with_stub) - 1.0) < 1e-9                           # 1 KiB x 1M tokens = exactly 1 GiB less booked
    assert p.kv_gib_for("dflash2") == with_stub


def _worker_stub(pool, algo_eagle=True, cls="Qwen4ExpForCausalLMMTP"):
    from flliper.srt.speculative.eagle_worker_v2 import EagleDraftWorker

    model = type(cls, (), {})()
    return EagleDraftWorker, SimpleNamespace(
        server_args=SA, topk=1, speculative_num_steps=3, _spec_solo_active=False, _spec_solo_is_host=False,
        speculative_algorithm=SimpleNamespace(is_eagle=lambda: algo_eagle, is_eagle3=lambda: False),
        draft_runner=SimpleNamespace(token_to_kv_pool=pool, model=model))


def test_a_stub_without_a_ring_is_a_named_boot_stop(formb_mtp):
    planned_stub = _Pool(_Pool())
    mr.guard_stub_pool(planned_stub)
    try:
        cls, w = _worker_stub(planned_stub, cls="SomeOtherDraft")
    except ImportError as exc:
        pytest.skip(f"worker import: {exc}")
    fn = cls._configure_mtp_ring
    # the stub is planned, but the draft is not the MTP head the ring serves: the ring cannot install -> a named stop, never a run
    with pytest.raises(RuntimeError, match="stub"):
        fn(w)
    assert mr.active() is None
    stub_pool = _Pool(_Pool())
    mr.guard_stub_pool(stub_pool)
    formb_mtp.setenv("FLLIPER_FORMHP_MTP_RING", "0")
    _c, w2 = _worker_stub(stub_pool, cls="SomeOtherDraft")
    with pytest.raises(RuntimeError, match="stub"):                       # a stub pool without a ring stops even with the switch off
        fn(w2)
    _c, w3 = _worker_stub(_Pool(_Pool()), cls="SomeOtherDraft")
    assert fn(w3) is False                                                # (b) no stub planned, full pool: the plain path, no stop


def test_a_full_draft_pool_under_the_env_stub_is_a_named_boot_stop(formb_mtp):
    # the planner booked no MTP KV per token, yet the draft runner holds a FULL pool (any way the pool decision missed): before v3 a
    # WARNING ("LEDGER MISMATCH") and a boot with unbooked VRAM, now a named stop (review M2a-2 v2 MUSS)
    try:
        cls, w = _worker_stub(_Pool(_Pool()))
    except ImportError as exc:
        pytest.skip(f"worker import: {exc}")
    with pytest.raises(mr.MtpStubRefused, match="pool is full"):
        cls._configure_mtp_ring(w)
    assert mr.active() is None


# ------------------------------------------------------------------ 230cn: the scheduler-path readers of the draft pool
class _MappedStub(_FullPool):
    """A guarded stub as the hybrid draft pool looks to the bootstrap: one full-attention layer in the mapping."""

    def __init__(self):
        super().__init__(_FullPool())
        self.full_attention_layer_id_mapping = {48: 0}


def _sched_with(pool, reqs):
    from types import SimpleNamespace as NS

    import torch

    dw = NS(draft_worker=NS(draft_runner=NS(token_to_kv_pool=pool)))
    return NS(draft_worker=dw, req_to_token_pool=NS(req_to_token=torch.arange(4 * 64).reshape(4, 64)),
              tree_cache=None), NS(reqs=reqs)


def test_admission_cold_on_the_ring_resets_seats_instead_of_scrubbing_the_stub(monkeypatch):
    # boot 230cn: arm_draft_cold_for_admission -> scrub_draft_kv -> stub.get_key_buffer stopped the boot by name 7 s after READY.
    # On the ring path the cold request is still MARKED (the 1-node seed round), and its "scrub" is the ring seat starting at the end
    # of its cached prefix (positions below are holes) -- no draft pool buffer is touched.
    from types import SimpleNamespace as NS

    from flliper.srt.managers import phase_flip_draft_bootstrap as pfdb

    stub = _MappedStub()
    mr.guard_stub_pool(stub)
    ring = mr.MtpDraftRing(mr.geometry(4, 64, 2, kv_heads=2, head_dim=64))
    mr.install(ring)
    try:
        assert pfdb.draft_kv_pool(NS(draft_worker=NS(draft_runner=NS(token_to_kv_pool=stub)))) is None   # every other reader: no pool
        assert pfdb.ring_stub_pool(NS(draft_worker=NS(draft_runner=NS(token_to_kv_pool=stub)))) is stub
        reqs = [NS(rid="a", req_pool_idx=2, prefix=40), NS(rid="b", req_pool_idx=3, prefix=0)]
        monkeypatch.setattr(pfdb, "prefix_len", lambda r: r.prefix)
        monkeypatch.setattr(pfdb, "draft_tier_armed_for", lambda s: False)
        monkeypatch.setattr(pfdb, "draft_cold_reason", lambda s, r, t: "restored target-only (test)" if r.prefix else None)
        monkeypatch.setattr(pfdb, "mark_draft_cold", lambda r, rounds=1: 1)
        sched, batch = _sched_with(stub, reqs)
        mr._ACTIVE["rids"][2] = "old-occupant"
        ring.valid_from[2] = 55                                              # the previous occupant's start
        out = pfdb.arm_draft_cold_for_admission(sched, batch)
        assert out["cold"] == 1 and out["rows"] == 0 and out["layers"] == [48]
        assert int(ring.valid_from[2]) == 40 and mr._ACTIVE["rids"][2] == "a"  # a new occupant starts at its prefix end
        assert getattr(reqs[0], pfdb.COLD_ARMED_ATTR) is True
        # the same request again later (window reopened): the bound only rises
        setattr(reqs[0], pfdb.COLD_ARMED_ATTR, False)
        reqs[0].prefix = 30
        pfdb.arm_draft_cold_for_admission(sched, NS(reqs=[reqs[0]]))
        assert int(ring.valid_from[2]) == 40
        # a flip cutover over carried requests: no scrub of the stub, seats start at the committed length
        import torch

        cut = NS(reqs=[reqs[1]], seq_lens=torch.tensor([17]))
        monkeypatch.setattr(pfdb, "build_bootstrap_draft_input", lambda s, b, topk: "seed")
        rep = pfdb.arm_draft_bootstrap(NS(req_to_token_pool=sched.req_to_token_pool), cut, sched.draft_worker)
        assert rep["armed"] and rep["rows"] == 0 and int(ring.valid_from[3]) == 17 and cut.spec_info == "seed"
    finally:
        mr.install(None)
    # a stub with no ring installed: a named stop, never a scrub of the stub
    reqs = [NS(rid="c", req_pool_idx=1, prefix=8)]
    sched, batch = _sched_with(stub, reqs)
    with pytest.raises(RuntimeError, match="no ring is installed"):
        pfdb.arm_draft_cold_for_admission(sched, batch)


def test_scheduler_path_readers_see_no_draft_pool_under_the_stub():
    # park carry (d_park_draft), dual-D compaction, flip readiness and the scrub all ask phase_flip_draft_bootstrap.draft_kv_pool:
    # the stub answers None there (as kv_cache_builder.get_draft_kv_pool), a full pool is returned unchanged
    from types import SimpleNamespace as NS

    from flliper.srt.managers import phase_flip_draft_bootstrap as pfdb

    full, stub = _MappedStub(), _MappedStub()
    mr.guard_stub_pool(stub)
    dw = lambda p: NS(draft_worker=NS(draft_runner=NS(token_to_kv_pool=p)))  # noqa: E731
    assert pfdb.draft_kv_pool(dw(full)) is full and pfdb.ring_stub_pool(dw(full)) is None
    assert pfdb.draft_kv_pool(dw(stub)) is None
    assert pfdb.draft_kv_pool(None) is None and pfdb.ring_stub_pool(None) is None


# ------------------------------------------------------------------ 230cp: the KV page move (FORMHP-KV-BACK) and the stub
def _cpu_qsa_pool(size, slot_space):
    from unittest import mock

    from flliper.srt.mem_cache.qsa_kv_pool import QSATokenToKVPool
    from flliper.srt.pdflip import d_seat_vram as dsv

    with mock.patch.object(dsv, "stage_form", lambda env=None: None):
        return QSATokenToKVPool(
            size=size, dtype=__import__("torch").bfloat16, page_size=64, head_num=1, head_dim=4, full_attention_layer_ids=[3, 7],
            device="cpu", mamba_pool=SimpleNamespace(), qsa_index_kv_heads=1, qsa_index_head_dim=8, qsa_compress_ratio=4,
            qsa_token_topk=8, num_request_slots=4, qsa_slot_space=slot_space, qsa_index_on_rank=True)


def test_the_kv_page_move_does_not_walk_the_stub_draft_pool():
    # boot 230cp: 12x "FORMHP-KV-BACK move-refused 983040->786432: buffers: draft._formhp_stub_qsa_compressed_k_buffer_pool[0]
    # (48, 1, 128): a token-slot dimension the page move does not know how to follow" -- the stub's guarded (renamed) buffer list met the
    # walker's fail-closed rule and every KV shrink waited. The stub holds no row at a target page id (the ring keys by seat, position):
    # the walker skips it, and no "draft?" refusal for a worker whose only pool is the stub.
    try:
        target = _cpu_qsa_pool(1024, 1024)
        stub = _cpu_qsa_pool(128, 128)
    except Exception as exc:  # noqa: BLE001 -- pool construction needs the real memory_pool on this host
        pytest.skip(f"QSA pool construction: {type(exc).__name__}: {exc}")
    from flliper.srt.pdflip import d_seat_vram as dsv

    mr.guard_stub_pool(stub)
    runner = SimpleNamespace(token_to_kv_pool=stub)
    dw = SimpleNamespace(draft_worker=SimpleNamespace(draft_runner=runner, draft_worker=SimpleNamespace(model_runner=runner)))
    alloc = SimpleNamespace(size=1024, page_size=64, _kvcache=target, _free_listeners=[], _alias_listeners=[])
    sched = SimpleNamespace(token_to_kv_pool_allocator=alloc, page_size=64, draft_worker=dw)
    assert [n for n, _p in dsv._kv_pools_of(sched)] == ["target"]
    found, why = dsv.kv_page_buffers(sched)
    assert why is None, why
    assert found and not any("draft" in n or "_formhp_stub" in n for n, _t, _g in found)
    # a FULL draft pool next to the target is still walked (and named) -- only the stub is exempt
    full = _cpu_qsa_pool(1024, 1024)
    runner.token_to_kv_pool = full
    assert [n for n, _p in dsv._kv_pools_of(sched)] == ["target", "draft"]

def test_the_ring_hangs_on_the_kv_cache_dtype(formb_mtp):
    """formhp-kvdtype-1105: the draft K/V follows the main KV format (Basalt) and the ring has only the int8 g64 form (528 B rows), so under another
    --kv-cache-dtype the ring (and with it the stub) is off and the MTP drafter keeps its draft KV pool, booked by the planner."""
    assert mr.ring_wanted() and mr.stub_planned_env() and mr.stub_planned(SA)
    formb_mtp.setenv("FLLIPER_FORMHP_KV_FORMAT", "fp8_e4m3")
    assert not mr.ring_wanted() and not mr.stub_planned_env() and not mr.stub_planned(SA)
    formb_mtp.delenv("FLLIPER_FORMHP_KV_FORMAT")
    formb_mtp.setenv("FLLIPER_FORMHP_KV_INT8", "1")  # the alias env alone (no server args) switches nothing
    assert not mr.ring_wanted() and not mr.stub_planned_env()
