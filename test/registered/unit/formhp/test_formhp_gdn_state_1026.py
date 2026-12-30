# SPDX-License-Identifier: Apache-2.0
"""formhp-mamba-1026 FORMHP-GDN: the plan's GDN post from the model geometry x seats + anchors (formb21 OOM 26.10.)."""

from __future__ import annotations

import copy
import types

import pytest
import torch

from flliper.srt import formhp_gdn_state as G

#: Qwen3.8-Flash-Next text config (both NVFP4 exports, read 26.10.): 36 GDN + 12 attention layers
QWEN38_FLASH_NEXT = {
    "text_config": {
        "num_hidden_layers": 48,
        "full_attention_interval": 4,
        "layer_types": (["linear_attention"] * 3 + ["full_attention"]) * 12,
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 48,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
        "linear_conv_kernel_dim": 4,
        "mamba_ssm_dtype": "float32",
        "dtype": "bfloat16",
    }
}
MIB = 1 << 20


def _sa(**kw):
    base = dict(max_running_requests=6, chunked_prefill_size=4096, mamba_track_interval=256, disable_radix_cache=False,
                speculative_algorithm="DFLASH", speculative_num_draft_tokens=8, max_speculative_num_draft_tokens=8,
                enable_linear_replayssm_spec=True, linear_replayssm_cache_len=16, enable_mamba_extra_buffer=lambda: True,
                disable_overlap_schedule=False, enable_hierarchical_cache=True, hicache_write_policy="write_back",
                mamba_anchor_ack_release=None)
    base.update(kw)
    return types.SimpleNamespace(**base)


@pytest.fixture(autouse=True)
def _bf16_ssm(monkeypatch):
    # the profile passes --mamba-ssm-dtype bfloat16 -> the server args publish FLLIPER_MAMBA_SSM_DTYPE (formb21)
    monkeypatch.setenv("FLLIPER_MAMBA_SSM_DTYPE", "bfloat16")
    monkeypatch.delenv("FLLIPER_FORMHP_GDN_ANCHOR_TOKENS", raising=False)
    monkeypatch.delenv("FLLIPER_MAMBA_CONV_DTYPE", raising=False)
    # formhp-statecache-1029: this file pins the all-VRAM pool with elastic anchors (the Notaus path) and the 65536
    # ladder; the host-RAM placement and the 4096 start are test_formhp_statecache_1029
    monkeypatch.setenv("FLLIPER_FORMHP_STATECACHE", "0")
    monkeypatch.setenv("FLLIPER_FORMHP_KV_SMALLSTART", "0")


def test_slot_bytes_match_the_runtime_per_req_of_formb21():
    """formb21 TP0: '[auto-mamba] ... per_req=56.11 MiB'; 'ReplaySSM spec ring ... 25.14 MiB per request row'."""
    g = G.geometry_from_config(QWEN38_FLASH_NEXT, draft_tokens=8, replayssm_spec=True, ring_len=16)
    assert g.layers == 36
    assert round(g.slot_bytes / MIB, 2) == 56.11
    assert g.ssm_slot_bytes == 36 * 48 * 128 * 128 * 2
    assert round(g.spec_row_bytes / MIB, 2) == 25.14
    assert (g.ssm_dtype, g.conv_dtype) == ("bfloat16", "bfloat16")


def test_ssm_dtype_follows_the_config_without_the_env(monkeypatch):
    monkeypatch.delenv("FLLIPER_MAMBA_SSM_DTYPE", raising=False)
    g = G.geometry_from_config(QWEN38_FLASH_NEXT)
    assert g.ssm_slot_bytes == 36 * 48 * 128 * 128 * 4 and g.ssm_dtype == "float32"


def test_formb21_pool_reproduced_and_the_old_constant_was_short():
    """formb21: 38 slots = 2.08 GiB state + 0.147 GiB spec built, 0.409 GiB booked. The new post books seats x floor
    + anchors and is never below what the seats alone hold."""
    post = G.post_from_server_args(_sa(), "", 65536, cfg=QWEN38_FLASH_NEXT)
    assert post.slots_per_seat == 5  # active + 2 ping-pong + donation + pinned checkpoint (mamba_pool_floor)
    assert post.seat_slots == 30
    assert post.anchor_tokens == 4096 and post.anchors == 16
    assert post.pool_slots == 46
    assert post.state_bytes == 47 * post.geometry.slot_bytes
    assert post.spec_bytes == 7 * post.geometry.spec_row_bytes
    assert post.total_gib > 0.409 + 1.8  # the constant was short by more than formb21's 1.82 GiB
    assert "46" not in post.line() or "anchors" in post.line()


def test_anchors_follow_depth_and_spacing(monkeypatch):
    post = G.post_from_server_args(_sa(), "", 524288, cfg=QWEN38_FLASH_NEXT)
    assert post.anchors == 128
    assert post.for_context(65536).anchors == 16
    assert post.anchors_for(65537) == 17
    monkeypatch.setenv("FLLIPER_FORMHP_GDN_ANCHOR_TOKENS", "16384")
    assert G.post_from_server_args(_sa(), "", 524288, cfg=QWEN38_FLASH_NEXT).anchors == 32
    monkeypatch.delenv("FLLIPER_FORMHP_GDN_ANCHOR_TOKENS")
    assert G.post_from_server_args(_sa(disable_radix_cache=True), "", 524288, cfg=QWEN38_FLASH_NEXT).anchors == 0


def test_seats_scale_the_post_linearly():
    one = G.post_from_server_args(_sa(max_running_requests=1), "", 0, cfg=QWEN38_FLASH_NEXT)
    six = G.post_from_server_args(_sa(), "", 0, cfg=QWEN38_FLASH_NEXT)
    assert six.seat_slots == 6 * one.seat_slots
    assert six.state_bytes - one.state_bytes == 25 * one.geometry.slot_bytes


def test_no_gdn_layer_no_post():
    cfg = copy.deepcopy(QWEN38_FLASH_NEXT)
    cfg["text_config"]["layer_types"] = ["full_attention"] * 48
    assert G.post_from_server_args(_sa(), "", 65536, cfg=cfg) is None


def _plan(gdn, **kw):
    from flliper.srt import formhp_construct as fc

    return fc.solve_boot_plan(fc.BootInputs(budgets_mib=(32607, 20480, 20480), context_tokens=65536, gdn=gdn, **kw))


def test_plan_books_the_geometry_post_and_buys_fewer_host_slots(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_KV_ELASTIC", "0")
    post = G.post_from_server_args(_sa(), "", 65536, cfg=QWEN38_FLASH_NEXT)
    old = _plan(None)
    new = _plan(post)
    assert new.gdn_post is not None and new.gdn_post.context_tokens == 65536
    assert abs(new.plan.posts.gdn_spec_state_gib - post.total_gib) < 1e-12
    dgib = post.total_gib - old.plan.posts.gdn_spec_state_gib
    slot = new.inputs.geometry.slot_gib
    assert old.capacity[0] - new.capacity[0] >= int(dgib / slot)
    assert any(n.startswith(G.MARK) for n in new.notes)
    assert "MEASURED bs1 constant" in old.plan.posts.source


def test_plan_anchors_cover_the_elastic_start_stage(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP", "1")
    monkeypatch.setenv("FLLIPER_PDFLIP_GROUP", "D")
    monkeypatch.delenv("FLLIPER_FORMHP_KV_ELASTIC", raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_KV_STAGE_TOKENS", raising=False)
    post = G.post_from_server_args(_sa(), "", 524288, cfg=QWEN38_FLASH_NEXT)
    boot = _plan(post, )
    assert boot.plan.posts.context_tokens == 65536
    assert boot.gdn_post.anchors == 16


def test_runtime_pool_takes_the_plan_on_every_rank(monkeypatch):
    from flliper.srt import formhp_construct as fc

    post = G.post_from_server_args(_sa(), "", 65536, cfg=QWEN38_FLASH_NEXT)
    boot = types.SimpleNamespace(gdn_post=post)
    for role in ("host", "peer1", "peer2"):
        monkeypatch.setattr(fc, "get_process_boot", lambda r=role: (boot, r))
        assert G.host_pool_slots(types.SimpleNamespace()) == 46
    assert G.host_pool_slots(types.SimpleNamespace(is_draft_worker=True)) is None
    monkeypatch.setattr(fc, "get_process_boot", lambda: None)
    assert G.host_pool_slots(types.SimpleNamespace()) is None


# ======================================================================================================================
# (b) the elastic anchors: born at the KV ceiling, pages + slot limit follow the KV stage
# ======================================================================================================================
ARMED = {"FLLIPER_FORMHP": "1", "FLLIPER_PDFLIP_GROUP": "D"}


@pytest.fixture
def armed(monkeypatch):
    from flliper.srt import formhp_kv_elastic as ke

    for k, v in ARMED.items():
        monkeypatch.setenv(k, v)
    for k in ("FLLIPER_FORMHP_KV_ELASTIC", "FLLIPER_FORMHP_KV_STAGE_TOKENS"):
        monkeypatch.delenv(k, raising=False)
    ke.set_boot_tokens(None)
    G._BORN.clear()
    yield
    ke.set_boot_tokens(None)
    G._BORN.clear()


def _post(ctx=65536, top=524288):
    return G.post_from_server_args(_sa(), "", top, cfg=QWEN38_FLASH_NEXT).for_context(ctx)


def test_elastic_post_books_the_booked_slots_and_the_tail_conv_only():
    p = _post()
    assert p.elastic and p.pool_slots == 46 and p.top_pool_slots == 30 + 128
    assert p.conv_tail_bytes == 112 * p.geometry.conv_slot_bytes
    assert p.total_bytes == p.state_bytes + p.spec_bytes + p.conv_tail_bytes
    assert "elastic tail (112 slots up to 524288 tokens)" in p.line()
    flat = _post(524288, 524288)
    assert not flat.elastic and flat.top_pool_slots == flat.pool_slots == 158 and flat.conv_tail_bytes == 0


class _Spans:
    available = True

    def __init__(self, sizes=None):
        self.sizes = dict(sizes or {})
        self.calls = []

    def info(self, ptr):
        n = self.sizes.get(int(ptr))
        return None if n is None else types.SimpleNamespace(size=n, mapped=n, active=True)

    def set_spans(self, ptr, spans, now):
        self.calls.append((int(ptr), tuple(spans)))
        return 0


def _boot(monkeypatch, post, role="host"):
    from flliper.srt import formhp_construct as fc

    monkeypatch.setattr(fc, "get_process_boot", lambda: (types.SimpleNamespace(gdn_post=post), role))


def test_runtime_pool_is_the_ceiling_on_every_rank_and_charges_only_the_mapped(monkeypatch, armed):
    from flliper.srt.pdflip import d_seat_vram as V

    monkeypatch.setattr(V, "tms", lambda: _Spans())
    p = _post()
    for role in ("host", "peer1", "peer2"):
        _boot(monkeypatch, p, role)
        assert G.runtime_pool(types.SimpleNamespace()) == (158, 46)
    per = p.geometry.slot_bytes
    assert G.runtime_charge_bytes(p, 158, 46, per) == 46 * per + 112 * p.geometry.conv_slot_bytes
    assert G.runtime_charge_bytes(p, 158, 46, 0) == 0  # a peer holds no GDN head
    monkeypatch.setenv("FLLIPER_FORMHP_KV_ELASTIC", "0")
    assert G.runtime_pool(types.SimpleNamespace()) == (46, 46)
    monkeypatch.delenv("FLLIPER_FORMHP_KV_ELASTIC")
    no_map = _Spans()
    no_map.available = False
    monkeypatch.setattr(V, "tms", lambda: no_map)
    assert G.runtime_pool(types.SimpleNamespace()) == (46, 46)  # no span map: the pool is the booked size


def _ssm(L=3, slots=11, per=4):
    return torch.zeros(L, slots, per, dtype=torch.float32)  # 16 B per slot


def test_birth_trims_the_host_ssm_to_the_booked_slots(monkeypatch, armed):
    from flliper.srt.pdflip import d_seat_vram as V

    monkeypatch.setattr(V, "tms", lambda: _Spans())  # the image's saver has the span map (patch 3)

    p = G.GdnStatePost(G.GdnGeometry(3, 20, 16, 4, 0, "f32", "f32"), seats=2, slots_per_seat=2, anchor_tokens=100,
                       context_tokens=200, top_tokens=600)
    assert (p.pool_slots, p.top_pool_slots) == (6, 10)
    t = _ssm(slots=p.top_pool_slots + 1)
    spans = _Spans({t.data_ptr(): t.numel() * 4})
    _boot(monkeypatch, p, "peer1")
    assert G.mamba_stage_born(t, 10, spans=spans, granule=8) is t and not spans.calls  # a peer: untouched
    _boot(monkeypatch, p, "host")
    assert G.mamba_stage_born(t, 9, spans=spans, granule=8) is t and not spans.calls  # another pool size: untouched
    G.mamba_stage_born(t, 10, spans=spans, granule=8)
    ptr, plan = spans.calls[-1]
    assert ptr == t.data_ptr()
    S, sb = 11, 16
    for layer in range(3):  # slots [0, 7) of every layer have pages, nothing above
        lo = layer * S * sb
        assert any(a <= lo and lo + 7 * sb <= b for a, b in plan)
        assert not any(a < lo + 8 * sb and b > lo + 8 * sb for a, b in plan)
    assert G.born()["virtual"] == 10
    G._BORN.clear()
    with pytest.raises(RuntimeError, match="not a saver allocation"):
        G.mamba_stage_born(t, 10, spans=_Spans(), granule=8)


def _alloc(size):
    from flliper.srt.mem_cache.allocator.mamba import MambaSlotAllocator

    return MambaSlotAllocator(size, "cpu")


def test_boot_limit_hands_out_only_the_mapped_slots(monkeypatch, armed):
    from flliper.srt.pdflip import d_seat_vram as V

    monkeypatch.setattr(V, "tms", lambda: _Spans())
    p = G.GdnStatePost(G.GdnGeometry(3, 20, 16, 4, 0, "f32", "f32"), 2, 2, 100, 200, top_tokens=600)
    t = _ssm(slots=11)
    _boot(monkeypatch, p, "host")
    G.mamba_stage_born(t, 10, spans=_Spans({t.data_ptr(): t.numel() * 4}), granule=8)
    a = _alloc(10)
    pool = types.SimpleNamespace(size=10)
    assert G.mamba_boot_limit(types.SimpleNamespace(mamba_allocator=a, mamba_pool=pool)) == 6
    got = a.alloc(6)
    assert sorted(got.tolist()) == [1, 2, 3, 4, 5, 6] and a.alloc(1) is None
    assert pool._pdflip_seat_keep == 7
    # a pool of the elastic size that was NOT born trimmed is refused by name
    G._BORN.clear()
    with pytest.raises(RuntimeError, match="not born trimmed"):
        G.mamba_boot_limit(types.SimpleNamespace(mamba_allocator=_alloc(10), mamba_pool=types.SimpleNamespace(size=10)))


def _gdn_slots(post, alloc, spans, compact=None, granule=8):
    from flliper.srt.pdflip import d_seat_vram as V

    geom = V.SlotTensorGeom("gdn_temporal", 3, post.top_pool_slots + 1, 16, 3 * (post.top_pool_slots + 1) * 16)
    pool = types.SimpleNamespace(size=post.top_pool_slots)
    return G.GdnSlots(post=post, virtual=post.top_pool_slots, ptr=0xBEEF, geom=geom, granule=granule, spans=spans,
                      alloc=alloc, pool=pool, cut_tokens=[200, 400, 600], compact=compact)


def test_gdn_slots_follow_the_stage_and_compact_before_the_pages_go():
    p = G.GdnStatePost(G.GdnGeometry(3, 20, 16, 4, 0, "f32", "f32"), 2, 2, 100, 200, top_tokens=600)
    a = _alloc(10)
    a.set_phase_limit(6)
    spans = _Spans()
    calls = []

    def compact(cache, alloc, lim):  # the tree's states above lim move down (here: free the high slots)
        calls.append(lim)
        held = [s for s in range(lim + 1, 11) if bool(alloc.slot_used[s])]
        alloc.free(torch.tensor(held, dtype=torch.int64))
        return len(held), 0

    g = _gdn_slots(p, a, spans, compact)
    assert [g.slots(t) for t in (200, 400, 600)] == [6, 8, 10]
    assert g.need(400) > 0 and g.need(200) == 0 and g.need(600) > g.need(400)
    assert g.map(400) == 0 and spans.calls[-1][0] == 0xBEEF
    g.lift(400)
    assert a.phase_limit == 8 and g.pool._pdflip_seat_keep == 9
    assert sorted(a.alloc(8).tolist()) == list(range(1, 9))
    # shrink to 200: slots 7, 8 are in use -> compaction first, then the limit comes down
    a.free(torch.tensor([1, 2, 3], dtype=torch.int64))
    assert g.lower(200) is None and calls == [6] and g.last_compact == (2, 0)
    assert a.phase_limit == 6 and g.tokens == 200 and g.pool._pdflip_seat_keep == 7
    # a refused compaction holds the anchors (named), nothing changes
    g.lift(400)
    a.alloc(5)  # takes 1,2,3,7,8 -> 7, 8 in use again

    def refuse(cache, alloc, lim):
        raise RuntimeError("slot 8 pinned (lock / write-through / load-back)")

    g._compact = refuse
    why = g.lower(200)
    assert why and "pinned" in why and a.phase_limit == 8 and g.tokens == 400


def _elastic_world(monkeypatch, compact=None):
    """The executor fake of test_formhp_kv_elastic_1026 (KV boot 1000 tokens, 1 B per 10 tokens, 100 B per row and layer)
    with a GDN pool of 2 seats x 2 slots + one anchor per 1000 tokens: 5 slots at the boot stage, 7 at 3000 tokens."""
    import importlib

    kt = importlib.import_module("test_formhp_kv_elastic_1026")
    w = kt._world()
    p = G.GdnStatePost(G.GdnGeometry(3, 20, 16, 4, 0, "f32", "f32"), 2, 2, 1000, 1000, top_tokens=3000)
    a = _alloc(p.top_pool_slots)
    a.set_phase_limit(p.pool_slots)
    spans = _Spans()
    g = _gdn_slots(p, a, spans, compact, granule=16)
    g.cuts = [G.keep_for(p, p.top_pool_slots, t) for t in (1000, 2000, 3000)]
    w.ex.gdn = g
    w.ex._k_cache.clear()
    return w, g, a, spans


def ke_slots(need):
    # _world: 100 B per row and layer, 2 layers, 6 rows: the largest k whose freed bytes pay ``need``
    for k in range(6, 0, -1):
        if (6 - k) * 100 * 2 >= need:
            return k
    return None


def _free_above(cache, alloc, lim):
    held = [s for s in range(lim + 1, int(alloc.size) + 1) if bool(alloc.slot_used[s])]
    alloc.free(torch.tensor(held, dtype=torch.int64))
    return len(held), 0


def test_executor_grow_pays_kv_and_anchors_then_maps_both(monkeypatch, caplog):
    import logging

    w, g, a, spans = _elastic_world(monkeypatch)
    need_kv, need_gdn = w.ex.kv.need(3000, 1000), g.need(3000)
    assert need_gdn > 0
    k = w.ex.k_for(3000)
    assert k == ke_slots(need_kv + need_gdn) and k < ke_slots(need_kv)  # the anchors cost host slots too
    with caplog.at_level(logging.INFO):
        ch = w.ex.grow(3000)
    assert ch.k_to == k and ch.gdn_from == 5 and ch.gdn_to == 7 and ch.gdn_mib > 0
    assert a.phase_limit is None  # the ceiling: every slot handed out
    assert spans.calls and spans.calls[-1][0] == 0xBEEF
    assert any("gdn_slots=5->7" in r.getMessage() for r in caplog.records)


def test_executor_shrink_compacts_and_returns_the_slots(monkeypatch, caplog):
    import logging

    w, g, a, spans = _elastic_world(monkeypatch, _free_above)
    w.ex.grow(3000)
    a.alloc(7)  # slots 1..7 in use (running requests + anchors)
    a.free(torch.tensor([1, 2, 3], dtype=torch.int64))
    with caplog.at_level(logging.INFO):
        ch = w.ex.shrink(1000)
    assert ch.gdn_from == 7 and ch.gdn_to == 5 and ch.gdn_moved == 2 and ch.gdn_mib < 0
    assert a.phase_limit == 5 and ch.k_to == 6  # every row back: the KV and the anchors returned their bytes
    assert any("gdn_compact=moved:2,evicted:0" in r.getMessage() for r in caplog.records)


def test_executor_shrink_with_held_anchors_keeps_their_slots_paid(monkeypatch):
    def refuse(cache, alloc, lim):
        raise RuntimeError("no free slot below 5 for un-backed state(s) [7]")

    w, g, a, spans = _elastic_world(monkeypatch, refuse)
    w.ex.grow(3000)
    a.alloc(7)
    ch = w.ex.shrink(1000)
    assert ch.gdn_to == 7 and "gdn held at 7 slots" in ch.note and w.ex.counters["gdn_held"] == 1
    # the KV went back, the anchors keep their pages: the host gets back only the rows the KV freed
    assert ch.k_to == ke_slots(g.need(3000)) and ch.k_to < 6
    assert a.phase_limit is None and g.tokens == 3000


def test_scheduler_tick_binds_the_tree_and_names_the_gdn_stages(monkeypatch, caplog):
    import logging

    from flliper.srt import formhp_kv_elastic as ke
    from flliper.srt.pdflip import d_seat_vram as V

    w, g, a, spans = _elastic_world(monkeypatch)
    ke.install(w.ex)
    monkeypatch.setattr(V, "_engage_kv_cap", lambda alloc, tokens, page: tokens)
    monkeypatch.setattr(V, "max_live_page", lambda alloc: 0)
    monkeypatch.setattr(ke, "resolved_stage_tokens", lambda env=None: (1000, 2000, 3000))
    mk = lambda i, n: types.SimpleNamespace(rid=f"r{i}", origin_input_ids=[0] * n, output_ids=[])
    tree = object()
    s = types.SimpleNamespace(
        running_batch=types.SimpleNamespace(reqs=[], batch_is_full=True), waiting_queue=[mk(1, 1500)], chunked_req=None,
        server_args=types.SimpleNamespace(max_running_requests=6, chunked_prefill_size=0, speculative_algorithm=None),
        token_to_kv_pool_allocator=object(), page_size=1, tree_cache=tree)
    try:
        with caplog.at_level(logging.INFO):
            st = ke.scheduler_tick(s)
    finally:
        ke.install(None)
    assert g.cache is tree and st.changed and w.ex.tokens == 2000 and g.slots(g.tokens) == 6 and a.phase_limit == 6
    assert any("gdn=1000:5,2000:6,3000:7 slots per stage" in r.getMessage() for r in caplog.records)
