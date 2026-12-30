# SPDX-License-Identifier: Apache-2.0
"""v100-1224 (FORMHP-DRAFT-CELLS): the DFlash draft's K/V cells are int8 codes with an FP16 scale per 64 values (srt/formhp_draft_cells.py), in the start Qwen has. With the real runner's method, the real
pool, the real plan and its ledger, the worker's writers, the draft's own layer over the real backend, the ways that move, park, scrub and store rows."""
from __future__ import annotations

import os
from types import SimpleNamespace

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest
import torch

from flliper.jit_kernel import draft_window as dw
from flliper.srt import formhp_draft_cells as dc
from flliper.srt import formhp_kvint8 as ki
from flliper.srt.environ import envs
from flliper.srt.layers.attention import draft_window_attn as dwa
from flliper.srt.model_executor import pool_configurator as pc
from flliper.srt.model_executor.forward_batch_info import ForwardMode
from flliper.srt.model_executor.model_runner import ModelRunner
from flliper.test.ci.ci_register import register_cpu_ci
from flliper.test.triton_interpret import interpreted_kernels

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

GEO, HEADS, LAYERS, GIB, W = (8, 128, 128), 32, 5, 1 << 30, 2048                                     # the Qwen's draft: 32 query heads over 8 K/V heads of 128, five layers
KV, HD, ROW = 8, 128, 1056
ROWS = 32897 + 64                                                                                     # start 16g: "32897 draft slots" and the pool's padding page


class Spec:
    def __init__(self, dflash=True):
        self.dflash = dflash

    def is_dflash_family(self):
        return self.dflash

    def is_dflash(self):
        return self.dflash


@pytest.fixture(autouse=True)
def formhp(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP", "1")
    monkeypatch.setenv(pc.DFLASH_WINDOW_POOL_ENV, "1")
    monkeypatch.delenv(dc.ENV, raising=False)
    monkeypatch.setattr(ki, "_ARGS", dict(ki._ARGS))
    monkeypatch.setattr(dc, "_PLANNED", {"cells": None})


def args(kv="int8_g64", **more):
    return SimpleNamespace(**{**dict(speculative_draft_window_size=W, page_size=64, speculative_num_draft_tokens=8, max_running_requests=8, chunked_prefill_size=16384, kv_cache_dtype=kv,
                                     max_total_tokens=2097152, weightless_kv_worker_cache_dtype=None, speculative_draft_attention_backend="flashinfer", speculative_draft_placement="solo",
                                     enable_page_major_kv_layout=False), **more})


def runner(draft, kv="int8_g64", dflash=True, heads=HEADS, **more):
    mc = SimpleNamespace(hf_config=SimpleNamespace(architectures=["DFlash2DraftModel"]), num_attention_heads=heads, head_dim=HD, v_head_dim=HD, get_total_num_kv_heads=lambda: KV)
    r = SimpleNamespace(is_draft_worker=draft, spec_algorithm=Spec(dflash), server_args=args(kv, **more), page_size=64, tp_rank=0, dtype=torch.bfloat16, model=None, is_weightless_worker=False,
                        model_config=mc, dflash_family_draft_num_layers=LAYERS, dflash_family_draft_kv_geometry=GEO, dflash_family_draft_heads=heads, _is_solo_draft_kv_host=lambda: True)
    r._record_kv_cache_dtype = lambda v: None
    return r


def cells(r, monkeypatch):
    monkeypatch.setattr(ki, "check_arg_applies", lambda *a, **k: True)                               # (it asks for the target's sparse profile)
    ModelRunner.configure_kv_cache_dtype(r)
    return r.kv_cache_dtype


def pool_of(monkeypatch, rows=256, layers=LAYERS, **kw):
    r = runner(True)
    cells(r, monkeypatch)
    return dc.make_pool(r, rows - 64, page_size=64, layer_num=layers, device="cpu", enable_memory_saver=False, **kw)


def attn(layer):
    return SimpleNamespace(layer_id=layer, k_scale=None, v_scale=None)


def fill(pool, layer, at, k, v):
    """The cells as formhp_kvint8's torch recipe packs them (the kernel, interpreted, takes a minute for a window)."""
    pool.k_buffer[layer][at], pool.v_buffer[layer][at] = ki.quantize_rows(k).view(-1, 1, ROW), ki.quantize_rows(v).view(-1, 1, ROW)


# ------------------------------------------------------------------------------------------------------------------------------ the format
@pytest.mark.parametrize("kv", ["int8_g64", "fp8_e4m3", "bf16"])
def test_the_draft_has_int8_cells_whatever_the_server_has(monkeypatch, caplog, kv):
    d, t = runner(True, kv), runner(False, kv)
    base = torch.bfloat16 if kv == "bf16" else torch.float8_e4m3fn
    with caplog.at_level("INFO"):
        assert cells(d, monkeypatch) is torch.float8_e4m3fn and d.draft_kv_cells == dc.INT8           # (what else asks the runner for a dtype goes by FP8, as beside the target's int8 pool)
        assert "the draft's K/V cells are int8_g64" in caplog.text
    assert cells(t, monkeypatch) is base and not hasattr(t, "draft_kv_cells")
    m = runner(True, kv, dflash=False)                                                                # an MTP head has cells of its own rule
    assert cells(m, monkeypatch) is base and m.draft_kv_cells != dc.INT8 and dc.make_pool(m, 64) is None and dc.make_pool(t, 64) is None
    monkeypatch.setenv(dc.ENV, "fp8_e4m3")
    assert cells(runner(True, kv), monkeypatch) is torch.float8_e4m3fn
    d = runner(True, kv)
    cells(d, monkeypatch)
    assert d.draft_kv_cells == "fp8_e4m3" and dc.make_pool(d, 64) is None, "the cells and the pool of before"
    monkeypatch.delenv(dc.ENV)
    monkeypatch.setenv("FLLIPER_FORMHP", "0")
    assert dc.spec_of_draft(runner(True, kv), "fp8_e4m3") == "fp8_e4m3"


@pytest.mark.parametrize("why, r", [("24 heads over 8", dict(heads=24)), ("no window", dict(speculative_draft_window_size=None)), ("16 draft rows", dict(speculative_num_draft_tokens=16)),
                                    ("page-major", dict(enable_page_major_kv_layout=True))])
def test_a_draft_the_reader_is_not_made_for(monkeypatch, caplog, why, r):
    with caplog.at_level("INFO"):
        d = runner(True, **r)
        assert cells(d, monkeypatch) is torch.float8_e4m3fn and d.draft_kv_cells == "fp8_e4m3" and why in caplog.text, "named, not silent"
    assert pc.formhp_solo_draft_cell_bytes(SimpleNamespace(**{**vars(runner(False, **r)), "kv_cache_dtype": torch.float8_e4m3fn})) == LAYERS * 2048, "and priced as what it gets"
    monkeypatch.setenv(dc.ENV, "int8_g64")
    with pytest.raises(ValueError, match=why):
        cells(runner(True, **r), monkeypatch)
    with pytest.raises(ValueError, match=why):
        pc.formhp_plan_draft_kv_gib(runner(False, **r))


@pytest.mark.parametrize("word", ["bf16", "int4", "int8_g16"])
def test_a_word_that_is_no_format_ends_the_start(monkeypatch, word):
    monkeypatch.setenv(dc.ENV, word)
    with pytest.raises(ValueError, match="FLLIPER_FORMHP_DRAFT_CELLS"):
        cells(runner(True), monkeypatch)
    with pytest.raises(ValueError):
        pc.formhp_plan_draft_kv_gib(runner(False))


def test_the_switch_is_registered_and_empty():
    assert envs.FLLIPER_FORMHP_DRAFT_CELLS.name == dc.ENV and envs.FLLIPER_FORMHP_DRAFT_CELLS.get() == ""


# ------------------------------------------------------------------------------------------------------------------------------ what it takes, and what is booked
@pytest.mark.parametrize("want, cell", [("", 2 * ROW), ("fp8_e4m3", 2048)])
def test_what_the_pool_takes_is_what_was_booked(monkeypatch, want, cell):
    """The plan before the cells' dtype is set, the budget behind it, and the bytes of the real pool -- in the start's own words."""
    from flliper.srt.mem_cache.memory_pool import MHATokenToKVPool

    monkeypatch.setenv(dc.ENV, want)
    target = runner(False)
    planned = pc.formhp_plan_draft_kv_gib(target)                                                      # (no kv_cache_dtype yet: the plan runs before the weights)
    assert planned * GIB == pytest.approx(ROWS * LAYERS * cell)
    assert planned * 1024 == pytest.approx({2 * ROW: 331.95, 2048: 321.88}[cell], abs=0.02)
    cells(target, monkeypatch)
    each = pc.formhp_solo_draft_cell_bytes(target)
    _c, reserve = pc.apply_window_pool_draft_charge(target, 13440, 13440 + each)
    assert reserve == pytest.approx(planned * GIB)
    d, few = runner(True), 256                                                                         # the pool's rows count, not how many a test makes
    dtype, kw = cells(d, monkeypatch), dict(page_size=64, layer_num=LAYERS, device="cpu", enable_memory_saver=False)
    pool = dc.make_pool(d, few - 64, **kw) or MHATokenToKVPool(few - 64, dtype=dtype, head_num=KV, head_dim=HD, **kw)
    held = sum(t.numel() * t.element_size() for t in list(pool.k_buffer) + list(pool.v_buffer))
    assert held / few * ROWS == pytest.approx(planned * GIB)


def torch_form(q, k_own, v_own, k_pool, v_pool, tab, li, le, *, width, window_left, scale, parts, room, causal):
    """The kernel's place on a machine without a card."""
    return dw.reference(q, k_own, v_own, k_pool, v_pool, tab, li, le, width=width, window_left=window_left, scale=scale, causal=causal, dtype=torch.float32)[0].to(torch.bfloat16)


def a_card(monkeypatch, fault=None):
    """A card that does it right -- or the one thing it does wrong."""
    store = ki.quant_store_committed

    def writer(k, v, k_bufs, v_bufs, loc, took, *a, **kw):
        store(k * (1.05 if fault == "writer" else 1.0), v, k_bufs, v_bufs, loc, took + (1 if fault == "spill" else 0) * (took < 8), *a, **kw)

    def kernel(*a, **kw):
        if fault == "build":
            raise RuntimeError("Failed to compile draft_window")
        return torch_form(*a, **kw) * (1.1 if fault == "reader" else 1.0)

    monkeypatch.setattr(dw, "attend", kernel)
    monkeypatch.setattr(ki, "quant_store_committed", writer)
    monkeypatch.setattr(dw, "unfit_card", lambda device: "compute capability 7.x" if fault == "card" else None)


FAULTS = [("reader", "attention is off by"), ("writer", "more than one step off"), ("spill", "not accepted"), ("card", "compute capability 7.x"), ("build", "Failed to compile draft_window")]


def solo_host(monkeypatch):
    """The draft's runner as the solo host has it, the class's own methods, the server's defaults for what the start does not say."""
    from flliper.test.rest_of import RestOf

    class Runner(RestOf):
        REAL = "flliper.srt.model_executor.model_runner:ModelRunner"

    class Args(SimpleNamespace):
        def __getattr__(self, name):
            from flliper.srt.server_args import ServerArgs

            if name.startswith("__") or name not in ServerArgs.__dataclass_fields__:
                raise AttributeError(name)
            return ServerArgs.__dataclass_fields__[name].default

    r = Runner()
    vars(r).update({**vars(runner(True)), "max_running_requests": 8, "max_total_num_tokens": 192, "device": "cpu", "is_draft_solo_host": True, "is_draft_pool_worker": True, "is_hybrid_swa": False,
                    "req_to_token_pool": SimpleNamespace(req_to_token=torch.zeros((9, W + 8), dtype=torch.int32), size=8), "token_to_kv_pool_allocator": object(), "is_hybrid_swa_compress": False,
                    "mambaish_config": None, "use_mla_backend": False, "enable_hisparse": False, "dcp_size": 1, "num_effective_layers": LAYERS, "start_layer": 0, "end_layer": LAYERS,
                    "post_capture_kv_active": False, "dllm_config": None, "sliding_window_size": None, "is_multimodal": False})
    from flliper.srt.speculative.spec_info import SpeculativeAlgorithm

    r.spec_algorithm = SpeculativeAlgorithm.DFLASH
    r.server_args = Args(**vars(r.server_args), speculative_algorithm="DFLASH", attention_backend="flashinfer", disaggregation_mode="null", enable_memory_saver=False)
    vars(r.model_config).update(context_len=1 << 20, is_multimodal=False, is_encoder_decoder=False)
    cells(r, monkeypatch)
    r._init_pools()
    return r


@pytest.mark.parametrize("want", ["", "fp8_e4m3"])
def test_the_runners_own_way_to_its_pool(monkeypatch, want):
    """ModelRunner._init_pools as the draft's runner on the solo host runs it: the pool the switch asks for, of the plan's size, under the draft's layers; and with the cells of before the stock pool."""
    from flliper.srt.mem_cache.memory_pool import MHATokenToKVPool

    monkeypatch.setenv(dc.ENV, want)
    a_card(monkeypatch)
    r = solo_host(monkeypatch)
    pool = r.token_to_kv_pool
    assert (dwa.of(r) is not None) == (want == "") and (want != "" or dwa.serving(r).pool is pool)
    assert isinstance(pool, MHATokenToKVPool) and len(pool.k_buffer) == LAYERS and pool.k_buffer[0].shape == ((256, 1, ROW) if want == "" else (256, KV, HD))
    held = sum(t.numel() * t.element_size() for t in list(pool.k_buffer) + list(pool.v_buffer))
    assert held / 256 * ROWS == pytest.approx(pc.formhp_plan_draft_kv_gib(runner(False)) * GIB)
    assert (dc.tag(pool) == dc.INT8) == (want == "")


@pytest.mark.parametrize("fault, says", FAULTS)
def test_a_card_that_does_not_do_it_right_starts_with_the_cells_of_before(monkeypatch, caplog, fault, says):
    """The start goes on, loudly: raw FP8 cells in the stock pool, FlashInfer's attention, the plan's word taken back."""
    from flliper.srt import formhp_plan as fp

    a_card(monkeypatch, fault)
    with caplog.at_level("INFO"):
        try:
            r = solo_host(monkeypatch)
        except RuntimeError as exc:
            raise AssertionError(f"the start ended: {exc}") from exc
    pool = r.token_to_kv_pool
    assert pool.k_buffer[0].shape == (256, KV, HD) and pool.dtype == torch.float8_e4m3fn and dc.tag(pool) == ""
    assert r.draft_kv_cells == dc.FP8 == dc.planned() and fp.draft_index_list_less_mib() == 0
    assert dwa.of(r) is None and dwa.serving(r) is None
    (line,) = [x for x in caplog.records if "FALLBACK" in x.getMessage()]
    assert line.levelname == "ERROR" and says in line.getMessage() and "FORMHP-DRAFT-CELLS" in line.getMessage()


@pytest.mark.parametrize("fault, says", FAULTS)
def test_who_insists_on_int8_gets_no_other_start(monkeypatch, fault, says):
    monkeypatch.setenv(dc.ENV, dc.INT8)
    a_card(monkeypatch, fault)
    with pytest.raises(RuntimeError, match=f"{says}.*FLLIPER_FORMHP_DRAFT_CELLS=fp8_e4m3"):
        solo_host(monkeypatch)


def test_the_plan_shows_it_as_a_post_and_books_no_index_list_for_it(monkeypatch):
    """The post of its own the boot prints (FORMHP-PLAN post dflash2_draft_kv_gib) and the ledger books at 'pools-draft'; and the 256 MiB of FlashInfer's index list, which this draft does not have."""
    import importlib.util

    from flliper.srt import formhp_plan as fp
    from flliper.srt import formhp_vram_ledger as vl

    p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "test_formhp_hostplan_1026.py")
    spec = importlib.util.spec_from_file_location("hostplan", p)
    hp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(hp)
    monkeypatch.setattr(fp, "plan_seats", lambda: 8)
    plans, graph = {}, {}
    for want in ("fp8_e4m3", ""):
        monkeypatch.setenv(dc.ENV, want)
        gib = pc.formhp_plan_draft_kv_gib(runner(False))                                              # as formhp_construct asks, before the posts are added up
        plans[want], graph[want] = hp._boot(draft_kv_gib=gib), fp.host_post_pool_items_mib()["draft verify graph"]
        for name, size in (("drafter[dflash2] window-pool KV", {"": 331.95, "fp8_e4m3": 321.88}[want]), ("runtime: draft verify graph", {"": 40, "fp8_e4m3": 256}[want])):
            e = {x.name: x for x in vl.entries_for_card(plans[want], 0)}[name]
            assert e.mib == pytest.approx(size, abs=0.2), name
    a, b = plans["fp8_e4m3"].plan, plans[""].plan
    assert graph == {"fp8_e4m3": 256, "": 40}
    assert (a.posts.host_runtime_gib - b.posts.host_runtime_gib) * 1024 == pytest.approx(216, abs=0.01), "the lump the list was measured in"
    assert (a.fixed_gib[0] - b.fixed_gib[0]) * 1024 == pytest.approx(216 - 10.07, abs=2)


def test_nobody_asked_means_the_index_list_is_booked():
    from flliper.srt import formhp_plan as fp

    assert dc.planned() is None and fp.draft_verify_graph_mib(8) == 256 and fp.draft_index_list_less_mib() == 0
    pc.formhp_plan_draft_kv_gib(runner(False, dflash=False))
    assert dc.planned() is None and fp.draft_verify_graph_mib(8) == 256, "another model's draft"


# ------------------------------------------------------------------------------------------------------------------------------ the writers
@pytest.mark.parametrize("interpreted", [False, True])
def test_a_rounds_accepted_rows_in_every_layer(monkeypatch, interpreted):
    """What the worker calls each round, by the kernel and by torch: the first rows of each session, in every layer, as formhp_kvint8 packs them; nothing else is touched."""
    import contextlib

    from flliper.srt.mem_cache import memory_pool as mp

    g = torch.Generator().manual_seed(3)
    k, v = ((torch.randn((LAYERS, 24 + more, KV, HD), generator=g) * s).to(torch.bfloat16)[:, :24] for s, more in ((3.0, 0), (40.0, 9)))      # V: the front of a larger workspace
    v[:, :, 2, :64] = 0
    loc, took = (torch.randperm(180, generator=g)[:24] + 1).view(3, 8), torch.tensor([8, 0, 3], dtype=torch.int32)
    with interpreted_kernels() if interpreted else contextlib.nullcontext():
        monkeypatch.setattr(mp, "_is_cuda", True)                                                     # the way of a card, on the CPU
        for how in ("all layers", "layer by layer"):
            pool = pool_of(monkeypatch)
            for b in pool.k_buffer + pool.v_buffer:
                b.fill_(9)
            layers = [attn(i) for i in range(LAYERS)]
            if how == "all layers":
                assert pool.set_kv_buffer_prefix_valid_layers(layers, loc, took, k, v) is True
            else:
                monkeypatch.setenv(mp.XKV_LAYERS_ENV, "0")
                assert pool.set_kv_buffer_prefix_valid_layers(layers, loc, took, k, v) is False, "the caller writes layer by layer"
                for i, a in enumerate(layers):
                    pool.set_kv_buffer_prefix_valid(a, loc, took, k[i], v[i], None, None)
            rows = [s * 8 + c for s in range(3) for c in range(int(took[s]))]
            for bufs, x in ((pool.k_buffer, k), (pool.v_buffer, v)):
                for i, b in enumerate(bufs):
                    want = torch.full((256, ROW), 9, dtype=torch.uint8)
                    want[loc.reshape(-1)[rows]] = ki.quantize_rows(x[i][rows])
                    assert torch.equal(b.view(256, ROW), want), (how, i)


def test_a_prompts_rows_go_the_targets_way_and_the_hybrid_scale_is_not_asked(monkeypatch):
    pool, g = pool_of(monkeypatch), torch.Generator().manual_seed(4)
    k, v = torch.randn((40, KV, HD), generator=g).to(torch.bfloat16), torch.randn((40, KV, HD), generator=g).to(torch.bfloat16)
    at = torch.randperm(180, generator=g)[:40] + 1
    pool.set_kv_buffer(attn(2), at, k, v, 1.0, 1.0)
    assert torch.equal(pool.k_buffer[2].view(-1, ROW)[at], ki.quantize_rows(k)) and torch.equal(pool.v_buffer[2].view(-1, ROW)[at], ki.quantize_rows(v))
    back = ki.dequantize_rows(pool.k_buffer[2][at], KV, HD)
    step = k.float().abs().reshape(40, KV, 2, 64).amax(-1).repeat_interleave(64, -1).reshape(40, KV, HD) / 127
    assert bool(((back - k.float()).abs() <= step * 0.51).all()) and pool.get_key_buffer(2) is pool.k_buffer[2]


def test_the_kernel_is_told_where_the_pool_ends(monkeypatch):
    """A slot past the pool's rows stops the kernel, not the neighbour's cells (the bound every masked writer of the pools has; the interpreter has no asserts, so what it is told is looked at)."""
    import inspect

    from flliper.kernels.ops.kvcache import int8_rows

    told, pool = [], pool_of(monkeypatch)
    monkeypatch.setenv("TRITON_INTERPRET", "1")
    monkeypatch.setattr(ki, "_kernels", lambda: SimpleNamespace(quant_store_committed={(2 * LAYERS, 8, KV): lambda *a, **k: told.append((a, k))}))
    k = torch.zeros((LAYERS, 16, KV, HD), dtype=torch.bfloat16)
    for off in ("0", "1"):
        monkeypatch.setenv("FLLIPER_DISABLE_KV_MASKED_BOUND_CHECK", off)
        assert pool.set_kv_buffer_prefix_valid_layers([attn(i) for i in range(LAYERS)], torch.ones((2, 8), dtype=torch.int64), torch.tensor([8, 8]), k, k)
    assert [(a[14], kw["debug"]) for a, kw in told] == [(256, True), (256, False)] and "tl.device_assert((slot >= 0) & (slot < bound)" in inspect.getsource(int8_rows)
    off_k, off_v = told[0][0][6], told[0][0][7]
    assert [int(pool.k_buffer[0].data_ptr() + d) for d in off_k] == [b.data_ptr() for b in pool.k_buffer] and [int(pool.v_buffer[0].data_ptr() + d) for d in off_v] == [b.data_ptr() for b in pool.v_buffer]


# ------------------------------------------------------------------------------------------------------------------------------ the draft's own layer, over the real backend
def of_its_own(call, *a, **kw):
    """The backend below has nothing of FlashInfer's: a way that still reaches for it is what these tests look for, not a gap of the stand-in."""
    try:
        return call(*a, **kw)
    except Exception as exc:  # noqa: BLE001
        raise AssertionError(f"the draft with int8 cells still goes FlashInfer's way: {type(exc).__name__}: {exc}") from exc


def test_the_drafts_layer_reads_the_pool_through_the_real_backend(monkeypatch):
    """The model's own attention module, the pool the runner makes, the backend the runner has: a round's rows of three sessions over their cells -- against the attention written down over the cells before
    they were packed. The kernel itself is test_v100_draft_window_1224's; in its place here stands its torch form, with what the backend hands it."""
    from flliper.srt.layers.attention.flashinfer_backend import FlashInferAttnBackend
    from flliper.srt.layers.radix_attention import AttentionType, RadixAttention
    from flliper.srt.model_executor.forward_context import ForwardContext, forward_context

    pool, g = pool_of(monkeypatch, rows=4096 + 64, layers=2), torch.Generator().manual_seed(5)
    lens, table = [W, 700, 0], torch.zeros((9, W + 8), dtype=torch.int32)
    k, v = torch.randn((4160, KV, HD), generator=g).to(torch.bfloat16), torch.randn((4160, KV, HD), generator=g).to(torch.bfloat16)
    fill(pool, 1, torch.arange(4160), k, v)
    order = torch.randperm(4000, generator=g).int() + 1
    lines = torch.tensor([4, 2, 7])
    for i, n in enumerate(lens):
        table[lines[i], :n] = order[i * 1000: i * 1000 + n]
    table[2, 5:9] = 0                                                                                 # positions whose cells the pool gave away
    seen = {}

    def kernel(q, k_own, v_own, k_pool, v_pool, tab, li, le, *, width, window_left, scale, parts, room, causal):
        seen.update(width=width, left=window_left, parts=parts, causal=causal, pool=k_pool)
        return dw.reference(q, k_own, v_own, k_pool, v_pool, tab, li, le, width=width, window_left=window_left, scale=scale, causal=causal, dtype=torch.float32)[0].to(torch.bfloat16)

    monkeypatch.setattr(dw, "attend", kernel)
    monkeypatch.setattr(dw, "unfit_card", lambda device: None)
    r = runner(True)
    cells(r, monkeypatch)
    r.token_to_kv_pool, r.req_to_token_pool = pool, SimpleNamespace(req_to_token=table)
    b = FlashInferAttnBackend.__new__(FlashInferAttnBackend)
    b.token_to_kv_pool, b._draft_window = pool, dwa.of(r)
    assert b._draft_window is not None and dwa.serving(r) is b._draft_window and dwa.of(r) is b._draft_window, "one a runner"
    assert b._draft_window.off_by <= dwa.TOLERANCE
    of_its_own(b.init_cuda_graph_state, 8, 64)
    assert b.cuda_graph_kv_indices == [], "no list of indices, 64 rows x a million of context"
    layer = RadixAttention(num_heads=HEADS, head_dim=HD, scaling=HD ** -0.5, num_kv_heads=KV, layer_id=1, sliding_window_size=W - 1, attn_type=AttentionType.ENCODER_ONLY)
    q, k_own, v_own = (torch.randn((24, h * HD), generator=g).to(torch.bfloat16) for h in (HEADS, KV, KV))
    fb = SimpleNamespace(forward_mode=ForwardMode.TARGET_VERIFY, req_pool_indices=lines, seq_lens=torch.tensor(lens, dtype=torch.int32), out_cache_loc=torch.full((24,), 3), batch_size=3)
    before = pool.k_buffer[1].clone()
    of_its_own(b.init_forward_metadata_out_graph, fb, in_capture=True)
    of_its_own(b.init_forward_metadata, fb)
    with forward_context(ForwardContext(attn_backend=b)):
        out = of_its_own(layer, q, k_own, v_own, fb)
    assert out.shape == (24, HEADS * HD) and out.dtype == torch.bfloat16
    assert seen["width"] == W and seen["left"] == W - 1 and seen["causal"] is False and seen["parts"] == b._draft_window.parts(3) and seen["pool"] is pool.k_buffer[1]
    assert torch.equal(pool.k_buffer[1], before), "the block's own rows do not go into the pool"
    for i, n in enumerate(lens):                                                                      # over the cells as they were: int8 with a scale is close
        at = table[lines[i], :n].long()
        keep = at > 0
        kk, vv = (torch.cat((x[at[keep]].float(), o.view(24, KV, HD)[i * 8: i * 8 + 8].float())) for x, o in ((k, k_own), (v, v_own)))
        pos = torch.cat((torch.arange(n)[keep], torch.arange(n, n + 8)))
        qq = q.view(24, HEADS, HD)[i * 8: i * 8 + 8].float()
        score = torch.einsum("rhd,chd->rhc", qq, kk.repeat_interleave(4, 1)) * HD ** -0.5
        score = score.masked_fill((pos[None] < n + torch.arange(8)[:, None] - (W - 1))[:, None], float("-inf"))
        want = torch.einsum("rhc,chd->rhd", score.softmax(-1), vv.repeat_interleave(4, 1))
        d = (out.view(24, HEADS, HD)[i * 8: i * 8 + 8].float() - want).abs().max()
        assert float(d) < 0.03, (i, float(d))
    with pytest.raises(RuntimeError, match="only"):
        b.forward_extend(q, k_own, v_own, layer, SimpleNamespace(forward_mode=ForwardMode.EXTEND))
    with pytest.raises(Exception) as e:
        b.forward_extend(q.repeat(3, 1), k_own.repeat(3, 1), v_own.repeat(3, 1), layer, fb)
    assert "room for 8 sessions" in str(e.value)


def test_the_real_backend_is_built_without_anything_of_flashinfers(monkeypatch):
    """FlashInferAttnBackend.__init__ for that runner, as the start calls it: no wrapper (8 MiB each on the card and pinned on the host), no plan, no index list, no counts of positions without a cell."""
    from flliper.srt.layers.attention import flashinfer_backend as fb
    from flliper.srt.runtime_context import get_context, get_parallel

    monkeypatch.setenv("FLLIPER_DFLASH_WINDOW_HOLE_MASK", "1")
    monkeypatch.setenv("FLLIPER_FLASHINFER_WORKSPACE_SIZE", str(1 << 20))
    a_card(monkeypatch)
    for name in ("BatchDecodeWithPagedKVCacheWrapper", "BatchPrefillWithPagedKVCacheWrapper", "BatchPrefillWithRaggedKVCacheWrapper"):
        monkeypatch.setattr(fb, name, lambda *a, _n=name, **k: pytest.fail(f"{_n} made for a draft it does not serve"), raising=False)
    r, sa = solo_host(monkeypatch), get_context().override_server_args()
    sa.install()
    try:
        with get_parallel().override(tp_size=1, tp_rank=0, attn_tp_size=1, attn_tp_rank=0, attn_dcp_size=1, attn_dcp_rank=0, attn_cp_size=1):
            b = of_its_own(fb.FlashInferAttnBackend, r)
    finally:
        sa.restore()
    assert b._draft_window is dwa.serving(r) is not None and b._dflash_window_hole_tok is None and b.prefill_wrapper_ragged is None
    assert b.prefill_wrappers_paged == b.prefill_wrappers_verify == b.decode_wrappers == []
    of_its_own(b.init_cuda_graph_state, 8, 64)
    assert b.cuda_graph_kv_indices == [] and b.get_cuda_graph_seq_len_fill_value() == 1


@pytest.mark.parametrize("fault, says", FAULTS)
def test_a_pool_nobody_checked_is_checked_by_the_backend(monkeypatch, fault, says):
    """A runner whose pool was made another way: too late for other cells, so this ends the start."""
    a_card(monkeypatch, fault)
    r = runner(True)
    cells(r, monkeypatch)
    r.token_to_kv_pool, r.req_to_token_pool = dc.make_pool(r, 64, page_size=64, layer_num=1, device="cpu", enable_memory_saver=False), SimpleNamespace(req_to_token=torch.zeros((2, 8), dtype=torch.int32))
    with pytest.raises(RuntimeError, match=f"{says}.*FLLIPER_FORMHP_DRAFT_CELLS=fp8_e4m3"):
        dwa.of(r)
    assert dwa.serving(r) is None


def test_a_check_is_good_for_one_pool(monkeypatch):
    """Checked before the pool is made; the pool that comes next is taken without another check, a third one is not."""
    a_card(monkeypatch)
    seen, plain = [], dwa.DraftWindow.selftest
    monkeypatch.setattr(dwa.DraftWindow, "selftest", lambda self: seen.append(1) or plain(self))
    r = runner(True)
    cells(r, monkeypatch)
    dc.settle(r, "cpu")
    r.req_to_token_pool = SimpleNamespace(req_to_token=torch.zeros((2, 8), dtype=torch.int32))
    make = lambda: dc.make_pool(r, 64, page_size=64, layer_num=1, device="cpu", enable_memory_saver=False)  # noqa: E731
    r.token_to_kv_pool = make()
    w = dwa.of(r)
    assert w.pool is r.token_to_kv_pool and dwa.of(r) is w and len(seen) == 1
    r.token_to_kv_pool = make()
    assert dwa.of(r) is not w and dwa.of(r).pool is r.token_to_kv_pool and len(seen) == 2


def test_no_other_runner_gets_it(monkeypatch):
    t, d = runner(False), runner(True)
    cells(t, monkeypatch)
    d.draft_kv_cells = "fp8_e4m3"
    for r in (t, d, SimpleNamespace(is_draft_worker=True)):
        r.token_to_kv_pool = SimpleNamespace()
        assert dwa.of(r) is None and dwa.serving(r) is None
    assert dwa.serving(None) is None


def test_it_is_made_for_the_rounds_the_server_has():
    """Not for the request rows of the pool, thousands on some servers: the room for the parts grows with the sessions."""
    assert dwa.sessions_of(runner(True)) == 8 and dwa.sessions_of(runner(True, max_running_requests=6, cuda_graph_bs_decode=[1, 2, 4, 12])) == 12
    assert dwa.sessions_of(runner(True, max_running_requests=None)) == 1


def test_its_room_and_its_parts(monkeypatch):
    w = dwa.DraftWindow(SimpleNamespace(token_to_kv_pool=pool_of(monkeypatch)), dc.shape_of(runner(True)), 8, torch.device("cpu"))
    parts = [w.parts(s) for s in range(1, 9)]
    assert all(1 <= p <= dw.MOST_PARTS for p in parts) and parts == sorted(parts, reverse=True)
    assert all(w.room.lse.shape[0] >= s * p * KV // 2 for s, p in enumerate(parts, 1)) and w.room.count.numel() == 32 and w.bytes() < 8 << 20


# ------------------------------------------------------------------------------------------------------------------------------ the worker's questions, the recorded round
def test_the_worker_plans_nothing_and_counts_no_holes(monkeypatch):
    from flliper.srt.speculative.dflash_worker_v2 import DFlashWorkerV2

    w = DFlashWorkerV2.__new__(DFlashWorkerV2)
    r = SimpleNamespace(_draft_window=None, attn_backend=None, tp_size=1)
    w.__dict__.update(draft_model_runner=r, _window_hole_mask=True, _solo_is_shadow=False, _spec_solo_active=False, _need_mamba_verify_commit=False,
                      _target_worker=SimpleNamespace(model_runner=SimpleNamespace(mambaish_config=None, attn_backend=None)))
    made = []

    class Draft:
        def init_attention_backends(self):
            made.append(1)
            r._draft_window = object()

    w._draft_worker = Draft()
    assert w._draft_window_attn() is None
    w.init_attention_backends()
    assert made == [1] and w._draft_window_attn() is r._draft_window and w._window_hole_mask is False
    assert w._draft_len_data_kernel_ok() is True, "it reads the lengths on the card"
    assert w._draft_plan_skip_probe_ids(SimpleNamespace(sampling_info=None), True, None) == ()


def test_the_recorded_round_has_no_plan_to_keep(monkeypatch):
    from flliper.srt.speculative import formhp_cxx_tail as ct
    from flliper.srt.speculative import formhp_round_record as rr

    w = dwa.DraftWindow(SimpleNamespace(token_to_kv_pool=pool_of(monkeypatch)), dc.shape_of(runner(True)), 2, torch.device("cpu"))
    w.begin()                                                                                         # no recording: nothing to say
    rec = SimpleNamespace(plan_sigs=[])
    monkeypatch.setattr(rr._TLS, "rec", rec, raising=False)
    w.begin()
    assert len(rec.plan_sigs) == 1, "the tail keeps no round whose plan nobody named"
    ((who, sig),) = rec.plan_sigs
    assert who is w and w._formhp_plan_sig == sig, "a later round finds it as it was recorded"
    assert next(iter(c for c in vars(ct).values() if isinstance(c, type) and "_recording_complete" in vars(c)))._recording_complete(None, rec) is None


# ------------------------------------------------------------------------------------------------------------------------------ who moves, parks, scrubs and stores rows
def test_a_moved_row_takes_its_scales_along(monkeypatch):
    pool, g = pool_of(monkeypatch, layers=1, enable_kv_cache_copy=True), torch.Generator().manual_seed(7)      # (as the server makes it for every speculative start)
    k, v = (torch.randn((200, KV, HD), generator=g) * torch.rand((200, 1, 1), generator=g) * 50).to(torch.bfloat16), torch.randn((200, KV, HD), generator=g).to(torch.bfloat16)
    fill(pool, 0, torch.arange(200), k, v)
    src, tgt = torch.tensor([3, 77, 199]), torch.tensor([201, 5, 240])
    pool.move_kv_cache(tgt, src)
    assert torch.equal(pool.k_buffer[0][tgt], ki.quantize_rows(k[src]).view(-1, 1, ROW)) and torch.equal(pool.v_buffer[0][tgt], ki.quantize_rows(v[src]).view(-1, 1, ROW))


def test_a_parked_request_comes_back_with_codes_and_scales(monkeypatch):
    """d_park_draft over the int8 pool (without a slot mapper; the window pool is not parked): the rows out to the host and back at other slots."""
    from flliper.srt.pdflip import d_park_draft as park

    pool, g = pool_of(monkeypatch, layers=2), torch.Generator().manual_seed(8)
    k, v = torch.randn((30, KV, HD), generator=g).to(torch.bfloat16), (torch.randn((30, KV, HD), generator=g) * 9).to(torch.bfloat16)
    for layer in range(2):
        fill(pool, layer, torch.arange(40, 70), k, v)
    sched = SimpleNamespace(draft_worker=SimpleNamespace(draft_worker=SimpleNamespace(draft_runner=SimpleNamespace(token_to_kv_pool=pool))))
    bufs = park.draft_buffers(sched)
    assert [park._row_bytes(b) for b in bufs] == [ROW] * 4
    positions, blocks = park._gather_nonzero(bufs, torch.arange(30, 80))
    assert positions.tolist() == list(range(10, 40))
    for b, blk in zip(bufs, blocks):
        b[positions + 100] = blk.view(-1, *b.shape[1:])
    assert torch.equal(ki.dequantize_rows(pool.v_buffer[1][110:140], KV, HD), ki.dequantize_rows(ki.quantize_rows(v), KV, HD))


def test_a_scrubbed_row_is_zero_and_the_hole_too(monkeypatch):
    from flliper.srt.managers import phase_flip_draft_bootstrap as boot
    from flliper.srt.speculative.dflash_worker_v2 import DFlashWorkerV2

    pool = pool_of(monkeypatch, layers=2)
    for b in pool.k_buffer + pool.v_buffer:
        b.fill_(1)
    boot.scrub_draft_kv(pool, [torch.tensor([4, 9])])
    assert all(int(b[[4, 9]].sum()) == 0 and int(b[5].sum()) == ROW for b in pool.k_buffer + pool.v_buffer)
    w = DFlashWorkerV2.__new__(DFlashWorkerV2)
    w.__dict__.update(draft_model_runner=SimpleNamespace(token_to_kv_pool=pool), _solo_pool_mapper=object(), _pad_sink_slot_set=True)
    assert w._zero_draft_hole_slot("a test") == 2 and all(int(b[0].sum()) == 0 for b in pool.k_buffer + pool.v_buffer)


def test_a_stored_page_names_its_cells(monkeypatch):
    """A page of raw FP8 cells is never found under an int8 page's key, nor the other way round; the old key is the old key. And a page is the packed rows, uncut."""
    from flliper.srt.mem_cache import kv_cache_builder as kb
    from flliper.srt.mem_cache.canonical_page_store import build_draft_window
    from flliper.srt.mem_cache.memory_pool import MHATokenToKVPool

    sa = SimpleNamespace(speculative_algorithm="DFLASH2", speculative_draft_model_path="/x", speculative_draft_model_revision=None, draft_kv_layout="replicated", enable_multi_layer_eagle=False)
    old = MHATokenToKVPool(64, page_size=64, dtype=torch.float8_e4m3fn, head_num=KV, head_dim=HD, layer_num=1, device="cpu", enable_memory_saver=False)
    new = pool_of(monkeypatch)
    assert kb.drafter_identity_hash(sa) == kb.drafter_identity_hash(sa, old) != kb.drafter_identity_hash(sa, new)
    worker = lambda pool: SimpleNamespace(draft_worker=SimpleNamespace(draft_runner=SimpleNamespace(token_to_kv_pool=pool, model_config=SimpleNamespace(get_total_num_kv_heads=lambda: KV))))  # noqa: E731
    assert kb.draft_total_kv_heads_of(worker(old), sa) == KV and kb.draft_total_kv_heads_of(worker(new), sa) == 1
    host = SimpleNamespace(head_num=new.head_num, head_dim=new.head_dim, dtype=new.dtype, layer_num=LAYERS, page_size=64, layout="layer_first", get_size_per_token=lambda: 2 * ROW * LAYERS)
    win = build_draft_window(host, 1, 0, 1)
    assert win.total_bytes == win.payload_bytes == 2 * ROW * LAYERS * 64
    spec = SimpleNamespace(is_ngram=lambda: False, is_none=lambda: False)
    reg = kb.resolve_draft_registration.__code__.co_names
    assert "drafter_identity_hash" in reg and spec is not None
