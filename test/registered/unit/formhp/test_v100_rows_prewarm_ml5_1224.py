# SPDX-License-Identifier: Apache-2.0
"""v100-1224 (FORMHP-ROWS-PREWARM): the attention's rows kernel of the 95B and the 422B is loaded before the server answers anybody, in every build a request can meet.

A start of the 95B said "skipped: no rows launch recorded and no QSA backend on this rank names a rows specialization"; the first short follow-up loaded the kernel (550 instead of
156 ms, once a start). The backend names its build now, off its own mixer and pool; and a form's second build -- one program a row, from the number of rows on where the card is full without more -- is loaded
beside the first, for the Qwen as well."""
from __future__ import annotations

import gc
import os
import types
import weakref

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402

from flliper.srt.layers.attention.qsa import rows_prewarm as W  # noqa: E402
from flliper.srt.layers.attention.qsa import sparse_attn as sa  # noqa: E402
from flliper.srt.layers.attention.sparse_mqa_backend import SparseMqaAttnBackend  # noqa: E402
from flliper.srt.models import mistral_large_5 as M  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

TOPK, LAYER = 2048, 3
HEADS = {"95B": 16, "422B": 22}


@pytest.fixture(autouse=True)
def _providers(monkeypatch):
    monkeypatch.setattr(sa, "_ROWS_PREWARM_PROVIDERS", [])


@pytest.fixture
def int8_pool(monkeypatch):
    """The pool the runner makes for these models: int8 rows with their scales, K and V in host RAM behind a resident ring, index keys in FP8."""
    monkeypatch.delenv("FLLIPER_FORMHP_KV_STREAM", raising=False)
    from flliper.srt import formhp_kvint8 as ki
    from flliper.srt import formhp_kvstream as ks
    from flliper.srt.mem_cache.sparse_mqa_kv_pool import KV_ROW_ALIGN, SparseMqaTokenToKVPool, stream_cap

    ki._reset_for_tests()
    ks._reset_for_tests()
    plan8 = ki.pool_plan(1, 256, align=KV_ROW_ALIGN, force=True)
    ks.configure(4, stream_cap(8), int8_geometry=plan8.geometry)
    full = ks.pool_class()(size=60, page_size=4, dtype=torch.uint8, head_num=1, head_dim=plan8.head_dim, layer_num=1, device="cpu", enable_memory_saver=False)
    yield SparseMqaTokenToKVPool(sparse_mqa_index_head_dim=128, sparse_mqa_index_fp8=True, size=60, page_size=4, dtype=torch.uint8, head_num=1, head_dim=plan8.head_dim,
                                 full_attention_layer_ids=[LAYER], device="cpu", mamba_pool=None, full_kv_pool=full)
    ki._reset_for_tests()
    ks._reset_for_tests()
    ks.note_geometry(0)


def mixer(heads, dtype=torch.bfloat16):
    """The real class with the numbers of the model's checkpoint, no weights."""
    m = M.SparseMQAMixer.__new__(M.SparseMQAMixer)
    nn.Module.__init__(m)
    m.heads, m.hd, m.dtype_, m.layer_id, m.kernel = heads, 256, dtype, LAYER, "auto"
    m.indexer = nn.Module()
    m.indexer.topk = TOPK
    return m


def backend(pool, m, draft=False):
    model = nn.Module()
    model.blocks = nn.ModuleList([nn.Linear(2, 2), m])
    runner = types.SimpleNamespace(token_to_kv_pool=pool, req_to_token_pool=types.SimpleNamespace(req_to_token=torch.zeros((2, 64), dtype=torch.int32)), device="cpu", model=model, is_draft_worker=draft,
                                   model_config=types.SimpleNamespace(context_len=64))
    return SparseMqaAttnBackend(runner), model


@pytest.mark.parametrize("name", list(HEADS))
@pytest.mark.parametrize("rows, keys", [(8, TOPK), (262, 40)], ids=["a round", "a short prompt behind 40 keys"])
def test_the_start_names_the_build_the_attention_launches(int8_pool, monkeypatch, name, rows, keys):
    from flliper.srt import formhp_kvint8 as ki

    m = mixer(HEADS[name])
    be, _model = backend(int8_pool, m)
    (sig,), errors = sa.derived_rows_prewarm_signatures()
    assert not errors and sig["source"] == "derived" and sig["kv_int8"].row_bytes == 272
    got = []
    monkeypatch.setattr(sa, "sparse_attn_rows_triton", lambda q, k, v, r, scale, row_counts=None, kv_int8=None: (got.append((q, k, v, r, kv_int8)), (q, None))[1])
    ring = int8_pool.get_key_buffer(LAYER), int8_pool.get_value_buffer(LAYER)
    staged = tuple(torch.zeros((500, 1, 272), dtype=torch.uint8) for _ in range(2))                    # what a prompt's chunk gathers of its cells
    for k, v in (ring, staged):
        M._rows_attend(m, torch.zeros((rows, m.heads, 256), dtype=torch.bfloat16), k, v, torch.zeros((rows, keys), dtype=torch.int32), "triton", TOPK, ki.pool_geometry(int8_pool))
        q, k, v, r, geo = got.pop()
        assert sa.rows_prewarm_key(heads=q.shape[1], head_dim=q.shape[2], dtype=q.dtype, k=r.shape[-1], k_pool=k, v_pool=v, kv_int8=geo) == sig["key"]
    del be


def test_who_names_nothing(int8_pool):
    be, _m = backend(int8_pool, mixer(16), draft=True)                                                 # its MTP head reads its ring
    assert sa.derived_rows_prewarm_signatures() == ([], [])
    be, _m = backend(int8_pool, mixer(16, dtype=torch.float32))                                        # the torch form serves it
    assert sa.derived_rows_prewarm_signatures() == ([], [])
    be, model = backend(int8_pool, mixer(16))
    assert len(sa.derived_rows_prewarm_signatures()[0]) == 1
    gone = weakref.ref(model)
    del model, _m
    gc.collect()
    assert gone() is None, "the backend lives as long as the process: it must not keep a model that is gone"
    assert be.rows_prewarm_signatures() == []


#: K/V heads, keys a row, the cards: (arch, multiprocessors)
MODELS = {"95B and 422B": (1, 2048), "Qwen": (2, 2051)}


def _signature(kv_heads, k):
    from flliper.srt import formhp_kvint8 as ki

    geo = ki.geometry(kv_heads, 256, 16)
    pool = torch.zeros((4, 1, geo.row_bytes), dtype=torch.uint8)
    return sa.rows_prewarm_signature(heads=24, head_dim=256, dtype=torch.bfloat16, k=k, k_pool=pool, v_pool=pool, kv_int8=geo)


@pytest.mark.parametrize("model", list(MODELS))
@pytest.mark.parametrize("arch, sms", [(120, 170), (86, 68)], ids=["5090", "3080"])
def test_no_number_of_rows_meets_a_cold_build(monkeypatch, model, arch, sms):
    """A build = the form of the launch table and whether several programs share a row (another Triton program). Every number of rows a request can bring meets one that was loaded."""
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda *a: "NVIDIA GeForce RTX 3080")
    kv_heads, k = MODELS[model]
    sig = _signature(kv_heads, k)
    table = sa.rows_table_for_arch(arch) or sa._L20_CONFIGS
    form = lambda q: next(cfg for limit, cfg in table if q <= limit)  # noqa: E731
    build = lambda q: (form(q), sa.rows_splits(q, kv_heads, k, form(q)[0], sms) > 1)  # noqa: E731
    points = sa.rows_launch_forms_of(sig, arch, sms)
    assert all(cfg == form(q) for q, cfg in points)
    warm = [build(q) for q, _cfg in points]
    assert len(set(warm)) == len(warm), "none twice"
    assert {build(q) for q in range(1, 9000)} == set(warm)
    before = {build(q) for q, _cfg in sa.rows_launch_forms(arch)}
    assert before < set(warm), "one build a form left some cold"


def test_a_form_that_comes_back_in_a_later_band_is_loaded_once_a_build(monkeypatch):
    """No table of today repeats a form; one that was tuned anew may."""
    small, large = (16, 4, 3), (8, 4, 3)
    monkeypatch.setattr(sa, "rows_table_for_arch", lambda arch: [(16, small), (64, large), (128, small), (float("inf"), large)])
    points = sa.rows_launch_forms_of(_signature(1, 2048), 120, 170)
    builds = [(cfg, sa.rows_splits(q, 1, 2048, cfg[0], 170) > 1) for q, cfg in points]
    assert len(builds) == len(set(builds)) and {cfg for _q, cfg in points} == {small, large}
    assert (large, False) in builds, "the band without an end reaches the number of rows from which on a row has one program"


def test_other_cells_have_one_build_a_form():
    sig = dict(_signature(1, 2048), kv_int8=None)
    assert sa.rows_launch_forms_of(sig, 120, 170) == sa.rows_launch_forms(120)


def test_the_warm_up_asks_each_signature_for_its_points():
    one, two = dict(_signature(1, 2048), source="derived"), dict(_signature(2, 2051), kv_int8=None, source="derived")
    seen = []
    res = W.prewarm_rows_forms(signatures=[one, two], forms=lambda s: sa.rows_launch_forms_of(s, 120, 170), launch=lambda q, *a, **kw: seen.append((q, "kv_int8" in kw)), stack_bytes=lambda: None,
                               census=lambda: (0, ""), make_inputs=lambda s, n, counts: (n, None, None))
    assert res.status == "ok" and [q for q, i in seen if i] == [n for q, _c in sa.rows_launch_forms_of(one, 120, 170) for n in (q, q)]
    assert 340 in [q for q, _i in seen] and [q for q, i in seen if not i] == [n for q, _c in sa.rows_launch_forms(120) for n in (q, q)]


def test_the_boot_hands_the_warm_up_the_points_of_each_signature(monkeypatch):
    import flliper.srt.rank_role as rr

    got = {}
    monkeypatch.setattr(rr, "this_rank_is_form_a_worker", lambda: False)
    monkeypatch.setattr(W, "prewarm_rows_forms", lambda **kw: (got.update(kw), (_ for _ in ()).throw(RuntimeError("enough")))[1])
    assert W.run_boot_prewarm() is None and got["forms"] is sa.rows_launch_forms_of
