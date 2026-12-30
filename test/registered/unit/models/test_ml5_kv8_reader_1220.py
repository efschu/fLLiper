"""nemochonk-1220 (k36): the readers of Mistral Large 5's runtime pool (``models.mistral_large_5._mqa_pool_attend`` / ``_rows_attend``) over
the 8-bit rows -- formhp_kvint8's padded int8 K / V rows and the e4m3 index keys -- give what they give over the 32-bit values those rows
hold (the same pool, dequantised into a float32 pool): the indexer scores, its top-k, the gathered K / V rows and the attention are the
same arithmetic on the same values, so the outputs are equal. Prefill with a chunk boundary and a decode step, scattered slots.

Mutants: a reader that cuts the padded rows without the pad, a reader that takes the index codes for values (no e4m3 decode, no scale).
CPU (the torch forms of the readers; the Triton writers through the interpreter when the run is under it), small model, < 1 GiB."""
import os
import sys
from unittest import mock

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nc_ref as R  # noqa: E402

from flliper.srt.configs.mistral_large_5 import mistral_large_5_config_from_params  # noqa: E402
from flliper.srt.models import mistral_large_5 as M  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=20, suite="base-a-test-cpu")


def _cfg():
    p = R.small_params()
    p["head_dim"] = 64                                    # whole groups of 64 values: the int8 rows' form (80 B a row with the pad)
    p["dsa"] = dict(p["dsa"], head_dim=16)
    return mistral_large_5_config_from_params(p)


def _mixer(cfg):
    torch.manual_seed(7)
    mx = M.SparseMQAMixer(cfg, torch.float32)
    for name, prm in mx.named_parameters():
        if name.endswith("norm_weight"):
            prm.data.fill_(1.0).add_(0.1 * torch.randn_like(prm))
        elif name.endswith("norm_bias"):
            prm.data.normal_(0.0, 0.1)
        else:
            prm.data.normal_(0.0, float(prm.shape[-1]) ** -0.5)
    mx.layer_id = cfg.full_attention_layer_ids[0]
    mx.kernel = "torch"
    mx.query_chunk = 4
    return mx


def _pool(cfg, int8: bool, fp8: bool):
    from flliper.srt import formhp_kvint8 as ki
    from flliper.srt.mem_cache.sparse_mqa_kv_pool import KV_ROW_ALIGN, SparseMqaTokenToKVPool

    kw = dict(sparse_mqa_index_head_dim=cfg.index_head_dim, sparse_mqa_index_fp8=fp8, size=200, page_size=1,
              full_attention_layer_ids=cfg.full_attention_layer_ids, device="cpu", mamba_pool=None)
    if int8:
        plan = ki.pool_plan(1, cfg.head_dim, align=KV_ROW_ALIGN, force=True)
        assert (plan.head_dim, plan.geometry.pad) == (80, 14)
        return SparseMqaTokenToKVPool(dtype=plan.dtype, head_num=1, head_dim=plan.head_dim, full_kv_pool_class=plan.pool_class, **kw)
    return SparseMqaTokenToKVPool(dtype=torch.float32, head_num=1, head_dim=cfg.head_dim, **kw)


@pytest.fixture()
def setup():
    from flliper.srt import formhp_kvint8 as ki

    ki._reset_for_tests()
    cfg = _cfg()
    mx = _mixer(cfg)
    p8 = _pool(cfg, int8=True, fp8=True)
    pf = _pool(cfg, int8=False, fp8=False)
    torch.manual_seed(8)
    n = 30
    slots = (torch.randperm(150)[:n] + 3).to(torch.int64)               # scattered: nothing may assume slot = position
    page = torch.zeros(1, 64, dtype=torch.int32)
    page[0, :n] = slots.to(torch.int32)
    x = torch.randn(n, cfg.hidden_size)
    yield ki, cfg, mx, p8, pf, slots, page, x
    ki._reset_for_tests()


def _copy_dequantised(ki, cfg, p8, pf, slots):
    """What the 8-bit pool holds, as float32 values in the float32 pool (the K / V rows, the index keys)."""
    from flliper.srt.mem_cache.sparse_mqa_kv_pool import dequant_index_rows

    lid = cfg.full_attention_layer_ids[0]
    geo = ki.pool_geometry(p8)
    a8 = ki.align_of(geo)
    for get8, getf in ((p8.get_key_buffer, pf.get_key_buffer), (p8.get_value_buffer, pf.get_value_buffer)):
        rows = get8(lid)[slots].reshape(-1, geo.row_bytes)
        getf(lid)[slots] = ki.dequantize_rows(rows, 1, cfg.head_dim, align=a8)
    pf.get_index_k_buffer(lid)[slots] = dequant_index_rows(p8.get_index_k_buffer(lid)[slots], cfg.index_head_dim)


def _run(mx, pool, x, slots, page, a, e, save):
    """Rows [a, e) of the sequence as one pass of ONE request (positions a .. e-1, the page's first e positions scored)."""
    pos = torch.arange(a, e)
    return M._mqa_pool_attend(mx, x[a:e], pool, slots[a:e], page, [0, e - a], pos, [e], save=save)


def test_the_readers_over_the_8_bit_rows_are_the_readers_over_their_values(setup):
    ki, cfg, mx, p8, pf, slots, page, x = setup
    assert ki.pool_geometry(p8).row_bytes == 80 and p8.index_fp8 and p8.get_index_k_buffer(mx.layer_id).shape[1] == cfg.index_head_dim + 4
    outs8, outsf = [], []
    for a, e in ((0, 17), (17, 29), (29, 30)):                          # a chunk, a chunk with a prefix, a decode step
        outs8.append(_run(mx, p8, x, slots, page, a, e, save=True))     # writes the rows: int8 K / V, e4m3 keys
        _copy_dequantised(ki, cfg, p8, pf, slots[:e])
        outsf.append(_run(mx, pf, x, slots, page, a, e, save=False))    # reads the same values from float32 rows
    for o8, of in zip(outs8, outsf):
        assert torch.allclose(o8, of, rtol=0, atol=1e-6), float((o8 - of).abs().max())


def test_the_int8_rows_are_the_32_bit_pass_up_to_their_quantisation(setup):
    """With 32-bit index keys the picks are the 32-bit pass's: the int8 K / V rows alone move the output, by their quantisation (half a step
    of a 64-value group's amax / 127) -- not by a misread."""
    ki, cfg, mx, p8, pf, slots, page, x = setup
    from flliper.srt import formhp_kvint8 as _ki

    _ki._reset_for_tests()
    kv8 = _pool(cfg, int8=True, fp8=False)
    p32 = _pool(cfg, int8=False, fp8=False)
    chunks = ((0, 17), (17, 29), (29, 30))
    got = torch.cat([_run(mx, kv8, x, slots, page, a, e, save=True) for a, e in chunks])
    ref = torch.cat([_run(mx, p32, x, slots, page, a, e, save=True) for a, e in chunks])
    rel = float((got - ref).norm() / ref.norm())
    assert 0.0 < rel < 1e-2, rel


def test_mutant_a_reader_that_cuts_the_rows_without_the_pad(setup):
    ki, cfg, mx, p8, pf, slots, page, x = setup
    good = _run(mx, p8, x, slots, page, 0, 20, save=True)
    _copy_dequantised(ki, cfg, p8, pf, slots[:20])
    geo = ki.pool_geometry(p8)
    unpadded = ki.geometry(1, cfg.head_dim)                             # 66 B: the row the pool does NOT hold
    with mock.patch.dict(p8.full_kv_pool.__dict__, {"kv_int8_geometry": unpadded}):
        try:
            bad = _run(mx, p8, x, slots, page, 0, 20, save=False)
            caught = not torch.allclose(bad, good, rtol=0, atol=1e-3)
        except RuntimeError:
            caught = True                                               # the rows do not even cut into 66-B pieces
    assert caught and ki.pool_geometry(p8) is geo


def test_mutant_a_reader_that_takes_the_index_codes_for_values(setup):
    ki, cfg, mx, p8, pf, slots, page, x = setup
    good = _run(mx, p8, x, slots, page, 0, 30, save=True)
    from flliper.srt.mem_cache import sparse_mqa_kv_pool as sm

    def codes_as_values(rows, dim):
        return rows.reshape(-1, dim + 4)[:, :dim].to(torch.int8).float()

    with mock.patch.object(sm, "dequant_index_rows", codes_as_values):
        bad = _run(mx, p8, x, slots, page, 0, 30, save=False)
    assert not torch.allclose(bad, good, rtol=0, atol=1e-3)
