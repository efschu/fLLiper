"""pd-v100 B1 (21.12.2026): one card's stage of the V100 prefill group (formhp_pdv100_worker.PStage).

Pinned here (CPU; a small model at dim 128 so the dense feed-forward's projections are MXFP8 by the model's own rule; 1Cat's TurboMind ops
= line v100's layout-scrambling emulation, the experts streamed in the TM store's record layout):
* the stage gives the block program's result on the model as loaded BIT FOR BIT -- every block fixed, and with the middle blocks streamed
  through two slots and through one, over two chunks (GDP states and the sparse-MQA rows carried, anchor cuts in the first chunk);
* an MXFP8 projection is bound as its exact dequant rounded once to fp16, a plain parameter (no ``.mx``: never W8A8 on the V100);
* a streamed block runs on tensors inside its slot, the module forgets them afterwards.
Mutants: the MXFP8 codes bound without their scales, the next block fetched into the slot still in use -- caught.
"""

from __future__ import annotations

import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nc_ref as R  # noqa: E402
from test_formhp_pdv100_moe_1221 import TmOpsIds  # noqa: E402

from flliper.srt import formhp_pdv100_block as B  # noqa: E402
from flliper.srt import formhp_pdv100_moe as MO  # noqa: E402
from flliper.srt import formhp_pdv100_store as ST  # noqa: E402
from flliper.srt import formhp_pdv100_worker as W  # noqa: E402
from flliper.srt.configs.mistral_large_5 import mistral_large_5_config_from_params  # noqa: E402
from flliper.srt.models import ml5_mxfp8 as MX  # noqa: E402
from flliper.srt.models import mistral_large_5 as M  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

T1, T2 = 13, 9


class CpuKernels(B.V100Kernels):
    """The V100 kernels' dispatch (the TM way for the experts) with the GDP rule's torch form (the sm_70 scan needs the card)."""
    delta = B.Kernels.delta


@pytest.fixture(scope="module")
def ckpt():
    torch.manual_seed(0)
    torch.set_num_threads(2)
    params = R.small_params(dim=128)
    params["head_dim"] = 64                               # whole int8 groups of the K / V rows (the block tests' world8 form)
    params["dsa"] = dict(params["dsa"], head_dim=16)
    return params, R.random_weights(params, seed=21), mistral_large_5_config_from_params(params)


def _model(ckpt):
    params, w, cfg = ckpt
    m = M.MistralLarge5TextModel(cfg, dtype=torch.float16)
    M.mx_bind(m)                                          # the product's views first: the loader packs into them (the server's order)
    M.load_checkpoint(m, w.items())
    return m


def _moe_blocks(m):
    return [i for i in m.block_ids if m.blocks[str(i)].spec.ffn == M.FFN_MOE]


def _tm_stage(m):
    moe = m.blocks[str(_moe_blocks(m)[0])].moe
    return MO.TmStage(TmOpsIds(), int(moe.down_proj.shape[0]), int(moe.experts_w1_packed.shape[1]), "cpu")


def _tm_source(m, st):
    """The model's experts in the TM store's record layout, a host block per MoE ordinal (what the shared store block holds)."""
    fields, _, stride = ST.record_fields(st)
    host = {}
    for o, b in enumerate(_moe_blocks(m)):
        ex = MO.expert_tensors(m.blocks[str(b)].moe)
        recs = {e: {"up_proj": (ex["w1"][e], ex["s1"][e]), "down_proj": (ex["w2"][e], ex["s2"][e])} for e in range(int(ex["w1"].shape[0]))}
        host[o] = ST.block_records(st, recs, fields, stride, len(recs), "cpu")[0]
    n_exp = int(MO.expert_tensors(m.blocks[str(_moe_blocks(m)[0])].moe)["w1"].shape[0])
    idx = ST.StoreIndex("", 0, sorted(host), stride, n_exp, fields, [], {}, "", "")
    return W.TmSource(host=lambda o: host[o], index=idx, side=lambda o: {}), {b: o for o, b in enumerate(_moe_blocks(m))}


def _rows(m, cfg):
    sd = [i for i in m.block_ids if m.blocks[str(i)].spec.mixer != M.MIXER_GDP]
    from flliper.srt.mem_cache.sparse_mqa_kv_pool import KV_ROW_ALIGN

    return B.RowsPool(T1 + T2 + 4, sd, 1, cfg.head_dim, cfg.index_head_dim, KV_ROW_ALIGN, torch.device("cpu"))


def _inputs(cfg):
    g = torch.Generator().manual_seed(4)
    return [(torch.randn(t, cfg.num_residual_streams, cfg.hidden_size, generator=g) * 0.5).to(torch.float16) for t in (T1, T2)]


def _dequant_model(m):
    """The reference's own conversion (independent of the worker's): every MXFP8 projection -> a plain parameter holding its exact dequant
    rounded once to fp16 (``MxView.dequant``), the scale storage and the rule gone."""
    for mod in m.modules():
        rules = mod.__dict__.get("_mx_rules") or {}
        for name in list(rules):
            p = mod._parameters[name]
            mod._parameters[name] = torch.nn.Parameter(p.mx.dequant(torch.float32).half(), requires_grad=False)
            del mod._parameters[name + "__mxs"]
            rules.pop(name)
    return m


def _reference(ckpt):
    """The block program over the model as loaded, its MXFP8 projections in fp16 (:func:`_dequant_model`), the experts on resident TM blocks."""
    params, w, cfg = ckpt
    m = _dequant_model(_model(ckpt))
    st = _tm_stage(m)
    kern = CpuKernels(tm_stage=st)
    for b in _moe_blocks(m):
        kern.tm_blocks[id(m.blocks[str(b)].moe)] = MO.tm_block_from_raw(st, MO.expert_tensors(m.blocks[str(b)].moe))
    gdp = {i: B.new_gdp_state(m.blocks[str(i)].mixer, "cpu") for i in m.block_ids if m.blocks[str(i)].spec.mixer == M.MIXER_GDP}
    rows = _rows(m, cfg)
    outs, snaps = [], {}
    pos = 0
    for c, x in enumerate(_inputs(cfg)):
        for i in m.block_ids:
            x, sn = B.block_forward(m.blocks[str(i)], x, gdp.get(i), kern, (4, 9) if c == 0 else (), rows, pos)
            if sn:
                snaps[(c, i)] = sn
        outs.append(x)
        pos += int(x.shape[0])
    return outs, gdp, rows, snaps


def _staged(ckpt, fixed, n_slots=2, check_slots=False):
    params, w, cfg = ckpt
    m = _model(ckpt)
    st = _tm_stage(m)
    src, ordinal = _tm_source(m, st)
    kern = CpuKernels(tm_stage=st)
    blocks = {i: m.blocks[str(i)] for i in m.block_ids}
    stage = W.PStage(blocks, fixed(m) if callable(fixed) else fixed, "cpu", kern, tm=src, ordinal=ordinal, n_slots=n_slots)
    gdp = {i: B.new_gdp_state(m.blocks[str(i)].mixer, "cpu") for i in m.block_ids if m.blocks[str(i)].spec.mixer == M.MIXER_GDP}
    rows = _rows(m, cfg)
    outs, snaps = [], {}
    pos = 0
    for c, x in enumerate(_inputs(cfg)):
        x, sn = stage.run_chunk(x, gdp, rows, pos, (4, 9) if c == 0 else ())
        snaps.update({(c, i): s for i, s in sn.items()})
        outs.append(x)
        pos += int(x.shape[0])
    return outs, gdp, rows, snaps, stage


def _same(ref, got):
    outs_r, gdp_r, rows_r, snaps_r = ref
    outs_g, gdp_g, rows_g, snaps_g = got[:4]
    for a, b in zip(outs_r, outs_g):
        assert torch.equal(a, b), f"streams differ: max {float((a.float() - b.float()).abs().max()):.3g}"
    for i in gdp_r:
        assert torch.equal(gdp_r[i].S, gdp_g[i].S) and torch.equal(gdp_r[i].conv, gdp_g[i].conv), f"GDP state of block {i}"
    for L in rows_r.k:
        assert torch.equal(rows_r.k[L], rows_g.k[L]) and torch.equal(rows_r.v[L], rows_g.v[L]) and torch.equal(rows_r.ik[L], rows_g.ik[L])
    assert sorted(snaps_r) == sorted(snaps_g)
    for key in snaps_r:
        for a, b in zip(snaps_r[key], snaps_g[key]):
            assert torch.equal(a.S, b.S)


@pytest.fixture(scope="module")
def ref(ckpt):
    return _reference(ckpt)


def test_model_has_mxfp8_projections(ckpt):
    m = _model(ckpt)
    kinds = {f.kind for i in m.block_ids for f in W.dense_fields(m.blocks[str(i)])}
    assert kinds == {"mx", "plain"}


def test_all_fixed_is_the_block_program(ckpt, ref):
    _same(ref, _staged(ckpt, lambda m: m.block_ids))


def test_streamed_through_two_slots(ckpt, ref):
    got = _staged(ckpt, lambda m: [m.block_ids[0], m.block_ids[-1]])
    _same(ref, got)
    stage = got[4]
    assert stage.loads == 2 * (len(stage.order) - 2) and len(stage.slots) == 2


def test_streamed_through_one_slot(ckpt, ref):
    _same(ref, _staged(ckpt, [], n_slots=1))


def test_mxfp8_bound_as_exact_fp16(ckpt):
    m0 = _model(ckpt)
    m = _model(ckpt)
    st = _tm_stage(m)
    src, ordinal = _tm_source(m, st)
    W.PStage({i: m.blocks[str(i)] for i in m.block_ids}, m.block_ids, "cpu", CpuKernels(tm_stage=st), tm=src, ordinal=ordinal)
    n = 0
    for i in m.block_ids:
        for f in W.dense_fields(m0.blocks[str(i)]):
            if f.kind != "mx":
                continue
            mod0, leaf = W._param_of(m0.blocks[str(i)], f.path)
            mod, _ = W._param_of(m.blocks[str(i)], f.path)
            p = mod._parameters[leaf]
            assert getattr(p, "mx", None) is None and p.dtype == torch.float16 and leaf + "__mxs" not in mod._parameters
            assert torch.equal(p, mod0._parameters[leaf].mx.dequant(torch.float32).half())
            n += 1
    assert n > 0


def test_streamed_block_runs_inside_its_slot(ckpt, monkeypatch):
    seen = []
    real = B.block_forward

    def spy(blk, *a, **kw):
        seen.append({n: (p.data_ptr(), p.numel()) for n, p in blk.named_parameters() if not n.rsplit(".", 1)[-1].startswith("experts_")})
        return real(blk, *a, **kw)

    monkeypatch.setattr(B, "block_forward", spy)
    _, _, _, _, stage = _staged(ckpt, [])
    spans = [(s.packed.data_ptr(), s.packed.data_ptr() + s.packed.numel(), s.fp16.data_ptr(), s.fp16.data_ptr() + s.fp16.numel()) for s in stage.slots]
    for params in seen:
        for name, (ptr, n) in params.items():
            assert n > 0 and any(a <= ptr < b or c <= ptr < d for a, b, c, d in spans), f"{name} outside every slot"
    for b in stage.order:
        assert all(p.numel() == 0 for n, p in stage.blocks[b].named_parameters() if not n.rsplit(".", 1)[-1].startswith("experts_"))


def _write_ckpt(path, params, w):
    import json

    from safetensors.torch import save_file

    os.makedirs(path, exist_ok=True)
    save_file({k: v.contiguous() for k, v in w.items()}, os.path.join(path, "consolidated-00001-of-00001.safetensors"))
    with open(os.path.join(path, "consolidated.safetensors.index.json"), "w") as f:
        json.dump({"weight_map": {k: "consolidated-00001-of-00001.safetensors" for k in w}}, f)
    with open(os.path.join(path, "params.json"), "w") as f:
        json.dump(params, f)


def test_p_model_of_a_block_range_from_the_checkpoint(ckpt, tmp_path):
    """load_p_model: blocks [2, 5] (+ the embedding) on the CPU from a checkpoint on disk -- every dense parameter as the full model loads
    it (MXFP8 packs equal), the routed experts never materialised, the other blocks absent."""
    params, w, cfg = ckpt
    d = str(tmp_path / "ck")
    _write_ckpt(d, params, w)
    lines = []
    m, cfg2, counts = W.load_p_model(d, 2, 5, with_embed=True, log=lines.append)
    full = _model(ckpt)
    assert m.block_ids == [2, 3, 4, 5] and any("materialised" in ln for ln in lines)
    assert torch.equal(m.embed_tokens, full.embed_tokens)
    n = 0
    for i in m.block_ids:
        mine = dict(m.blocks[str(i)].named_parameters())
        for name, p in full.blocks[str(i)].named_parameters():
            q = mine[name]
            if name.rsplit(".", 1)[-1].startswith("experts_"):
                assert q.device.type == "meta"
                continue
            assert torch.equal(q, p), name
            n += 1
    assert n > 20


def _stage_of(ckpt, ids, fixed):
    params, w, cfg = ckpt
    m = _model(ckpt)
    st = _tm_stage(m)
    src, ordinal = _tm_source(m, st)
    blocks = {i: m.blocks[str(i)] for i in ids}
    return m, W.PStage(blocks, fixed, "cpu", CpuKernels(tm_stage=st), tm=src, ordinal={b: o for b, o in ordinal.items() if b in blocks})


def test_two_stages_over_the_link_are_the_one_stage(ckpt, ref, tmp_path):
    """Stage 1 (the first blocks) and stage 2 (the rest) in two threads, the chunks' streams over a Link of 2 slots: the second stage's
    output, every GDP state and every sparse-MQA row are the one-stage block program's, bit for bit."""
    import threading

    from flliper.srt import formhp_pdv100_link as LK
    from flliper.srt.mem_cache.sparse_mqa_kv_pool import KV_ROW_ALIGN

    params, w, cfg = ckpt
    ids = _model(ckpt).block_ids
    k = len(ids) // 2
    m1, s1 = _stage_of(ckpt, ids[:k], [ids[0]])
    m2, s2 = _stage_of(ckpt, ids[k:], [])
    xs = _inputs(cfg)
    bounds = [0, T1, T1 + T2]

    def rows_for(m, blk_ids):
        sd = [i for i in blk_ids if m.blocks[str(i)].spec.mixer != M.MIXER_GDP]
        return B.RowsPool(T1 + T2 + 4, sd, 1, cfg.head_dim, cfg.index_head_dim, KV_ROW_ALIGN, torch.device("cpu"))

    j1 = W.new_job(s1, 7, bounds, rows_for(m1, ids[:k]), {0: (4, 9)})
    j2 = W.new_job(s2, 7, bounds, rows_for(m2, ids[k:]), {0: (4, 9)})
    path = str(tmp_path / "link.blk")
    out_link = LK.Link.create(path, 2, max(T1, T2), cfg.num_residual_streams, cfg.hidden_size)
    in_link = LK.Link.attach(path, 2, max(T1, T2), cfg.num_residual_streams, cfg.hidden_size)
    outs, errs = [], []

    def second():
        try:
            W.run_stage(s2, j2, lambda i: in_link.get(timeout=60)[0], lambda i, out, last: outs.append(out))
        except Exception as exc:  # noqa: BLE001
            errs.append(exc)

    th = threading.Thread(target=second)
    th.start()
    W.run_stage(s1, j1, lambda i: xs[i], lambda i, out, last: out_link.put(out, bounds[i], 7, last, timeout=60))
    th.join(120)
    assert not errs, errs
    outs_r, gdp_r, rows_r, snaps_r = ref
    assert len(outs) == 2 and all(torch.equal(a, b) for a, b in zip(outs, outs_r))
    for j in (j1, j2):
        for b, st in j.gdp.items():
            assert torch.equal(st.S, gdp_r[b].S) and torch.equal(st.conv, gdp_r[b].conv)
        for L in j.rows.k:
            assert torch.equal(j.rows.k[L], rows_r.k[L]) and torch.equal(j.rows.ik[L], rows_r.ik[L])
    assert sorted(list(j1.snaps) + list(j2.snaps)) == sorted(snaps_r)
    in_link.close()
    out_link.close()


def test_handoff_package_round_trip(ckpt, tmp_path):
    """A finished stage's package (GDP states + anchors in pool form, index rows and K / V rows of the prompt, the last hidden) written to a
    shared block and opened by the importing side: every field byte for byte, the anchors at the cut positions, the header complete."""
    from flliper.srt import formhp_pdv100_handoff as HO
    from flliper.srt.mem_cache.sparse_mqa_kv_pool import KV_ROW_ALIGN

    params, w, cfg = ckpt
    m, stage = _stage_of(ckpt, _model(ckpt).block_ids, [])
    sd = [i for i in stage.order if m.blocks[str(i)].spec.mixer != M.MIXER_GDP]
    rows = B.RowsPool(T1 + T2 + 4, sd, 1, cfg.head_dim, cfg.index_head_dim, KV_ROW_ALIGN, torch.device("cpu"))
    bounds = [0, T1, T1 + T2]
    job = W.new_job(stage, 3, bounds, rows, {0: (0, 4, 9), 1: (T2,)})
    xs = _inputs(cfg)
    outs = []
    W.run_stage(stage, job, lambda i: xs[i], lambda i, out, last: outs.append(out))
    hidden = m.final_hidden(outs[-1][-1:]) if hasattr(m, "readout_logit") else outs[-1][-1:, 0]
    tens = HO.stage_tensors(job, stage, sd, 0, T1 + T2, torch.float16, kv_in_host=False, last_hidden=hidden)
    gdp_ids = sorted(job.gdp)
    assert {f"anchor.{p}.{gdp_ids[0]}.S" for p in (0, 4, 9, T1 + T2)} <= set(tens)
    blk = HO.write_package(str(tmp_path / "pkg.blk"), tens, {"rid": 3, "stage": 1, "first": 0, "tokens": T1 + T2})
    got_blk, hdr, views = HO.open_package(str(tmp_path / "pkg.blk"))
    assert hdr["complete"] and hdr["rid"] == 3 and sorted(views) == sorted(tens)
    for k, t in tens.items():
        assert torch.equal(views[k], t.cpu()), k
    S, conv = B.state_for_pool(job.gdp[gdp_ids[0]], torch.float16, *HO._conv_geometry(HO.stage_shapes(stage, gdp_ids[0])))
    assert torch.equal(views[f"gdp.{gdp_ids[0]}.S"], S) and torch.equal(views[f"gdp.{gdp_ids[0]}.conv"], conv)
    got_blk.release()
    blk.release()


def test_incomplete_package_is_never_read(tmp_path):
    from flliper.srt import formhp_pdv100_handoff as HO
    from flliper.srt.layers.moe import formhp_formstore as FS

    blk = FS.PinnedBlock(HO.HEADER + 4096, str(tmp_path / "half.blk"))
    raw = b'{"magic": "PDV100-HANDOFF", "fields": [], "complete": false}'
    blk.view(0, len(raw))[:] = raw
    with pytest.raises(HO.HandoffError, match="not complete"):
        HO.open_package(str(tmp_path / "half.blk"))
    blk.release()


# ---------------------------------------------------------------------------------------------------------------------------------------
# mutants
# ---------------------------------------------------------------------------------------------------------------------------------------
def _mutant(fn, old: str, new: str):
    import inspect

    src = inspect.getsource(fn)
    assert old in src, f"the mutation point {old!r} is gone from {fn.__name__}"
    lines = src.splitlines()
    indent = len(lines[0]) - len(lines[0].lstrip())
    src = "\n".join(ln[indent:] for ln in lines)
    ns = dict(sys.modules[fn.__module__].__dict__)
    exec(compile(src.replace(old, new, 1), f"<mutant {fn.__name__}>", "exec"), ns)
    return ns[fn.__name__]


def test_mutant_codes_without_scales_is_caught(ckpt, ref, monkeypatch):
    old = 'dst.copy_(MX.dequant_mxfp8(view(packed, at[f.path + "#codes"]), view(packed, at[f.path + "#scales"]), torch.float32))'
    monkeypatch.setattr(W, "unpack", _mutant(W.unpack, old, 'dst.copy_(view(packed, at[f.path + "#codes"]).view(torch.float8_e4m3fn).float())'))
    with pytest.raises(AssertionError):
        test_all_fixed_is_the_block_program(ckpt, ref)


def test_mutant_fetch_into_the_slot_in_use_is_caught(ckpt, ref, monkeypatch):
    """One slot: the next block's bytes must wait for the running block -- fetched before it runs, they overwrite what it reads."""
    monkeypatch.setattr(W.PStage, "run_chunks", _mutant(W.PStage.run_chunks, "if j is not None and j >= r and rot[j - r] not in released:",
                                                        "if False:"))
    with pytest.raises((AssertionError, RuntimeError)):
        test_streamed_through_one_slot(ckpt, ref)



def test_block_cache_keeps_blocks_resident(ckpt, ref):
    """The stage's slots are a block cache -- with a slot for every streamed block the second chunk moves NO bytes,
    with three slots one block stays resident and the rest rotate; the results are the two-slot stream's, bit for bit, and a shrink
    keeps the most recently used blocks."""
    two = _staged(ckpt, [], n_slots=2)
    _same(ref, two)
    n_s = len(two[4].order)
    full = _staged(ckpt, [], n_slots=n_s)
    _same(ref, full)
    assert full[4].loads == n_s                           # chunk 1 fetched every block, chunk 2 none
    three = _staged(ckpt, [], n_slots=3)
    _same(ref, three)
    if n_s > 3:
        assert three[4].loads == n_s + (n_s - 1)          # chunk 2: one block resident, the others rotate
    st = full[4]
    assert st.set_capacity(2) == 2 and sorted(sl.holds for sl in st.slots) == sorted(st.order[-2:])
    assert st.set_capacity(5) == 5


def test_run_chunk_over_a_jobs_blocks_is_that_stage(ckpt):
    """The split k is the job's: run_chunk(ids=) over a subset of the stage's blocks equals a stage built from exactly those blocks."""
    params, w, cfg = ckpt
    ids = _model(ckpt).block_ids
    sub = ids[1:-1]
    m_all, s_all = _stage_of(ckpt, ids, [ids[0]])
    m_sub, s_sub = _stage_of(ckpt, sub, [])
    x = _inputs(cfg)[0]
    for stage, mm in ((s_all, m_all), (s_sub, m_sub)):
        gdp = {i: B.new_gdp_state(mm.blocks[str(i)].mixer, "cpu") for i in sub if mm.blocks[str(i)].spec.mixer == M.MIXER_GDP}
        rows = _rows(mm, cfg)
        out, _ = stage.run_chunk(x.clone(), gdp, rows, 0, (), ids=sub if stage is s_all else None)
        if stage is s_all:
            a_out, a_gdp, a_rows = out, gdp, rows
        else:
            b_out, b_gdp, b_rows = out, gdp, rows
    assert torch.equal(a_out, b_out)
    for i in a_gdp:
        assert torch.equal(a_gdp[i].S, b_gdp[i].S)
    for L in b_rows.k:
        if L in sub:
            assert torch.equal(a_rows.k[L], b_rows.k[L]) and torch.equal(a_rows.ik[L], b_rows.ik[L])


def test_one_pass_of_several_jobs_is_each_job_alone(ckpt):
    """(lever 0, bundling): PStage.run_chunks -- ONE pass over the blocks (each block's bytes once) with the chunks of
    three jobs, each with its own GDP states, RowsPool and positions (one of them in its SECOND chunk, at depth) -- gives every job exactly
    what it gets alone: its streams, its GDP states, its sparse-MQA rows (index keys, K, V), bit for bit."""
    from flliper.srt.mem_cache.sparse_mqa_kv_pool import KV_ROW_ALIGN

    params, w, cfg = ckpt
    ids = _model(ckpt).block_ids
    g = torch.Generator().manual_seed(61)
    S, D = cfg.num_residual_streams, cfg.hidden_size
    xs = {name: (torch.randn(t, S, D, generator=g) * 0.5).to(torch.float16) for name, t in (("a", 9), ("b", 5), ("c0", 7), ("c1", 6))}

    def fresh():
        m, st = _stage_of(ckpt, ids, [ids[0]])
        sd = [i for i in ids if m.blocks[str(i)].spec.mixer != M.MIXER_GDP]
        mk = lambda n: B.RowsPool(n, sd, 1, cfg.head_dim, cfg.index_head_dim, KV_ROW_ALIGN, torch.device("cpu"))   # noqa: E731
        jobs = {k: W.new_job(st, 1, [0], mk(20)) for k in ("a", "b", "c")}
        return st, sd, jobs

    # alone: c's first chunk, then a, b, c's second chunk -- each its own run_chunk
    st1, sd, alone = fresh()
    st1.run_chunk(xs["c0"], alone["c"].gdp, alone["c"].rows, 0)
    out_alone = {"a": st1.run_chunk(xs["a"], alone["a"].gdp, alone["a"].rows, 0)[0],
                 "b": st1.run_chunk(xs["b"], alone["b"].gdp, alone["b"].rows, 0)[0],
                 "c": st1.run_chunk(xs["c1"], alone["c"].gdp, alone["c"].rows, 7)[0]}
    # one pass: c's first chunk alone (its own pass), then a, b and c's second chunk in ONE pass
    st2, _sd, both = fresh()
    st2.run_chunk(xs["c0"], both["c"].gdp, both["c"].rows, 0)
    res = st2.run_chunks([W.PassItem(xs["a"], both["a"].gdp, both["a"].rows, 0), W.PassItem(xs["b"], both["b"].gdp, both["b"].rows, 0),
                          W.PassItem(xs["c1"], both["c"].gdp, both["c"].rows, 7)])
    for (k_, (out, _sn)) in zip(("a", "b", "c"), res):
        assert torch.equal(out, out_alone[k_]), f"{k_}: streams"
        for b, st_ in alone[k_].gdp.items():
            assert torch.equal(both[k_].gdp[b].S, st_.S), f"{k_}: GDP {b}"
        for L in sd:
            assert torch.equal(both[k_].rows.ik[L], alone[k_].rows.ik[L]), f"{k_}: index {L}"
            assert torch.equal(both[k_].rows.k[L], alone[k_].rows.k[L]) and torch.equal(both[k_].rows.v[L], alone[k_].rows.v[L]), f"{k_}: K/V {L}"
