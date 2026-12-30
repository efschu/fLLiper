"""v100-1224: the decode step of a GDP mixer whose projections stay PACKED (EXL3, the 422B) runs the three fused kernels, not the torch
path's chain of single operations. The REAL model class with packed matrices, filled through its own loader; Triton's interpreter runs the kernels.

  * the step on the runtime's pool (check passes of 1 / 4 / 8 tokens, one and two sequences) and the committing decode step against the mixer written out in FLOAT64 from the packed
    weights: outputs, the state after every token, the conv window. The kernels may be no further from it than the chain is; there is no equality test;
  * no operation between the products: 5 packed products, 1 for decay | beta, 3 kernels and 2 conversions (the chain: 79 launches at 4 tokens);
  * q | k | v | gate in ONE launch: a stand-in for the extension resolves every address of its tables and computes each slice by the codec, so the step is measured against FLOAT64
    through the card's own way; what keeps a launch each (one row, more than 32, slices too narrow, tables not made before a recording), and the boot's look at it with its mutant;
  * the storage: decay | beta one weight, the conv taps one table, the parameters are views of them and hold what the loader read;
  * the switch, and what stays with the chain (a prefill's row count, the switch off, a failed check);
  * the boot's check passes on it, and turns the way off, named, when q | k | v are read from the wrong place, the gate is another head's, or a taps table is stale;
  * every new launch compiles for the 5090 (sm_120) with the types the model hands over."""
import os
import subprocess
import sys

import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "models"))
import nc_ref as R  # noqa: E402

from flliper.srt.configs import mistral_large_5 as C  # noqa: E402
from flliper.srt.models import mistral_large_5 as M  # noqa: E402
from flliper.srt.models import ml5_exl3 as X  # noqa: E402

gs = pytest.importorskip("flliper.kernels.ops.mamba.gdp_step")

BITS = 5
PACKED = ("wq", "wk", "wv", "wo", "wo_gate", "w1", "w2", "shared_w1", "shared_w2", "down_proj", "up_proj", "lm_head")
#: (heads, key width, value width, Householder steps): 128-column projections (a tile of 128) and 256-column ones as in the 422B (q | k | v = 256 | 768 | 768, three steps)
SHAPES = {"narrow": (2, 64, 64, 2), "422b": (4, 64, 64, 3)}


def _params(shape):
    h, kd, vd, r = shape
    p = R.small_params()
    p.update(dim=256, hidden_dim=512, n_heads=2, head_dim=128, vocab_size=384)
    p["gdp"].update(n_qk_heads=h, n_v_heads=h, qk_head_dim=kd, v_head_dim=vd, num_householder=r, conv_kernel_size=gs.GDP_TAPS)
    p["moe"].update(expert_hidden_dim=256, expert_latent_dim=128)
    p["dsa"].update(n_heads=1, head_dim=128)
    return p


def _packed(rows, k, g, scale):
    sg = lambda n: torch.where(torch.rand(n, generator=g) < 0.5, -1.0, 1.0)   # noqa: E731
    return {"trellis": torch.randint(-32768, 32768, (k // 16, rows // 16, 16 * BITS), generator=g, dtype=torch.int32).to(torch.int16),
            "suh": (sg(k) * (torch.rand(k, generator=g) * 0.5 + 0.75) * scale).to(torch.float16),
            "svh": (sg(rows) * (torch.rand(rows, generator=g) * 0.5 + 0.75)).to(torch.float16)}


def _build(shape):
    """The host's way: built on meta, projections declared packed, the mixers' storage, then everybody else's, then the loader. -> (model, checkpoint)"""
    p = _params(shape)
    cfg = C.MistralLarge5Config(**dict(C.mistral_large_5_config_dict(p), experts_format="exl3"))
    g = torch.Generator().manual_seed(17)
    inv, ck = {}, {}
    for name, t in R.random_weights(p, seed=11).items():
        if ".experts." in name or name.endswith("qscale_weight") or name.startswith(("mtp", "vision")):
            continue
        a = C.map_checkpoint_name(name, cfg.blocks)
        if a.target.rpartition(".")[2] in PACKED:
            inv[a.target] = name[: -len(".weight")]
            for part, v in _packed(int(t.shape[0]), int(t.shape[1]), g, float(t.float().std()) * 0.9).items():
                ck[f"{inv[a.target]}.{part}"] = v
        else:
            ck[name] = t
    with torch.device("meta"):
        model = M.MistralLarge5TextModel(cfg, dtype=torch.bfloat16)
    assert X.declare(model, {t: BITS for t in inv}) == len(inv) > 10
    mixers = [b.mixer for b in model.blocks.values() if isinstance(b.mixer, M.GDPMixer)]
    assert M.materialize_gdp_fused(model, torch.device("cpu")) == len(mixers) > 0
    for mod in model.modules():
        for n, q in list(mod._parameters.items()):
            if q is not None and q.device.type == "meta":
                mod._parameters[n] = torch.nn.Parameter(torch.empty(q.shape, dtype=q.dtype), requires_grad=False)
    M.load_checkpoint(model, ck.items())
    return model, ck


@pytest.fixture(scope="module", params=sorted(SHAPES))
def mixer(request):
    was = os.environ.get("FLLIPER_ML5_MXFP8")
    os.environ["FLLIPER_ML5_MXFP8"] = "0"
    try:
        model, ck = _build(SHAPES[request.param])
        m = next(b.mixer for b in model.blocks.values() if isinstance(b.mixer, M.GDPMixer))
        m.__dict__["_test_model"] = (model, ck)
        yield m
    finally:
        os.environ.pop("FLLIPER_ML5_MXFP8") if was is None else os.environ.__setitem__("FLLIPER_ML5_MXFP8", was)


@pytest.fixture(autouse=True)
def _as_started(monkeypatch):
    monkeypatch.delenv("FLLIPER_ML5_GDP_PACKED", raising=False)
    monkeypatch.delenv(X.ENV_ONE_START, raising=False)
    monkeypatch.setenv("TRITON_INTERPRET", "1")
    M._GDP_PACKED_OFF[0] = X._ONE_OFF[0] = None
    X._SLABS.clear()
    yield
    M._GDP_PACKED_OFF[0] = X._ONE_OFF[0] = None
    X._SLABS.clear()


def _pool(m, seqs, width, seed=3):
    g = torch.Generator().manual_seed(seed)
    rnd = lambda *s, sc=1.0: torch.randn(*s, generator=g, dtype=torch.float32) * sc        # noqa: E731
    c = int(m.cw_all.shape[0])
    return dict(x=rnd(seqs * width, int(m.wq.shape[1])).to(torch.bfloat16), conv=rnd(seqs + 1, c, 3, sc=0.5).to(torch.bfloat16),
                s=rnd(seqs + 1, m.h, m.vd, m.kd, sc=0.1), slots=torch.arange(seqs, 0, -1), irows=torch.arange(seqs))


def _check_pass(m, p, seqs, width):
    ssm = torch.zeros(seqs, width, m.h, m.vd, m.kd)
    win = torch.zeros(seqs, int(m.cw_all.shape[0]), width + 2, dtype=torch.bfloat16)
    return m.verify_pool(p["x"], p["s"], p["conv"], p["slots"], ssm, win, p["irows"], width, phys=win), ssm, win


def _float64(m, p, seqs, width):
    """The mixer written out in float64 from the packed weights: products, conv, delta rule, gate, norm, out-projection."""
    x = p["x"].double()
    lin = lambda w: x @ w.dequant().double().t()                                            # noqa: E731
    raw = torch.cat([lin(m.wq), lin(m.wk), lin(m.wv)], dim=1).view(seqs, width, -1)
    ab = x @ torch.cat([m.w_decay, m.w_beta]).double().t()
    y, states, win = gs.reference_step(raw, lin(m.wo_gate).view(seqs, width, -1), ab.view(seqs, width, -1), cw=torch.cat([m.q_conv1d, m.k_conv1d, m.v_conv1d]),
                                       tail=p["conv"][p["slots"]].transpose(1, 2), s0=p["s"][p["slots"]], a_log=m.A_log, dt_bias=m.dt_bias, o_norm=m.o_norm, heads=m.h,
                                       key_dim=m.kd, value_dim=m.vd, householder=m.r, eps=float(m.eps), lower=m.lower)
    return y.view(seqs * width, -1) @ m.wo.dequant().double().t(), states, win


def _off(got, ref):
    """(output: largest error over a row's rms; state and window: largest error over the largest value)"""
    y, s, w = ref
    rms = y.pow(2).mean(-1, keepdim=True).sqrt()
    return (float(((got[0].double() - y).abs() / rms).max()), float((got[1].double() - s).abs().max() / s.abs().max()), float((got[2].double() - w).abs().max() / w.abs().max()))


@pytest.mark.parametrize("seqs,width", [(1, 4), (2, 4), (1, 8), (1, 1), (2, 3)])
def test_a_check_pass_is_no_further_from_float64_than_the_chain(mixer, seqs, width, monkeypatch):
    p = _pool(mixer, seqs, width)
    assert mixer.x3_in is not None and mixer._fused(p["x"]), "on by default"
    before = (p["s"].clone(), p["conv"].clone())
    new = _check_pass(mixer, p, seqs, width)
    assert torch.equal(p["s"], before[0]) and torch.equal(p["conv"], before[1]), "a check pass commits nothing"
    monkeypatch.setenv("FLLIPER_ML5_GDP_PACKED", "0")
    assert not mixer._fused(p["x"])
    old, ref = _check_pass(mixer, p, seqs, width), _float64(mixer, p, seqs, width)
    a, b = _off(new, ref), _off(old, ref)
    print(f"ABSTAND {seqs}x{width}: drei Kerne {a} Kette {b}")
    assert new[0].dtype == torch.bfloat16 and all(torch.isfinite(t.float()).all() for t in new)
    for what, e, f in zip(("output", "states"), a, b):
        assert e <= 1.5 * f + 1e-3, f"{what}: {e:.2e} from float64, the chain {f:.2e}"
    # the window is the products' rows in bf16. The interpreter cuts a float32 off to bf16 where the card rounds to nearest (cvt.rn.bf16.f32 in the PTX): one step of bf16 here
    assert a[0] < 0.02 and a[1] < 3e-3 and a[2] < 2 ** -7, a


def test_a_decode_step_commits_the_state_and_the_tail(mixer, monkeypatch):
    p = _pool(mixer, 2, 1, seed=5)
    y64, s64, w64 = _float64(mixer, p, 2, 1)
    s, conv = p["s"].clone(), p["conv"].clone()
    y = mixer.decode_step(p["x"], s, conv, p["slots"], conv_cm=True)
    rms = y64.pow(2).mean(-1, keepdim=True).sqrt()
    assert float(((y.double() - y64).abs() / rms).max()) < 0.02
    assert float((s[p["slots"]].double() - s64[:, 0]).abs().max() / s64.abs().max()) < 3e-3
    assert float((conv[p["slots"]].double() - w64).abs().max() / w64.abs().max()) < 2 ** -7, "the tail is the last three rows"
    assert torch.equal(s[0], p["s"][0]) and torch.equal(conv[0], p["conv"][0]), "another slot's state stays"


def _runtime(model, cfg):
    """The runtime's own state pool and hybrid backend over the model, in the dtypes it serves in (conv rows bf16, states float32)."""
    from flliper.srt.layers.attention.hybrid_linear_attn_backend import HybridLinearAttnBackend
    from flliper.srt.layers.attention.linear.gdp_backend import GDPAttnBackend
    from flliper.srt.layers.attention.sparse_mqa_backend import SparseMqaAttnBackend
    from flliper.srt.mem_cache.memory_pool import HybridReqToTokenPool
    from flliper.srt.mem_cache.sparse_mqa_kv_pool import SparseMqaTokenToKVPool

    r2t = HybridReqToTokenPool(size=4, mamba_size=8, mamba_spec_state_size=3, max_context_len=64, device="cpu", enable_memory_saver=False, cache_params=cfg.mamba2_cache_params,
                               mamba_layer_ids=cfg.gdp_layer_ids, enable_mamba_extra_buffer=False, speculative_num_draft_tokens=4, speculative_eagle_topk=1)
    pool = SparseMqaTokenToKVPool(sparse_mqa_index_head_dim=cfg.index_head_dim, size=256, dtype=torch.bfloat16, page_size=1, head_num=1, head_dim=cfg.head_dim,
                                  full_attention_layer_ids=cfg.full_attention_layer_ids, device="cpu", mamba_pool=r2t.mamba_pool)
    runner = type("Runner", (), dict(device="cpu", is_draft_worker=False, req_to_token_pool=r2t, token_to_kv_pool=pool,
                                     server_args=type("SA", (), dict(speculative_eagle_topk=1, enable_unified_memory=False))()))()
    return r2t, HybridLinearAttnBackend(SparseMqaAttnBackend(runner), GDPAttnBackend(runner), cfg.full_attention_layer_ids)


@pytest.mark.parametrize("on", ["1", "0"], ids=["three kernels", "chain"])
def test_rounds_on_the_runtimes_own_pool_from_nothing_with_commits(mixer, monkeypatch, on):
    """The way a served token takes: fresh requests (a state and a conv tail of zeros), check passes of four tokens through the real backend and pool, the runtime's commit of the accepted ones, the
    next pass from there -- two requests that accept different counts. Every accepted row and the state left behind against ONE float64 run over the accepted tokens."""
    from flliper.srt.layers.attention import hybrid_linear_attn_backend as hb
    from flliper.srt.model_executor.forward_batch_info import ForwardBatch, ForwardMode

    def scatter(dst, src, slots, steps):                                                     # the commit's two kernels want a card; this is the rule they state
        for i, (d, t) in enumerate(zip(slots.tolist(), steps.tolist())):
            if t >= 0:
                dst[:, d] = src[:, i, t]

    monkeypatch.setattr(hb, "fused_mamba_state_scatter_with_mask", scatter)
    monkeypatch.setattr(hb, "fused_conv_window_scatter_with_mask", scatter)
    monkeypatch.setenv("FLLIPER_ML5_GDP_PACKED", on)
    model, _ = mixer._test_model
    cfg, gdp = model.config, [b.mixer for b in model.blocks.values() if isinstance(b.mixer, M.GDPMixer)][:2]
    r2t, backend = _runtime(model, cfg)
    reqs, slots, total, w = [1, 2], [5, 3], 16, 4
    cache = r2t.mamba_pool.mamba_cache
    cache.temporal.normal_(), cache.conv[0].normal_()
    for r, m_ in zip(reqs, slots):
        r2t.req_index_to_mamba_index_mapping[r] = m_
        cache.temporal[:, m_] = 0.0                                                          # what the runtime hands a fresh request: nothing
        cache.conv[0][:, m_] = 0.0
    g = torch.Generator().manual_seed(21)
    rows = {(i, r): torch.randn(total, int(m.wq.shape[1]), generator=g, dtype=torch.float32).to(torch.bfloat16) for i, m in enumerate(gdp) for r in reqs}
    for r in reqs:
        rows[(0, r)][1] = 0.0                                                                # a token whose row is all zeros
    accepted, at, seen = {1: [3, 4, 1], 2: [1, 2, 4]}, {1: 0, 2: 0}, {k: [] for k in rows}
    took = []
    monkeypatch.setattr(M.GDPMixer, "_fused_step", (lambda f: lambda self, *a, **k: (took.append(1), f(self, *a, **k))[1])(M.GDPMixer._fused_step))
    for n in range(3):
        fb = ForwardBatch(forward_mode=ForwardMode.TARGET_VERIFY, batch_size=2, input_ids=torch.zeros(2 * w, dtype=torch.int64), req_pool_indices=torch.tensor(reqs),
                          seq_lens=torch.tensor([at[r] + w for r in reqs]), out_cache_loc=torch.arange(2 * w), seq_lens_sum=sum(at[r] + w for r in reqs))
        fb.positions = torch.cat([at[r] + torch.arange(w) for r in reqs])
        fb.spec_info = type("Spec", (), dict(draft_token_num=w, retrieve_next_token=None, retrieve_next_sibling=None, retrieve_parent_token=None))()
        backend.init_forward_metadata(fb)
        for i, m in enumerate(gdp):
            y = backend.forward(layer=m, forward_batch=fb, mixed_qkv=torch.cat([rows[(i, r)][at[r]: at[r] + w] for r in reqs]))
            for j, r in enumerate(reqs):
                seen[(i, r)].append(y[j * w: j * w + accepted[r][n]])
        backend.update_mamba_state_after_mtp_verify(torch.tensor([accepted[r][n] - 1 for r in reqs]), None, None, model)
        for r in reqs:
            at[r] += accepted[r][n]
    assert len(took) == (6 if on == "1" else 0), took
    for (i, r), ys in seen.items():
        m, n = gdp[i], at[r]
        p = dict(x=rows[(i, r)][:n], conv=torch.zeros(1, int(m.cw_all.shape[0]), 3), s=torch.zeros(1, m.h, m.vd, m.kd), slots=torch.zeros(1, dtype=torch.int64))
        y64, s64, win = _float64(m, p, 1, n)
        got, rms = torch.cat(ys).double(), y64.pow(2).mean(-1, keepdim=True).sqrt()
        layer, slot = r2t.mamba_map[m.layer_id], slots[reqs.index(r)]
        far = (float(((got - y64).abs() / rms.clamp_min(1e-9)).max()), float((cache.temporal[layer, slot].double() - s64[0, -1]).abs().max() / s64.abs().max()),
               float((cache.conv[0][layer, slot].double() - win[0, :, -3:]).abs().max() / win.abs().max()))
        print("POOL", on, i, r, far)
        assert got.shape == y64.shape and far[0] < 0.05 and far[1] < 1e-2 and far[2] < 2 ** -7, far


def test_a_padded_row_changes_nothing(mixer):
    """A recorded batch wider than what runs in it: its empty places carry slot -1. The rows that are there come out as without them, and nobody's state is touched."""
    p = _pool(mixer, 2, 4)
    alone = _check_pass(mixer, dict(p, x=p["x"][:4], slots=p["slots"][:1], irows=p["irows"][:1]), 1, 4)
    padded = _check_pass(mixer, dict(p, slots=torch.tensor([int(p["slots"][0]), -1])), 2, 4)
    assert torch.equal(padded[0][:4], alone[0]) and torch.equal(padded[1][0], alone[1][0]) and not bool(padded[1][1].any()) and not bool(padded[2][1].any())


class _Launches:
    """Stands in for a Triton kernel: counts, computes nothing."""

    def __init__(self, name, log):
        self.name, self.log = name, log

    def __getitem__(self, grid):
        return lambda *a, **k: self.log.append(self.name)


def test_between_the_products_there_is_nothing_but_the_three_kernels(mixer, monkeypatch):
    """The card's own way through ``products`` / ``linear`` (its extension replaced by the codec): what is launched, and with what."""
    from torch.utils._python_dispatch import TorchDispatchMode

    from flliper.kernels.ops.gemm import ml5_mmvf
    from flliper.srt.expfmt.kernel_impl import exl3_cuda
    from flliper.srt.layers.quantization import exl3 as q

    log, seen = [], []

    class Ext:
        @staticmethod
        def exl3_gemm(a, tr, y, su, had, sv, shape, mcg, mul1, sms):
            assert a.dtype == y.dtype == had.dtype == torch.float16 and a.is_contiguous() and y.is_contiguous() and had.data_ptr() != a.data_ptr()
            assert (shape, mcg, mul1, sms) == (-1, False, True, 170) and y.shape == (a.shape[0], sv.shape[0]) and a.shape[1] == su.shape[0]
            seen.append((a.data_ptr(), y))
            log.append("exl3_gemm")

    monkeypatch.setenv(X.ENV_ONE_START, "0")
    monkeypatch.setattr(X.X3Weight, "is_cuda", property(lambda self: True))
    monkeypatch.setattr(exl3_cuda, "ext", lambda: Ext)
    monkeypatch.setattr(q, "part_force_sms", lambda dev, n: 170)
    for mod, name in ((gs, "_gdp_conv_kernel"), (gs, "_gdp_conv_tok_kernel"), (gs, "_gdp_delta_kernel"), (gs, "_gdp_out_kernel"), (ml5_mmvf, "_mmvf_kernel")):
        monkeypatch.setattr(mod, name, _Launches(name, log))
    quiet = {"empty", "empty_like", "view", "slice", "select", "transpose", "detach", "alias", "expand", "_unsafe_view", "as_strided", "_reshape_alias", "t", "unsqueeze"}

    class Ops(TorchDispatchMode):
        def __torch_dispatch__(self, f, t, a=(), k=None):
            n = f._schema.name.split("::")[-1]
            if n not in quiet:
                log.append(n)
            return f(*a, **(k or {}))

    p = _pool(mixer, 1, 4)
    ssm, win = torch.zeros(1, 4, mixer.h, mixer.vd, mixer.kd), torch.zeros(1, int(mixer.cw_all.shape[0]), 6, dtype=torch.bfloat16)
    with Ops():
        mixer.verify_pool(p["x"], p["s"], p["conv"], p["slots"], ssm, win, p["irows"], 4, phys=win)
    assert log == ["_to_copy"] + ["exl3_gemm"] * 4 + ["_mmvf_kernel", "_gdp_conv_tok_kernel", "_gdp_delta_kernel", "_gdp_out_kernel", "exl3_gemm", "_to_copy"], log
    assert len({at for at, _ in seen[:4]}) == 1, "the rows become fp16 once for the four"
    ends = [int(y.data_ptr()) + 2 * y.numel() for _, y in seen[:4]]
    assert [int(y.data_ptr()) for _, y in seen[1:4]] == ends[:3], "q | k | v | gate one behind the other"


def test_decay_beta_and_the_taps_are_views_of_one_storage_and_hold_the_checkpoint(mixer):
    _, ck = mixer._test_model
    tail = mixer.x3_in.tail
    assert mixer.w_decay.data_ptr() == tail.data_ptr() and tail.shape[0] == mixer.h * (1 + mixer.r) and tail.dtype == torch.bfloat16
    assert torch.equal(tail, torch.cat([mixer.w_decay, mixer.w_beta])) and torch.equal(mixer.cw_all, torch.cat([mixer.q_conv1d, mixer.k_conv1d, mixer.v_conv1d]))
    assert [w.name for w in mixer.x3_in.heads] == ["wq", "wk", "wv", "wo_gate"] and mixer.w_in is None
    assert any(torch.equal(t.to(torch.bfloat16), mixer.w_beta) for t in ck.values() if t.shape == mixer.w_beta.shape), "filled through the views by the loader"
    twin = [n for n, _ in mixer.named_parameters()]
    assert "w_decay" in twin and "wq" not in twin and "wq__x3t" in twin and "tail" not in twin


def test_what_keeps_the_chain(mixer, monkeypatch):
    x = torch.zeros(4, int(mixer.wq.shape[1]), dtype=torch.bfloat16)
    assert mixer._fused(x)
    assert not mixer._fused(x.float()) and not mixer._fused(torch.zeros(512, x.shape[1], dtype=torch.bfloat16)), "a prefill pass multiplies the unpacked weight"
    for off in ("0", "off"):
        monkeypatch.setenv("FLLIPER_ML5_GDP_PACKED", off)
        assert not mixer._fused(x)
    monkeypatch.delenv("FLLIPER_ML5_GDP_PACKED")
    monkeypatch.setenv("TRITON_INTERPRET", "0")
    assert not mixer._fused(x), "rows in host memory and no interpreter"


def test_the_boots_check_passes_and_says_how_far(mixer):
    txt = M.gdp_packed_selftest(mixer, "cpu")
    assert M.gdp_packed_on() and "distance to float64" in txt and "nan" not in txt, txt


def test_a_check_that_did_not_see_the_new_way_is_no_pass(mixer, monkeypatch, caplog):
    monkeypatch.setenv("FLLIPER_EXL3_DENSE_UNPACK_ROWS", "8")                              # its 8 rows would be multiplied through the unpacked weight
    with caplog.at_level("ERROR"):
        txt = M.gdp_packed_selftest(mixer, "cpu")
    assert "do not take the three kernels" in txt and not M.gdp_packed_on() and "GDP-PACKED SELFTEST FAILED" in caplog.text


def _swapped(m, x):
    buf, (q, k, v, gate) = X.products(x, m.x3_in.heads)
    return torch.cat([q.flatten(), v.flatten(), k.flatten()]), gate


def _other_heads_gate(m, x):
    buf, (q, k, v, gate) = X.products(x, m.x3_in.heads)
    return buf[: buf.numel() - gate.numel()], gate.roll(m.vd, dims=1).contiguous()


def _rows_side_by_side(m, x):
    """q | k | v copied side by side, as the unpacked mixer has them: the kernels must read them one behind the other"""
    buf, (q, k, v, gate) = X.products(x, m.x3_in.heads)
    return torch.cat([q, k, v], dim=1).flatten(), gate


def _one_nan(m, x):
    """a NaN in the keys of the last row: a comparison with it is always false, so it could pass as nothing worse found"""
    buf, (q, k, v, gate) = X.products(x, m.x3_in.heads)
    k[-1, -1] = float("nan")
    return buf[: buf.numel() - gate.numel()], gate


@pytest.mark.parametrize("wrong", [_swapped, _other_heads_gate, _rows_side_by_side, _one_nan], ids=["k_and_v_swapped", "another_heads_gate", "rows_side_by_side", "a_nan"])
def test_mutant_the_boots_check_turns_a_wrong_way_off_and_names_it(mixer, monkeypatch, caplog, wrong):
    monkeypatch.setattr(X.X3In, "rows", lambda self, x: wrong(mixer, x))
    with caplog.at_level("ERROR"):
        txt = M.gdp_packed_selftest(mixer, "cpu")
    assert not M.gdp_packed_on(), txt
    line = next(r.getMessage() for r in caplog.records if "GDP-PACKED SELFTEST FAILED" in r.getMessage())
    from flliper.srt import formhp_selftest_report as rep

    assert rep.verdict(line, 40) is False and rep.name_of(line) == "GDP-PACKED"
    assert not mixer._fused(torch.zeros(4, int(mixer.wq.shape[1]), dtype=torch.bfloat16)), "the mixers keep the chain"


def test_mutant_stale_taps(mixer, monkeypatch):
    monkeypatch.setattr(mixer, "cw_all", mixer.cw_all.flip(0))
    p = _pool(mixer, 1, 4)
    new, ref = _check_pass(mixer, p, 1, 4), None
    monkeypatch.undo()
    ref = _float64(mixer, p, 1, 4)
    assert _off(new, ref)[0] > 0.1


def test_wrong_shapes_are_refused():
    z = lambda *s, dt=torch.float16: torch.zeros(*s, dtype=dt)                               # noqa: E731
    kw = dict(cw=z(640, 4, dt=torch.bfloat16), conv_buf=z(1, 640, 3, dt=torch.bfloat16), s_buf=torch.zeros(1, 2, 64, 64), slots=torch.zeros(1, dtype=torch.int64),
              a_log=torch.zeros(2), dt_bias=torch.zeros(2), o_norm=z(128), heads=2, key_dim=64, value_dim=64, householder=2, eps=1e-6, lower=None, width=4)
    ab = z(4, 6, dt=torch.bfloat16)
    for lin, gate, more in ((z(4, 640), z(4, 128), ab), (z(4 * 640), z(4, 64), ab), (z(4 * 640), z(4, 128), None), (z(4 * 640), z(4, 128, dt=torch.bfloat16), ab)):
        with pytest.raises(ValueError, match="gdp_step"):
            gs.gdp_step(lin, gate=gate, ab=more, **kw)


class _Card:
    """Stands in for the extension on a card: the products by the codec, in float64. ``exl3_mgemm`` gets ADDRESSES; each is looked up in the tensors it may point into (this mixer's rows, the
    shared slabs), so a wrong table fails here or shows in the numbers instead of corrupting a card."""

    def __init__(self, m):
        self.m, self.calls = m, []

    def _at(self, ptr):
        known = [w.part(p) for w in (*self.m.x3_in.heads, self.m.wo) for p in X.SUFFIX] + [s.flat for s in X._SLABS.values()]
        for t in known:
            off = ptr - int(t.data_ptr())
            if 0 <= off < t.numel() * t.element_size():
                return t, off
        raise AssertionError(f"address {ptr:#x} points into no tensor of the launch")

    def exl3_gemm(self, a, tr, y, su, had, sv, shape, mcg, mul1, sms):
        from flliper.srt.expfmt import exl3_codec as codec

        w = torch.from_numpy(codec.reconstruct_weight(tr.numpy(), su.numpy(), sv.numpy(), "mul1", torch_layout=True).copy()).double()
        y.copy_(a.double() @ w.t())
        self.calls.append(("each", int(a.shape[0])))

    def reconstruct_had_slice(self, out, tr, su, sv, bits, mcg, mul1, n0):
        from flliper.srt.expfmt import exl3_codec as codec

        n = int(out.shape[1])
        assert out.dtype == torch.float16 and out.is_contiguous() and tuple(out.shape) == (su.numel(), n) and n % 128 == n0 % 128 == 0 and sv.numel() == tr.shape[1] * 16 - n0
        assert (bits, bool(mcg), bool(mul1)) == (float(BITS), False, True)
        out.copy_(torch.from_numpy(codec.reconstruct_weight(tr.numpy()[:, n0 // 16: (n0 + n) // 16], su.numpy(), sv.numpy()[:n], "mul1").copy()))

    def exl3_mgemm(self, a, b, c, suh, a_had, svh, indices, weights, k, shape, mcg, mul1, lo, hi, sms, tokens, n_list, c_ptrs, strides, srcs, n_src):
        from flliper.srt.expfmt import exl3_codec as codec

        rows, k_in, n = int(a.shape[1]), int(a.shape[2]), int(n_list.numel())
        assert a.dim() == 3 and a.shape[0] == 1 and a.dtype == a_had.dtype == c.dtype == torch.float16 and tuple(a_had.shape) == (n_src, rows, k_in) and a_had.is_contiguous()
        assert (indices, weights, k, shape, bool(mcg), bool(mul1), lo, hi, sms, tokens) == (None, None, float(BITS), -1, False, True, -1, -1, 170, 1)
        assert b.dtype == suh.dtype == svh.dtype == c_ptrs.dtype == torch.long and b.numel() == svh.numel() == c_ptrs.numel() == strides.numel() == srcs.numel() == n == c.shape[0]
        for j in range(n):
            wide, full, tile = int(n_list[j]), int(strides[j]), 16 * BITS * 2
            (tr, t_off), (su, s_off), (sv, v_off), (out, o_off) = (self._at(int(p)) for p in (b[j], suh[srcs[j]], svh[j], c_ptrs[j]))
            n0 = t_off // tile * 16
            assert t_off % tile == 0 and tr.shape[1] * 16 == full == sv.numel() and v_off == 2 * n0 and s_off == 0 and su.numel() == k_in and n0 + wide <= full
            w = torch.from_numpy(codec.reconstruct_weight(tr.numpy()[:, n0 // 16: (n0 + wide) // 16], su.numpy(), sv.numpy()[n0: n0 + wide], "mul1", torch_layout=True).copy())
            y = a[0].double() @ w.double().t()
            for r in range(rows):
                out[o_off // 2 + r * full: o_off // 2 + r * full + wide] = y[r].to(torch.float16)
        self.calls.append(("one", rows, n))


@pytest.fixture()
def card(mixer, monkeypatch):
    """The mixer as on a card: its products go through the extension."""
    from flliper.srt.expfmt.kernel_impl import exl3_cuda
    from flliper.srt.layers.quantization import exl3 as q

    c = _Card(mixer)
    monkeypatch.setattr(X.X3Weight, "is_cuda", property(lambda self: True))
    monkeypatch.setattr(exl3_cuda, "ext", lambda: c)
    monkeypatch.setattr(q, "gemm_force_sms", lambda dev: 170)
    monkeypatch.setattr(mixer.x3_in, "_module", None)
    return c


def _shake(y, by):
    y.add_((torch.randn(y.shape, generator=torch.Generator().manual_seed(1)) * by * y.float().pow(2).mean().sqrt()).to(y.dtype))
    return True


def _wide(m):
    return int(m.wq.shape[0]) >= 256                                                         # slices of 128 columns are too narrow for the one launch


@pytest.mark.parametrize("seqs,width", [(1, 4), (2, 4), (1, 1)])
def test_the_step_on_the_cards_way_against_float64(mixer, card, seqs, width):
    p = _pool(mixer, seqs, width)
    assert mixer.x3_in.prepare() == _wide(mixer)
    new = _check_pass(mixer, p, seqs, width)
    one = _wide(mixer) and seqs * width > 1
    assert card.calls == ([("one", seqs * width, 8)] if one else [("each", seqs * width)] * 4) + [("each", seqs * width)], card.calls
    a = _off(new, _float64(mixer, p, seqs, width))
    assert a[0] < 0.02 and a[1] < 3e-3 and a[2] < 2 ** -7, a


def test_the_one_launch_writes_what_four_launches_write(mixer, card):
    x = torch.randn(32, int(mixer.wq.shape[1]), generator=torch.Generator().manual_seed(9))
    for rows in (2, 7, 32):
        buf, blocks = X.products(x[:rows], mixer.x3_in.heads)
        qkv, gate = mixer.x3_in.rows(x[:rows])
        assert qkv.shape == (rows * int(mixer.cw_all.shape[0]),) and gate.shape == blocks[-1].shape and qkv.is_contiguous() and gate.is_contiguous()
        assert float((torch.cat([qkv, gate.reshape(-1)]).double() - buf.double()).abs().max() / buf.double().pow(2).mean().sqrt()) < 2e-3
        assert (card.calls[-1][0] == "one") == _wide(mixer)
    if _wide(mixer):
        assert len(X._SLABS) == 1 and next(iter(X._SLABS.values())).flat.numel() == 32 * (int(mixer.cw_all.shape[0]) + mixer.h * mixer.vd)


def test_what_keeps_a_launch_each(mixer, card, monkeypatch):
    from flliper.srt.layers.quantization import exl3 as q

    if not _wide(mixer):
        assert not mixer.x3_in.prepare()
        return
    x = torch.zeros(40, int(mixer.wq.shape[1]))

    def one(rows):
        card.calls.clear()
        mixer.x3_in.rows(x[:rows])
        return card.calls[0][0] == "one"

    monkeypatch.setattr(q, "_capturing", lambda: True)
    assert not one(4) and not X._SLABS, "a recording makes nothing"
    monkeypatch.setattr(q, "_capturing", lambda: False)
    assert mixer.x3_in.prepare()
    monkeypatch.setattr(q, "_capturing", lambda: True)
    assert one(4) and one(32) and not one(1) and not one(33)
    monkeypatch.setenv(X.ENV_ONE_START, "0")
    assert not one(4)
    monkeypatch.delenv(X.ENV_ONE_START)
    monkeypatch.setenv(q.ENV_BUNDLE, "0")
    assert not one(4), "the tree's own switch for such launches holds here too"


def test_the_boots_look_at_the_one_launch_and_its_mutant(mixer, card, monkeypatch):
    mixer.x3_in.prepare()
    txt = X.one_start_check(mixer.x3_in)
    assert X.one_start_on() and (("distance to the unpacked product" in txt) == _wide(mixer)), txt
    if not _wide(mixer):
        return
    d = X.one_start_distances(mixer.x3_in, 8)
    assert d.shape == (4, 2, 2) and float(d.max()) < 5e-3 and float(d.min()) > 0, d                # both ways are fp16 roundings away from the unpacked product, no more
    # a launch that is off by itself by a few roundings more than today's, on one projection: named, whichever of the two forms is meant to be right
    real, exact, cols = card.exl3_mgemm, _Card.exl3_gemm, int(mixer.cw_all.shape[0]) + mixer.h * mixer.vd
    for noise, on in ((2e-4, True), (3e-3, False)):
        monkeypatch.setattr(X, "_ONE_OFF", [None])
        monkeypatch.setattr(card, "exl3_mgemm", lambda *a, _n=noise: (real(*a), _shake(next(iter(X._SLABS.values())).flat[: int(a[0].shape[1]) * cols], _n)) and None)
        assert "distance" in X.one_start_check(mixer.x3_in) and X.one_start_on() == on, noise
    monkeypatch.setattr(card, "exl3_mgemm", real)
    # a launch EACH that is off does not pass for the one launch's fault
    monkeypatch.setattr(X, "_ONE_OFF", [None])
    monkeypatch.setattr(card, "exl3_gemm", lambda a, tr, y, *r: (exact(card, a, tr, y, *r), _shake(y, 3e-3)) and None)
    assert "distance" in X.one_start_check(mixer.x3_in) and X.one_start_on()
    monkeypatch.undo()
    monkeypatch.setattr(X.X3Weight, "is_cuda", property(lambda self: True))
    from flliper.srt.expfmt.kernel_impl import exl3_cuda
    from flliper.srt.layers.quantization import exl3 as q

    monkeypatch.setattr(exl3_cuda, "ext", lambda: card)
    monkeypatch.setattr(q, "gemm_force_sms", lambda dev: 170)
    monkeypatch.setattr(X, "_ONE_OFF", [None])
    slabs = next(iter(X._SLABS.values()))
    monkeypatch.setattr(slabs, "at", slabs.at.roll(1, dims=1))                                 # every slice's rows into its neighbour's place
    assert "distance" in X.one_start_check(mixer.x3_in) and not X.one_start_on()
    card.calls.clear()
    mixer.x3_in.rows(torch.zeros(4, int(mixer.wq.shape[1])))
    assert card.calls == [("each", 4)] * 4 and M.gdp_packed_on(), "a launch each; the three kernels stay"


COMPILE = r'''
import torch
from flliper.test import triton_compile_check as tcc
from flliper.kernels.ops.mamba import gdp_step as gs
H, K, V, R = 40, 128, 64, 3                       # the 422B: q | k | v = 5120 | 15360 | 7680 columns, gate 2560
c, launches = H * K * (1 + R) + H * R * V, []
z = lambda *s, dt=torch.bfloat16: torch.zeros(*s, dtype=dt)
for w, b, mode in ((4, 1, "inter"), (4, 2, "inter"), (1, 1, "decode"), (8, 1, "inter")):
    kw = dict(cw=z(c, 4), conv_buf=z(b, c, 3), s_buf=z(b, H, V, K, dt=torch.float32), slots=torch.zeros(b, dtype=torch.int64), a_log=z(H, dt=torch.float32),
              dt_bias=z(H, dt=torch.float32), o_norm=z(H * V), heads=H, key_dim=K, value_dim=V, householder=R, eps=1e-6, lower=None, width=w, conv_cm=True)
    inter = (z(b, w, H, V, K, dt=torch.float32), z(b, c, w + 2), torch.zeros(b, dtype=torch.int64)) if mode == "inter" else None
    with tcc.capture(gs, "_gdp_conv_kernel") as rc, tcc.capture(gs, "_gdp_conv_tok_kernel") as rt, tcc.capture(gs, "_gdp_delta_kernel") as rd, tcc.capture(gs, "_gdp_out_kernel") as ro:
        y = gs.gdp_step(z(b * w * c, dt=torch.float16), gate=z(b * w, H * V, dt=torch.float16), ab=z(b * w, H + H * R), inter=inter, **kw)
    assert y.dtype == torch.float16 and len(rc) + len(rt) == 1 and len(rd) == len(ro) == 1 and bool(rt) == (mode == "inter")
    launches += rc + rt + rd + ro
res = tcc.compile_all(launches, cc=120)
bad = [(k, e) for k, e in res if e]
for k, e in bad[:6]:
    print("BAD", k[:160], "|", e[:300])
assert not bad, f"{len(bad)} of {len(res)} do not compile for sm_120"
print("GDP-PACKED-COMPILE OK", len(res))
'''


def test_every_new_launch_compiles_for_the_5090():
    pytest.importorskip("triton")
    env = {k: v for k, v in os.environ.items() if k != "TRITON_INTERPRET"}
    env["CUDA_VISIBLE_DEVICES"] = ""
    r = subprocess.run([sys.executable, "-c", COMPILE], env=env, capture_output=True, text=True, timeout=1500)
    out = (r.stdout or "") + (r.stderr or "")
    if "No module named 'triton.backends.nvidia'" in out or "ptxas" in out and "not found" in out:
        pytest.skip("no NVIDIA Triton backend / ptxas in this environment")
    assert r.returncode == 0 and "GDP-PACKED-COMPILE OK" in r.stdout, out[-4000:]
