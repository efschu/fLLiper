# SPDX-License-Identifier: Apache-2.0
"""formhp-exl3-1121 (device): the EXL3 tier call ON A CARD against the float64 reference, with REAL experts of the checkpoint.

What a card has to show before a boot is read: ExLlamaV3's fused MoE kernel (``exllamav3_ext.exl3_moe_coop`` through
``kernel_impl.exl3_cuda``) decodes the checkpoint's own rows to the numbers the reference codec gives --
  * one decode row and a decode batch, a row chunk larger than one launch (25 rows at top-10), a prefill chunk;
  * lanes of another tier (-1) and zero weights contribute exactly 0 (the card's partial is the sum over ITS lanes only);
  * the arena is read in place (the pointer tables), twice the same call gives the same bits.
Skipped without a card, without ``exllamav3_ext`` (FLLIPER_EXL3_EXT_DIR) or without the checkpoint (FLLIPER_EXL3_TEST_CKPT).
Prints ``EXL3-DEVICE`` lines (error against the reference, ms per call) -- the first device numbers of the format.
"""

from __future__ import annotations

import json
import os
import time

import numpy as np
import pytest
import torch

CKPT = os.environ.get("FLLIPER_EXL3_TEST_CKPT", "/models/Qwen3.8-Flash-Next-exl3-4.05bpw-turboderp")
LAYER = int(os.environ.get("FLLIPER_EXL3_TEST_LAYER", "7"))
SLOTS = int(os.environ.get("FLLIPER_EXL3_TEST_SLOTS", "24"))


def _why_not():
    if not torch.cuda.is_available():
        return "no CUDA card visible"
    if not os.path.exists(os.path.join(CKPT, "config.json")):
        return f"no checkpoint at {CKPT}"
    try:
        from flliper.srt.expfmt.kernel_impl import exl3_cuda

        exl3_cuda.ext()
    except Exception as exc:  # noqa: BLE001 -- the refusal text is the skip reason
        return str(exc)[:300]
    return None


_WHY = _why_not()
pytestmark = pytest.mark.skipif(_WHY is not None, reason=_WHY or "")


@pytest.fixture(scope="module")
def rig():
    from flliper.srt.expfmt.kernel_impl import exl3_arena as A
    from flliper.srt.layers.moe.formhp_v100_experts_exl3 import expert_record
    from flliper.srt.model_loader import exl3_dense as xd

    with open(os.path.join(CKPT, "config.json")) as fh:
        cfg = json.load(fh)
    tc = cfg.get("text_config") or cfg
    hidden, inter, top_k, n_exp = int(tc["hidden_size"]), int(tc["moe_intermediate_size"]), int(tc["num_experts_per_tok"]), int(tc["num_experts"])
    cb = str((xd.quant_config(CKPT) or {}).get("codebook") or "3inst").lower()
    experts = [int(e) for e in np.linspace(0, n_exp - 1, SLOTS).round()]          # spread over the layer's shards
    projs = [A.payload_to_projections(expert_record(CKPT, LAYER, e, hidden, inter), cb) for e in experts]
    cpu = A.block_from_projections(projs)
    dev = torch.device("cuda")
    card = A.copy_block(cpu, device=dev)
    name = torch.cuda.get_device_name(dev)
    cap = torch.cuda.get_device_capability(dev)
    print(f"\nEXL3-DEVICE card {name} sm_{cap[0]}{cap[1]}: layer {LAYER}, {SLOTS} real experts (ids {experts[0]}..{experts[-1]}), K {cpu.k13}/{cpu.k2}, "
          f"codebook {cb}, {cpu.nbytes() / SLOTS:.0f} B per slot")
    return {"A": A, "cpu": cpu, "card": card, "dev": dev, "hidden": hidden, "top_k": top_k, "name": name}


def _case(rig, rows, seed, foreign=0.3, zero=0.1):
    """Hidden rows at the model's activation scale, top-k local ids with ``foreign`` of the lanes on another tier (-1) and ``zero`` of
    the weights exactly 0."""
    g = torch.Generator().manual_seed(seed)
    x = (torch.randn(rows, rig["hidden"], generator=g) * 0.6).to(torch.bfloat16)
    ids = torch.stack([torch.randperm(SLOTS, generator=g)[: rig["top_k"]] for _ in range(rows)]).to(torch.int64)
    ids[torch.rand(ids.shape, generator=g) < foreign] = -1
    w = torch.rand(rows, rig["top_k"], generator=g).to(torch.float32)
    w = w / w.sum(-1, keepdim=True)
    w[torch.rand(w.shape, generator=g) < zero] = 0.0
    return x, ids, w


def _card(rig, x, ids, w, **kw):
    dev = rig["dev"]
    out = rig["A"].masked_moe(x.to(dev), rig["card"], ids.to(dev), w.to(dev), **kw)
    torch.cuda.synchronize(dev)
    return out


@pytest.mark.parametrize("rows", [1, 8, 25, 26, 60])
def test_the_card_gives_the_references_numbers_on_real_experts(rig, rows):
    x, ids, w = _case(rig, rows, 1000 + rows)
    want = rig["A"].masked_moe(x, rig["cpu"], ids, w, out_fp32=True).to(torch.float64)         # the float64 reference from the same bytes
    got = _card(rig, x, ids, w, out_fp32=True).detach().to("cpu").to(torch.float64)
    assert got.shape == want.shape and torch.isfinite(got).all()
    err = float((got - want).norm() / want.norm().clamp_min(1e-30))
    cos = float(torch.nn.functional.cosine_similarity(got.flatten(), want.flatten(), dim=0))
    print(f"\nEXL3-DEVICE {rig['name']} rows {rows}: rel err {err:.2e}, cos {cos:.6f}, |ref| {float(want.norm()):.3f}")
    assert cos > 0.9995 and err < 3e-2, (rows, err, cos)                                    # fp16 activations in the kernel


def test_foreign_lanes_and_zero_weights_contribute_exactly_nothing(rig):
    x, ids, w = _case(rig, 12, 77, foreign=0.0, zero=0.0)
    full = _card(rig, x, ids, w, out_fp32=True).clone()
    ids2, w2 = ids.clone(), w.clone()
    ids2[:, ::2] = -1                                                                       # every second lane lives on another tier
    half_a = _card(rig, x, ids2, w, out_fp32=True).clone()
    ids3 = ids.clone()
    ids3[:, 1::2] = -1
    half_b = _card(rig, x, ids3, w, out_fp32=True).clone()
    assert float((half_a + half_b - full).abs().max()) <= 2e-2 * float(full.abs().max())    # the tiers' partials add up to the whole
    w2[:, ::2] = 0.0                                                                        # a zero weight is the same as a foreign lane
    zero_w = _card(rig, x, ids, w2, out_fp32=True)
    assert float((zero_w - half_a).abs().max()) <= 2e-3 * float(full.abs().max())
    none = ids.clone().fill_(-1)
    assert float(_card(rig, x, none, w, out_fp32=True).abs().max()) == 0.0                  # a card without a lane returns zeros


def test_the_same_call_twice_gives_the_same_bits_and_leaves_the_arena_alone(rig):
    x, ids, w = _case(rig, 40, 5)
    before = [t.clone() for t in rig["card"].tensors()]
    a = _card(rig, x, ids, w, out_fp32=True).clone()
    b = _card(rig, x, ids, w, out_fp32=True).clone()
    assert torch.equal(a, b)
    assert all(torch.equal(p, q) for p, q in zip(before, rig["card"].tensors())), "the tier call wrote into the arena"


@pytest.mark.parametrize("rows", [1, 8, 256, 4096])
def test_time_per_tier_call(rig, rows):
    """A measurement, no gate: ms per tier call over ``SLOTS`` real experts at the model's top-k (every lane local)."""
    x, ids, w = _case(rig, rows, 9 + rows, foreign=0.0, zero=0.0)
    dev = rig["dev"]
    xd_, idd, wd = x.to(dev), ids.to(dev), w.to(dev)
    for _ in range(3):
        rig["A"].masked_moe(xd_, rig["card"], idd, wd)
    torch.cuda.synchronize(dev)
    n = 20 if rows <= 256 else 5
    t0 = time.perf_counter()
    for _ in range(n):
        out = rig["A"].masked_moe(xd_, rig["card"], idd, wd)
    torch.cuda.synchronize(dev)
    ms = (time.perf_counter() - t0) * 1e3 / n
    assert out.shape == (rows, rig["hidden"]) and torch.isfinite(out).all()
    print(f"\nEXL3-DEVICE {rig['name']} time rows {rows}: {ms:.3f} ms per tier call ({ms * 1e3 / rows:.1f} us per row, "
          f"{rows * rig['top_k']} expert calls)")


# ---------------------------------------------------------------------------------------------------------------------------------
# the FIXED layers (attention, GDN, shared expert, head) straight from their packed rows -- ExLlamaV3's exl3_gemm (nothing
# of the checkpoint is unpacked; computed as ExLlamaV3 computes it). What the card has to show before the model's linears use it:
# the checkpoint's own linears against the reference codec, the time per call from one decode row to a prefill chunk, and whether the
# launch can be recorded into a CUDA graph (the decode window is one).

DENSE = [("layers.0.linear_attn.in_proj_qkv", None), ("layers.0.linear_attn.in_proj_z", None), ("layers.0.linear_attn.out_proj", None),
         ("self_attn.q_proj", None), ("self_attn.o_proj", None), ("layers.0.mlp.shared_expert.gate_proj", None),
         ("layers.0.mlp.shared_expert.down_proj", None), ("lm_head", 2560)]


@pytest.fixture(scope="module")
def dense():
    """{suffix: (trellis, suh, svh on the card, codebook, reference weight [in, cols] float64 of the first ``cols`` outputs)}."""
    from flliper.srt.expfmt import exl3_codec as C
    from flliper.srt.model_loader import exl3_dense as xd

    lin = xd.plan(CKPT)["linears"]
    dev = torch.device("cuda")
    out = {}
    for suffix, cols in DENSE:
        hit = [l for l in lin if l[0].endswith(suffix + ".weight") and "visual" not in l[0] and not l[0].startswith("mtp.")]
        assert hit, f"no dense EXL3 linear ...{suffix} in {CKPT}"
        name, parts, k_in, n_out, k, cb, _tin, _tout = hit[0]
        arr = {}
        for part, dt in (("trellis", np.int16), ("suh", np.float16), ("svh", np.float16)):
            fn, base, ent = parts[part]
            a0, b0 = ent["data_offsets"]
            with open(os.path.join(CKPT, fn), "rb") as fh:
                fh.seek(int(base) + int(a0))
                arr[part] = np.frombuffer(fh.read(int(b0) - int(a0)), dtype=dt).reshape(ent["shape"]).copy()
        nref = min(int(cols or 1280), n_out)
        nref -= nref % 128
        ref = C.reconstruct_weight(np.ascontiguousarray(arr["trellis"][:, : nref // 16]), arr["suh"], arr["svh"][:nref], cb).astype(np.float64)
        out[suffix] = (name, torch.from_numpy(arr["trellis"]).to(dev), torch.from_numpy(arr["suh"]).to(dev), torch.from_numpy(arr["svh"]).to(dev),
                       cb, torch.from_numpy(ref), k, k_in, n_out)
    return out


def _gemm(ext, x16, tr, suh, svh, cb, fp32=False, scratch=None):
    y = torch.empty((x16.shape[0], svh.shape[0]), dtype=torch.float32 if fp32 else torch.float16, device=x16.device)
    ext.exl3_gemm(x16, tr, y, suh, scratch if scratch is not None else torch.empty_like(x16), svh, -1, cb == "mcg", cb == "mul1", 0)
    return y


@pytest.mark.parametrize("suffix", [d[0] for d in DENSE])
def test_a_fixed_layer_from_its_packed_rows_gives_the_references_numbers(dense, suffix):
    from flliper.srt.expfmt.kernel_impl import exl3_cuda

    ext = exl3_cuda.ext()
    name, tr, suh, svh, cb, ref, k, k_in, n_out = dense[suffix]
    g = torch.Generator().manual_seed(len(suffix))
    for rows in (1, 8, 200):
        x = (torch.randn(rows, k_in, generator=g) * 0.6).to(torch.float16)
        y = _gemm(ext, x.cuda().contiguous(), tr, suh, svh, cb, fp32=True)
        torch.cuda.synchronize()
        got = y[:, : ref.shape[1]].double().cpu()
        want = x.double() @ ref
        err = float((got - want).norm() / want.norm().clamp_min(1e-30))
        assert torch.isfinite(y).all() and err < 2e-2, (name, rows, err)
    print(f"\nEXL3-DEVICE dense {name} K{k} {k_in}->{n_out} ({tr.numel() * 2 / 2**20:.1f} MiB packed, {k_in * n_out * 2 / 2**20:.1f} MiB as bf16): "
          f"rel err {err:.2e} at 200 rows")


@pytest.mark.parametrize("suffix", [d[0] for d in DENSE])
def test_time_of_a_fixed_layer_from_packed_rows_against_the_same_layer_unpacked(dense, suffix):
    """A measurement, no gate: ms per call of exl3_gemm (packed) and of a plain fp16 matmul on the unpacked weight -- from one decode
    row to a prefill chunk. The first calls of a shape are printed apart (the kernel's autotuner)."""
    from flliper.srt.expfmt import exl3_codec as C
    from flliper.srt.expfmt.kernel_impl import exl3_cuda

    ext = exl3_cuda.ext()
    name, tr, suh, svh, cb, _ref, k, k_in, n_out = dense[suffix]
    dev = tr.device
    dense_w = None
    if n_out <= 16384:      # the unpacked twin on the card (not the head: 1.2 GiB)
        w = C.reconstruct_weight(tr.cpu().numpy(), suh.cpu().numpy(), svh.cpu().numpy(), cb)
        dense_w = torch.from_numpy(w).to(dev).to(torch.float16)
    line = []
    for rows in (1, 8, 256, 4096):
        x = (torch.randn(rows, k_in, device=dev) * 0.6).to(torch.float16)
        sc = torch.empty_like(x)
        first = []
        for _ in range(6):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            _gemm(ext, x, tr, suh, svh, cb, scratch=sc)
            torch.cuda.synchronize()
            first.append((time.perf_counter() - t0) * 1e3)
        n = 20 if rows <= 256 else 4
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(n):
            _gemm(ext, x, tr, suh, svh, cb, scratch=sc)
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1e3 / n
        md = float("nan")
        if dense_w is not None:
            for _ in range(3):
                x @ dense_w
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(n):
                x @ dense_w
            torch.cuda.synchronize()
            md = (time.perf_counter() - t0) * 1e3 / n
        line.append(f"rows {rows}: packed {ms:.3f} ms / unpacked {md:.3f} ms (first calls {'/'.join(f'{v:.1f}' for v in first[:4])})")
    print(f"\nEXL3-DEVICE dense time {name} K{k} {k_in}->{n_out}: " + "; ".join(line))


def test_a_packed_fixed_layer_can_be_recorded_into_a_cuda_graph_and_replayed(dense):
    """The decode window is a captured CUDA graph: after the shape's warm-up the launch must record and replay with the same numbers."""
    from flliper.srt.expfmt.kernel_impl import exl3_cuda

    ext = exl3_cuda.ext()
    name, tr, suh, svh, cb, _ref, k, k_in, n_out = dense["layers.0.linear_attn.in_proj_qkv"]
    dev = tr.device
    for rows in (1, 8):
        x = (torch.randn(rows, k_in, device=dev) * 0.6).to(torch.float16)
        sc = torch.empty_like(x)
        y = torch.empty((rows, n_out), dtype=torch.float16, device=dev)
        for _ in range(8):                                                     # warm-up outside the capture (autotuner settles)
            ext.exl3_gemm(x, tr, y, suh, sc, svh, -1, cb == "mcg", cb == "mul1", 0)
        torch.cuda.synchronize()
        want = y.clone()
        graph = torch.cuda.CUDAGraph()
        y.zero_()
        with torch.cuda.graph(graph):
            ext.exl3_gemm(x, tr, y, suh, sc, svh, -1, cb == "mcg", cb == "mul1", 0)
        y.zero_()
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(y, want), f"{name} rows {rows}: the replayed graph gives other numbers"
        x2 = (torch.randn(rows, k_in, device=dev) * 0.6).to(torch.float16)
        x.copy_(x2)                                                            # new input in the captured buffer
        graph.replay()
        torch.cuda.synchronize()
        got = y.clone()
        ext.exl3_gemm(x, tr, y, suh, sc, svh, -1, cb == "mcg", cb == "mul1", 0)
        torch.cuda.synchronize()
        assert torch.equal(got, y), f"{name} rows {rows}: replay on a new input differs from the direct call"
    print(f"\nEXL3-DEVICE dense graph {name}: capture + replay OK at rows 1 and 8")


# ---------------------------------------------------------------------------------------------------------------------------------
# the model's own way to its packed fixed layers: layers/quantization/exl3.Exl3LinearMethod on the card, with the real checkpoint

def test_the_models_packed_method_computes_a_real_fused_layer_and_the_real_head_on_the_card():
    """What the server does at build and at every forward: the method resolves a module to the checkpoint's packed linears, reads their
    rows onto the card and computes with exl3_gemm -- a fused GDN input projection (two parts side by side) and the head (fp32 logits)."""
    from flliper.srt.expfmt import exl3_codec as C
    from flliper.srt.layers.quantization import exl3 as Q

    qc = Q.Exl3Config(bits=4.05, codebook="mul1", model_dir=CKPT)
    dev = torch.device("cuda")
    g = torch.Generator().manual_seed(12)

    def ref_cols(part, cols):
        name, parts, k_in, n_out, k, cb = part
        arr = {}
        for leaf, dt in (("trellis", np.int16), ("suh", np.float16), ("svh", np.float16)):
            fn, base, ent = parts[leaf]
            a0, b0 = ent["data_offsets"]
            with open(os.path.join(CKPT, fn), "rb") as fh:
                fh.seek(int(base) + int(a0))
                arr[leaf] = np.frombuffer(fh.read(int(b0) - int(a0)), dtype=dt).reshape(ent["shape"])
        return C.reconstruct_weight(np.ascontiguousarray(arr["trellis"][:, : cols // 16]), arr["suh"], arr["svh"][:cols], cb).astype(np.float64)

    # a fused module: in_proj_qkv | in_proj_z
    prefix = "model.layers.0.linear_attn.in_proj_qkvz"
    parts = Q.linear_parts(CKPT, prefix)
    assert parts and len(parts) == 2, parts and [p[0] for p in parts]
    lay = torch.nn.Module()
    with torch.device(dev):
        Q.Exl3LinearMethod(qc, prefix, parts).create_weights(lay, parts[0][2], [p[3] for p in parts], parts[0][2], sum(p[3] for p in parts), torch.bfloat16)
    assert lay.exl3_trellis_0.is_cuda and lay.exl3_trellis_1.is_cuda
    m = Q.Exl3LinearMethod(qc, prefix, parts)
    x = (torch.randn(9, parts[0][2], generator=g) * 0.6).to(torch.bfloat16)
    y = m.apply(lay, x.to(dev))
    torch.cuda.synchronize()
    assert y.dtype == torch.bfloat16 and tuple(y.shape) == (9, parts[0][3] + parts[1][3]) and torch.isfinite(y).all()
    off, worst = 0, 0.0
    for p in parts:
        want = x.double() @ torch.from_numpy(ref_cols(p, 1280))
        got = y[:, off:off + 1280].double().cpu()
        worst = max(worst, float((got - want).norm() / want.norm()))
        off += p[3]
    assert worst < 2e-2, worst
    # the head
    hp = Q.linear_parts(CKPT, "lm_head")
    assert hp and len(hp) == 1
    head = torch.nn.Module()
    hm = Q.Exl3LinearMethod(qc, "lm_head", hp, fp32_out=True)
    with torch.device(dev):
        hm.create_weights(head, hp[0][2], [hp[0][3]], hp[0][2], hp[0][3], torch.bfloat16)
    hs = (torch.randn(4, hp[0][2], generator=g) * 0.6).to(torch.bfloat16)
    logits = hm.apply(head, hs.to(dev))
    torch.cuda.synchronize()
    want = hs.double() @ torch.from_numpy(ref_cols(hp[0], 2560))
    got = logits[:, :2560].double().cpu()
    herr = float((got - want).norm() / want.norm())
    assert logits.dtype == torch.float32 and tuple(logits.shape) == (4, hp[0][3]) and herr < 2e-2, herr
    assert torch.equal(got.argmax(-1), want.argmax(-1))
    print(f"\nEXL3-DEVICE method {prefix}: 2 parts, rel err {worst:.2e}; lm_head fp32 logits rel err {herr:.2e} (first 2560 classes), "
          f"card holds {sum(p.numel() * p.element_size() for p in lay.parameters()) / 2**20:.1f} + "
          f"{sum(p.numel() * p.element_size() for p in head.parameters()) / 2**20:.1f} MiB packed")


@pytest.mark.parametrize("rows", [1, 8, 256, 1021, 4093])
def test_time_of_the_kernels_own_tuning_against_a_forced_launch(dense, rows):
    """A measurement, no gate: exl3_gemm with its autotuner (first call of a row count tunes) against force_num_sms (no tuner)."""
    from flliper.srt.expfmt.kernel_impl import exl3_cuda

    ext = exl3_cuda.ext()
    name, tr, suh, svh, cb, _ref, k, k_in, n_out = dense["layers.0.linear_attn.out_proj"]
    dev = tr.device
    x = (torch.randn(rows + 3, k_in, device=dev) * 0.6).to(torch.float16)        # a row count no other test used: the tuner starts cold
    sc = torch.empty_like(x)
    y = torch.empty((rows + 3, n_out), dtype=torch.float16, device=dev)
    sms = torch.cuda.get_device_properties(dev).multi_processor_count

    def run(force, n):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(n):
            ext.exl3_gemm(x, tr, y, suh, sc, svh, -1, cb == "mcg", cb == "mul1", force)
        torch.cuda.synchronize()
        return (time.perf_counter() - t0) * 1e3 / n

    f_first = run(sms, 1)
    f = run(sms, 20)
    yf = y.clone()
    t_first = run(0, 1)
    t = run(0, 20)
    # two kernel shapes may sum in another order: the numbers agree to fp16 rounding, not always to the bit (seen at 259 rows)
    diff = float((y.float() - yf.float()).abs().max() / yf.float().abs().max().clamp_min(1e-9))
    print(f"\nEXL3-DEVICE dense tuner {name} rows {rows + 3}: forced({sms} SMs) first {f_first:.2f} ms then {f:.3f} ms; tuned first {t_first:.1f} ms "
          f"then {t:.3f} ms; max rel diff {diff:.1e}")
    assert diff < 5e-3, diff


def test_time_of_every_fixed_layer_at_the_decode_row_counts_and_as_one_recorded_graph(dense):
    """A measurement with one gate (finite numbers): the third boot (21.11.) died with the host silent at the first attention layer
    of a decode round (bs 8, 72 rows). Every dense geometry at the decode row counts through the model's launch (fixed, no tuner) --
    one launch must stay in the sub-millisecond range --, then all of them recorded into ONE CUDA graph and replayed 50 times."""
    from flliper.srt.expfmt.kernel_impl import exl3_cuda
    from flliper.srt.layers.quantization import exl3 as Q

    ext = exl3_cuda.ext()
    dev = torch.device("cuda")
    sms = Q.gemm_force_sms(dev)
    worst = (0.0, "")
    for rows in (9, 18, 36, 72, 128):
        for suffix, (name, tr, suh, svh, cb, _ref, k, k_in, n_out) in dense.items():
            x = (torch.randn(rows, k_in, device=dev) * 0.6).to(torch.float16)
            sc = torch.empty_like(x)
            y = torch.empty((rows, n_out), dtype=torch.float16, device=dev)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            ext.exl3_gemm(x, tr, y, suh, sc, svh, -1, cb == "mcg", cb == "mul1", sms)
            torch.cuda.synchronize()
            first = (time.perf_counter() - t0) * 1e3
            t0 = time.perf_counter()
            for _ in range(10):
                ext.exl3_gemm(x, tr, y, suh, sc, svh, -1, cb == "mcg", cb == "mul1", sms)
            torch.cuda.synchronize()
            ms = (time.perf_counter() - t0) * 1e3 / 10
            assert torch.isfinite(y).all(), (name, rows)
            if max(first, ms) > worst[0]:
                worst = (max(first, ms), f"{name} rows {rows} first {first:.2f} ms then {ms:.3f} ms")
    print(f"\nEXL3-DEVICE dense decode shapes (forced {sms} SMs): slowest launch {worst[1]}")
    rows = 72
    bufs = []
    for suffix, (name, tr, suh, svh, cb, _ref, k, k_in, n_out) in dense.items():
        x = (torch.randn(rows, k_in, device=dev) * 0.6).to(torch.float16)
        bufs.append((x, torch.empty_like(x), torch.empty((rows, n_out), dtype=torch.float16, device=dev), tr, suh, svh, cb))

    def run_all():
        for x, sc, y, tr, suh, svh, cb in bufs:
            ext.exl3_gemm(x, tr, y, suh, sc, svh, -1, cb == "mcg", cb == "mul1", sms)

    run_all()
    torch.cuda.synchronize()
    want = [b[2].clone() for b in bufs]
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run_all()
    for b in bufs:
        b[2].zero_()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(50):
        graph.replay()
    torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) * 1e3 / 50
    assert all(torch.equal(b[2], w) for b, w in zip(bufs, want)), "the replayed graph gives other numbers"
    print(f"\nEXL3-DEVICE dense graph of {len(bufs)} fixed layers at {rows} rows: {ms:.3f} ms per replay")


# ---------------------------------------------------------------------------------------------------------------------------------
# the GROUPED expert kernel (exl3_moe + exl3_moe_gather): tier calls of more rows than one cooperative launch (26 rows up at top-10).
# The tests above already run it at 26 / 60 / 256 / 4096 rows (the default); here: its mask, its time against the cooperative kernel
# in row chunks at the bs 8 verify size, and a recorded CUDA graph.

def test_the_grouped_kernel_masks_foreign_lanes_and_zero_weights(rig, monkeypatch):
    from flliper.srt.expfmt.kernel_impl import exl3_cuda

    monkeypatch.setenv(exl3_cuda.ENV_GROUPED, "1")
    x, ids, w = _case(rig, 72, 311, foreign=0.0, zero=0.0)
    full = _card(rig, x, ids, w, out_fp32=True).clone()
    ids2, ids3, w2 = ids.clone(), ids.clone(), w.clone()
    ids2[:, ::2] = -1
    ids3[:, 1::2] = -1
    half_a = _card(rig, x, ids2, w, out_fp32=True).clone()
    half_b = _card(rig, x, ids3, w, out_fp32=True).clone()
    assert float((half_a + half_b - full).abs().max()) <= 2e-2 * float(full.abs().max())
    w2[:, ::2] = 0.0
    assert float((_card(rig, x, ids, w2, out_fp32=True) - half_a).abs().max()) <= 2e-3 * float(full.abs().max())
    assert float(_card(rig, x, ids.clone().fill_(-1), w, out_fp32=True).abs().max()) == 0.0
    want = rig["A"].masked_moe(x, rig["cpu"], ids, w, out_fp32=True).to(torch.float64)
    err = float((full.double().cpu() - want).norm() / want.norm())
    print(f"\nEXL3-DEVICE grouped {rig['name']} rows 72: rel err {err:.2e}")
    assert err < 3e-2, err


@pytest.mark.parametrize("rows", [27, 40, 48, 56, 64, 72, 256, 1024])   # 40..64 = five to eight seats' decode rows: where does the grouped kernel start to win?
def test_time_grouped_against_cooperative_chunks(rig, rows, monkeypatch):
    """A measurement, no gate: ms per tier call through the grouped kernel (default) and through the cooperative kernel in 25-row
    chunks (FLLIPER_EXL3_MOE_GROUPED=0, the first boots' path)."""
    from flliper.srt.expfmt.kernel_impl import exl3_cuda

    x, ids, w = _case(rig, rows, 400 + rows, foreign=0.3, zero=0.0)
    dev = rig["dev"]
    xd_, idd, wd = x.to(dev), ids.to(dev), w.to(dev)

    def run(n):
        # 30 calls before the clock: a new row count is a new launch shape (ExLlamaV3 tunes a shape at its first calls); then the BEST of three
        # timed series. FINDING gap X3A37 (22.11.): with 3 warm-up calls and one series the grouped kernel read 0.47 / 0.52 / 0.39 / 0.41 / 0.50
        # / 0.62 ms at 27 / 40 / 48 / 56 / 64 / 72 rows on the 5090 -- not monotonic, and 0.62 where 21.11. had read 0.38: no ground for a bound
        for _ in range(30):
            rig["A"].masked_moe(xd_, rig["card"], idd, wd)
        torch.cuda.synchronize(dev)
        best, o = float("inf"), None
        for _rep in range(3):
            t0 = time.perf_counter()
            for _ in range(n):
                o = rig["A"].masked_moe(xd_, rig["card"], idd, wd, out_fp32=True)
            torch.cuda.synchronize(dev)
            best = min(best, (time.perf_counter() - t0) * 1e3 / n)
        return best, o.clone()

    n = 20 if rows <= 256 else 5
    tg = tc = float("inf")
    og = oc = None
    for _order in range(2):                                            # both kernels twice, alternating: neither is always the first after an idle card
        monkeypatch.setenv(exl3_cuda.ENV_GROUPED, "1")
        # the grouped arm IS the grouped kernel at every row count above one cooperative launch (below GROUPED_MIN_ROWS both arms ran the
        # cooperative kernel up to 22.11.: "rows 27: grouped 0.186 ms, cooperative chunks 0.184 ms" compared the kernel with itself)
        monkeypatch.setenv(exl3_cuda.ENV_GROUPED_MIN_ROWS, "2")
        t, og = run(n)
        tg = min(tg, t)
        monkeypatch.setenv(exl3_cuda.ENV_GROUPED, "0")
        t, oc = run(n)
        tc = min(tc, t)
    diff = float((og - oc).abs().max() / oc.abs().max().clamp_min(1e-9))
    print(f"\nEXL3-DEVICE grouped time {rig['name']} rows {rows}: grouped {tg:.3f} ms, cooperative chunks {tc:.3f} ms ({tc / tg:.2f}x); "
          f"max rel diff {diff:.1e}; buffers {exl3_cuda.fused_buffer_bytes(dev, rig['hidden'], 640, rig['top_k']) / 2**20:.0f} MiB")
    assert diff < 2e-2, diff


def test_the_grouped_kernel_can_be_recorded_into_a_cuda_graph_and_replayed(rig, monkeypatch):
    """A bs 8 verify round (72 rows) is part of the captured decode graph: sort, counts, the fused launch and the gather must record
    and replay with the same numbers on new inputs."""
    from flliper.srt.expfmt.kernel_impl import exl3_cuda

    monkeypatch.setenv(exl3_cuda.ENV_GROUPED, "1")
    dev = rig["dev"]
    x, ids, w = _case(rig, 72, 77, foreign=0.3, zero=0.05)
    xd_, idd, wd = x.to(dev), ids.to(dev), w.to(dev)
    for _ in range(3):
        rig["A"].masked_moe(xd_, rig["card"], idd, wd, out_fp32=True)
    torch.cuda.synchronize(dev)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = rig["A"].masked_moe(xd_, rig["card"], idd, wd, out_fp32=True)
    x2, ids2, w2 = _case(rig, 72, 78, foreign=0.3, zero=0.05)
    xd_.copy_(x2.to(dev)); idd.copy_(ids2.to(dev)); wd.copy_(w2.to(dev))
    graph.replay()
    torch.cuda.synchronize(dev)
    got = out.clone()
    want = rig["A"].masked_moe(xd_, rig["card"], idd, wd, out_fp32=True)
    torch.cuda.synchronize(dev)
    assert torch.equal(got, want), "the replayed graph differs from the direct call on the new input"
    print(f"\nEXL3-DEVICE grouped graph {rig['name']}: capture + replay OK at 72 rows")


# ---------------------------------------------------------------------------------------------------------------------------------
# the prefill's way through a fixed layer: a TRANSIENT unpacked weight (layers/quantization/exl3.unpack_min_rows; prefill
# and decode never run at the same time, the prefill takes the fastest way)

@pytest.mark.parametrize("prefix", ["model.layers.0.linear_attn.in_proj_qkvz", "model.layers.0.linear_attn.out_proj",
                                    "model.layers.0.mlp.shared_expert.gate_up_proj", "model.layers.0.mlp.shared_expert.down_proj"])
def test_a_prefill_sized_call_through_the_transient_unpacked_weight_on_the_card(prefix, monkeypatch):
    """The real layer at 1024 and 4096 rows: the unpack path against the packed kernel's numbers (same card, same rows), and the time of
    both -- a measurement with one gate (the two ways agree to fp16 rounding)."""
    from flliper.srt.layers.quantization import exl3 as Q

    qc = Q.Exl3Config(bits=4.05, codebook="mul1", model_dir=CKPT)
    dev = torch.device("cuda")
    parts = Q.linear_parts(CKPT, prefix)
    assert parts, prefix
    lay = torch.nn.Module()
    m = Q.Exl3LinearMethod(qc, prefix, parts)
    with torch.device(dev):
        m.create_weights(lay, parts[0][2], [p[3] for p in parts], parts[0][2], sum(p[3] for p in parts), torch.bfloat16)
    line = []
    for rows in (512, 1024, 4096):
        x = (torch.randn(rows, parts[0][2], device=dev) * 0.6).to(torch.bfloat16)

        def run(n):
            for _ in range(2):
                m.apply(lay, x)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(n):
                y = m.apply(lay, x)
            torch.cuda.synchronize()
            return (time.perf_counter() - t0) * 1e3 / n, y.clone()

        monkeypatch.setenv(Q.ENV_UNPACK_ROWS, "1")
        tu, yu = run(5)
        monkeypatch.setenv(Q.ENV_UNPACK_ROWS, "0")
        tp, yp = run(5)
        diff = float((yu.float() - yp.float()).norm() / yp.float().norm().clamp_min(1e-9))
        assert torch.isfinite(yu).all() and diff < 1e-2, (prefix, rows, diff)
        line.append(f"rows {rows}: unpack {tu:.3f} ms / packed {tp:.3f} ms ({tp / tu:.2f}x)")
    buf = sum(int(b.numel()) * 2 for b in Q._UNPACK_BUF.values()) / 2**20
    print(f"\nEXL3-DEVICE dense unpack {prefix}: " + "; ".join(line) + f"; scratch {buf:.0f} MiB")


@pytest.mark.parametrize("rows", [72, 256, 832, 4096])
def test_time_grouped_against_cooperative_chunks_at_a_cards_real_arena(rig, rows, monkeypatch):
    """A measurement, no gate -- the one that counts for the default: an arena as wide as a card's real one (168 slots of a layer: the
    24 real experts repeated), top-10 with 40 % of the lanes on other tiers -- about 9 rows per expert in a 256-row chunk, not 75.
    Boot gap X3A12, 5090: 72 rows 0.79 / 0.69 ms, 256 rows 2.78 / 0.78 ms, 832 rows 9.06 / 3.00 ms, 4096 rows 44.1 / 12.1 ms
    (cooperative chunks / grouped). It cleared the grouped kernel of boot X3A11's 4.4 s prefill windows (those were the cold stream's
    CPU fall-back)."""
    from flliper.srt.expfmt.kernel_impl import exl3_arena as A
    from flliper.srt.expfmt.kernel_impl import exl3_cuda

    dev = rig["dev"]
    wide = 168
    idx = torch.arange(wide, device=dev) % SLOTS
    blk = A.Exl3ArenaBlock(codebook=rig["card"].codebook, **{f: getattr(rig["card"], f).index_select(0, idx).contiguous() for f in A.FIELDS})
    g = torch.Generator().manual_seed(rows)
    x = (torch.randn(rows, rig["hidden"], generator=g) * 0.6).to(torch.bfloat16).to(dev)
    ids = torch.stack([torch.randperm(wide, generator=g)[: rig["top_k"]] for _ in range(rows)]).to(torch.int64)
    ids[torch.rand(ids.shape, generator=g) < 0.4] = -1
    ids = ids.to(dev)
    w = torch.rand(rows, rig["top_k"], generator=g).to(dev)

    def run(n):
        for _ in range(2):
            A.masked_moe(x, blk, ids, w)
        torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        for _ in range(n):
            o = A.masked_moe(x, blk, ids, w, out_fp32=True)
        torch.cuda.synchronize(dev)
        return (time.perf_counter() - t0) * 1e3 / n, o.clone()

    n = 10 if rows <= 256 else 3
    monkeypatch.setenv(exl3_cuda.ENV_GROUPED, "0")
    tc, oc = run(n)
    monkeypatch.setenv(exl3_cuda.ENV_GROUPED, "1")
    tg, og = run(n)
    diff = float((og - oc).abs().max() / oc.abs().max().clamp_min(1e-9))
    print(f"\nEXL3-DEVICE wide arena {rig['name']} {wide} slots rows {rows}: cooperative chunks {tc:.3f} ms, grouped {tg:.3f} ms "
          f"(grouped/cooperative {tg / tc:.2f}x); max rel diff {diff:.1e}")
    assert diff < 2e-2, diff


@pytest.mark.parametrize("prefix", ["model.layers.0.linear_attn.in_proj_qkvz", "model.layers.3.self_attn.qkv_proj"])
def test_time_of_a_fused_module_as_the_server_runs_it_and_where_it_goes(prefix):
    """A measurement, no gate (the smaller weights should make the decode FASTER -- FORMHP-DENSECLOCK-FINE of boot X3A15
    at 8 rows: q/k/v 197 us against 88 us for the NVFP4 boots' one bf16 product, in_proj 54 against 45 us). The fused module through
    ``Exl3LinearMethod.apply`` as ONE recorded graph at the decode's row counts, and its pieces on their own: the kernel launches
    alone (fp16 in, per-part buffers), the two dtype conversions, the concatenation; against one bf16 product of the same shape."""
    from flliper.srt.expfmt.kernel_impl import exl3_cuda
    from flliper.srt.layers.quantization import exl3 as Q

    parts = Q.linear_parts(CKPT, prefix)
    if not parts:
        pytest.skip(f"{prefix}: not a packed module of this checkpoint")
    qc = Q.Exl3Config(bits=4.05, codebook="mul1", model_dir=CKPT)
    dev = torch.device("cuda")
    lay = torch.nn.Module()
    m = Q.Exl3LinearMethod(qc, prefix, parts)
    with torch.device(dev):
        m.create_weights(lay, parts[0][2], [p[3] for p in parts], parts[0][2], sum(p[3] for p in parts), torch.bfloat16)
    ext = exl3_cuda.ext()
    k_in, n_tot = int(parts[0][2]), sum(int(p[3]) for p in parts)
    wref = (torch.randn(n_tot, k_in, device=dev) * 0.02).to(torch.bfloat16)          # a bf16 weight of the same shape (the NVFP4 boots' form)
    sms = Q.gemm_force_sms(dev)
    line = []
    for rows in (1, 8, 16):
        x = (torch.randn(rows, k_in, device=dev) * 0.6).to(torch.bfloat16)
        a = x.to(torch.float16).contiguous()
        scratch = torch.empty_like(a)
        bufs = [torch.empty((rows, int(p[3])), dtype=torch.float16, device=dev) for p in parts]

        def kernels():
            for i, (p, b) in enumerate(zip(parts, bufs)):
                ext.exl3_gemm(a, getattr(lay, f"exl3_trellis_{i}"), b, getattr(lay, f"exl3_suh_{i}"), scratch, getattr(lay, f"exl3_svh_{i}"),
                              -1, p[5] == "mcg", p[5] == "mul1", sms)

        pieces = {"apply": lambda: m.apply(lay, x), "kernels": kernels, "to_fp16": lambda: x.to(torch.float16),
                  "cat": lambda: torch.cat(bufs, dim=1), "to_bf16": lambda: bufs[0].to(torch.bfloat16), "bf16_product": lambda: x @ wref.t()}
        t = {}
        for name, fn in pieces.items():
            for _ in range(3):
                fn()
            torch.cuda.synchronize()
            gr = torch.cuda.CUDAGraph()
            with torch.cuda.graph(gr):
                fn()
            torch.cuda.synchronize()
            n = 200
            t0 = time.perf_counter()
            for _ in range(n):
                gr.replay()
            torch.cuda.synchronize()
            t[name] = (time.perf_counter() - t0) * 1e6 / n
        line.append(f"rows {rows}: apply {t['apply']:.1f} us = kernels {t['kernels']:.1f} ({len(parts)} launches) + to_fp16 {t['to_fp16']:.1f} + "
                    f"cat {t['cat']:.1f} + to_bf16 {t['to_bf16']:.1f}; one bf16 product {t['bf16_product']:.1f} us")
    print(f"\nEXL3-DEVICE fused {prefix} {k_in}->{n_tot} in {len(parts)} parts (recorded graphs, replayed): " + " | ".join(line))


@pytest.mark.parametrize("prefix", ["model.layers.3.self_attn.qkv_proj", "model.layers.0.linear_attn.in_proj_qkvz"])
def test_time_of_the_parts_by_launch_shape_and_as_one_sliced_mgemm(prefix):
    """A measurement for the next step (dense kernels at the memory bandwidth), no gate. FINDING gap X3A19: q/k/v at 8 rows = 90 us
    for three launches against 22.6 us at one row and 20.6 us for one bf16 product. Two candidates, both ExLlamaV3's own:
      * the launch shape: this code forces every launch onto all SMs (``gemm_force_sms``, against the tuner's synchronous first
        call); the kernel's own choice (force 0: tuned, first call named) and smaller forced grids, per part;
      * ONE launch for the whole module: ``exl3_mgemm`` in sliced mode (ExLlamaV3 ``SlicedMultiLinear`` / ``project_qkv_sliced``:
        equal-width column slices of the parts, one input transform per part) -- its numbers against the per-part launches."""
    import math

    from flliper.srt.expfmt.kernel_impl import exl3_cuda
    from flliper.srt.layers.quantization import exl3 as Q

    parts = Q.linear_parts(CKPT, prefix)
    if not parts:
        pytest.skip(f"{prefix}: not a packed module of this checkpoint")
    qc = Q.Exl3Config(bits=4.05, codebook="mul1", model_dir=CKPT)
    dev = torch.device("cuda")
    lay = torch.nn.Module()
    with torch.device(dev):
        Q.Exl3LinearMethod(qc, prefix, parts).create_weights(lay, parts[0][2], [p[3] for p in parts], parts[0][2], sum(p[3] for p in parts), torch.bfloat16)
    ext = exl3_cuda.ext()
    k_in, widths, K, cb = int(parts[0][2]), [int(p[3]) for p in parts], int(parts[0][4]), parts[0][5]
    tr = [getattr(lay, f"exl3_trellis_{i}") for i in range(len(parts))]
    su = [getattr(lay, f"exl3_suh_{i}") for i in range(len(parts))]
    sv = [getattr(lay, f"exl3_svh_{i}") for i in range(len(parts))]
    sms_all = Q.gemm_force_sms(dev)

    def graph_us(fn, n=200):
        for _ in range(3):
            fn()
        torch.cuda.synchronize()
        gr = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gr):
            fn()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(n):
            gr.replay()
        torch.cuda.synchronize()
        return (time.perf_counter() - t0) * 1e6 / n

    # the sliced bundle's tables (built eagerly, outside any capture)
    width = math.gcd(*widths)
    sliced_ok = width % 128 == 0 and width >= 256 and callable(getattr(ext, "exl3_mgemm", None))
    tgt = [(i, n0) for i, n in enumerate(widths) for n0 in range(0, n, width)]
    if sliced_ok:
        p_tr = torch.tensor([tr[i].data_ptr() + (n0 // 16) * int(tr[i].shape[-1]) * tr[i].element_size() for i, n0 in tgt], dtype=torch.long, device=dev)
        p_sv = torch.tensor([sv[i].data_ptr() + n0 * sv[i].element_size() for i, n0 in tgt], dtype=torch.long, device=dev)
        p_su = torch.tensor([s.data_ptr() for s in su], dtype=torch.long, device=dev)
        n_list = torch.full((len(tgt),), width, dtype=torch.int32, device=dev)
        strides = torch.tensor([widths[i] for i, _ in tgt], dtype=torch.int32, device=dev)
        srcs = torch.tensor([i for i, _ in tgt], dtype=torch.int32, device=dev)
        carrier = torch.empty((1, 1, width), dtype=torch.float16, device=dev)
    lines = []
    for rows in (1, 8, 16):
        a = (torch.randn(rows, k_in, device=dev) * 0.6).to(torch.float16).contiguous()
        scratch = torch.empty_like(a)
        refs = [torch.empty((rows, n), dtype=torch.float16, device=dev) for n in widths]

        def part(i, sms, out=None):
            ext.exl3_gemm(a, tr[i], refs[i] if out is None else out, su[i], scratch, sv[i], -1, cb == "mcg", cb == "mul1", sms)

        # the kernel's own launch choice: the first call of every part tunes (named), then timed like the others
        t0 = time.perf_counter()
        for i in range(len(parts)):
            part(i, 0)
        torch.cuda.synchronize()
        first_auto_ms = (time.perf_counter() - t0) * 1e3
        auto = [refs[i].clone() for i in range(len(parts))]
        for i in range(len(parts)):
            part(i, sms_all)
        torch.cuda.synchronize()
        for i in range(len(parts)):                                   # the launch shape changes no number beyond fp16 rounding
            d = float((auto[i].float() - refs[i].float()).abs().max() / refs[i].float().abs().max().clamp_min(1e-9))
            assert d < 2e-3, (prefix, rows, i, d)
        per = []
        for i, n in enumerate(widths):
            ts = {s: graph_us(lambda i=i, s=s: part(i, s)) for s in (sms_all, 0) + ((32, 8) if n <= 1024 else (64,))}
            per.append(f"{n}: " + " ".join(f"sms{s}={v:.1f}" for s, v in ts.items()))
        t_forced = graph_us(lambda: [part(i, sms_all) for i in range(len(parts))])
        t_auto = graph_us(lambda: [part(i, 0) for i in range(len(parts))])
        t_sl = float("nan")
        if sliced_ok:
            outs = [torch.empty((rows, n), dtype=torch.float16, device=dev) for n in widths]
            c_ptrs = torch.tensor([outs[i].data_ptr() + n0 * outs[i].element_size() for i, n0 in tgt], dtype=torch.long, device=dev)
            had = torch.empty((len(parts), rows, k_in), dtype=torch.float16, device=dev)

            def sliced(force=0):
                ext.exl3_mgemm(a.view(1, rows, k_in), p_tr, carrier.expand(len(tgt), rows, width), p_su, had, p_sv, None, None, float(K), -1,
                               cb == "mcg", cb == "mul1", -1, -1, force, 1, n_list, c_ptrs, strides, srcs, len(parts))

            sliced()
            torch.cuda.synchronize()
            dmax, dl2 = 0.0, 0.0
            for i in range(len(parts)):
                o, r = outs[i].float(), refs[i].float()
                # another kernel, another summation order in fp16 (gap X3A19: 0.5-0.75 % of the largest element): named, bounded loosely
                dmax = max(dmax, float((o - r).abs().max() / r.abs().max().clamp_min(1e-9)))
                dl2 = max(dl2, float((o - r).norm() / r.norm().clamp_min(1e-9)))
                assert torch.isfinite(outs[i]).all() and dmax < 3e-2, (prefix, rows, i, dmax)
            t_sl = graph_us(sliced)
            # the FIXED launch (force_num_sms > 0: no tuner -- what the server runs): its numbers and its time
            keep = [o.clone() for o in outs]
            sliced(sms_all)
            torch.cuda.synchronize()
            dfix = max(float((o.float() - k_.float()).abs().max() / k_.float().abs().max().clamp_min(1e-9)) for o, k_ in zip(outs, keep))
            assert dfix < 3e-2, (prefix, rows, dfix)
            t_fix = graph_us(lambda: sliced(sms_all))
            sl_txt = (f"{t_sl:.1f} us tuned / {t_fix:.1f} us FIXED launch ({len(tgt)} slices of {width}; vs the per-part launches: rel L2 "
                      f"{dl2:.1e}, max {dmax:.1e}; fixed vs tuned max {dfix:.1e})")
        else:
            sl_txt = "n/a"
        lines.append(f"rows {rows}: all parts forced {t_forced:.1f} us, own choice {t_auto:.1f} us (first calls {first_auto_ms:.0f} ms), "
                     f"ONE sliced mgemm {sl_txt} | per part " + "; ".join(per))
    print(f"\nEXL3-DEVICE launch {prefix} {k_in}->{'+'.join(map(str, widths))} K{K}: " + " || ".join(lines))


@pytest.mark.parametrize("prefix", ["model.layers.3.self_attn.qkv_proj", "model.layers.0.linear_attn.in_proj_qkvz"])
def test_the_method_runs_a_fused_module_as_one_launch_on_the_card(prefix, monkeypatch):
    """The server's own path (Exl3LinearMethod.apply, bundle_on): at 2..32 rows a module of several parts is ONE exl3_mgemm in sliced
    mode with a fixed launch -- against the float64 reference of the checkpoint's rows, against the launch per part, recorded into a
    CUDA graph and replayed on a new input; a first call INSIDE a capture (no tables yet) runs per part and gives the same numbers."""
    from flliper.srt.expfmt import exl3_codec as C
    from flliper.srt.layers.quantization import exl3 as Q

    parts = Q.linear_parts(CKPT, prefix)
    if not parts:
        pytest.skip(f"{prefix}: not a packed module of this checkpoint")
    monkeypatch.delenv(Q.ENV_BUNDLE, raising=False)
    monkeypatch.setenv(Q.ENV_BUNDLE_ANY_ARCH, "1")        # ONE stream here: the bundle on every card (a server's 5090 keeps the parts)
    Q._BUNDLE_BUF.clear()
    qc = Q.Exl3Config(bits=4.05, codebook="mul1", model_dir=CKPT)
    dev = torch.device("cuda")
    m = Q.Exl3LinearMethod(qc, prefix, parts)

    def build():
        lay = torch.nn.Module()
        with torch.device(dev):
            m.create_weights(lay, parts[0][2], [p[3] for p in parts], parts[0][2], sum(p[3] for p in parts), torch.bfloat16)
        return lay

    def ref_cols(part, cols):
        _name, pp, _k_in, _n_out, _k, cb = part
        arr = {}
        for leaf, dt in (("trellis", np.int16), ("suh", np.float16), ("svh", np.float16)):
            fn, base, ent = pp[leaf]
            a0, b0 = ent["data_offsets"]
            with open(os.path.join(CKPT, fn), "rb") as fh:
                fh.seek(int(base) + int(a0))
                arr[leaf] = np.frombuffer(fh.read(int(b0) - int(a0)), dtype=dt).reshape(ent["shape"])
        return C.reconstruct_weight(np.ascontiguousarray(arr["trellis"][:, : cols // 16]), arr["suh"], arr["svh"][:cols], cb).astype(np.float64)

    g = torch.Generator().manual_seed(31)
    k_in = int(parts[0][2])
    # (1) a first call inside a capture: no tables, no buffers -> the launch per part, recorded. The kernel module's own first call
    # is eager, as in a server (gap X3A21: "exl3 lock buffer allocation failed ... not permitted when stream is capturing" when this
    # test was the first of its process -- the module allocates its lock buffer at its first launch)
    warm = build()
    monkeypatch.setenv(Q.ENV_BUNDLE, "0")
    m.apply(warm, (torch.randn(8, k_in, generator=g) * 0.6).to(torch.bfloat16).to(dev))
    torch.cuda.synchronize()
    monkeypatch.delenv(Q.ENV_BUNDLE, raising=False)
    del warm
    lay0 = build()
    x0 = (torch.randn(8, k_in, generator=g) * 0.6).to(torch.bfloat16).to(dev)
    gr0 = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gr0):
        y0 = m.apply(lay0, x0)
    gr0.replay()
    torch.cuda.synchronize()
    assert getattr(lay0, "_exl3_bundle", None) is None and not Q._BUNDLE_BUF, "tables / buffers must not be built inside a capture"
    # (2) eager: the bundle
    lay = build()
    cols = 512
    worst = {}
    for rows in (2, 8, 16, 32):
        x = (torch.randn(rows, k_in, generator=g) * 0.6).to(torch.bfloat16)
        y = m.apply(lay, x.to(dev))
        torch.cuda.synchronize()
        assert isinstance(lay._exl3_bundle, dict) and any(k[3] == rows for k in Q._BUNDLE_BUF), rows
        off, w_ = 0, 0.0
        for p in parts:
            want = x.double() @ torch.from_numpy(ref_cols(p, cols))
            got = y[:, off:off + cols].double().cpu()
            w_ = max(w_, float((got - want).norm() / want.norm()))
            off += int(p[3])
        assert torch.isfinite(y).all() and w_ < 2e-2, (rows, w_)
        monkeypatch.setenv(Q.ENV_BUNDLE, "0")
        yp = m.apply(lay, x.to(dev))                                         # the launch per part: its own distance to the reference
        monkeypatch.delenv(Q.ENV_BUNDLE, raising=False)
        off, wp = 0, 0.0
        for p in parts:
            want = x.double() @ torch.from_numpy(ref_cols(p, cols))
            wp = max(wp, float((yp[:, off:off + cols].double().cpu() - want).norm() / want.norm()))
            off += int(p[3])
        mutual = float((y.float() - yp.float()).norm() / yp.float().norm())
        worst[rows] = (w_, wp, mutual)
        # gap X3A20, 5090: at 2 rows the two paths are 7.6e-3 apart (8 rows: 5e-4) -- two kernels' fp16 rounding at few rows, each
        # inside the reference's bound; the bound here is that one, both distances are named below
        assert wp < 2e-2 and mutual < 2e-2, (rows, w_, wp, mutual)
    # (3) recorded and replayed on a new input
    xs = (torch.randn(8, k_in, generator=g) * 0.6).to(torch.bfloat16).to(dev)
    m.apply(lay, xs)
    gr = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gr):
        yg = m.apply(lay, xs)
    xs.copy_((torch.randn(8, k_in, generator=g) * 0.6).to(torch.bfloat16))
    gr.replay()
    torch.cuda.synchronize()
    direct = m.apply(lay, xs)
    torch.cuda.synchronize()
    assert torch.equal(yg, direct), "replay on a new input differs from the direct call"
    assert torch.equal(y0, m.apply(lay0, x0)) or float((y0.float() - m.apply(lay0, x0).float()).norm() / y0.float().norm()) < 5e-3
    print(f"\nEXL3-DEVICE bundle {prefix}: {len(lay._exl3_bundle['tgt'])} slices of {lay._exl3_bundle['width']}, rel err vs float64 "
          + ", ".join(f"rows {r}: bundle {v[0]:.1e} / per part {v[1]:.1e} (apart {v[2]:.1e})" for r, v in worst.items())
          + "; capture + replay OK; a first call inside a capture runs per part")


def test_the_ngram_rows_of_a_whole_prefill_chunk_decode_on_the_card_inside_their_booked_step(monkeypatch):
    """FINDING boot X3A19 (21.11., boot dead): ``torch.OutOfMemoryError: Tried to allocate 274.00 MiB`` in the n-gram
    table's ``decode_rows`` -- 223 232 rows (a 13 952-token chunk, 16 rows a token) in ONE step on int64 windows, ~1.5 GiB nobody
    had booked. The same gather now, on both of the card's paths -- the torch decode in steps and ExLlamaV3's own kernel
    (``ngram_dequant``, one launch a step): the rows against the CPU decode, what each holds beside the caller's rows (the plan
    post ``PLAN_PLE_DECODE_MIB``), and a decode-sized gather (128 rows = 8 tokens) as a recorded graph, where the round pays it
    (boot X3A19: ``head_ms`` 0.74 ms a round against 0.20 ms for the NVFP4 boot)."""
    from flliper.srt.expfmt.kernel_impl import exl3_cuda as XC
    from flliper.srt.models import qwen4_exp_ple_exl3 as P

    try:
        path = P.table_path(CKPT)
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"no n-gram table in {CKPT}: {e}")
    if not os.path.exists(path):
        pytest.skip(f"no n-gram table at {path}")
    t = P.Exl3MappedPleTable(path)
    try:
        dev = torch.device("cuda")
        n = 223232
        rng = np.random.default_rng(3)
        ids_np = np.sort(rng.integers(0, t.total_rows, size=n).astype(np.int64))       # every hash head; sorted: the page cache's order
        raw_np = np.ascontiguousarray(t.read_rows(ids_np))
        ids, raw = torch.from_numpy(ids_np).to(dev), torch.from_numpy(raw_np).view(torch.uint8).reshape(n, t.row_bytes).to(dev)
        keep = torch.ones(n, dtype=torch.bool, device=dev)
        keep[::5] = False
        t.consts_on(dev)                                                                   # the decode's tables: resident, built once
        probe = np.concatenate([np.arange(0, 3000), np.arange(n - 3000, n), rng.integers(0, n, size=3000)])
        want = t.lookup_cpu(ids_np[probe])
        k = keep.cpu()[torch.from_numpy(probe)]
        lines = []
        for arm in ("torch", "kernel"):
            monkeypatch.setenv(P.ENV_NGRAM_KERNEL, "0" if arm == "torch" else "1")
            if arm == "kernel" and P.ngram_kernel(dev) is None:
                lines.append("kernel: this kernel module has no ngram_dequant (the torch decode serves)")
                continue
            out = torch.empty((n, t.embedding_dim), dtype=torch.bfloat16, device=dev)
            t.dequantize_device(raw[:64], 64, ids[:64], out=out[:64])                    # warm
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            base = torch.cuda.memory_allocated()
            t0 = time.perf_counter()
            t.dequantize_device(raw, n, ids, out=out, keep=keep)
            torch.cuda.synchronize()
            ms = (time.perf_counter() - t0) * 1e3
            peak_mib = (torch.cuda.max_memory_allocated() - base) / 2 ** 20
            assert peak_mib <= XC.PLAN_PLE_DECODE_MIB, f"{arm}: the decode held {peak_mib:.1f} MiB beside its rows, booked {XC.PLAN_PLE_DECODE_MIB}"
            got = out[torch.from_numpy(probe).to(dev)].cpu()
            assert int(torch.count_nonzero(got[~k].view(torch.int16))) == 0, arm
            gk, wk = got[k], want[k]
            differ = int((gk.view(torch.int16) != wk.view(torch.int16)).sum())
            worst = float(((gk.float() - wk.float()).abs() / wk.float().abs().clamp_min(1e-3)).max())
            if arm == "torch":
                assert differ == 0, "the card's torch decode is not the CPU decode's bits"
            else:
                # one formula (the CPU stand-in of ngram.cu is bit-equal to the reference); a card may fuse cb * scale + bias
                assert differ <= gk.numel() // 1000 and worst <= 2.0 ** -6, (differ, gk.numel(), worst)
            # a decode-sized gather as a recorded graph, replayed on other rows
            m = 128
            r_in, i_in = raw[:m].clone(), ids[:m].clone()
            o = torch.empty((m, t.embedding_dim), dtype=torch.bfloat16, device=dev)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                t.dequantize_device(r_in, m, i_in, out=o)
            r_in.copy_(raw[5000:5000 + m])
            i_in.copy_(ids[5000:5000 + m])
            g.replay()
            torch.cuda.synchronize()
            wm = t.lookup_cpu(ids_np[5000:5000 + m])
            dm = int((o.cpu().view(torch.int16) != wm.view(torch.int16)).sum())
            assert dm == 0 if arm == "torch" else dm <= m * t.embedding_dim // 500, (arm, dm)
            t1 = time.perf_counter()
            for _ in range(300):
                g.replay()
            torch.cuda.synchronize()
            us = (time.perf_counter() - t1) * 1e6 / 300
            lines.append(f"{arm}: {n} rows in {ms:.1f} ms, {peak_mib:.1f} MiB beside the rows (booked {XC.PLAN_PLE_DECODE_MIB}), "
                         f"{differ} of {gk.numel()} values off the CPU decode's bits (worst {worst:.1e}); 128 rows as a graph {us:.1f} us a replay")
            del out
        print("\nEXL3-DEVICE n-gram decode (a 13952-token chunk; one step on int64 as up to X3A19: ~1.5 GiB): " + " || ".join(lines))
    finally:
        t.close()


def test_time_of_a_decode_tier_call_in_the_servers_shape_by_touched_experts(rig, monkeypatch):
    """A measurement, no gate: what the planner prices -- ONE tier call of a decode round on a card (8 rows = bs 1 with its verify
    rows, top-10) over an arena as wide as the host's (336 slots: the real experts repeated, 833 MiB -- not resident in the card's
    cache), recorded into a graph and replayed, by the number of DISTINCT local experts the round touches.

    FINDING boot X3A19 (21.11., FORMHP-GRAPHCLOCK): host_tier 8.59 ms of a 19.67-ms round = 179 us a layer at a median of 43
    host experts, against 3.03 ms / 63 us at 29.5 experts for the NVFP4 boot -- the whole gap of the round. The boot's plan was priced
    with 'host 46.52+8.886/expert, peer 239.4+0/expert' (FORMHP-TIER-COST, 49 lines carried from every EXL3 boot so far): 13 layers
    entirely on the host, 35 with ~55 host slots. This gives the fixed part and the part per touched expert of the kernel itself."""
    from flliper.srt.expfmt.kernel_impl import exl3_arena as A
    from flliper.srt.expfmt.kernel_impl import exl3_cuda

    dev = rig["dev"]
    wide, rows, top_k = 336, 8, rig["top_k"]
    idx = torch.arange(wide, device=dev) % SLOTS
    blk = A.Exl3ArenaBlock(codebook=rig["card"].codebook, **{f: getattr(rig["card"], f).index_select(0, idx).contiguous() for f in A.FIELDS})
    g = torch.Generator().manual_seed(77)
    x = (torch.randn(rows, rig["hidden"], generator=g) * 0.6).to(torch.bfloat16).to(dev)
    w = torch.rand(rows, top_k, generator=g).to(dev)
    monkeypatch.setenv(exl3_cuda.ENV_GROUPED, "1")

    def case(local, distinct):
        """ids [rows, top_k]: ``local`` lanes on this card over ``distinct`` different experts (a row never twice the same), the rest -1."""
        ids = torch.full((rows, top_k), -1, dtype=torch.int64)
        pool = torch.randperm(wide, generator=g)[:distinct].tolist()
        lanes = [(r, k) for k in range(top_k) for r in range(rows)][:local]              # filled column by column: every row gets its share
        used = {r: set() for r in range(rows)}
        for n, (r, k) in enumerate(lanes):
            e = pool[n % distinct]
            tries = 0
            while e in used[r] and tries < distinct:
                n += 1
                e = pool[n % distinct]
                tries += 1
            if e in used[r]:
                continue
            used[r].add(e)
            ids[r, k] = e
        return ids.to(dev), int(len({int(v) for v in ids.flatten().tolist() if v >= 0})), int((ids >= 0).sum())

    def graph_us(ids):
        out = [None]
        for _ in range(3):
            A.masked_moe(x, blk, ids, w, out_fp32=True)
        torch.cuda.synchronize(dev)
        gr = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gr):
            out[0] = A.masked_moe(x, blk, ids, w, out_fp32=True)
        for _ in range(20):
            gr.replay()
        torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        for _ in range(200):
            gr.replay()
        torch.cuda.synchronize(dev)
        return (time.perf_counter() - t0) * 1e6 / 200

    pts, txt = [], []
    for local, distinct in ((8, 8), (16, 16), (32, 32), (48, 48), (64, 64), (80, 80), (48, 24), (48, 12), (80, 40), (80, 10)):
        ids, d, l = case(local, distinct)
        us = graph_us(ids)
        pts.append((l, d, us))
        txt.append(f"{l} lanes / {d} experts {us:.1f} us")
    # least squares us = f + a * experts + b * lanes over the points
    m = np.array([[1.0, d, l] for l, d, _us in pts])
    y = np.array([us for _l, _d, us in pts])
    f, a, b = np.linalg.lstsq(m, y, rcond=None)[0]
    res = float(np.abs(m @ np.array([f, a, b]) - y).max())
    one_mib = sum(getattr(blk, fl)[0].numel() * getattr(blk, fl)[0].element_size() for fl in A.FIELDS) / 2 ** 20
    print(f"\nEXL3-DEVICE decode tier call {rig['name']} {wide} slots ({one_mib:.2f} MiB an expert), 8 rows, recorded graph: "
          + "; ".join(txt) + f" | fit {f:.1f} us + {a:.2f} us per touched expert + {b:.2f} us per lane (worst residual {res:.1f} us); "
          f"{one_mib / max(a, 1e-9) * 1e6 / 1024:.0f} GiB/s of packed expert bytes at the per-expert slope")


_EQUAL_CHILD = r"""
import os, sys, time
import torch
from flliper.srt.layers.quantization import exl3 as Q
ckpt, prefix = sys.argv[1], sys.argv[2]
parts = Q.linear_parts(ckpt, prefix)
qc = Q.Exl3Config(bits=4.05, codebook="mul1", model_dir=ckpt)
dev = torch.device("cuda")
m = Q.Exl3LinearMethod(qc, prefix, parts)
lay = torch.nn.Module()
with torch.device(dev):
    m.create_weights(lay, parts[0][2], [p[3] for p in parts], parts[0][2], sum(p[3] for p in parts), torch.bfloat16)
g = torch.Generator().manual_seed(5)
print("CHILD widths", [int(p[3]) for p in parts], flush=True)
for rows in (8, 2, 32):
    x = (torch.randn(rows, int(parts[0][2]), generator=g) * 0.6).to(torch.bfloat16).to(dev)
    os.environ[Q.ENV_BUNDLE] = "0"
    yp = m.apply(lay, x)
    torch.cuda.synchronize()
    os.environ[Q.ENV_BUNDLE] = "1"
    print("CHILD rows", rows, "per-part done; bundle starts", flush=True)
    t0 = time.perf_counter()
    y = m.apply(lay, x)
    torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) * 1e3
    b = getattr(lay, "_exl3_bundle", None)
    d = float((y.float() - yp.float()).norm() / yp.float().norm())
    print("CHILD rows", rows, "bundle", "yes" if isinstance(b, dict) else "no", "ms %.2f apart %.2e" % (ms, d), flush=True)
print("CHILD END", flush=True)
"""


def test_a_bundle_of_equally_wide_parts_on_the_card_in_a_child_with_a_deadline():
    """A finding, no gate. Boot X3A20 (21.11.) died in its first eager round: the host never came back from the card
    after the shared expert's gate | up (640 | 640) had become a sliced bundle -- the one multi-part module the gap had not run. Here
    that bundle runs through the model's method with ``ENV_BUNDLE_EQUAL=1`` in a CHILD process with a deadline (a kernel that does
    not end can only be stopped with its process); the line names what the card does. The server keeps the launch per part for
    equally wide parts whatever this says."""
    import subprocess
    import sys

    from flliper.srt.layers.quantization import exl3 as Q

    prefix = "model.layers.0.mlp.shared_expert.gate_up_proj"
    if not Q.linear_parts(CKPT, prefix):
        pytest.skip(f"{prefix}: not a packed module of this checkpoint")
    env = dict(os.environ)
    env[Q.ENV_BUNDLE_EQUAL] = "1"
    env.pop("PYTEST_ADDOPTS", None)
    out, state = "", "ended"
    try:
        r = subprocess.run([sys.executable, "-c", _EQUAL_CHILD, CKPT, prefix], env=env, capture_output=True, text=True, timeout=90)
        out = (r.stdout or "") + ("" if r.returncode == 0 else f" [rc {r.returncode}: {(r.stderr or '').strip()[-300:]}]")
        state = "ended" if r.returncode == 0 else f"failed rc {r.returncode}"
    except subprocess.TimeoutExpired as e:
        raw = e.stdout or b""
        out = raw.decode("utf-8", "replace") if isinstance(raw, (bytes, bytearray)) else str(raw)
        state = "DID NOT END within 90 s (child killed)"
    steps = " | ".join(l[6:] for l in out.splitlines() if l.startswith("CHILD "))
    print(f"\nEXL3-DEVICE equal-width bundle {prefix}: {state}: {steps[:900]}")


_TWO_STREAMS_CHILD = r"""
import os, sys, threading, time
import torch
from flliper.srt.layers.quantization import exl3 as Q
ckpt, arm, rounds = sys.argv[1], sys.argv[2], int(sys.argv[3])
os.environ[Q.ENV_BUNDLE] = "1" if arm in ("bundle", "mix", "mlp") else "0"
os.environ[Q.ENV_BUNDLE_ANY_ARCH] = "1"
os.environ[Q.ENV_NARROW_SMS] = "1" if arm == "narrow" else "0"       # the server's launch (all SMs) on every arm but 'narrow'
dev = torch.device("cuda")
qc = Q.Exl3Config(bits=4.05, codebook="mul1", model_dir=ckpt)
g = torch.Generator().manual_seed(9)
def build(prefix, rows=8):
    parts = Q.linear_parts(ckpt, prefix)
    m = Q.Exl3LinearMethod(qc, prefix, parts)
    lay = torch.nn.Module()
    with torch.device(dev):
        m.create_weights(lay, parts[0][2], [p[3] for p in parts], parts[0][2], sum(p[3] for p in parts), torch.bfloat16)
    x = (torch.randn(rows, int(parts[0][2]), generator=g) * 0.6).to(torch.bfloat16).to(dev)
    return m, lay, x
if arm.startswith("narrow"):
    # two NARROW modules (640 | 640: launches of 40 SMs each unless switched to all SMs) -- two launches fit the card side by side
    A = [build("model.layers.0.mlp.shared_expert.gate_up_proj")]
    B = [build("model.layers.3.mlp.shared_expert.gate_up_proj")]
elif arm == "mlp":
    # the server's window: the shared expert as ONE fused launch on the side stream beside bundles and single launches on the main stream
    A = ["mlp"]
    B = [build("model.layers.3.self_attn.qkv_proj"), build("model.layers.0.linear_attn.in_proj_qkvz"), build("model.layers.0.linear_attn.out_proj")]
elif arm == "mix":
    # the server's mix with the bundle on: bundles (q | k | v, in_proj) beside single launches on every SM, on both streams
    A = [build("model.layers.3.self_attn.qkv_proj"), build("model.layers.3.self_attn.o_proj"), build("model.layers.3.mlp.shared_expert.gate_up_proj")]
    B = [build("model.layers.0.linear_attn.in_proj_qkvz"), build("model.layers.0.linear_attn.out_proj"), build("model.layers.0.mlp.shared_expert.down_proj"),
         build("model.layers.7.self_attn.qkv_proj", rows=16)]
else:
    A = [build("model.layers.3.self_attn.qkv_proj")]
    B = [build("model.layers.0.linear_attn.in_proj_qkvz")]
if A == ["mlp"]:
    _mg, lg, xg = build("model.layers.0.mlp.shared_expert.gate_up_proj")
    _md, ld, _xd = build("model.layers.0.mlp.shared_expert.down_proj")
    A = []
def run(mods):
    if not mods:
        return Q.mlp_fused(lg, ld, xg)
    for m, lay, x in mods:
        y = m.apply(lay, x)
    return y
for _ in range(2):                                   # eager first calls: tables, buffers, the module's lock buffer
    run(A); run(B)
torch.cuda.synchronize()
side = torch.cuda.Stream(device=dev)
gr = torch.cuda.CUDAGraph()
with torch.cuda.stream(side):
    with torch.cuda.graph(gr):
        for _ in range(12):                          # a round's worth of the modules on the side stream
            ya = run(A)
    side.synchronize()
nb = sum(isinstance(getattr(lay, "_exl3_bundle", None), dict) for _m, lay, _x in A + B)
if arm == "mlp":
    assert isinstance(getattr(lg, "_exl3_mlp", None), dict) and ya is not None, "the fused shared expert was not recorded"
print("CHILD arm", arm, "bundled modules", nb, "of", len(A) + len(B), "graph recorded", flush=True)
done = [0]
def side_loop():
    with torch.cuda.stream(side):
        for i in range(rounds):
            gr.replay()
            if i % 16 == 15:
                side.synchronize()
        side.synchronize()
    done[0] = 1
t = threading.Thread(target=side_loop)
t0 = time.perf_counter()
t.start()
n = 0
while not done[0]:
    for _ in range(8):
        run(B)                                       # the scheduler thread's own work, on its own stream, at the same time
    torch.cuda.synchronize()
    n += 8
    if n % 2000 == 0:
        print("CHILD eager rounds", n, flush=True)
t.join()
torch.cuda.synchronize()
print("CHILD END arm %s: %d graph replays on the side stream beside %d eager rounds in %.2f s" % (arm, rounds, n, time.perf_counter() - t0), flush=True)
"""


@pytest.mark.parametrize("arm", ["parts", "bundle", "narrow", "narrow_all_sms", "mix", "mlp"])
def test_two_streams_at_once_one_replaying_a_graph_one_computing_eagerly_in_a_child_with_a_deadline(arm):
    """A finding, no gate -- what killed the boots X3A20 and X3A21 (21.11.): the server replays its round graphs on
    a side stream while the scheduler thread computes on its own. Here: q | k | v recorded on a side stream and replayed in a
    thread, in_proj computed eagerly beside it, 8 rows -- once with a launch per part (``exl3_gemm``: ``grid.sync()``), once as
    sliced bundles (``exl3_mgemm``: from sm_90 on its z-groups count in the card's ONE lock buffer). A CHILD with a deadline: a
    kernel that does not end can only be stopped with its process.

    Gap X3A23 (5090): BOTH of these arms ended -- and the boot without a bundle died all the same (round 3). In both arms one
    of the two streams' launches takes all 170 SMs, so no two launches ever ran side by side. The arms 'narrow' / 'narrow_all_sms'
    put two modules of narrow parts (640 | 640) on the two streams: launches of 40 SMs fit side by side and meet in the kernels'
    ordered tile locks (``locks[slice_m * blocks_n + slice2_n]``, the card's one lock buffer); launches on all SMs cannot.
    Gap X3A23 second run (22.11., 5090): [narrow] DID NOT END within 120 s; [narrow_all_sms] 2000 graph replays beside 1048
    eager calls in 1.57 s; [parts] 1.18 s; [bundle] 0.69 s -- and the boot with every launch on all SMs came up."""
    import subprocess
    import sys

    env = dict(os.environ)
    env.pop("PYTEST_ADDOPTS", None)
    state, out = "ended", ""
    try:
        # 'mix' = the stress of the server's own mix (bundles beside all-SM launches): ten times the replays
        r = subprocess.run([sys.executable, "-c", _TWO_STREAMS_CHILD, CKPT, arm, "20000" if arm in ("mix", "mlp") else "2000"], env=env, capture_output=True,
                           text=True, timeout=120)
        out = r.stdout or ""
        if r.returncode != 0:
            state = f"failed rc {r.returncode}: {(r.stderr or '').strip()[-300:]}"
    except subprocess.TimeoutExpired as e:
        raw = e.stdout or b""
        out = raw.decode("utf-8", "replace") if isinstance(raw, (bytes, bytearray)) else str(raw)
        state = "DID NOT END within 120 s (child killed)"
    steps = " | ".join(l[6:] for l in out.splitlines() if l.startswith("CHILD "))
    cc = torch.cuda.get_device_capability(0)
    print(f"\nEXL3-DEVICE two streams [{arm}] {torch.cuda.get_device_name(0)} sm_{cc[0]}{cc[1]}: {state}: {steps[-700:]}")


_HAMMER_CHILD = r"""
import os, sys, time
import torch
from flliper.srt.layers.quantization import exl3 as Q
from flliper.srt.model_loader import exl3_dense as xd
ckpt, narrow, reps = sys.argv[1], sys.argv[2], int(sys.argv[3])
os.environ[Q.ENV_NARROW_SMS] = narrow
dev = torch.device("cuda")
qc = Q.Exl3Config(bits=4.05, codebook="mul1", model_dir=ckpt)
names = sorted({l[0] for l in xd.plan(ckpt)["linears"] if "visual" not in l[0] and not l[0].startswith("mtp.")})
pref = []
for lay in (0, 3):
    for suf in ("self_attn.qkv_proj", "linear_attn.in_proj_qkvz", "mlp.shared_expert.gate_up_proj"):
        pref.append(f"model.layers.{lay}.{suf}")
    for n in names:
        if f".layers.{lay}." in n and n.endswith(".weight"):
            pref.append(n[:-7].replace("language_model.", ""))
pref.append("lm_head")
seen = set()
g = torch.Generator().manual_seed(3)
for prefix in pref:
    try:
        parts = Q.linear_parts(ckpt, prefix)
    except Exception:
        parts = None
    if not parts:
        continue
    key = (int(parts[0][2]), tuple(int(p[3]) for p in parts))
    if key in seen:
        continue
    seen.add(key)
    m = Q.Exl3LinearMethod(qc, prefix, parts)
    lay = torch.nn.Module()
    with torch.device(dev):
        m.create_weights(lay, parts[0][2], [p[3] for p in parts], parts[0][2], sum(p[3] for p in parts), torch.bfloat16)
    sms = [Q.part_force_sms(dev, int(p[3])) for p in parts]
    for rows in (8, 1, 16):
        x = (torch.randn(rows, key[0], generator=g) * 0.6).to(torch.bfloat16).to(dev)
        for _ in range(2):
            m.apply(lay, x)
        torch.cuda.synchronize()
        gr = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gr):
            for _ in range(8):
                y = m.apply(lay, x)
        torch.cuda.synchronize()
        print("CHILD start", prefix.split("layers.")[-1], "in", key[0], "widths", list(key[1]), "sms", sms, "rows", rows, flush=True)
        t0 = time.perf_counter()
        for i in range(reps):
            gr.replay()
            if i % 64 == 63:
                torch.cuda.synchronize()
        torch.cuda.synchronize()
        print("CHILD done %.2f s" % (time.perf_counter() - t0), flush=True)
    del lay
print("CHILD END", flush=True)
"""


@pytest.mark.parametrize("narrow", ["1", "0"])
def test_every_fixed_layer_shape_replayed_many_times_in_a_child_with_a_deadline(narrow):
    """A finding, no gate. Boots X3A20 / X3A21 / X3A23 (21.11.) all died with the host silent inside a
    decode round (round 21 / 13 / 3, before layer 1 / 1 / 7) -- with the sliced bundle and without it. What the three have in
    common against X3A19 is the launch of NARROW parts on fewer SMs (``part_force_sms``), and the gap had run that only for the
    512-wide k / v parts. Here every distinct fixed-layer shape of the model (layers 0 and 3 and the head) is recorded at 1, 8 and
    16 rows and replayed thousands of times, with narrow launches on and off, in a CHILD with a deadline; the last 'start' line
    without a 'done' names a launch that does not end."""
    import subprocess
    import sys

    env = dict(os.environ)
    env.pop("PYTEST_ADDOPTS", None)
    state, out = "ended", ""
    try:
        r = subprocess.run([sys.executable, "-c", _HAMMER_CHILD, CKPT, narrow, "4000"], env=env, capture_output=True, text=True, timeout=240)
        out = r.stdout or ""
        if r.returncode != 0:
            state = f"failed rc {r.returncode}: {(r.stderr or '').strip()[-300:]}"
    except subprocess.TimeoutExpired as e:
        raw = e.stdout or b""
        out = raw.decode("utf-8", "replace") if isinstance(raw, (bytes, bytearray)) else str(raw)
        state = "DID NOT END within 240 s (child killed)"
    lines = [l[6:] for l in out.splitlines() if l.startswith("CHILD ")]
    starts = [l for l in lines if l.startswith("start")]
    dones = [l for l in lines if l.startswith("done")]
    open_ = starts[len(dones):] if len(starts) > len(dones) else []
    print(f"\nEXL3-DEVICE hammer narrow_sms={narrow}: {state}; {len(dones)} of {len(starts)} shape runs ended"
          + (f"; NOT ENDED: {open_[0]}" if open_ else "") + " | shapes: " + " ; ".join(sorted({s_.split(' rows')[0][6:] for s_ in starts}))[:900])


def test_the_shared_expert_as_one_fused_launch_on_the_card(monkeypatch):
    """FINDING boot X3A29 (22.11., FORMHP-GRAPHCLOCK): host_tier 130-160 us a layer with 14-20 routed experts on the 5090 (their kernel
    alone ~55 us) -- the shared expert runs beside them as three all-SM ``exl3_gemm`` launches plus casts. ExLlamaV3's own way
    (blocksparse_mlp.cpp "Shared expert fused launch"): one ``exl3_moe_coop`` launch with one-entry tables. Here: the model's shared
    expert of the checkpoint both ways against the float64 reference of its rows, recorded and replayed, and the time of each."""
    from flliper.srt.expfmt import exl3_codec as C
    from flliper.srt.layers.quantization import exl3 as Q

    pg, pd = "model.layers.0.mlp.shared_expert.gate_up_proj", "model.layers.0.mlp.shared_expert.down_proj"
    parts_g, parts_d = Q.linear_parts(CKPT, pg), Q.linear_parts(CKPT, pd)
    if not parts_g or not parts_d:
        pytest.skip("no packed shared expert in this checkpoint")
    monkeypatch.delenv(Q.ENV_MLP_FUSED, raising=False)
    Q._MLP_BUF.clear()
    qc = Q.Exl3Config(bits=4.05, codebook="mul1", model_dir=CKPT)
    dev = torch.device("cuda")
    mg, md = Q.Exl3LinearMethod(qc, pg, parts_g), Q.Exl3LinearMethod(qc, pd, parts_d)
    lg, ld = torch.nn.Module(), torch.nn.Module()
    with torch.device(dev):
        mg.create_weights(lg, parts_g[0][2], [p[3] for p in parts_g], parts_g[0][2], sum(p[3] for p in parts_g), torch.bfloat16)
        md.create_weights(ld, parts_d[0][2], [p[3] for p in parts_d], parts_d[0][2], sum(p[3] for p in parts_d), torch.bfloat16)
    k_in, inter = int(parts_g[0][2]), int(parts_g[0][3])

    def weight(part):
        _name, pp, _k, _n, _kk, cb = part
        arr = {}
        for leaf, dt in (("trellis", np.int16), ("suh", np.float16), ("svh", np.float16)):
            fn, base, ent = pp[leaf]
            a0, b0 = ent["data_offsets"]
            with open(os.path.join(CKPT, fn), "rb") as fh:
                fh.seek(int(base) + int(a0))
                arr[leaf] = np.frombuffer(fh.read(int(b0) - int(a0)), dtype=dt).reshape(ent["shape"])
        return torch.from_numpy(C.reconstruct_weight(arr["trellis"], arr["suh"], arr["svh"], cb).astype(np.float64))

    wg, wu, wd = weight(parts_g[0]), weight(parts_g[1]), weight(parts_d[0])

    def linears(x):                                                     # the path of every boot up to X3A29
        gu = mg.apply(lg, x)
        return md.apply(ld, torch.nn.functional.silu(gu[..., :inter]) * gu[..., inter:])

    def graph_us(fn, n=300):
        for _ in range(3):
            fn()
        torch.cuda.synchronize()
        gr = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gr):
            fn()
        torch.cuda.synchronize()
        for _ in range(20):
            gr.replay()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(n):
            gr.replay()
        torch.cuda.synchronize()
        return (time.perf_counter() - t0) * 1e6 / n

    g = torch.Generator().manual_seed(41)
    txt = []
    for rows in (1, 8, 16, 32, 64):
        x = (torch.randn(rows, k_in, generator=g) * 0.6).to(torch.bfloat16)
        xd = x.to(dev)
        gg = x.double() @ wg
        want = ((gg * torch.sigmoid(gg)) * (x.double() @ wu)) @ wd
        yf = Q.mlp_fused(lg, ld, xd)
        assert yf is not None and yf.dtype == torch.bfloat16 and tuple(yf.shape) == (rows, int(parts_d[0][3]))
        yl = linears(xd)
        torch.cuda.synchronize()
        ef = float((yf.double().cpu() - want).norm() / want.norm())
        el = float((yl.double().cpu() - want).norm() / want.norm())
        assert torch.isfinite(yf).all() and ef < 2e-2 and el < 2e-2, (rows, ef, el)
        tf = graph_us(lambda: Q.mlp_fused(lg, ld, xd))
        tl = graph_us(lambda: linears(xd))
        txt.append(f"rows {rows}: fused {tf:.1f} us (rel err {ef:.1e}) / three linears {tl:.1f} us ({el:.1e})")
    # recorded, replayed on another input
    xs = (torch.randn(8, k_in, generator=g) * 0.6).to(torch.bfloat16).to(dev)
    gr = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gr):
        yg = Q.mlp_fused(lg, ld, xs)
    xs.copy_((torch.randn(8, k_in, generator=g) * 0.6).to(torch.bfloat16))
    gr.replay()
    torch.cuda.synchronize()
    assert torch.equal(yg, Q.mlp_fused(lg, ld, xs)), "replay on a new input differs from the direct call"
    assert Q.mlp_fused(lg, ld, torch.zeros((65, k_in), dtype=torch.bfloat16, device=dev)) is None
    print(f"\nEXL3-DEVICE shared expert {torch.cuda.get_device_name(0)} {k_in}->{inter}->{int(parts_d[0][3])} K{parts_g[0][4]}/{parts_d[0][4]} "
          "(recorded graphs): " + "; ".join(txt) + "; capture + replay OK")


# ---------------------------------------------------------------------------------------------------------------------------------------------
# warm 3 (a measurement): which step of the sampling verify is not bit-reproducible on the card?
# ---------------------------------------------------------------------------------------------------------------------------------------------
def _same(a, b) -> bool:
    if isinstance(a, (tuple, list)):
        return all(_same(x, y) for x, y in zip(a, b))
    return a.dtype == b.dtype and a.shape == b.shape and bool(torch.equal(a, b))


def _first_off(a, b) -> str:
    if isinstance(a, (tuple, list)):
        for i, (x, y) in enumerate(zip(a, b)):
            if not _same(x, y):
                return f"[{i}] " + _first_off(x, y)
        return "-"
    d = (a != b).reshape(-1)
    n = int(d.sum())
    if n == 0:
        return "-"
    i = int(torch.nonzero(d)[0])
    return f"{n} of {d.numel()} differ, first at {i}: {a.reshape(-1)[i].item()!r} / {b.reshape(-1)[i].item()!r}"


def test_which_step_of_the_sampling_verify_is_not_bit_reproducible_on_the_card():
    """FINDING 22.11. (10 of 70 boots, NVFP4 and EXL3): the selacc graph's self-test (replay == eager) and the C++ round's self-test (engine == python) fail on ONE sampled token one or
    two ids beside the other run's -- same kernels, same inputs, same uniforms. This names the step: every step of the verify's target distribution and its draw is run again and again
    on identical inputs (eager, and as a recorded graph against the eager result) and compared byte for byte. A measurement: it prints, it does not grade."""
    import torch.nn.functional as F

    from flliper.srt.speculative import dflash_utils as du
    from flliper.srt.speculative import formhp_segment_graph as sgm

    dev = torch.device("cuda")
    with open(os.path.join(CKPT, "config.json")) as fh:
        cfg = json.load(fh)
    vocab = int((cfg.get("text_config") or cfg).get("vocab_size") or 248320)
    rows, runs = 64, int(os.environ.get("FLLIPER_EXL3_TEST_REPRO_RUNS", "200"))
    g = torch.Generator().manual_seed(20261122)
    # a warm phase's verify logits (a random prompt): a wide distribution with a few peaks per row, fp32 as the head hands them over
    logits = torch.randn(rows, vocab, generator=g) * 2.5
    peaks = torch.randint(0, vocab, (rows, 48), generator=g)
    logits.scatter_add_(1, peaks, torch.rand(rows, 48, generator=g) * 9.0)
    logits = logits.to(dev)
    temps = torch.full((rows, 1), 0.8, device=dev)
    top_ks = torch.full((rows,), 40, dtype=torch.int32, device=dev)
    top_ks_all = torch.full((rows,), 1 << 30, dtype=torch.int32, device=dev)
    top_ps = torch.full((rows,), 0.9, device=dev)
    min_ps = torch.full((rows,), 0.05, device=dev)
    probs = F.softmax(logits / temps, dim=-1)
    lines = []

    def proxy(nk, np_, nm, tk=top_ks):
        return sgm.SamplingProxy(temperatures=temps, top_ks=tk, top_ps=top_ps, need_top_k_sampling=nk, need_top_p_sampling=np_, min_ps=min_ps, need_min_p_sampling=nm)

    def target(nk, np_, nm, tk=top_ks, mk=None):
        return du.build_dflash_verify_target_probs(next_token_logits=logits, sampling_info=proxy(nk, np_, nm, tk), draft_token_num=1, bs=rows, max_top_k=mk,
                                                   uniform_top_k_value=None, use_sparse_topk=True)

    steps = [("softmax", lambda: F.softmax(logits / temps, dim=-1)), ("sum", lambda: probs.sum(-1)), ("cumsum", lambda: torch.cumsum(probs, dim=-1)),
             ("logsumexp", lambda: torch.logsumexp(logits, dim=-1)), ("sort", lambda: tuple(torch.sort(probs, dim=-1, descending=True))),
             ("topk 40", lambda: tuple(torch.topk(logits, 40, dim=-1)))]
    if getattr(du, "top_k_renorm_prob", None) is not None:
        steps.append(("kernel top_k_renorm 40", lambda: du.top_k_renorm_prob(probs, top_ks)))
        steps.append(("kernel top_k_renorm all", lambda: du.top_k_renorm_prob(probs, top_ks_all)))
    if getattr(du, "top_p_renorm_prob", None) is not None:
        steps.append(("kernel top_p_renorm 0.9", lambda: du.top_p_renorm_prob(probs, top_ps)))
    if getattr(du, "top_k_renorm_prob", None) is not None and hasattr(du, "top_k_renorm_reproducible"):
        # warm 4: is the kernel's kept SET the same every run (only its values move), and is the reproducible form what its name says?
        steps.append(("kernel top_k_renorm 40: kept set", lambda: du.top_k_renorm_prob(probs, top_ks) > 0))
        steps.append(("kernel top_k_renorm all: kept set", lambda: du.top_k_renorm_prob(probs, top_ks_all) > 0))
        steps.append(("reproducible top_k_renorm 40", lambda: du.top_k_renorm_reproducible(probs, top_ks)))
        steps.append(("reproducible top_k_renorm all", lambda: du.top_k_renorm_reproducible(probs, top_ks_all)))
    steps += [("target no filter", lambda: target(False, False, False)), ("target top_k 40 (sparse)", lambda: target(True, False, False, mk=40)),
              ("target top_k all (the failed boots' variant)", lambda: target(True, False, False, tk=top_ks_all, mk=1 << 30)),
              ("target top_p", lambda: target(False, True, False)), ("target joint top_k+top_p (parity)", lambda: target(True, True, False, mk=40)),
              ("target min_p (parity)", lambda: target(True, True, True, mk=40))]
    for name, fn in steps:
        try:
            first = fn()
            off, what = 0, "-"
            for _ in range(runs - 1):
                cur = fn()
                if not _same(first, cur):
                    off += 1
                    if what == "-":
                        what = _first_off(first, cur)
            # the same step as a recorded graph, replayed, against the eager result
            gr = torch.cuda.CUDAGraph()
            torch.cuda.synchronize()
            with torch.cuda.graph(gr):
                held = fn()
            g_off, g_what = 0, "-"
            for _ in range(runs):
                gr.replay()
                if not _same(first, held):
                    g_off += 1
                    if g_what == "-":
                        g_what = _first_off(first, held)
            lines.append(f"{name}: eager {off}/{runs - 1} off ({what}); graph {g_off}/{runs} off ({g_what})")
            del gr, held, first
        except Exception as exc:  # noqa: BLE001 -- a step this build does not have is named, the others run
            lines.append(f"{name}: not run ({type(exc).__name__}: {str(exc)[:120]})")
    # the draw itself: accept + final sampling of one position per row (64 draws a call), fixed uniforms, on each target
    if getattr(du, "_DFLASH_SAMPLING_VERIFY_AVAILABLE", False):
        cands = torch.randint(0, vocab, (rows, 1), generator=g).to(dev)
        sets = int(os.environ.get("FLLIPER_EXL3_TEST_REPRO_SETS", "150"))
        for name, (nk, np_, nm, tk, mk) in (("draw no filter", (False, False, False, top_ks, None)), ("draw top_k all", (True, False, False, top_ks_all, 1 << 30)),
                                            ("draw top_p", (False, True, False, top_ks, None)), ("draw joint (parity)", (True, True, False, top_ks, 40)),
                                            ("draw min_p (parity)", (True, True, True, top_ks, 40))):
            try:
                u1 = torch.empty(rows, 1, device=dev)
                u2 = torch.empty(rows, device=dev)

                def draw():
                    n, b = du.compute_dflash_sampling_correct_drafts_and_bonus(
                        candidates=cands, next_token_logits=logits, sampling_info=proxy(nk, np_, nm, tk), max_top_k=mk, uniform_top_k_value=None, threshold_single=1.0,
                        threshold_acc=1.0, uniform_samples=u1, uniform_samples_for_final_sampling=u2, use_sparse_topk=True)
                    return n.clone(), b.clone()

                gr = torch.cuda.CUDAGraph()
                u1.uniform_(generator=None)
                u2.uniform_(generator=None)
                draw()
                torch.cuda.synchronize()
                with torch.cuda.graph(gr):
                    held = draw()
                off = g_off = 0
                what = g_what = "-"
                for _ in range(sets):
                    u1.uniform_()
                    u2.uniform_()
                    a = draw()
                    b = draw()
                    gr.replay()
                    if not _same(a, b):
                        off += 1
                        what = _first_off(a, b) if what == "-" else what
                    if not _same(a, held):
                        g_off += 1
                        g_what = _first_off(a, held) if g_what == "-" else g_what
                lines.append(f"{name}: eager twice {off}/{sets} calls off ({what}); graph vs eager {g_off}/{sets} off ({g_what}) [{rows} draws a call]")
                del gr, held
            except Exception as exc:  # noqa: BLE001
                lines.append(f"{name}: not run ({type(exc).__name__}: {str(exc)[:160]})")
    else:
        lines.append("draw: the sampling verify kernels are not in this build")
    print(f"\nEXL3-DEVICE repro {torch.cuda.get_device_name(0)} rows {rows} vocab {vocab}, {runs} runs a step: " + " || ".join(lines))
    assert lines
