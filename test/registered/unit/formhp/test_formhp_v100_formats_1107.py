# SPDX-License-Identifier: Apache-2.0
"""formhp-v100-formats-1107: the V100 expert path of every checkpoint format -- selection, activation switch, GGUF and int4 experts, the
format-neutral swap payload and its ingest. CPU only (no V100 test: the V100 runs in the production server).

Numbers rule: every KERNEL result is compared with an fp32
reference by TOLERANCE; byte equality is asserted only where bytes are COPIED (payload pack / unpack, landing, export, the checkpoint rows in
the arena). The sm_70 kernels themselves (ggml-cuda, moe_wna16) are replaced here by small CPU emulations of their documented contract
(``GgmlOpsRef`` / ``Wna16RefOps``); the real ones run in the GPU commands listed in the report. The reference is an INDEPENDENT dequantisation:
gguf-py's numpy ``dequantize`` for ggml blocks, the host's own expfmt loaders for the int4 conventions.
"""
from __future__ import annotations

import json
import os
import struct
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt.layers.moe import formhp_peer_roundclock as RC  # noqa: E402
from flliper.srt.layers.moe import formhp_v100_experts_gguf as XG  # noqa: E402
from flliper.srt.layers.moe import formhp_v100_experts_int4 as XI  # noqa: E402
from flliper.srt.layers.moe import formhp_v100_forms as F  # noqa: E402
from flliper.srt.layers.moe import formhp_v100_gguf as GG  # noqa: E402
from flliper.srt.layers.moe import formhp_v100_host as HOST  # noqa: E402
from flliper.srt.layers.moe import formhp_arena_1cat as ING  # noqa: E402
from flliper.srt.layers.moe import formhp_arena_1cat_raw as RAW  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_codec as PL  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_cascade as sc  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

gguf = pytest.importorskip("gguf")
from gguf.constants import GGML_QUANT_SIZES, GGMLQuantizationType as QT  # noqa: E402
from gguf.quants import dequantize as gguf_dequantize  # noqa: E402

CPU = torch.device("cpu")


# ======================================================================================================================================
# helpers
# ======================================================================================================================================
#: byte offsets of the fp16 scale fields (d, dmin) inside one block of a ggml type -- overwritten with small finite values so random
#: bytes make a valid block (llama.cpp block structs: ggml-common.h)
_SCALE_FIELDS = {QT.Q4_0: (0,), QT.Q8_0: (0,), QT.IQ4_NL: (0,), QT.IQ4_XS: (0,), QT.IQ3_S: (0,), QT.Q4_K: (0, 2), QT.Q5_K: (0, 2),
                 QT.Q6_K: (208,), QT.Q2_K: (80, 82), QT.Q3_K: (108,)}


def rand_rows(qt, rows: int, cols: int, gen: torch.Generator, n: int) -> np.ndarray:
    """[n, rows, row_bytes] uint8: random ggml blocks with finite fp16 scales."""
    bv, bb = GGML_QUANT_SIZES[qt]
    rb = cols // bv * bb
    a = torch.randint(0, 256, (n, rows, cols // bv, bb), generator=gen, dtype=torch.int64).to(torch.uint8).numpy().copy()
    for off in _SCALE_FIELDS[qt]:
        sc_ = (np.abs(torch.randn(n, rows, cols // bv, generator=gen).numpy()) * 2e-4 + 1e-4).astype(np.float16)  # weights ~ 0.01..0.1
        a[..., off:off + 2] = sc_.view(np.uint8).reshape(n, rows, cols // bv, 2)
    return np.ascontiguousarray(a.reshape(n, rows, rb))


def deq(rows_u8: np.ndarray, qt) -> torch.Tensor:
    """fp32 [rows, cols] of ONE matrix of ggml blocks [rows, row_bytes] (gguf-py numpy dequantize = the independent reference)."""
    return torch.from_numpy(np.asarray(gguf_dequantize(rows_u8, qt), dtype=np.float32)).clone()


def write_gguf(path: str, H: int, I: int, E: int, K: int, layer_types, gen: torch.Generator, fused_gate_up: bool = False):
    """A tiny GGUF with routed experts: layer_types = [(gate_qt, up_qt, down_qt), ...]. Returns {layer: {"gate","up","down"} -> uint8 [E, rows, rb]}."""
    w = gguf.GGUFWriter(path, "qwen3moe")
    w.add_uint32("qwen3moe.block_count", len(layer_types))
    w.add_uint32("qwen3moe.expert_used_count", K)
    w.add_uint32("qwen3moe.embedding_length", H)
    bank = {}
    for L, (tg, tu, td) in enumerate(layer_types):
        g, u, d = rand_rows(tg, I, H, gen, E), rand_rows(tu, I, H, gen, E), rand_rows(td, H, I, gen, E)
        bank[L] = {"gate": g, "up": u, "down": d}
        if fused_gate_up:
            assert tg == tu
            w.add_tensor(f"blk.{L}.ffn_gate_up_exps.weight", np.concatenate([g, u], 1), raw_dtype=tg)
        else:
            w.add_tensor(f"blk.{L}.ffn_gate_exps.weight", g, raw_dtype=tg)
            w.add_tensor(f"blk.{L}.ffn_up_exps.weight", u, raw_dtype=tu)
        w.add_tensor(f"blk.{L}.ffn_down_exps.weight", d, raw_dtype=td)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return bank


class GgmlOpsRef:
    """CPU stand-in of the ggml-cuda ops (``GgmlOps``): the documented contract of mul_mat_id on the checkpoint's blocks, computed from gguf-py's
    dequantisation in fp32. ``mmq_rows``: the row count from which the 'prefill' op bit is reported (so both routes are exercised)."""

    name = "cpu-gguf-py-reference"
    needs_sm70 = False
    BIT_MMVF, BIT_MMF, BIT_MMVQ, BIT_MMQ, BIT_BLAS = 1, 2, 4, 8, 16

    def __init__(self, fail=()):
        self.calls = []
        self.fail = set(fail)   # {(kind, ggml_type or None)}: ops that refuse like the 1Cat MoE MMQ does for IQ types at K = 640

    def moe(self, kind, x, w, ids, t, rows, top_k, tokens):
        self.calls.append((kind, int(t), int(tokens)))
        if (kind, int(t)) in self.fail or (kind, None) in self.fail:
            raise RuntimeError(f"select_moe_kernel, runtime_moe.cu:382, upstream MoE {kind} does not support this type/shape/device")
        cap, _r, _rb = w.shape
        cols = x.shape[1]
        out = torch.zeros(tokens * top_k, rows)
        cache = {}
        for tok in range(tokens):
            for j in range(top_k):
                e = int(ids[tok, j])
                if e not in cache:
                    cache[e] = deq(w[e].numpy(), QT(t))
                out[tok * top_k + j] = cache[e][:rows, :cols] @ x[tok].float()
        return out.half().reshape(tokens, top_k, rows)

    def dequant(self, w2d, t, rows, cols):
        return deq(w2d.numpy(), QT(t))[:rows, :cols].half()


def ref_moe(h, ids, wts, held, mats, H):
    """fp32 reference: sum_j w[t, j] * SwiGLU-expert_{ids[t, j]}(h[t]) over the held experts; mats[e] = (Wg [I,H], Wu [I,H], Wd [H,I]) fp32."""
    out = torch.zeros(h.shape[0], H)
    for t in range(h.shape[0]):
        for j in range(ids.shape[1]):
            e = int(ids[t, j])
            if e not in held:
                continue
            wg, wu, wd = mats[e]
            x = h[t].float()
            out[t] += float(wts[t, j]) * (((torch.nn.functional.silu(wg @ x) * (wu @ x))) @ wd.t())
    return out


def rel(a, b):
    return float((a - b).norm() / (b.norm() + 1e-9))


# ======================================================================================================================================
# 1  selection, activation switch, ON line
# ======================================================================================================================================
G_QWEN = F.Geometry(2560, 640, 512, 10, 48)
G_OTHER = F.Geometry(2048, 768, 128, 8, 24)


def test_provider_matrix_every_known_format_is_built_and_an_unknown_one_is_named():
    m = F.matrix()
    assert all(m[f].startswith("BUILT") for f in ("nvfp4", "gguf", "int4", "fp8", "mxfp4")), m
    with pytest.raises(F.V100FormRefused, match="no V100 kernel provider") as e:
        F.select("awq-marlin-exotic", G_OTHER, env={})
    assert "awq-marlin-exotic" in str(e.value) and "nvfp4" in str(e.value)   # named: the format and the formats that exist
    for f in ("fp8", "mxfp4"):
        s = F.select(f, G_OTHER, env={})
        assert s.form == "grouped" and s.act == "fp16"
        with pytest.raises(F.V100FormRefused, match="compute activations in"):
            F.select(f, G_OTHER, env={"FLLIPER_FORMHP_ACT_PRECISION": f"{f}=q8_1"})


def test_select_forms_per_format():
    assert F.select("nvfp4", G_QWEN, env={}).form == "fast"
    assert F.select("nvfp4", G_OTHER, env={}).form == "grouped"
    for fmt in ("gguf", "int4"):
        for g in (G_QWEN, G_OTHER, F.Geometry(4096, 1408, 64, 6, 28)):  # any geometry, no TurboMind constraint (1408 % 32 == 0 not needed)
            s = F.select(fmt, g, env={})
            assert s.form == "raw" and s.max_experts_per_layer == g.n_experts
    s = F.select("gguf", G_QWEN, env={})
    assert s.act == "q8_1" and s.kernel_label() == "ggml-cuda-mmvq-mmq"
    assert F.select("int4", G_QWEN, env={}).kernel_label() == "vllm-moe-wna16"
    ln = s.on_line("host", rank=3, bdf="0000:14:00.0")
    for tok in ("V100-KERNEL", "format=gguf", "form=raw", "kernel=ggml-cuda-mmvq-mmq", "act=q8_1", "rank=3"):
        assert tok in ln


@pytest.mark.parametrize("env,fmt,want", [
    ({}, "gguf", "q8_1"), ({}, "nvfp4", "fp16"), ({}, "int4", "fp16"),
    ({"FLLIPER_FORMHP_ACT_PRECISION": "fp16"}, "gguf", "fp16"),                       # one value for every format
    ({"FLLIPER_FORMHP_ACT_PRECISION": "gguf=fp16,nvfp4=fp16"}, "gguf", "fp16"),      # pairs
    ({"FLLIPER_FORMHP_ACT_PRECISION": "gguf=fp16"}, "nvfp4", "fp16"),                # another format keeps its default
    ({"FLLIPER_FORMHP_ACT_PRECISION": "v100:gguf=fp16"}, "gguf", "fp16"),            # card class scope: this class
    ({"FLLIPER_FORMHP_ACT_PRECISION": "rtx3080:gguf=fp16"}, "gguf", "q8_1"),         # another class: not this card's
    ({"FLLIPER_FORMHP_V100_ACT": "gguf=fp16"}, "gguf", "fp16"),                       # the old name still counts
    ({"FLLIPER_FORMHP_ACT_PRECISION": "gguf=q8_1", "FLLIPER_FORMHP_V100_ACT": "gguf=fp16"}, "gguf", "q8_1"),  # the new name wins
])
def test_activation_precision_switch(env, fmt, want):
    assert F.act_for(fmt, env) == want
    assert F.select(fmt, G_OTHER, env=env).act == want


def test_activation_precision_refusals_by_name():
    with pytest.raises(F.V100FormRefused, match="bf16"):
        F.select("gguf", G_OTHER, env={"FLLIPER_FORMHP_ACT_PRECISION": "bf16"})
    with pytest.raises(F.V100FormRefused, match="compute activations in"):  # NVFP4 kernels compute 16-bit activations only
        F.select("nvfp4", G_OTHER, env={"FLLIPER_FORMHP_ACT_PRECISION": "nvfp4=q8_1"})
    with pytest.raises(F.V100FormRefused, match="compute activations in"):
        F.select("int4", G_OTHER, env={"FLLIPER_FORMHP_ACT_PRECISION": "int4=q8_1"})


def test_handshake_section_roundtrip_with_peer_validation():
    import importlib.util

    spec = importlib.util.spec_from_file_location("formhp_v100_peer_t", os.path.join(os.path.dirname(XG.__file__), "formhp_v100_peer.py"))
    P = importlib.util.module_from_spec(spec)
    sys.modules["formhp_v100_peer_t"] = P
    spec.loader.exec_module(P)
    for fmt in ("gguf", "int4", "nvfp4"):
        s = F.select(fmt, G_OTHER, env={})
        assert P.validate_kernel(s.handshake()) == s.handshake()
    with pytest.raises(P.V100PeerError, match="form"):
        P.validate_kernel({**F.select("gguf", G_OTHER, env={}).handshake(), "form": "magic"})


def test_expert_bytes_and_physics_floor():
    sel_n = F.select("nvfp4", G_QWEN, env={})
    # NVFP4: codes 2I*H/2 + I*H/2, block scales (H/16)*2I + (I/16)*H (one byte each), 3 fp32 globals
    assert F.expert_bytes(sel_n) == 2560 * 1280 // 2 * 1 + 640 * 2560 // 2 + 160 * 1280 + 40 * 2560 + 12
    # uniform routing: one row of top-10 of 512 touches held x (1 - (1 - 10/512)^1) = held x 10/512 of a layer's experts
    assert abs(F.expected_touched(128, 512, 10, 1) - 128 * 10 / 512) < 1e-9
    assert F.expected_touched(128, 512, 10, 10_000) == pytest.approx(128, abs=1e-6)
    ms = F.physics_floor_ms(sel_n, "", 128, 6, 48, bw_gbs=900.0)
    want = F.expected_touched(128, 512, 10, 6) * F.expert_bytes(sel_n) * 48 / 900e9 * 1e3
    assert ms == pytest.approx(want) and 0.5 < ms < 20  # a V100 floor of a few ms per round at bs6, not 0 and not seconds


# ======================================================================================================================================
# 2  roundclock: the Nutzenmass (FEATURE-EFFECT target = the HBM floor)
# ======================================================================================================================================
def _clock(physics=None):
    out = []
    c = RC.RoundClock(rank=3, seat=1, kind="v100-sxm2-16gb", every=2, layers=2, emit=out.append, kernel="gguf-ggml-cuda-mmvq-mmq-act_q8_1")
    if physics is not None:
        c.physics_fn, c.physics_src = physics, "hbm_floor_900GBs_gguf_q8_1_uniform_routing"
    return c, out


def _good_trace():
    """[L, 8] stamps (ns) in the column order STORE_ENTER, REQ_STORED, WAIT_ENTER, WAIT_OK, COPY_END: compute 6 + 6 us, put 1 + 1 us."""
    def row(we, wo, ce, se, rs):
        r = [0] * 8
        r[RC.WAIT_ENTER], r[RC.WAIT_OK], r[RC.COPY_END], r[RC.STORE_ENTER], r[RC.REQ_STORED] = we, wo, ce, se, rs
        return r
    return [row(10_000, 12_000, 14_000, 20_000, 21_000), row(22_000, 23_000, 30_000, 36_000, 37_000)]


def test_feature_effect_without_physics_is_unchanged():
    c, out = _clock()
    c.note_round(6, 3.0)
    c.note_trace(_good_trace())
    c.note_round(6, 3.0)
    fe = [l for l in out if l.startswith("FEATURE-EFFECT")][0]
    assert "target=- physics=- " in fe and "verdict=MEASURED" in fe


@pytest.mark.parametrize("floor,verdict", [(0.020, "AT_PHYSICS"), (0.0001, "IMPL_GAP")])
def test_feature_effect_with_hbm_floor(floor, verdict):
    c, out = _clock(lambda rows: floor)
    c.note_round(6, 3.0)
    c.note_trace(_good_trace())
    c.note_round(6, 3.0)
    fe = [l for l in out if l.startswith("FEATURE-EFFECT")][0]
    assert f"target={floor:.3f}" in fe and "physics=hbm_floor_900GBs_gguf_q8_1_uniform_routing" in fe and f"verdict={verdict}" in fe
    from flliper.srt.feature_effect import VERDICTS
    assert verdict in VERDICTS


# ======================================================================================================================================
# 3  GGUF: header, geometry, rows
# ======================================================================================================================================
H_G, I_G, E_G, K_G = 64, 32, 6, 2


def _mk_dir(tmp_path, layer_types, H, I, E, K, fused=False, seed=3):
    gen = torch.Generator().manual_seed(seed)
    p = tmp_path / "model-Q.gguf"
    bank = write_gguf(str(p), H, I, E, K, layer_types, gen, fused_gate_up=fused)
    return str(tmp_path), bank


def test_gguf_type_table_equals_gguf_py():
    for qt, (bv, bb) in GGML_QUANT_SIZES.items():
        if int(qt.value) in GG.GGML_TYPES:
            name, v, b = GG.GGML_TYPES[int(qt.value)]
            assert (name, v, b) == (qt.name, bv, bb), qt.name


@pytest.mark.parametrize("fused", [False, True])
def test_gguf_header_geometry_types_and_rows_equal_the_file_bytes(tmp_path, fused):
    H, I, E, K = 256, 256, 6, 2
    types = [(QT.Q4_K, QT.Q4_K, QT.Q6_K), (QT.Q4_K, QT.Q4_K, QT.Q8_0)] if fused else [(QT.Q4_K, QT.Q5_K, QT.Q6_K), (QT.IQ4_NL, QT.IQ4_NL, QT.Q8_0)]
    d, bank = _mk_dir(tmp_path, types, H, I, E, K, fused=fused)
    ck = GG.GgufCheckpoint(d)
    assert ck.layers == [0, 1] and ck.num_experts == E and ck.geometry() == (H, I) and ck.top_k() == K and ck.block_count() == 2
    assert ck.type_table() == {L: tuple(int(t.value) for t in types[L]) for L in (0, 1)}
    assert ck.split_gate_up() == (not fused and types[0][0] != types[0][1])
    ck.check_shapes(0)
    ids = [4, 1, 5]
    for L in (0, 1):
        rows = ck.expert_rows(L, ids)
        assert rows["w1"].tobytes() == bank[L]["gate"][ids].tobytes()  # copied bytes: byte equality is right here
        assert rows["w3"].tobytes() == bank[L]["up"][ids].tobytes()
        assert rows["w2"].tobytes() == bank[L]["down"][ids].tobytes()
    g = F.geometry_from_checkpoint(d)
    assert (g.hidden, g.inter, g.n_experts, g.top_k, g.n_layers) == (H, I, E, K, 2)
    sel = F.select_for_checkpoint(d)
    assert sel.format == "gguf" and sel.form == "raw" and sel.act == "q8_1" and sel.max_experts_per_layer == E
    # host side: the same selection through the host's entry points; a directory with only .gguf files is readable
    assert HOST.kernel_selection(d).on_line() == sel.on_line()
    assert HOST.max_experts_per_layer(d) == E


@pytest.mark.parametrize("fused", [False, True])
@pytest.mark.parametrize("readers", [None, "1", "2", "9"])
def test_a_layers_experts_are_the_files_bytes_in_the_order_asked_for_however_many_read(tmp_path, monkeypatch, fused, readers):
    """:meth:`GgufCheckpoint.expert_rows` copies some side by side. A copy that fails (the disk) fails the load, and is no expert of zeros."""
    monkeypatch.delenv(GG.ENV_READERS, raising=False) if readers is None else monkeypatch.setenv(GG.ENV_READERS, readers)
    d, bank = _mk_dir(tmp_path, [(QT.Q4_K, QT.Q4_K, QT.Q6_K)], 256, 256, 12, 2, fused=fused)
    ck = GG.GgufCheckpoint(d)
    for ids in ([7, 0, 11, 3, 5, 1, 10], [6], [2, 9], list(range(12)), []):
        rows = ck.expert_rows(0, ids)
        for k, name in (("w1", "gate"), ("w3", "up"), ("w2", "down")):
            assert rows[k].dtype == np.uint8 and rows[k].flags.c_contiguous and rows[k].shape == bank[0][name][ids].shape if ids else rows[k].shape[0] == 0
            assert rows[k].tobytes() == bank[0][name][ids].tobytes()

    class Torn(np.ndarray):
        def __getitem__(self, at):
            if np.any(np.asarray(at if not isinstance(at, tuple) else at[0]) == 5) and not isinstance(at, tuple):
                raise OSError(5, "Input/output error")
            return super().__getitem__(at)

    ref = ck._refs[0]["down"]
    ck._mm[ref.name] = ck._bank(ref).view(Torn)
    with pytest.raises(OSError, match="Input/output error"):
        ck.expert_rows(0, [4, 5, 6])
    assert ck.expert_rows(0, [4, 6])["w2"].tobytes() == bank[0]["down"][[4, 6]].tobytes()


def test_gguf_without_experts_is_refused_by_name(tmp_path):
    w = gguf.GGUFWriter(str(tmp_path / "x.gguf"), "llama")
    w.add_tensor("token_embd.weight", np.zeros((4, 4), np.float32))
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
    with pytest.raises(GG.GgufError, match="without routed expert tensors"):
        GG.GgufCheckpoint(str(tmp_path))


# ======================================================================================================================================
# 4  swap payload: layout == the host's MarlinPayloadCodec (formhp-einecode-s5a-1110: the V100 has no copy of it any more -- ONE class, the 3080's)
# ======================================================================================================================================
def test_payload_codec_of_the_v100_is_the_host_class_nvfp4():
    H, I = 2560, 640
    codec = ING.marlin_codec(H, I)
    assert type(codec) is sc.MarlinPayloadCodec and PL.MarlinPayloadCodec is sc.MarlinPayloadCodec   # no second layout: the host's class itself
    ref = sc.MarlinPayloadCodec({f: s for f, s in ING.marlin_shapes(H, I).items()})
    assert codec.nbytes == ref.nbytes == ING.payload_nbytes(F.select("nvfp4", F.Geometry(H, I, 512, 10, 48), env={}))
    assert codec.exact_off == ref.exact_off and codec.offsets == ref.offsets and list(codec.fields) == list(ref.fields) == list(sc.MARLIN_FIELDS)


def test_payload_table_gguf_equals_codec_over_arena_blocks(tmp_path):
    H, I, E = 256, 256, 4
    d, _bank = _mk_dir(tmp_path, [(QT.Q4_K, QT.Q4_K, QT.Q6_K), (QT.Q4_K, QT.Q4_K, QT.Q8_0)], H, I, E, 2)
    ck = GG.GgufCheckpoint(d)
    table = GG.payload_table(ck, PL)   # PL = the codec leaf: the table IS a MarlinPayloadCodec (``from_layer_shapes``)
    assert isinstance(table, sc.MarlinPayloadCodec) and table.layered
    rbs = {L: tuple(GG.row_bytes(t, c) for t, c in zip(ck.types(L), (H, H, I))) for L in (0, 1)}
    # the host's blocks (gguf_arena.GgufArenaBlock fields, 1 expert): w13 [1, 2I, rb], w2 [1, H, rb], tt int32 [1, 3]
    blocks = {L: {"w13": ((2 * I, rbs[L][0]), torch.uint8), "w2": ((H, rbs[L][2]), torch.uint8), "tt": ((3,), torch.int32)} for L in (0, 1)}
    codec = sc.MarlinPayloadCodec.from_blocks({L: types_ns(blocks[L]) for L in blocks})
    assert table.nbytes == codec.nbytes
    for L in (0, 1):
        c = codec.for_layer(L)
        spec = table.for_layer(L)
        assert list(spec.fields) == list(c.fields) and spec.offsets == c.offsets and spec.exact_off == c.exact_off and spec.describe() == c.describe()


def types_ns(shapes):
    """A duck-typed arena block (fields() + attributes of shape [1, ...]) for MarlinPayloadCodec.from_blocks."""
    import types as _t

    ns = _t.SimpleNamespace(**{f: torch.zeros((1,) + tuple(s), dtype=dt) for f, (s, dt) in shapes.items()})
    ns.fields = lambda: tuple(shapes)
    return ns


def test_payload_pack_views_roundtrip_gap_zeroing_and_format_id():
    spec = PL.MarlinPayloadCodec({"w13": ((6, 20), torch.uint8), "w2": ((4, 18), torch.uint8), "tt": ((3,), torch.int32)})
    g = torch.Generator().manual_seed(2)
    f = {"w13": torch.randint(0, 256, (6, 20), generator=g, dtype=torch.int64).to(torch.uint8),
         "w2": torch.randint(0, 256, (4, 18), generator=g, dtype=torch.int64).to(torch.uint8), "tt": torch.tensor([12, 12, 14], dtype=torch.int32)}
    a = PL.pack_record(spec, f)
    dirty = torch.full((spec.nbytes,), 0x5A, dtype=torch.uint8)
    b = PL.pack_record(spec, f, out=dirty)  # a reused buffer gives the same bytes as a fresh one (gaps zeroed)
    assert torch.equal(a, b)
    views, ex = PL.record_views(spec, a)
    assert all(torch.equal(views[k], f[k]) for k in f) and bool(torch.isnan(ex).all())
    with pytest.raises(sc.FormhpControlError, match="missing"):
        PL.pack_record(spec, {k: v for k, v in f.items() if k != "tt"})
    # the format id lives in the free header bytes (+40) and a payload of another format is named
    slot = torch.zeros(PL.HEADER_BYTES + spec.nbytes, dtype=torch.uint8)
    PL.check_format_id(slot, "gguf")  # unstamped = the lane of today
    PL.write_format_id(slot, "gguf")
    assert PL.read_format_id(slot) == PL.FORMAT_IDS["gguf"]
    PL.check_format_id(slot, "gguf")
    with pytest.raises(sc.FormhpControlError, match="stamped format 'gguf'"):
        PL.check_format_id(slot, "int4")


# ======================================================================================================================================
# 5  GGUF experts on the V100 class (CPU ops stand-in): MoE vs fp32 reference, dead lanes, per-layer types, A16 switch, swap ingest
# ======================================================================================================================================
def _gguf_experts(tmp_path, types, H, I, E, K, held, env=None, fused=False, cap_extra=0):
    d, bank = _mk_dir(tmp_path, types, H, I, E, K, fused=fused)
    sel = F.select_for_checkpoint(d, env=env or {})
    ops = GgmlOpsRef()
    x = XG.V100ExpertsGguf(d, {L: list(held[L]) for L in held}, CPU, selection=sel, ops=ops, log=lambda s: None, spare=cap_extra,
                           prefill_slab_tokens=8)
    return x, ops, d, bank, sel


def _mats(bank, L, types, ids):
    tg, tu, td = types[L]
    return {e: (deq(bank[L]["gate"][e], tg), deq(bank[L]["up"][e], tu), deq(bank[L]["down"][e], td)) for e in ids}


@pytest.mark.parametrize("types,fused", [
    ([(QT.Q4_K, QT.Q4_K, QT.Q6_K), (QT.Q5_K, QT.Q5_K, QT.Q8_0)], True),           # one gate/up type per layer, mixed per layer
    ([(QT.Q4_K, QT.Q5_K, QT.Q6_K), (QT.IQ4_NL, QT.IQ4_NL, QT.IQ4_NL)], False),     # gate != up in layer 0
    ([(QT.Q8_0, QT.Q8_0, QT.Q8_0), (QT.IQ3_S, QT.IQ3_S, QT.IQ4_XS)], True),
])
def test_gguf_experts_match_fp32_reference(tmp_path, types, fused):
    H, I, E, K = 256, 256, 6, 2
    held = {0: [1, 3, 4], 1: [0, 2, 5]}
    x, ops, d, bank, sel = _gguf_experts(tmp_path, types, H, I, E, K, held, fused=fused)
    gen = torch.Generator().manual_seed(5)
    for L in (0, 1):
        mats = _mats(bank, L, types, held[L])
        for T in (1, 3, 11):  # 11 > 8 slab tokens and > PREFILL gate? both op kinds appear over the calls
            h = (torch.randn(T, H, generator=gen) * 0.5).bfloat16()
            ids = torch.stack([torch.randperm(E, generator=gen)[:K] for _ in range(T)]).to(torch.int64)
            wts = torch.softmax(torch.randn(T, K, generator=gen), 1)
            got = x.partial(L, h, ids, wts)
            ref = ref_moe(h.float(), ids, wts, set(held[L]), mats, H)
            assert got.dtype == torch.float32 and got.shape == (T, H)
            assert rel(got, ref) < 5e-3, (L, T, rel(got, ref))  # fp16 intermediates of the emulated op: tolerance, never bit-equality
    assert {k for k, _t, _n in ops.calls} >= {"mmvq"}
    # byte equality where bytes are copied: the arena holds the checkpoint rows
    for L in (0, 1):
        for l, e in enumerate(held[L]):
            r, gate, up = x.read_slot(L, l), bank[L]["gate"][e].tobytes(), bank[L]["up"][e].tobytes()
            assert {f: t.numpy().tobytes() for f, t in r.items()} == {**({"w13": gate + up} if x.one else {"w1": gate, "w3": up}), "w2": bank[L]["down"][e].tobytes()}
            assert x.w1[L][l].numpy().tobytes() == gate and x.w3[L][l].numpy().tobytes() == up


def test_gguf_foreign_experts_add_exactly_zero_and_g2l(tmp_path):
    H, I, E, K = 256, 256, 5, 2
    types = [(QT.Q4_K, QT.Q4_K, QT.Q6_K)]
    x, _ops, _d, _b, _s = _gguf_experts(tmp_path, types, H, I, E, K, {0: [0, 1]}, fused=True)
    h = torch.randn(2, H).bfloat16()
    ids = torch.tensor([[3, 4], [2, 3]])  # nothing here
    out = x.partial(0, h, ids, torch.full((2, K), 0.5))
    assert float(out.abs().max()) == 0.0
    wk = x.work_for(2)
    assert float(x.decode_into(wk, 0, h, ids, torch.full((2, K), 0.5)).abs().max()) == 0.0


def test_gguf_activation_switch_a16_path_agrees_within_tolerance(tmp_path):
    H, I, E, K = 256, 256, 4, 2
    types = [(QT.Q4_K, QT.Q5_K, QT.Q6_K)]
    held = {0: [0, 2, 3]}
    d, bank = _mk_dir(tmp_path, types, H, I, E, K)
    outs = {}
    for act in ("q8_1", "fp16"):
        sel = F.select_for_checkpoint(d, env={"FLLIPER_FORMHP_ACT_PRECISION": f"gguf={act}"})
        assert sel.act == act
        x = XG.V100ExpertsGguf(d, held, CPU, selection=sel, ops=GgmlOpsRef(), log=lambda s: None)
        gen = torch.Generator().manual_seed(9)
        h = (torch.randn(4, H, generator=gen) * 0.5).bfloat16()
        ids = torch.tensor([[0, 1], [2, 3], [3, 0], [1, 2]])
        wts = torch.softmax(torch.randn(4, K, generator=gen), 1)
        outs[act] = x.partial(0, h, ids, wts)
        ref = ref_moe(h.float(), ids, wts, set(held[0]), _mats(bank, 0, types, held[0]), H)
        assert rel(outs[act], ref) < 5e-3, act
    assert rel(outs["q8_1"], outs["fp16"]) < 5e-3


def test_gguf_refuses_by_name_a_type_without_a_graph_safe_op(tmp_path):
    d, _b = _mk_dir(tmp_path, [(QT.Q4_K, QT.Q4_K, QT.Q6_K)], 256, 256, 4, 2, fused=True)
    ops = GgmlOpsRef(fail={("mmvq", None), ("upstream", None), ("mmq", None)})   # no decode op of the chain runs
    with pytest.raises(XG.V100ExpertsError, match="no decode op of the chain"):
        XG.V100ExpertsGguf(d, {0: [0, 1]}, CPU, selection=F.select_for_checkpoint(d), ops=ops, log=lambda s: None)


@pytest.mark.parametrize("fail,dec,pre", [
    ((), "mmvq", "mmq"),                                           # everything runs: mmvq decodes, mmq prefills
    ((("mmq", None),), "mmvq", "upstream"),                        # the 1Cat MoE MMQ refuses (07.11. V100 window): prefill falls back, named
    ((("mmq", None), ("upstream", None)), "mmvq", "grouped"),
    ((("mmq", None), ("upstream", None), ("grouped", None)), "mmvq", "mmvq"),   # per-row vectors run every type: nothing is refused
    ((("mmvq", None),), "upstream", "mmq"),                        # no graph-safe mmvq: decode falls to the next of its chain
])
def test_gguf_kernel_chain_is_measured_per_type_and_falls_back_by_name(tmp_path, fail, dec, pre):
    H, I, E, K = 256, 256, 4, 2
    types = [(QT.IQ4_NL, QT.IQ4_NL, QT.Q8_0)]
    said = []
    d, bank = _mk_dir(tmp_path, types, H, I, E, K, fused=True)
    ops = GgmlOpsRef(fail=fail)
    x = XG.V100ExpertsGguf(d, {0: [0, 2]}, CPU, selection=F.select_for_checkpoint(d), ops=ops, log=said.append, prefill_slab_tokens=128)
    assert x.route[0] == {"w13": {"dec": dec, "pre": pre}, "w2": {"dec": dec, "pre": pre}}
    assert any("GGUF-ROUTE IQ4_NL" in l and f"decode {dec}, prefill {pre}" in l for l in said) or any("GGUF-ROUTE Q8_0" in l for l in said)
    # the chosen ops are the ones used: a decode-size and a prefill-size call both agree with the fp32 reference
    gen = torch.Generator().manual_seed(3)
    mats = _mats(bank, 0, types, [0, 2])
    for T in (3, 70):
        h = (torch.randn(T, H, generator=gen) * 0.5).bfloat16()
        ids = torch.stack([torch.randperm(E, generator=gen)[:K] for _ in range(T)])
        wts = torch.softmax(torch.randn(T, K, generator=gen), 1)
        ops.calls.clear()
        got = x.partial(0, h, ids, wts)
        assert rel(got, ref_moe(h.float(), ids, wts, {0, 2}, mats, H)) < 5e-3
        assert ops.calls and all(k == (pre if n >= XG.PREFILL_MMQ_MIN_TOKENS else dec) for k, _t, n in ops.calls), ops.calls   # n = the live lanes of the call


def test_gguf_ingest_lifecycle_land_commit_export_release(tmp_path):
    H, I, E, K = 256, 256, 6, 2
    types = [(QT.Q4_K, QT.Q5_K, QT.Q6_K), (QT.IQ4_NL, QT.IQ4_NL, QT.Q8_0)]
    held = {0: [1, 3], 1: [0, 2]}
    x, _ops, d, bank, sel = _gguf_experts(tmp_path, types, H, I, E, K, held, cap_extra=2)
    ing = RAW.V100RawIngest(x, log=lambda s: None)
    assert RAW.payload_nbytes(sel, d) == ing.codec.nbytes
    # PREPARE of a held expert -> payload; the payload fields are the checkpoint rows (copy)
    pay = ing.export_payload(0, 3)
    ck_pay = RAW.checkpoint_payload(sel, d, 0, 3)   # the host's way: the same payload built straight from the checkpoint's raw blocks
    assert torch.equal(ck_pay[:pay.numel()], pay)
    views, _ex = PL.record_views(ing.codec.table.for_layer(0), pay)
    assert views["w1"].numpy().tobytes() == bank[0]["gate"][3].tobytes() and views["w3"].numpy().tobytes() == bank[0]["up"][3].tobytes()
    assert views["w2"].numpy().tobytes() == bank[0]["down"][3].tobytes() and views["tt"].tolist() == [int(t.value) for t in types[0]]
    # LAND the payload of expert 3 as a foreign id, then it is held but not routed until COMMIT
    free0 = len(ing.free_slots(0))
    f_id = 5
    slot = ing.ingest_payload(0, f_id, pay)
    assert ing.local_of(0, f_id) == slot and len(ing.free_slots(0)) == free0 - 1 and int(x.g2l[0, f_id]) == -1
    h = torch.randn(2, H).bfloat16()
    ids = torch.tensor([[f_id, 0], [f_id, 4]])
    assert float(x.partial(0, h, ids, torch.full((2, K), 0.5)).abs().max()) == 0.0   # LANDED, not routed
    ing.publish(0, f_id)
    out = x.partial(0, h, ids, torch.full((2, K), 0.5))
    mats = _mats(bank, 0, types, [3])
    ref = ref_moe(h.float(), torch.tensor([[0, 9], [0, 9]]), torch.full((2, K), 0.5), {0}, {0: mats[3]}, H)  # expert 5 here IS expert 3's bytes
    assert rel(out, ref) < 5e-3 and float(out.abs().max()) > 0
    # export again: byte-equal copy of what was landed
    again = ing.export_payload(0, f_id)
    assert torch.equal(again[:pay.numel()], pay)
    # a payload with another layer's types is refused by name and the slot stays free
    free1 = len(ing.free_slots(1))
    with pytest.raises(RAW.V100IngestError, match="payload ggml types"):
        ing.ingest_payload(1, 4, pay)
    assert len(ing.free_slots(1)) == free1
    # release frees the slot and unroutes
    ing.release(0, f_id)
    assert ing.local_of(0, f_id) is None and int(x.g2l[0, f_id]) == -1
    # the dry round trip the peer runs before serving
    assert "layer" in ing.selftest()


def test_gguf_ingest_from_checkpoint_and_full_arena_selftest(tmp_path):
    H, I, E, K = 256, 256, 4, 2
    types = [(QT.Q4_K, QT.Q4_K, QT.Q6_K)]
    x, _o, d, bank, _s = _gguf_experts(tmp_path, types, H, I, E, K, {0: [0, 1]}, fused=True, cap_extra=0)
    ing = RAW.V100RawIngest(x, log=lambda s: None)
    assert ing.free_slots(0) == []
    rep = ing.selftest()   # a FULL arena: the in-place round trip
    assert rep["in_place"] is True
    with pytest.raises(RAW.V100IngestError, match="no free local slot"):
        ing.ingest_checkpoint(0, 3)


# ======================================================================================================================================
# 6  int4: the checkpoint conventions == the host's own expfmt loaders; wna16 route; MoE vs reference; payload
# ======================================================================================================================================
def _pack_cols(codes, bits=4):  # uint8 [A, B] -> int32 [A, B/8] along dim 1 (value j at bits 4j)
    a, b = codes.shape
    c = codes.to(torch.int64).reshape(a, b // 8, 8)
    sh = torch.arange(8, dtype=torch.int64) * 4
    return _to_i32((c << sh).sum(-1))


def _to_i32(v):
    v = v & 0xFFFFFFFF
    return torch.where(v >= 2 ** 31, v - 2 ** 32, v).to(torch.int32)


def test_int4_conventions_equal_the_hosts_expfmt_loaders():
    from flliper.srt.expfmt.loaders import awq as host_awq
    from flliper.srt.expfmt.loaders import gptq_family as host_gptq  # noqa: F401
    from flliper.srt.expfmt.formats.grouped import boot_descriptor  # noqa: F401

    gen = torch.Generator().manual_seed(1)
    N, Kd, G = 16, 64, 32
    codes = torch.randint(0, 16, (N, Kd), generator=gen, dtype=torch.uint8)
    zeros = torch.randint(0, 16, (N, Kd // G), generator=gen, dtype=torch.uint8)
    scales = (torch.rand(N, Kd // G, generator=gen) * 0.1 + 0.01).bfloat16()
    # compressed-tensors asymmetric: weight_packed [N, K/8] along K; zero point [N/8, K/g] along N
    r = {"weight_packed": _pack_cols(codes), "weight_scale": scales, "weight_zero_point": _pack_cols(zeros.t().contiguous()).t().contiguous()}
    st, sc_, zr = XI.canonical_ct(r, "t")
    assert torch.equal(XI.unpack_stream4(st), codes) and torch.equal(sc_, scales) and torch.equal(zr, zeros)
    # symmetric: no zero point tensor
    st, sc_, zr = XI.canonical_ct({"weight_packed": r["weight_packed"], "weight_scale": scales}, "t")
    assert zr is None and torch.equal(XI.unpack_stream4(st), codes)
    # AWQ GEMM vs the host loader
    order = torch.tensor(XI.AWQ_ORDER)

    def awq_pack(m):  # uint8 [A, N] -> int32 [A, N/8], nibble i of a word holds column 8m + AWQ_ORDER[i]
        a, n = m.shape
        v = m.reshape(a, n // 8, 8)[:, :, order].to(torch.int64)
        return _to_i32((v << (torch.arange(8, dtype=torch.int64) * 4)).sum(-1))

    awq = {"qweight": awq_pack(codes.t().contiguous()), "qzeros": awq_pack(zeros.t().contiguous()), "scales": scales.half().t().contiguous()}
    mine = XI.canonical_awq(awq, "t")
    theirs = host_awq.awq_from_tensors(awq, "t", desc=_host_desc("awq"))
    assert torch.equal(mine[0], theirs.codes) and torch.equal(mine[1], theirs.scales) and torch.equal(mine[2], theirs.zeros)
    assert torch.equal(XI.unpack_stream4(mine[0]), codes) and torch.equal(mine[2], zeros)
    # GPTQ: qweight [K/8, N] along K; v1 stores zeros - 1
    qw = _pack_cols(codes).t().contiguous()
    gp = {"qweight": qw, "scales": scales.half().t().contiguous(), "qzeros": _pack_cols(((zeros.t().to(torch.int16) - 1) & 15).to(torch.uint8).contiguous()),
          "g_idx": torch.arange(Kd, dtype=torch.int32) // G}
    st, sc_, zr = XI.canonical_gptq(gp, "t")
    assert torch.equal(XI.unpack_stream4(st), codes) and torch.equal(zr, zeros)
    st, sc_, zr = XI.canonical_gptq({**gp, "qzeros": _pack_cols(zeros.t().contiguous())}, "t", v2=True)
    assert torch.equal(zr, zeros)
    with pytest.raises(XI.V100ExpertsError, match="g_idx is not trivial"):
        XI.canonical_gptq({**gp, "g_idx": torch.randperm(Kd).to(torch.int32)}, "t")


def _host_desc(kind):
    from flliper.srt.expfmt.descriptor import FormatDescriptor

    return FormatDescriptor("int-zp", 4, 32, "float16", "awq" if kind == "awq" else "ct-pack-quantized", zp_dtype="int4")


def test_scales_to_fp16_exact_or_refused():
    ok = (torch.rand(8, 4) * 3 + 0.01).bfloat16()
    assert torch.equal(XI.scales_to_fp16(ok, "t").float(), ok.float())      # bf16 -> fp16 is exact for ordinary scales
    assert XI.scales_to_fp16(torch.tensor([1.5], dtype=torch.float16), "t").dtype == torch.float16
    bad = torch.tensor([1e-9, 1.0], dtype=torch.bfloat16)                   # below the fp16 range: not representable, never rounded silently
    with pytest.raises(XI.V100ExpertsError, match="not exactly representable in fp16"):
        XI.scales_to_fp16(bad, "layer 3 expert 7 gate_proj")
    with pytest.raises(XI.V100ExpertsError, match="not exactly representable"):
        XI.scales_to_fp16(torch.tensor([1e6], dtype=torch.bfloat16), "t")   # above fp16 max


class Wna16RefOps:
    """CPU stand-in of ``moe_wna16_gemm`` (vLLM csrc/moe/moe_wna16.cu contract): out[id] = a[id // top_k] @ ((code - zero) * scale)^T for every
    id in sorted_token_ids of a block whose expert_id >= 0; the sentinel (id >= out rows) and unused blocks are skipped."""

    name = "cpu-wna16-reference"
    needs_sm70 = False

    def __init__(self):
        self.calls = 0

    def gemm(self, a, out, q, s, z, sorted_ids, expert_ids, ntpp, top_k, bm, bn, bk):
        self.calls += 1
        n_valid = out.shape[0]
        G = q.shape[2] * 2 // s.shape[2]
        zeros_cache = {}
        for b in range(int(ntpp[0]) // bm):
            e = int(expert_ids[b])
            if e < 0:
                continue
            if e not in zeros_cache:
                codes = XI.unpack_stream4(q[e]).float()                                       # [N, K]
                zz = torch.stack([z[e] & 15, z[e] >> 4], 1).reshape(-1, z.shape[2]).float()  # [N, K/g]
                zeros_cache[e] = (codes - zz.repeat_interleave(G, 1)) * s[e].float().repeat_interleave(G, 1)
            w = zeros_cache[e]
            for i in range(bm):
                idx = int(sorted_ids[b * bm + i])
                if idx >= n_valid:
                    continue
                out[idx] = (w @ a[idx // top_k].float()).half()


def _int4_checkpoint(path, H, I, E, K, layers, G, sym, gen, bf16_scales=True, config_sym=None):
    """A compressed-tensors pack-quantized int4 checkpoint (random codes): returns {(L, e, proj): (codes[N,K], scales[N,K/g], zeros|None)}."""
    from safetensors.torch import save_file

    cfg = {"hidden_size": H, "moe_intermediate_size": I, "num_experts": E, "num_experts_per_tok": K, "num_hidden_layers": layers,
           "quantization_config": {"quant_method": "compressed-tensors", "format": "pack-quantized", "config_groups": {"group_0": {
               "format": "pack-quantized", "targets": ["Linear"],
               "weights": {"num_bits": 4, "type": "int", "group_size": None if G < 0 else G, "symmetric": sym if config_sym is None else config_sym,
                           "strategy": "channel" if G < 0 else "group", "actorder": None}}}}}
    os.makedirs(path, exist_ok=True)
    json.dump(cfg, open(os.path.join(path, "config.json"), "w"))
    tensors, truth, wm = {}, {}, {}
    sdt = torch.bfloat16 if bf16_scales else torch.float16
    for L in range(layers):
        for e in range(E):
            for p, (n, k) in (("gate_proj", (I, H)), ("up_proj", (I, H)), ("down_proj", (H, I))):
                codes = torch.randint(0, 16, (n, k), generator=gen, dtype=torch.uint8)
                cols = 1 if G < 0 else k // G
                scales = (torch.rand(n, cols, generator=gen) * 0.2 + 0.01).to(sdt)
                zeros = None if sym else torch.randint(0, 16, (n, cols), generator=gen, dtype=torch.uint8)
                pre = f"model.layers.{L}.mlp.experts.{e}.{p}."
                tensors[pre + "weight_packed"] = _pack_cols(codes)
                tensors[pre + "weight_scale"] = scales
                tensors[pre + "weight_shape"] = torch.tensor([n, k], dtype=torch.int64)
                if zeros is not None:
                    tensors[pre + "weight_zero_point"] = _pack_cols(zeros.t().contiguous()).t().contiguous()
                truth[(L, e, p)] = (codes, scales, zeros)
    save_file(tensors, os.path.join(path, "model.safetensors"))
    json.dump({"weight_map": {k: "model.safetensors" for k in tensors}}, open(os.path.join(path, "model.safetensors.index.json"), "w"))
    return truth


def _deq_int4(rec, sym):
    codes, scales, zeros = rec
    G = codes.shape[1] // scales.shape[1]
    z = torch.full(scales.shape, 8.0) if zeros is None else zeros.float()
    return (codes.float() - z.repeat_interleave(G, 1)) * scales.float().repeat_interleave(G, 1)


@pytest.mark.parametrize("sym", [False, True])
def test_int4_experts_match_fp32_reference_decode_and_dequant_paths(tmp_path, sym):
    H, I, E, K, G, LAY = 128, 64, 8, 2, 32, 2
    gen = torch.Generator().manual_seed(7)
    d = str(tmp_path / "ck")
    truth = _int4_checkpoint(d, H, I, E, K, LAY, G, sym, gen)
    sel = F.select_for_checkpoint(d)
    assert sel.format == "int4" and sel.form == "raw" and sel.act == "fp16"
    held = {0: [1, 2, 5, 7], 1: [0, 3, 4]}
    ops = Wna16RefOps()
    x = XI.V100ExpertsInt4(d, held, CPU, selection=sel, ops=ops, log=lambda s: None, prefill_slab_tokens=128, spare=1)
    assert x.group == G and x.conv == "ct" and x.cap[0] == 5
    mats = {L: {e: tuple(_deq_int4(truth[(L, e, p)], sym) for p in ("gate_proj", "up_proj", "down_proj")) for e in held[L]} for L in held}
    for L in held:
        for T in (1, 4, 70):   # 1, 4: the wna16 kernel path; 70 > DECODE_KERNEL_MAX_TOKENS: the dequantise-and-GEMM path
            h = (torch.randn(T, H, generator=gen) * 0.5).bfloat16()
            ids = torch.stack([torch.randperm(E, generator=gen)[:K] for _ in range(T)]).to(torch.int64)
            wts = torch.softmax(torch.randn(T, K, generator=gen), 1)
            before = ops.calls
            got = x.partial(L, h, ids, wts)
            assert (ops.calls > before) == (T <= XI.DECODE_KERNEL_MAX_TOKENS)
            ref = ref_moe(h.float(), ids, wts, set(held[L]), mats[L], H)
            assert rel(got, ref) < 5e-3, (sym, L, T, rel(got, ref))
    # decode_into (the graph body) agrees with partial on the same rows
    wk = x.work_for(3)
    h = (torch.randn(3, H, generator=gen) * 0.5).bfloat16()
    ids = torch.tensor([[1, 2], [5, 6], [0, 7]])
    wts = torch.full((3, K), 0.5)
    assert rel(x.decode_into(wk, 0, h, ids, wts), x.partial(0, h, ids, wts)) < 1e-6
    # arena rows are the checkpoint's: codes bytes, and the zero points (explicit 8 for a symmetric checkpoint)
    r = x.read_slot(0, 1)
    c, s_, z = truth[(0, 2, "gate_proj")]
    assert torch.equal(XI.unpack_stream4(r["gate_proj"][0]), c) and torch.equal(r["gate_proj"][1].float(), s_.float())
    assert torch.equal(r["gate_proj"][2], torch.full_like(r["gate_proj"][2], 8) if sym else z)


def test_route_blocks_pads_per_expert_to_the_block_size_and_drops_dead_lanes():
    local = torch.tensor([2, 0, 2, 2, 1, 0, 2, 1])   # 8 lanes
    valid = torch.tensor([1, 1, 1, 0, 1, 1, 1, 0], dtype=torch.bool)
    bm, cap = 4, 3
    sid, eid, ntpp = XI.route_blocks(local, valid, cap, bm)
    R = 8
    live = [(int(i), int(local[i])) for i in range(R) if bool(valid[i])]
    assert int(ntpp[0]) == 12 and int(ntpp[0]) % bm == 0          # expert 0: 2 lanes, 1: 1, 2: 3 -> 3 blocks of 4
    got = {}
    for b in range(int(ntpp[0]) // bm):
        e = int(eid[b])
        assert e >= 0
        for i in range(bm):
            idx = int(sid[b * bm + i])
            if idx != R:
                got.setdefault(e, []).append(idx)
    assert {e: sorted(v) for e, v in got.items()} == {0: [1, 5], 1: [4], 2: [0, 2, 6]}
    assert all(int(e) == -1 for e in eid[int(ntpp[0]) // bm:])   # blocks past the padded end are unused
    assert sorted(i for v in got.values() for i in v) == sorted(i for i, _e in live)  # the dead lanes (3, 7) appear nowhere


def test_int4_ingest_lifecycle_and_payload_nbytes_equals_the_spec(tmp_path):
    H, I, E, K, G = 128, 64, 6, 2, 32
    gen = torch.Generator().manual_seed(3)
    d = str(tmp_path / "ck")
    truth = _int4_checkpoint(d, H, I, E, K, 1, G, False, gen)
    sel = F.select_for_checkpoint(d)
    x = XI.V100ExpertsInt4(d, {0: [0, 1, 2]}, CPU, selection=sel, ops=Wna16RefOps(), log=lambda s: None, spare=2, prefill_slab_tokens=16)
    ing = RAW.V100RawIngest(x, log=lambda s: None)
    assert RAW.payload_nbytes(sel, d) == ing.codec.nbytes
    assert ing.codec.has_zp and ing.codec.scale_dtype == torch.bfloat16
    pay = ing.export_payload(0, 1)
    assert torch.equal(RAW.checkpoint_payload(sel, d, 0, 1)[:pay.numel()], pay)   # straight from the checkpoint == exported from the arena: bytes
    views, _ex = PL.record_views(ing.codec.spec, pay)
    c, s_, z = truth[(0, 1, "up_proj")]
    assert torch.equal(XI.unpack_stream4(views["up_q"]), c) and torch.equal(views["up_s"], s_) and torch.equal(views["up_z"], z)  # copies: exact
    slot = ing.ingest_payload(0, 5, pay, publish=True)
    assert ing.local_of(0, 5) == slot and int(x.g2l[0, 5]) == slot
    again = ing.export_payload(0, 5)
    assert torch.equal(again[:pay.numel()], pay)
    ing.release(0, 5)
    assert ing.local_of(0, 5) is None
    # the checkpoint path lands the same bytes
    s2 = ing.ingest_checkpoint(0, 4)
    r = x.read_slot(0, s2)
    assert torch.equal(XI.unpack_stream4(r["down_proj"][0]), truth[(0, 4, "down_proj")][0])
    assert "layer" in ing.selftest()
    # peer-visible format-blind surface is complete
    for name in ("warm", "capacity", "free_slots", "holds", "local_of", "ingest_payload", "export_payload", "publish", "release", "sync_g2l", "selftest"):
        assert callable(getattr(ing, name)), name


def test_int4_scale_not_representable_in_fp16_is_a_named_land_refusal(tmp_path):
    H, I, E, K, G = 128, 64, 4, 2, 32
    gen = torch.Generator().manual_seed(4)
    d = str(tmp_path / "ck")
    _int4_checkpoint(d, H, I, E, K, 1, G, True, gen)
    sel = F.select_for_checkpoint(d)
    x = XI.V100ExpertsInt4(d, {0: [0, 1]}, CPU, selection=sel, ops=Wna16RefOps(), log=lambda s: None, spare=1, prefill_slab_tokens=16)
    ing = RAW.V100RawIngest(x, log=lambda s: None)
    pay = ing.export_payload(0, 0)
    views, _ex = PL.record_views(ing.codec.spec, pay)
    views["gate_s"].view(torch.int16)[0, 0] = torch.tensor(1e-9, dtype=torch.bfloat16).view(torch.int16)  # poison one scale
    with pytest.raises(RAW.V100IngestError, match="not exactly representable"):
        ing.ingest_payload(0, 3, pay)
    assert ing.local_of(0, 3) is None and len(ing.free_slots(0)) == 1   # the slot stays free


def test_int4_sizes_and_selection_from_checkpoint(tmp_path):
    H, I, E, K, G = 128, 64, 8, 2, 32
    d = str(tmp_path / "ck")
    _int4_checkpoint(d, H, I, E, K, 1, G, False, torch.Generator().manual_seed(8))
    sel = F.select_for_checkpoint(d)
    assert F.int4_group_size(d) == (32, True)
    codes = (2 * I * H + H * I) // 2
    scales = (2 * I * (H // G) + H * (I // G)) * 2
    zeros = (2 * I * (H // G) + H * (I // G)) // 2
    assert F.expert_bytes(sel, d) == codes + scales + zeros


# ======================================================================================================================================
# 7  the host/peer boundary: a GGUF boot's handshake carries the kernel, the peer's section validation agrees
# ======================================================================================================================================
def test_build_handshake_refuses_a_geometry_the_checkpoint_does_not_have_by_name():
    sel = F.select("gguf", G_OTHER, env={})
    import types as _t

    g = _t.SimpleNamespace(peers=(1,), host_rank=0, hidden_size=1024, top_k=8, dtype_bytes=2, layers_per_round=24,
                           seat_of=lambda r: 0, window_bytes=1)
    with pytest.raises(HOST.V100JoinError, match="checkpoint's geometry"):
        HOST.build_handshake(geometry=g, rank=1, boot_id="b", tier_map=None, prefill=False, max_cells=1, counter_base=0, host_window={},
                             peer_window={}, board_path="", board_world=2, model_dir="", deadline_s=1.0, host_timeout_s=1.0, kernel=sel)


# ======================================================================================================================================
# 8  multi-part GGUF (llama.cpp gguf-split: the real UD-IQ4_XS checkpoint is 3 shards, shard 1 = metadata only)
# ======================================================================================================================================
def _write_split(dirpath, H, I, E, K, layer_types, gen, tensors_count_delta=0, drop_last=False):
    """3 shards: 00001 metadata only, 00002 layer 0, 00003 layer 1 (+ split.* keys like gguf-split writes them)."""
    n = 3
    banks = {}
    total = sum(3 for _ in layer_types)
    for no in range(n):
        w = gguf.GGUFWriter(os.path.join(str(dirpath), f"m-{no + 1:05d}-of-{n:05d}.gguf"), "qwen3moe")
        w.add_uint32("qwen3moe.block_count", len(layer_types))
        w.add_uint32("qwen3moe.expert_used_count", K)
        w.add_uint16("split.no", no)
        w.add_uint16("split.count", n)
        w.add_int32("split.tensors.count", total + tensors_count_delta)
        if no >= 1:
            L = no - 1
            tg, tu, td = layer_types[L]
            g, u, d = rand_rows(tg, I, H, gen, E), rand_rows(tu, I, H, gen, E), rand_rows(td, H, I, gen, E)
            banks[L] = {"gate": g, "up": u, "down": d}
            w.add_tensor(f"blk.{L}.ffn_gate_exps.weight", g, raw_dtype=tg)
            w.add_tensor(f"blk.{L}.ffn_up_exps.weight", u, raw_dtype=tu)
            w.add_tensor(f"blk.{L}.ffn_down_exps.weight", d, raw_dtype=td)
        w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
    if drop_last:
        os.remove(os.path.join(str(dirpath), f"m-{n:05d}-of-{n:05d}.gguf"))
    return banks


def test_multipart_gguf_reads_tensors_across_shards_and_computes(tmp_path):
    H, I, E, K = 256, 256, 4, 2
    types = [(QT.Q4_K, QT.Q4_K, QT.Q6_K), (QT.IQ4_NL, QT.IQ4_NL, QT.Q8_0)]
    bank = _write_split(tmp_path, H, I, E, K, types, torch.Generator().manual_seed(21), tensors_count_delta=0)
    ck = GG.GgufCheckpoint(str(tmp_path))
    assert [os.path.basename(f) for f in ck.files] == ["m-00001-of-00003.gguf", "m-00002-of-00003.gguf", "m-00003-of-00003.gguf"]
    assert ck.layers == [0, 1] and ck.geometry() == (H, I) and ck.top_k() == K and len(ck.tensors) == 6
    for L in (0, 1):
        r = ck.expert_rows(L, [2, 0])
        assert r["w1"].tobytes() == bank[L]["gate"][[2, 0]].tobytes() and r["w2"].tobytes() == bank[L]["down"][[2, 0]].tobytes()
    sel = F.select_for_checkpoint(str(tmp_path))
    assert sel.format == "gguf" and sel.geometry.n_experts == E and sel.geometry.top_k == K
    x = XG.V100ExpertsGguf(str(tmp_path), {0: [0, 2], 1: [1, 3]}, CPU, selection=sel, ops=GgmlOpsRef(), log=lambda s: None, prefill_slab_tokens=8)
    h = torch.randn(2, H).bfloat16()
    ids = torch.tensor([[0, 1], [2, 3]])
    wts = torch.full((2, K), 0.5)
    mats = _mats(bank, 0, types, [0, 2])
    assert rel(x.partial(0, h, ids, wts), ref_moe(h.float(), ids, wts, {0, 2}, mats, H)) < 5e-3
    # the payload table is built over all shards
    assert RAW.payload_nbytes(sel, str(tmp_path)) == GG.payload_table(ck, PL).nbytes


def test_multipart_gguf_with_a_missing_shard_or_wrong_tensor_count_is_refused_by_name(tmp_path):
    H, I, E, K = 256, 256, 3, 2
    types = [(QT.Q4_K, QT.Q4_K, QT.Q6_K), (QT.Q8_0, QT.Q8_0, QT.Q8_0)]
    a = tmp_path / "missing"
    a.mkdir()
    _write_split(a, H, I, E, K, types, torch.Generator().manual_seed(1), drop_last=True)
    with pytest.raises(GG.GgufError, match=r"names 3 parts, 2 found"):
        GG.GgufCheckpoint(str(a))
    b = tmp_path / "count"
    b.mkdir()
    _write_split(b, H, I, E, K, types, torch.Generator().manual_seed(1), tensors_count_delta=3)
    with pytest.raises(GG.GgufError, match="split.tensors.count=9"):
        GG.GgufCheckpoint(str(b))


# ======================================================================================================================================
# 9  FP8 (block-128 and the other scale forms) and MXFP4 (ct / gpt-oss) on the TurboMind stages: layout-scrambling emulation of prepare / stage
# ======================================================================================================================================
from flliper.srt.layers.moe import formhp_v100_experts_tm as TM  # noqa: E402

_E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0])


class TmOpsRef:
    """CPU stand-in of the 1Cat TurboMind prepare / strided-pointer / dense-stage ops. ``prepare`` returns a deliberately SCRAMBLED layout (a fixed
    pseudo-random permutation of the code units and of the scales, odd shapes, packed nibbles as int32 for the 4-bit kind) so the code under test
    cannot rely on any layout; ``stage`` undoes the scramble it knows and multiplies in fp32. ``transform`` makes prepare change the scale values
    (a mutant: the load check must catch it)."""

    name = "cpu-turbomind-emulation"
    needs_sm70 = False

    def __init__(self, transform=False):
        self.transform = transform
        self.stage_calls = 0

    @staticmethod
    def _perm(n: int, seed: int) -> torch.Tensor:
        return torch.randperm(n, generator=torch.Generator().manual_seed(seed))

    def prepare(self, kind, codes, scales, group):
        k, n = codes.shape
        bits8 = kind == "fp8"
        src = self._perm(k * n, k * 100003 + n)
        src_s = self._perm(scales.numel(), k * 7919 + n + 1)
        cb = codes.contiguous().view(torch.uint8).reshape(-1)
        u = cb[src.to(cb.device)]
        if bits8:
            w = u.reshape(n, k)
        else:
            w = (u[0::2] | (u[1::2] << 4)).contiguous().view(torch.int32).reshape(k, n // 8)
        s = scales.reshape(-1)[src_s.to(scales.device)].reshape(scales.shape)
        if self.transform:
            s = s * 2
        return [w, s, torch.tensor([k, n], dtype=torch.int64)]

    def build_ptrs(self, w, s, k_ld, q_ld, n):
        return [w, s]

    def _undo(self, kind, pw, ps, k, n, group):
        src = self._perm(k * n, k * 100003 + n)
        src_s = self._perm(ps.numel(), k * 7919 + n + 1)
        b = pw.contiguous().view(torch.uint8).reshape(-1)
        u = b if kind == "fp8" else torch.stack([b & 15, b >> 4], -1).reshape(-1)
        codes = torch.empty(k * n, dtype=torch.uint8)
        codes[src] = u
        sc = torch.empty(ps.numel(), dtype=ps.dtype)
        sc[src_s] = ps.reshape(-1)
        return codes.reshape(k, n), sc.reshape(k // group, n)

    def stage(self, kind, out, x, offs, dense_ids, pw, ps, c, k, n, group):
        self.stage_calls += 1
        for e in range(c):
            a, b = int(offs[e]), int(offs[e + 1])
            if b <= a:
                continue
            codes, sc = self._undo(kind, pw[e], ps[e], k, n, group)
            if kind == "fp8":
                val = codes.view(torch.float8_e4m3fn).float()
                g = 128
            else:
                val = _E2M1[codes.long()]
                g = 16
            W = val * sc.float().repeat_interleave(g, 0)
            out[a:b] = (x[a:b].float() @ W).half()


def _rand_fp8_bytes(shape, gen):
    return (torch.randn(*shape, generator=gen) * 0.5).clamp(-400, 400).to(torch.float8_e4m3fn).view(torch.uint8)


def _fp8_checkpoint(path, H, I, E, K, layers, form, gen, names="weight_scale_inv"):
    from safetensors.torch import save_file

    cfg = {"hidden_size": H, "moe_intermediate_size": I, "num_experts": E, "num_experts_per_tok": K, "num_hidden_layers": layers,
           "quantization_config": {"quant_method": "fp8", "fmt": "e4m3", "weight_block_size": [128, 128]}}
    os.makedirs(path, exist_ok=True)
    json.dump(cfg, open(os.path.join(path, "config.json"), "w"))
    tensors, truth = {}, {}
    for L in range(layers):
        for e in range(E):
            for p, (n, k) in (("gate_proj", (I, H)), ("up_proj", (I, H)), ("down_proj", (H, I))):
                w = _rand_fp8_bytes((n, k), gen)
                sh = {"block": (-(-n // 128), k // 128), "row": (n, k // 128), "channel": (n, 1), "tensor": (1,)}[form]
                s = (torch.rand(*sh, generator=gen) * 0.05 + 0.005)
                pre = f"model.layers.{L}.mlp.experts.{e}.{p}."
                tensors[pre + "weight"] = w.view(torch.float8_e4m3fn)
                tensors[pre + names] = s
                truth[(L, e, p)] = (w, s)
    save_file(tensors, os.path.join(path, "model.safetensors"))
    json.dump({"weight_map": {k: "model.safetensors" for k in tensors}}, open(os.path.join(path, "model.safetensors.index.json"), "w"))
    return truth


def _fp8_ref(w_u8, s, form):
    """fp32 [N, K] straight from the shipped values (independent of the code under test)."""
    n, k = w_u8.shape
    wf = w_u8.view(torch.float8_e4m3fn).float()
    if form == "tensor":
        sc = s.reshape(1, 1).expand(n, k)
    elif form == "channel":
        sc = s.reshape(n, 1).expand(n, k)
    elif form == "row":
        sc = s.repeat_interleave(128, 1)
    else:
        sc = s.repeat_interleave(128, 0)[:n].repeat_interleave(128, 1)
    return wf * sc


@pytest.mark.parametrize("form,names", [("block", "weight_scale_inv"), ("row", "weight_scale"), ("channel", "weight_scale"), ("tensor", "weight_scale")])
def test_fp8_experts_match_reference_and_export_returns_the_shipped_values(tmp_path, form, names):
    H, I, E, K = 256, 256, 8, 2
    gen = torch.Generator().manual_seed(31)
    d = str(tmp_path / "ck")
    truth = _fp8_checkpoint(d, H, I, E, K, 1, form, gen, names)
    sel = F.select_for_checkpoint(d)
    assert sel.format == "fp8" and sel.form == "grouped" and sel.act == "fp16" and sel.kernel_label() == "1cat-fp8-dense-stage-g128"
    held = {0: [1, 2, 5, 7]}
    x = TM.V100ExpertsTm(d, held, CPU, selection=sel, ops=TmOpsRef(), log=lambda s: None, spare=1, prefill_slab_tokens=8)
    assert x.spec.scale_form == form
    mats = {e: tuple(_fp8_ref(*truth[(0, e, p)], form) for p in ("gate_proj", "up_proj", "down_proj")) for e in held[0]}
    gen2 = torch.Generator().manual_seed(2)
    for T in (1, 5, 11):
        h = (torch.randn(T, H, generator=gen2) * 0.5).bfloat16()
        ids = torch.stack([torch.randperm(E, generator=gen2)[:K] for _ in range(T)])
        wts = torch.softmax(torch.randn(T, K, generator=gen2), 1)
        got = x.partial(0, h, ids, wts)
        assert rel(got, ref_moe(h.float(), ids, wts, set(held[0]), mats, H)) < 5e-3, (form, T)
    wk = x.work_for(3)
    h = (torch.randn(3, H, generator=gen2) * 0.5).bfloat16()
    ids = torch.tensor([[1, 0], [5, 6], [2, 7]])
    assert rel(x.decode_into(wk, 0, h, ids, torch.full((3, K), 0.5)), x.partial(0, h, ids, torch.full((3, K), 0.5))) < 1e-6
    # export = the shipped values (a measured inverse of a scrambled layout; copies: byte equality)
    assert x.can_export
    for l, e in enumerate(held[0]):
        rec = x.read_slot(0, l)
        for p in ("gate_proj", "up_proj", "down_proj"):
            w, s = truth[(0, e, p)]
            assert torch.equal(rec[p][0], w) and torch.equal(rec[p][1], s), (form, e, p)


@pytest.mark.parametrize("form", ["block", "channel"])
def test_fp8_payload_ingest_and_checkpoint_payload(tmp_path, form):
    H, I, E, K = 256, 256, 6, 2
    gen = torch.Generator().manual_seed(32)
    d = str(tmp_path / "ck")
    truth = _fp8_checkpoint(d, H, I, E, K, 1, form, gen, "weight_scale_inv" if form == "block" else "weight_scale")
    sel = F.select_for_checkpoint(d)
    x = TM.V100ExpertsTm(d, {0: [0, 1, 2]}, CPU, selection=sel, ops=TmOpsRef(), log=lambda s: None, spare=2, prefill_slab_tokens=8)
    ing = RAW.V100RawIngest(x, log=lambda s: None)
    assert RAW.payload_nbytes(sel, d) == ing.codec.nbytes
    ing.warm()
    pay = ing.export_payload(0, 1)
    ck_pay = RAW.checkpoint_payload(sel, d, 0, 1)
    assert torch.equal(ck_pay[:pay.numel()], pay)       # arena export == straight from the checkpoint: the transport is exact
    f_id = 5
    slot = ing.ingest_payload(0, f_id, pay, publish=True)
    assert ing.local_of(0, f_id) == slot and int(x.g2l[0, f_id]) == slot
    assert torch.equal(ing.export_payload(0, f_id)[:pay.numel()], pay)
    h = torch.randn(2, H).bfloat16()
    a = x.partial(0, h, torch.tensor([[1, 4], [1, 4]]), torch.tensor([[1.0, 0.0]] * 2))
    b = x.partial(0, h, torch.tensor([[f_id, 4], [f_id, 4]]), torch.tensor([[1.0, 0.0]] * 2))
    assert rel(a, b) < 1e-6 and float(a.abs().max()) > 0
    ing.release(0, f_id)
    assert "layer" in ing.selftest()
    ing.ingest_checkpoint(0, 3)
    assert torch.equal(x.read_slot(0, ing.local_of(0, 3))["down_proj"][0], truth[(0, 3, "down_proj")][0])


def test_fp8_geometry_not_multiple_of_128_is_refused_by_name_and_value_transform_is_caught(tmp_path):
    gen = torch.Generator().manual_seed(33)
    d = str(tmp_path / "bad")
    _fp8_checkpoint(d, 256, 192, 4, 2, 1, "row", gen, "weight_scale")
    with pytest.raises(TM.V100ExpertsError, match="multiples of 128"):
        TM.V100ExpertsTm(d, {0: [0]}, CPU, selection=F.select_for_checkpoint(d), ops=TmOpsRef(), log=lambda s: None)
    d2 = str(tmp_path / "ok")
    _fp8_checkpoint(d2, 256, 256, 4, 2, 1, "block", gen)
    with pytest.raises(TM.V100ExpertsError, match="computes wrong on this build"):   # a prepare that changes a scale: the stage selfcheck names it before any load
        TM.V100ExpertsTm(d2, {0: [0, 1]}, CPU, selection=F.select_for_checkpoint(d2), ops=TmOpsRef(transform=True), log=lambda s: None)


def _mx_checkpoint(path, H, I, E, K, layers, gen, lo=110, hi=125, gpt_oss=False):
    from safetensors.torch import save_file

    os.makedirs(path, exist_ok=True)
    if gpt_oss:
        cfg = {"hidden_size": H, "intermediate_size": I, "num_local_experts": E, "num_experts_per_tok": K, "num_hidden_layers": layers,
               "quantization_config": {"quant_method": "mxfp4"}}
    else:
        cfg = {"hidden_size": H, "moe_intermediate_size": I, "num_experts": E, "num_experts_per_tok": K, "num_hidden_layers": layers,
               "quantization_config": {"quant_method": "compressed-tensors", "format": "mxfp4-pack-quantized", "config_groups": {"group_0": {
                   "format": "mxfp4-pack-quantized", "targets": ["Linear"], "weights": {"num_bits": 4, "type": "float", "group_size": 32, "strategy": "group"}}}}}
    json.dump(cfg, open(os.path.join(path, "config.json"), "w"))
    tensors, truth = {}, {}

    def blk(n, k):
        w = torch.randint(0, 256, (n, k // 2), generator=gen, dtype=torch.int64).to(torch.uint8)
        s = torch.randint(lo, hi + 1, (n, k // 32), generator=gen, dtype=torch.int64).to(torch.uint8)
        return w, s

    for L in range(layers):
        if gpt_oss:
            gu_w = torch.zeros(E, 2 * I, H // 32, 16, dtype=torch.uint8)
            gu_s = torch.zeros(E, 2 * I, H // 32, dtype=torch.uint8)
            d_w = torch.zeros(E, H, I // 32, 16, dtype=torch.uint8)
            d_s = torch.zeros(E, H, I // 32, dtype=torch.uint8)
        for e in range(E):
            g, u, dn = blk(I, H), blk(I, H), blk(H, I)
            truth[(L, e, "gate_proj")], truth[(L, e, "up_proj")], truth[(L, e, "down_proj")] = g, u, dn
            if gpt_oss:
                gu_w[e, 0::2], gu_w[e, 1::2] = g[0].reshape(I, H // 32, 16), u[0].reshape(I, H // 32, 16)
                gu_s[e, 0::2], gu_s[e, 1::2] = g[1], u[1]
                d_w[e], d_s[e] = dn[0].reshape(H, I // 32, 16), dn[1]
            else:
                for p, (w, s) in (("gate_proj", g), ("up_proj", u), ("down_proj", dn)):
                    pre = f"model.layers.{L}.mlp.experts.{e}.{p}."
                    tensors[pre + "weight_packed"], tensors[pre + "weight_scale"] = w, s
        if gpt_oss:
            pre = f"model.layers.{L}.mlp.experts."
            tensors.update({pre + "gate_up_proj_blocks": gu_w, pre + "gate_up_proj_scales": gu_s, pre + "down_proj_blocks": d_w,
                            pre + "down_proj_scales": d_s, pre + "gate_up_proj_bias": torch.zeros(E, 2 * I), pre + "down_proj_bias": torch.zeros(E, H)})
    save_file(tensors, os.path.join(path, "model.safetensors"))
    json.dump({"weight_map": {k: "model.safetensors" for k in tensors}}, open(os.path.join(path, "model.safetensors.index.json"), "w"))
    return truth


def _mx_ref(w, s):
    n, k2 = w.shape
    codes = torch.stack([w & 15, w >> 4], -1).reshape(n, k2 * 2)
    return _E2M1[codes.long()] * torch.exp2(s.float() - 127.0).repeat_interleave(32, 1)


@pytest.mark.parametrize("gpt_oss", [False, True])
def test_mxfp4_experts_match_reference_and_export_returns_the_shipped_bytes(tmp_path, gpt_oss):
    H, I, E, K = 256, 256, 8, 2
    gen = torch.Generator().manual_seed(41)
    d = str(tmp_path / "ck")
    truth = _mx_checkpoint(d, H, I, E, K, 1, gen, gpt_oss=gpt_oss)
    sel = F.select_for_checkpoint(d)
    assert sel.format == "mxfp4" and sel.form == "grouped" and sel.kernel_label() == "1cat-nvfp4-stage-g16-fp16scales"
    held = {0: [0, 3, 4, 6]}
    x = TM.V100ExpertsTm(d, held, CPU, selection=sel, ops=TmOpsRef(), log=lambda s: None, spare=1, prefill_slab_tokens=8)
    assert x.spec.convention == ("gpt-oss" if gpt_oss else "ct")
    mats = {e: tuple(_mx_ref(*truth[(0, e, p)]) for p in ("gate_proj", "up_proj", "down_proj")) for e in held[0]}
    gen2 = torch.Generator().manual_seed(5)
    for T in (1, 6, 12):
        h = (torch.randn(T, H, generator=gen2) * 0.5).bfloat16()
        ids = torch.stack([torch.randperm(E, generator=gen2)[:K] for _ in range(T)])
        wts = torch.softmax(torch.randn(T, K, generator=gen2), 1)
        got = x.partial(0, h, ids, wts)
        assert rel(got, ref_moe(h.float(), ids, wts, set(held[0]), mats, H)) < 5e-3, T
    assert x.can_export
    for l, e in enumerate(held[0]):
        rec = x.read_slot(0, l)
        for p in ("gate_proj", "up_proj", "down_proj"):
            w, s = truth[(0, e, p)]
            assert torch.equal(rec[p][0], w) and torch.equal(rec[p][1], s), (e, p)    # nibbles and e8m0 bytes exactly as shipped
    ing = RAW.V100RawIngest(x, log=lambda s: None)
    pay = ing.export_payload(0, 3)
    assert RAW.payload_nbytes(sel, d) == ing.codec.nbytes and torch.equal(RAW.checkpoint_payload(sel, d, 0, 3)[:pay.numel()], pay)
    assert "layer" in ing.selftest()


def test_mxfp4_e8m0_outside_the_fp16_range_is_refused_by_name_with_the_histogram_range(tmp_path):
    gen = torch.Generator().manual_seed(42)
    d = str(tmp_path / "ck")
    _mx_checkpoint(d, 256, 256, 4, 2, 1, gen, lo=95, hi=120)
    with pytest.raises(TM.V100ExpertsError, match=r"outside 103\.\.142"):
        TM.V100ExpertsTm(d, {0: [0, 1]}, CPU, selection=F.select_for_checkpoint(d), ops=TmOpsRef(), log=lambda s: None)
    # the boundary codes themselves are exact fp16 numbers (2^-24 and 2^15) and load
    d2 = str(tmp_path / "edge")
    _mx_checkpoint(d2, 256, 256, 4, 2, 1, gen, lo=103, hi=142)
    TM.V100ExpertsTm(d2, {0: [0, 1]}, CPU, selection=F.select_for_checkpoint(d2), ops=TmOpsRef(), log=lambda s: None)
    assert torch.exp2(torch.tensor(103 - 127.0)).half().float() == 2.0 ** -24 and torch.exp2(torch.tensor(142 - 127.0)).half().float() == 2.0 ** 15


def test_export_unavailable_when_prepare_is_not_a_pure_permutation_is_named_and_graceful(tmp_path):
    class ValueMapOps(TmOpsRef):
        def prepare(self, kind, codes, scales, group):
            r = super().prepare(kind, codes, scales, group)
            u = r[0].view(torch.uint8)
            if int(u.reshape(-1)[0]) == 5 and bool((u == 5).all()):   # only the all-equal probe of code 5: map it to 7 (a value transform)
                r[0] = torch.full_like(r[0], 7)
            return r

    gen = torch.Generator().manual_seed(43)
    d = str(tmp_path / "ck")
    _fp8_checkpoint(d, 256, 256, 4, 2, 1, "block", gen)
    x = TM.V100ExpertsTm(d, {0: [0, 1]}, CPU, selection=F.select_for_checkpoint(d), ops=ValueMapOps(), log=lambda s: None, spare=1, prefill_slab_tokens=8)
    err = x.warm_export()
    assert err and "bijection" in err and not x.can_export
    ing = RAW.V100RawIngest(x, log=lambda s: None)
    with pytest.raises(RAW.V100IngestError, match="export of fp8 experts unavailable"):
        ing.export_payload(0, 0)
    assert "skipped" in ing.selftest()
    # landing still works and computes
    pay = RAW.checkpoint_payload(F.select_for_checkpoint(d), d, 0, 3)
    ing.ingest_payload(0, 3, pay, publish=True)
    assert float(x.partial(0, torch.randn(1, 256).bfloat16(), torch.tensor([[3, 2]]), torch.tensor([[1.0, 0.0]])).abs().max()) > 0


def _tool(name):
    import importlib.util

    root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
    spec = importlib.util.spec_from_file_location(name, os.path.join(root, "tools", "v100", name + ".py"))
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def test_mxfp4_scale_histogram_tool(tmp_path, capsys, monkeypatch):
    d = str(tmp_path / "ck")
    _mx_checkpoint(d, 256, 256, 4, 2, 1, torch.Generator().manual_seed(7), lo=100, hi=120)
    T = _tool("mxfp4_scale_histogram")
    monkeypatch.setattr(sys, "argv", ["h", d, "--layers", "0"])
    assert T.main() == 1                                   # codes 100..102 lie outside 103..142
    out = capsys.readouterr().out
    assert "OUTSIDE the fp16 range" in out and "e8m0 100 = 2^-27" in out
    d2 = str(tmp_path / "ok")
    _mx_checkpoint(d2, 256, 256, 4, 2, 1, torch.Generator().manual_seed(7), lo=110, hi=125)
    monkeypatch.setattr(sys, "argv", ["h", d2, "--layers", "0"])
    assert T.main() == 0 and "100.0000 %" in capsys.readouterr().out


def test_emulator_with_formats_imports_and_selects_the_payload_per_format(tmp_path):
    E_ = _tool("v100_peer_emulator")
    assert "--format" in open(E_.__file__).read() and callable(E_.swap_phase) and callable(E_.verify)
    gen = torch.Generator().manual_seed(8)
    d = str(tmp_path / "ck")
    _fp8_checkpoint(d, 256, 256, 4, 2, 1, "block", gen)
    sel = F.select_for_checkpoint(d)
    # the emulator's mailbox size and PREPARE/LAND payload for a non-NVFP4 format come from the same two functions the peer checks
    assert RAW.payload_nbytes(sel, d) == RAW.make_codec(sel, d).nbytes == len(RAW.checkpoint_payload(sel, d, 0, 2).numpy().tobytes())


# ======================================================================================================================================
# 10  review of e2ef0ec78 (B2 .. B12)
# ======================================================================================================================================
def test_b2_gguf_layer_without_start_experts_but_spare_has_a_route_and_serves_after_the_first_land(tmp_path):
    types = [(QT.Q4_K, QT.Q4_K, QT.Q6_K), (QT.Q4_K, QT.Q4_K, QT.Q6_K)]
    x, ops, d, bank, sel = _gguf_experts(tmp_path, types, 256, 256, 4, 2, {0: [0, 1], 1: []}, fused=True, cap_extra=2)
    assert x.route[1]["w13"]["dec"] and x.route[1]["w2"]["pre"]                      # a route exists (the decode graph capture needs it)
    h = torch.randn(2, 256).bfloat16()
    ids = torch.tensor([[0, 1], [2, 3]])
    w = torch.full((2, 2), 0.5)
    assert float(x.partial(1, h, ids, w).abs().max()) == 0.0                        # nothing landed yet: zero, no KeyError
    assert float(x.decode_into(x.work_for(2), 1, h, ids, w).abs().max()) == 0.0
    ing = RAW.V100RawIngest(x, log=lambda s: None)
    pay = ing.export_payload(0, 1)
    ing.ingest_payload(1, 3, pay, publish=True)                                      # the first LAND into the empty layer
    out = x.partial(1, h, torch.tensor([[3, 2], [3, 2]]), torch.tensor([[1.0, 0.0]] * 2))
    mats = _mats(bank, 0, types, [1])
    assert rel(out, ref_moe(h.float(), torch.tensor([[1, 9], [1, 9]]), torch.tensor([[1.0, 0.0]] * 2), {1}, {1: mats[1]}, 256)) < 5e-3


def test_b2_a_layer_whose_type_is_new_and_empty_is_measured_on_the_zero_slot_by_running_only(tmp_path):
    types = [(QT.Q4_K, QT.Q4_K, QT.Q6_K), (QT.Q8_0, QT.Q8_0, QT.Q8_0)]
    said = []
    d, _b = _mk_dir(tmp_path, types, 256, 256, 4, 2, fused=True)
    ops = GgmlOpsRef(fail={("mmq", int(QT.Q8_0.value))})                              # the 1Cat MoE MMQ refuses Q8_0 here
    x = XG.V100ExpertsGguf(d, {0: [0], 1: []}, CPU, selection=F.select_for_checkpoint(d), ops=ops, log=said.append, spare=1, prefill_slab_tokens=8)
    assert x.route[1]["w13"] == {"dec": "mmvq", "pre": "upstream"} and any("zero slot" in l or "runs" in l for l in said + [str(x._trials)])


def test_b3_the_decode_graph_body_never_takes_the_prefill_chain_at_any_bucket(tmp_path):
    d, bank = _mk_dir(tmp_path, [(QT.IQ4_NL, QT.IQ4_NL, QT.Q8_0)], 256, 256, 4, 2, fused=True)
    ops = GgmlOpsRef(fail={("mmq", None), ("upstream", None)})                        # prefill chain ends in 'grouped' (not capturable)
    x = XG.V100ExpertsGguf(d, {0: [0, 2]}, CPU, selection=F.select_for_checkpoint(d), ops=ops, log=lambda s: None, prefill_slab_tokens=128)
    assert x.route[0]["w13"] == {"dec": "mmvq", "pre": "grouped"}
    for T in (1, 6, 16, 48, 64):
        ops.calls.clear()
        h = torch.randn(T, 256).bfloat16()
        x.decode_into(x.work_for(T), 0, h, torch.randint(0, 4, (T, 2)), torch.full((T, 2), 0.5))
        assert {k for k, _t, _n in ops.calls} == {"mmvq"}, (T, ops.calls)


def test_b7_gguf_prefill_computes_only_the_live_lanes_and_the_graph_body_keeps_static_shapes(tmp_path):
    types = [(QT.Q4_K, QT.Q4_K, QT.Q6_K)]
    x, ops, d, bank, sel = _gguf_experts(tmp_path, types, 256, 256, 8, 2, {0: [1, 5]}, fused=True)
    gen = torch.Generator().manual_seed(4)
    T = 12
    h = (torch.randn(T, 256, generator=gen) * 0.5).bfloat16()
    ids = torch.stack([torch.randperm(8, generator=gen)[:2] for _ in range(T)])
    w = torch.softmax(torch.randn(T, 2, generator=gen), 1)
    live = int(((ids == 1) | (ids == 5)).sum())
    ops.calls.clear()
    got = x.partial(0, h[:8], ids[:8], w[:8])
    live8 = int(((ids[:8] == 1) | (ids[:8] == 5)).sum())
    assert {n for _k, _t, n in ops.calls} == {live8} and live8 < 8 * 2               # R live lanes, not T x K
    mats = _mats(bank, 0, types, [1, 5])
    assert rel(got, ref_moe(h[:8].float(), ids[:8], w[:8], {1, 5}, mats, 256)) < 5e-3
    ops.calls.clear()
    x.decode_into(x.work_for(8), 0, h[:8], ids[:8], w[:8])
    assert {n for _k, _t, n in ops.calls} == {8, 16}                                  # static: gate/up T lanes x top_k, down T*K rows (fixed shapes)


def test_b4_mxfp4_export_inverse_levels_follow_the_size_real_geometries(tmp_path):
    for (H, I) in ((2048, 1152), (2560, 640)):
        d = str(tmp_path / f"mx{H}")
        _mx_checkpoint(d, H, I, 2, 1, 1, torch.Generator().manual_seed(1))
        x = TM.V100ExpertsTm(d, {0: [0]}, CPU, selection=F.select_for_checkpoint(d), ops=TmOpsRef(), log=lambda s: None, prefill_slab_tokens=8)
        assert x.warm_export() is None, (H, I)
        rec = x.read_slot(0, 0)
        assert rec["gate_proj"][0].shape == (I, H // 2) and rec["down_proj"][1].shape == (H, I // 32)


def test_b4_fp8_export_at_real_geometry(tmp_path):
    d = str(tmp_path / "f8")
    truth = _fp8_checkpoint(d, 2560, 640 + 0, 2, 1, 1, "block", torch.Generator().manual_seed(2))
    x = TM.V100ExpertsTm(d, {0: [0]}, CPU, selection=F.select_for_checkpoint(d), ops=TmOpsRef(), log=lambda s: None, prefill_slab_tokens=8)
    rec = x.read_slot(0, 0)
    assert torch.equal(rec["down_proj"][0], truth[(0, 0, "down_proj")][0]) and torch.equal(rec["gate_proj"][1], truth[(0, 0, "gate_proj")][1])


def _mmproj(path):
    w = gguf.GGUFWriter(path, "clip")
    w.add_tensor("v.blk.0.attn_q.weight", np.zeros((8, 8), np.float32))
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()


def test_b5_gguf_directory_with_an_mmproj_beside_the_model_ignores_it(tmp_path):
    gen = torch.Generator().manual_seed(3)
    write_gguf(str(tmp_path / "qwen3-moe-q4_k_m.gguf"), 256, 256, 4, 2, [(QT.Q4_K, QT.Q4_K, QT.Q6_K)], gen, fused_gate_up=True)
    _mmproj(str(tmp_path / "mmproj-f16.gguf"))
    ck = GG.GgufCheckpoint(str(tmp_path))
    assert [os.path.basename(f) for f in ck.files] == ["qwen3-moe-q4_k_m.gguf"]
    assert GG.geometry_fields(str(tmp_path))["n_experts"] == 4 and F.has_gguf(str(tmp_path))
    only = tmp_path / "only"
    only.mkdir()
    _mmproj(str(only / "mmproj-f16.gguf"))
    assert not F.has_gguf(str(only))                                                  # an mmproj alone is no language model


def test_b5_two_quants_side_by_side_are_a_named_error_not_a_silent_merge(tmp_path):
    gen = torch.Generator().manual_seed(3)
    write_gguf(str(tmp_path / "M-Q4_K_M.gguf"), 256, 256, 4, 2, [(QT.Q4_K, QT.Q4_K, QT.Q6_K)], gen, fused_gate_up=True)
    write_gguf(str(tmp_path / "M-Q8_0.gguf"), 256, 256, 4, 2, [(QT.Q8_0, QT.Q8_0, QT.Q8_0)], gen, fused_gate_up=True)
    with pytest.raises(GG.GgufError, match="2 GGUF checkpoints side by side") as e:
        GG.GgufCheckpoint(str(tmp_path))
    assert "M-Q4_K_M.gguf" in str(e.value) and "M-Q8_0.gguf" in str(e.value)
    # a path to ONE of them selects it
    ck = GG.GgufCheckpoint(str(tmp_path / "M-Q8_0.gguf"))
    assert ck.type_table() == {0: tuple(int(t.value) for t in (QT.Q8_0,) * 3)}


def test_b5_split_set_with_mmproj_and_a_gguf_folder_inside_a_checkpoint(tmp_path):
    gen = torch.Generator().manual_seed(21)
    _write_split(tmp_path, 256, 256, 4, 2, [(QT.Q4_K, QT.Q4_K, QT.Q6_K), (QT.IQ4_NL, QT.IQ4_NL, QT.Q8_0)], gen)
    _mmproj(str(tmp_path / "mmproj-BF16.gguf"))
    assert len(GG.GgufCheckpoint(str(tmp_path)).files) == 3
    # a part's path selects its group
    assert len(GG.GgufCheckpoint(str(tmp_path / "m-00002-of-00003.gguf")).files) == 3
    # a safetensors checkpoint with an unrelated gguf folder inside is NOT a GGUF checkpoint
    st = tmp_path / "st"
    (st / "extras").mkdir(parents=True)
    _mmproj(str(st / "extras" / "x.gguf"))
    assert not F.has_gguf(str(st))
    with pytest.raises(GG.GgufError, match="pass that directory"):
        GG.gguf_files(str(st))


def test_b6_mxfp4_gpt_oss_hidden_2880_runs_with_the_stage_measured_not_assumed(tmp_path):
    d = str(tmp_path / "ck")
    truth = _mx_checkpoint(d, 2880, 64, 4, 2, 1, torch.Generator().manual_seed(9), gpt_oss=True)
    sel = F.select_for_checkpoint(d)
    assert sel.format == "mxfp4" and sel.geometry.hidden == 2880
    x = TM.V100ExpertsTm(d, {0: [0, 1]}, CPU, selection=sel, ops=TmOpsRef(), log=lambda s: None, prefill_slab_tokens=8)
    assert "stage selfcheck" in x.stage_check and "k2880" in x.stage_check
    mats = {e: tuple(_mx_ref(*truth[(0, e, p)]) for p in ("gate_proj", "up_proj", "down_proj")) for e in (0, 1)}
    h = (torch.randn(3, 2880) * 0.5).bfloat16()
    ids = torch.tensor([[0, 1], [1, 3], [2, 0]])
    w = torch.softmax(torch.randn(3, 2), 1)
    assert rel(x.partial(0, h, ids, w), ref_moe(h.float(), ids, w, {0, 1}, mats, 2880)) < 5e-3
    # a build whose stage does not take this K: a NAMED, measured refusal (no padding of the weights)
    class NoK2880(TmOpsRef):
        def stage(self, kind, out, x_, offs, dense_ids, pw, ps, c, k, n, group):
            if k == 2880:
                raise RuntimeError("k % 128 != 0")
            return super().stage(kind, out, x_, offs, dense_ids, pw, ps, c, k, n, group)

    with pytest.raises(TM.V100ExpertsError, match=r"stage \[k=2880.*does not run on this build.*measured at load"):
        TM.V100ExpertsTm(d, {0: [0]}, CPU, selection=sel, ops=NoK2880(), log=lambda s: None, prefill_slab_tokens=8)
    # the forms rule: mxfp4 needs multiples of 32 (its scale groups), nvfp4 / fp8 keep 128
    assert F.select("mxfp4", F.Geometry(2880, 2880, 32, 4, 24), env={}).form == "grouped"
    with pytest.raises(F.V100FormRefused, match="multiples of 32"):
        F.select("mxfp4", F.Geometry(2888, 2880, 32, 4, 24), env={})


def test_b8_the_mxfp4_provider_note_states_where_the_product_rounds():
    note = F.PROVIDERS["mxfp4"].note
    assert "103..142" in note and "104..140" in note and "compute rounding" in note


def test_b9_int4_zero_points_come_from_the_tensor_index_not_the_config(tmp_path):
    gen = torch.Generator().manual_seed(12)
    d1 = str(tmp_path / "lies_sym")      # the config says symmetric, the tensors carry zero points (asymmetric data)
    truth = _int4_checkpoint(d1, 128, 64, 4, 2, 1, 32, False, gen, config_sym=True)
    assert F.int4_group_size(d1) == (32, True)
    sel = F.select_for_checkpoint(d1)
    x = XI.V100ExpertsInt4(d1, {0: [0, 1]}, CPU, selection=sel, ops=Wna16RefOps(), log=lambda s: None, prefill_slab_tokens=8)
    ing = RAW.V100RawIngest(x, log=lambda s: None)
    assert ing.codec.has_zp
    mats = {e: tuple(_deq_int4(truth[(0, e, p)], False) for p in ("gate_proj", "up_proj", "down_proj")) for e in (0, 1)}
    h = (torch.randn(2, 128) * 0.5).bfloat16()
    ids = torch.tensor([[0, 1], [1, 3]])
    w = torch.softmax(torch.randn(2, 2), 1)
    assert rel(x.partial(0, h, ids, w), ref_moe(h.float(), ids, w, {0, 1}, mats, 128)) < 5e-3
    d2 = str(tmp_path / "lies_asym")     # the config says asymmetric, no zero-point tensor exists
    _int4_checkpoint(d2, 128, 64, 4, 2, 1, 32, True, gen, config_sym=False)
    assert F.int4_group_size(d2) == (32, False)
    x2 = XI.V100ExpertsInt4(d2, {0: [0]}, CPU, selection=F.select_for_checkpoint(d2), ops=Wna16RefOps(), log=lambda s: None, prefill_slab_tokens=8)
    assert not RAW.V100RawIngest(x2, log=lambda s: None).codec.has_zp


@pytest.mark.parametrize("G,expect_kernel_group", [(-1, 128), (256, 128)])
def test_b10_int4_per_channel_and_coarse_groups_are_served_by_exact_replication(tmp_path, G, expect_kernel_group):
    H, I, E, K = 256, 256, 4, 2
    gen = torch.Generator().manual_seed(13)
    d = str(tmp_path / "ck")
    truth = _int4_checkpoint(d, H, I, E, K, 1, G, False, gen)
    assert F.int4_group_size(d) == (G, True)
    sel = F.select_for_checkpoint(d)
    x = XI.V100ExpertsInt4(d, {0: [0, 2]}, CPU, selection=sel, ops=Wna16RefOps(), log=lambda s: None, prefill_slab_tokens=8, spare=1)
    assert x.group == expect_kernel_group and x.group_ck == G
    mats = {e: tuple(_deq_int4(truth[(0, e, p)], False) for p in ("gate_proj", "up_proj", "down_proj")) for e in (0, 2)}
    gen2 = torch.Generator().manual_seed(2)
    for T in (3, 70):
        h = (torch.randn(T, H, generator=gen2) * 0.5).bfloat16()
        ids = torch.stack([torch.randperm(E, generator=gen2)[:K] for _ in range(T)])
        w = torch.softmax(torch.randn(T, K, generator=gen2), 1)
        assert rel(x.partial(0, h, ids, w), ref_moe(h.float(), ids, w, {0, 2}, mats, H)) < 5e-3, T
    rec = x.read_record(0, 1)                                                          # the shipped form comes back: [N, 1] / [N, K/256]
    for p in ("gate_proj", "up_proj", "down_proj"):
        c, s_, z = truth[(0, 2, p)]
        assert torch.equal(rec[p][1].float(), s_.float()) and torch.equal(rec[p][2], z) and rec[p][1].shape == s_.shape
    ing = RAW.V100RawIngest(x, log=lambda s: None)
    assert RAW.payload_nbytes(sel, d) == ing.codec.nbytes
    pay = ing.export_payload(0, 2)
    assert torch.equal(RAW.checkpoint_payload(sel, d, 0, 2)[:pay.numel()], pay)       # straight from the checkpoint == exported from the arena
    ing.ingest_payload(0, 3, pay, publish=True)
    assert torch.equal(ing.export_payload(0, 3)[:pay.numel()], pay)
    # a finer group than the kernel has is refused by name
    with pytest.raises(XI.V100ExpertsError, match="computes group 32 / 64 / 128"):
        XI.kernel_group(16, 256, 256)
    with pytest.raises(XI.V100ExpertsError, match="multiples of 128"):
        XI.kernel_group(-1, 192, 256)


def test_b11_the_vram_plan_books_the_measured_inverse_permanent_and_peak(tmp_path):
    d = str(tmp_path / "f8")
    _fp8_checkpoint(d, 256, 256, 4, 2, 1, "block", torch.Generator().manual_seed(2))
    x = TM.V100ExpertsTm(d, {0: [0, 1]}, CPU, selection=F.select_for_checkpoint(d), ops=TmOpsRef(), log=lambda s: None, prefill_slab_tokens=8)
    k13, k2 = 256 * 512, 256 * 256
    keep = 8 * (k13 + (256 // 128) * 512 + k2 + (256 // 128) * 256)
    assert x.plan["inverse"] == keep and x.plan["inverse_peak"] == 8 * 6 * k13
    assert x.plan["total"] == x.plan["arena"] + x.plan["prefill"] + keep


def test_b12_block_config_has_no_dead_branch_and_keeps_the_k_block_a_multiple_of_the_group():
    assert XI.block_config(2560, 1280, 32) == (128, 128) and XI.block_config(640, 2560, 128) == (128, 128)
    assert XI.block_config(96, 128, 32) == (128, 32) or XI.block_config(96, 128, 32)[1] % 32 == 0
    with pytest.raises(XI.V100ExpertsError, match="no block config"):
        XI.block_config(100, 128, 32)


def test_b2_the_first_land_into_an_empty_started_layer_makes_the_numeric_probe_and_refuses_a_wrong_route_op(tmp_path):
    class WrongOnRealRows(GgmlOpsRef):
        """Runs fine on the zero slot (zeros out) but computes wrong on real rows -- what the zero-slot probe cannot see."""

        def moe(self, kind, x, w, ids, t, rows, top_k, tokens):
            out = super().moe(kind, x, w, ids, t, rows, top_k, tokens)
            return out * 3 if (kind == "mmvq" and bool(w[0].any())) else out

    types = [(QT.Q4_K, QT.Q4_K, QT.Q6_K), (QT.Q8_0, QT.Q8_0, QT.Q8_0)]   # layer 1: a type no numeric probe has seen
    d, bank = _mk_dir(tmp_path, types, 256, 256, 4, 2, fused=True)
    x = XG.V100ExpertsGguf(d, {0: [0, 1], 1: []}, CPU, selection=F.select_for_checkpoint(d), ops=WrongOnRealRows(), log=lambda s: None, spare=2,
                           prefill_slab_tokens=8)
    assert 1 in x._pending_numeric and x.route[1]["w13"]["dec"] == "mmvq"         # layer 1: route from the zero slot
    ing = RAW.V100RawIngest(x, log=lambda s: None)
    # layer 0 started with experts: its route was measured numerically at load and mmvq was REJECTED there (wrong on real rows)
    assert x.route[0]["w13"]["dec"] != "mmvq"
    # land layer 0's expert bytes under layer 1's types: build layer 1's own payload from the checkpoint instead
    pay = RAW.checkpoint_payload(F.select_for_checkpoint(d), d, 1, 3)
    with pytest.raises(RAW.V100IngestError, match="disagrees with the dequantised reference on the first landed expert"):
        ing.ingest_payload(1, 3, pay)
    assert ing.local_of(1, 3) is None and len(ing.free_slots(1)) == 2             # nothing published, the slot stays free


# ======================================================================================================================================
# 9  formhp-einecode-s5a-1110 (E): the V100's arena behind the 3080's PeerSwapData (arena_io hook) -- LAND into the HOST-NAMED slot, PREPARE out of it
# ======================================================================================================================================
def _peer_swap_over_gguf_arena(tmp_path, held_slots):
    """A shared ``PeerSwapData`` (the 3080's LAND / PREPARE / COMMIT) over a GGUF V100 arena through ``OneCatArenaIO``; the host's map says expert ``held[L][i]``
    sits in slot ``held_slots[L][i]``. -> (data, mailbox, ing, io, tier_map, x, d, sel, held)."""
    import types as _t

    from flliper.srt.layers.moe import formhp_arena_1cat as AR

    H, I, E, K = 256, 256, 6, 2
    types = [(QT.Q4_K, QT.Q5_K, QT.Q6_K), (QT.IQ4_NL, QT.IQ4_NL, QT.Q8_0)]
    held = {0: [1, 3], 1: [0, 2]}
    x, _ops, d, bank, sel = _gguf_experts(tmp_path, types, H, I, E, K, held, cap_extra=2)
    ing = RAW.V100RawIngest(x, log=lambda s: None)
    codec = ing.codec.table
    mb = sc.SwapMailbox(torch.zeros(sc.SwapMailbox.bytes_needed(codec, 4, 1), dtype=torch.uint8), codec, 4, n_seats=1)
    tier = 1
    tier_of = torch.zeros(2, E, dtype=torch.uint8)
    slot_of = torch.full((2, E), -1, dtype=torch.int16)
    for L in held:
        for e, s in zip(held[L], held_slots[L]):
            tier_of[L, e] = tier
            slot_of[L, e] = s
    tm = _t.SimpleNamespace(tier_of=tier_of, slot_of=slot_of)
    io = AR.OneCatArenaIO(ing)
    data = sc.PeerSwapData(mb, _t.SimpleNamespace(blocks={}), tier, 0, tm, arena_io=io)
    return data, mb, ing, io, tm, x, d, sel, held, AR


def test_the_shared_peer_swap_data_lands_into_the_host_named_slot_and_prepares_out_of_it(tmp_path):
    data, mb, ing, io, tm, x, d, sel, held, AR = _peer_swap_over_gguf_arena(tmp_path, {0: [0, 1], 1: [0, 1]})
    assert data.io is io and ing.local_of(0, 1) == 0 and ing.local_of(0, 3) == 1            # the host's order = the arena's rows (the invariant this seam needs)
    free = ing.free_slots(0)
    assert len(free) >= 2
    s_new = free[0]
    pay = ing.export_payload(0, 3)
    job = 7
    mb.put_payload(0, sc.DOWN, 2, job, 0, 5, pay)                                           # the host's DOWN row: expert 5 (= expert 3's bytes) for the named spare row
    cells = torch.tensor([[0, 5, 1, s_new, 2]], dtype=torch.int32).numpy()
    data.land(cells, job)
    assert ing.local_of(0, 5) == s_new                                                      # the card took the row the HOST named, no choice of its own
    assert ing.export_payload(0, 5)[:pay.numel()].equal(pay[:pay.numel()]) and io.stats["landed"] == 1
    # the COMMIT of the shared plane after a LAND is a flip only (no second copy)
    data.commit(cells, job)
    assert data.stats["flipped"] == 1 and ing.local_of(0, 5) == s_new
    # PREPARE: the expert in the host's slot -> the UP row, header + payload
    pcells = torch.tensor([[0, 3, 1, 1, 0]], dtype=torch.int32).numpy()
    data.prepare(pcells, 8)
    assert tuple(mb.header(0, sc.UP, 0).tolist()) == (8, 0, 3, 1)
    got = mb.rows(0, sc.UP, 0, 1)[0, 64:64 + pay.numel()]
    assert got.equal(pay[:pay.numel()]) and io.stats["exported"] == 1


def test_the_named_row_is_taken_a_pair_cell_falls_back_to_a_free_row_and_no_row_refuses_by_name(tmp_path):
    data, mb, ing, io, tm, x, d, sel, held, AR = _peer_swap_over_gguf_arena(tmp_path, {0: [0, 1], 1: [0, 1]})
    pay = ing.export_payload(0, 3)
    cap = ing.capacity(0)
    free = list(ing.free_slots(0))
    # (1) a FREE named row is taken exactly as named
    mb.put_payload(0, sc.DOWN, 0, 9, 0, 5, pay)
    data.land(torch.tensor([[0, 5, 1, free[0], 0]], dtype=torch.int32).numpy(), 9)
    assert ing.local_of(0, 5) == free[0] and io.stats["landed"] == 1
    # (2) PAIR case: the named slot is the HOME of an expert of this tier (expert 1 sits in slot 0 of the host's map) -- the cell lands in a FREE row and is counted
    mb.put_payload(0, sc.DOWN, 0, 10, 0, 4, pay)
    data.land(torch.tensor([[0, 4, 1, int(tm.slot_of[0, 1]), 0]], dtype=torch.int32).numpy(), 10)
    assert ing.local_of(0, 4) == free[1]                                                   # the first free row, not the occupied home
    assert data.stats["land_slot_occupied"] == 1 and io.stats["pair_rows"] == 1            # both sides count it: the plane (pair_cells) and the hook
    assert tuple(tm.slot_of[0].tolist()) == (-1, 0, -1, 1, -1, -1)                         # the LAND itself never moves the map: the COMMIT takes over the home
    # (3) no free row left -> the named refusal; the expert is nowhere, the map untouched
    mb.put_payload(0, sc.DOWN, 0, 11, 0, 0, pay)
    assert list(ing.free_slots(0)) == []
    with pytest.raises(AR.ArenaRefused, match="no spare row"):
        data.land(torch.tensor([[0, 0, 1, cap - 1, 0]], dtype=torch.int32).numpy(), 11)
    assert ing.local_of(0, 0) is None and ing.local_of(0, 5) == free[0] and io.stats["refused"] == 1


def test_the_marlin_arena_hook_is_the_default_and_names_the_exact_global_guard():
    import types as _t

    data = sc.PeerSwapData(None, _t.SimpleNamespace(blocks={}), 1, 0, _t.SimpleNamespace())
    assert type(data.io) is sc.MarlinArenaIO
    from flliper.srt.layers.quantization import nvfp4_expert_layouts as nl

    g = torch.tensor([[0.0013, 0.00071], [0.5, 2.0]])                                       # rows = (g13, g2) of two experts
    p13 = nl.global_scale_f32_to_marlin(g[:, 0]).reshape(-1)
    p2 = nl.global_scale_f32_to_marlin(g[:, 1]).reshape(-1)
    ok = nl.exact_globals_agree(g, p13, p2)
    assert ok.tolist() == [True, True]
    bad = nl.exact_globals_agree(g, torch.zeros_like(p13), p2)                # layer 47's processed globals [0, 0] against a right pair
    assert bad.tolist() == [False, False]


def test_the_marlin_landing_reports_a_row_whose_processed_globals_differ_from_its_exact_pair(caplog):
    import logging
    import types as _t

    from flliper.srt.layers.quantization import nvfp4_expert_layouts as nl

    codec = ING.marlin_codec(256, 256)
    mb = sc.SwapMailbox(torch.zeros(sc.SwapMailbox.bytes_needed(codec, 3, 1), dtype=torch.uint8), codec, 3, n_seats=1)
    zeros = {f: torch.zeros(s, dtype=dt) for f, (s, dt) in ING.marlin_shapes(256, 256).items()}
    pair = torch.tensor([0.0013, 0.00071])

    def row(k, e, gs13, gs2, exact):
        f = dict(zeros, gs13=gs13.reshape(1).to(torch.bfloat16), gs2=gs2.reshape(1).to(torch.bfloat16))
        mb.put_payload(0, sc.DOWN, k, 1, 0, e, PL.pack_record(codec, f, exact))

    g13, g2 = (nl.global_scale_f32_to_marlin(pair[i:i + 1]).reshape(1) for i in (0, 1))
    row(0, 10, g13, g2, pair)                                     # exact pair, processed words agree
    row(1, 11, torch.zeros(1), torch.zeros(1), pair)              # layer 47's case: exact pair right, processed globals [0, 0]
    row(2, 12, torch.zeros(1), torch.zeros(1), None)              # no exact pair (the 3080's usual [nan, nan]): nothing to compare
    peer = _t.SimpleNamespace(mailbox=mb, seat=0, stats={})
    run = [(0, 0, 10, 0), (1, 0, 11, 1), (2, 0, 12, 2)]
    with caplog.at_level(logging.ERROR):
        sc.MarlinArenaIO.exact_guard(peer, mb.rows(0, sc.DOWN, 0, 3), run)
    assert peer.stats == {"exact_guard_checked": 2, "exact_guard_miss": 1}
    assert any("EXACT-GUARD" in r.getMessage() and "(0, 11)" in r.getMessage() for r in caplog.records)


# ---------------------------------------------------------------------------------------------------------------------------------
# formhp-einecode-s5a-1110 (E), shared hooks: refusal by name = NACK on the swap thread / the control; the lane (BAR1) halves through the arena hook
# ---------------------------------------------------------------------------------------------------------------------------------
def test_a_refusal_of_the_arena_hook_on_the_swap_thread_is_a_nack_not_an_error_and_the_control_answers_it(tmp_path):
    from flliper.srt.layers.moe import formhp_control as fc

    data, mb, ing, io, tm, x, d, sel, held, AR = _peer_swap_over_gguf_arena(tmp_path, {0: [0, 1], 1: [0, 1]})
    cap = ing.capacity(0)
    pay = ing.export_payload(0, 3)
    mb.put_payload(0, sc.DOWN, 0, 3, 0, 5, pay)
    for e in (0, 2):                                                            # fill the spare rows: the next LAND has no row left (capacity 4, two held at the boot)
        ing.ingest_payload(0, e, pay)
    assert not ing.free_slots(0)
    held_now = len(ing.holds(0))
    h = data.land_async(torch.tensor([[0, 5, 1, cap - 1, 0]], dtype=torch.int32).numpy(), 3)
    assert h.done.wait(30) and h.error is None and "no spare row" in h.nack and h.nack_detail[:2] == (0, 5) and h.nack_detail[2] == cap
    assert h.nack_detail[3] == held_now                                         # held is recounted AFTER the rollback (which frees only the job's own landings: none here)
    data.close()
    sent = []
    ctl = _t_ns(_ack_lock=__import__("threading").Lock(), _inflight=(11, b"\0" * 8, _t_ns(done=h.done, error=h.error, nack=h.nack, nack_detail=h.nack_detail, kind="LAND", job=3)),
                _nack=lambda seq, det: sent.append((seq, det)), _ack=lambda *a, **k: sent.append("ACK"))
    assert fc.PeerControl._finish_inflight(ctl) == 1 and sent == [(11, h.nack_detail)]      # NACK_FP + detail, never an ack, never a raised error
    # a Marlin arena never refuses: the handle's nack stays None
    assert sc._PrepareHandle(1).nack is None and issubclass(sc.SwapRefused, sc.FormhpControlError) and AR.ArenaRefused.swap_refusal and sc.SwapRefused.swap_refusal


def _t_ns(**kw):
    import types as _t

    return _t.SimpleNamespace(**kw)


class _FakeLane:
    """The shape of the lane the V100 peer hands PeerSwapData: rows(seat, direction, k0, n) over a uint8 [slots, stride] staging, verify_row, push / push_ack."""

    def __init__(self, rows, ack=False):
        self.t, self.ack, self.pushed, self.bad = rows, ack, [], {}

    def rows(self, seat, direction, k0, n):
        return self.t[k0:k0 + n]

    def verify_row(self, k):
        return self.bad.get(k)

    def push(self, k, job, layer, expert, payload):
        self.pushed.append(("payload", k, job, layer, expert, int(payload.numel())))

    def push_ack(self, k, job, layer, expert):
        self.pushed.append(("ack", k, job, layer, expert))


def test_onecat_lane_halves_land_into_the_host_named_slot_and_push_out_of_it(tmp_path):
    data, mb, ing, io, tm, x, d, sel, held, AR = _peer_swap_over_gguf_arena(tmp_path, {0: [0, 1], 1: [0, 1]})
    pay = ing.export_payload(0, 3)
    stride = mb.stride
    staging = torch.zeros(2, stride, dtype=torch.uint8)
    staging[1, 64:64 + pay.numel()] = pay
    lane = _FakeLane(staging)
    free = ing.free_slots(0)
    assert io.land_bar(data, [(1, 0, 5, free[0])], lane) is ing.dev and ing.local_of(0, 5) == free[0]
    assert ing.export_payload(0, 5)[:pay.numel()].equal(pay[:pay.numel()])
    lane.bad[1] = "slot 1: payload words differ"
    with pytest.raises(AR.ArenaRefused, match="lane checksum mismatch"):
        io.land_bar(data, [(1, 0, 6, free[1])], lane)
    assert ing.local_of(0, 6) is None
    io.export_bar(data, [(0, 0, 3, 1)], 9, lane)
    lane.ack = True
    io.export_bar(data, [(1, 0, 3, 1)], 9, lane)
    assert lane.pushed == [("payload", 0, 9, 0, 3, int(pay.numel())), ("ack", 1, 9, 0, 3)]
    io.export_bar(data, [(2, 0, 3, 0)], 9, lane)     # a row unequal to the named slot is the card's business: PREPARE finds the expert through local_of, no refusal
    assert lane.pushed[-1] == ("ack", 2, 9, 0, 3)    # only an expert NOTHING holds is refused ("not held on this card")
    with pytest.raises(AR.ArenaRefused, match="not held on this card"):
        io.export_bar(data, [(3, 0, 7, 0)], 9, lane)


# ---------------------------------------------------------------------------------------------------------------------------------
# formhp-einecode-s5a-1110 (E), PeerSwapData step 1b/2 hooks: handle bookkeeping, on_done at the event, own swap stream, all-or-nothing, reuse in the named row
# ---------------------------------------------------------------------------------------------------------------------------------
def test_the_handle_carries_what_a_peer_that_books_the_job_itself_reads_and_on_done_fires_at_the_event(tmp_path):
    data, mb, ing, io, tm, x, d, sel, held, AR = _peer_swap_over_gguf_arena(tmp_path, {0: [0, 1], 1: [0, 1]})
    seen = []
    data.on_done = lambda h, t: seen.append((h.kind, h.job, len(h.items), h.done.is_set(), h.nack, round(h.ms, 6) >= 0))
    pay = ing.export_payload(0, 3)
    free = ing.free_slots(0)
    mb.put_payload(0, sc.DOWN, 0, 4, 0, 5, pay)
    h = data.land_async(torch.tensor([[0, 5, 1, free[0], 0]], dtype=torch.int32).numpy(), 4)
    assert h.done.wait(30) and h.error is None and h.nack is None and h.kind == "LAND" and len(h.items) == 1
    h2 = data.prepare_async(torch.tensor([[0, 3, 1, 1, 0]], dtype=torch.int32).numpy(), 5)
    assert h2.done.wait(30) and h2.error is None and h2.kind == "PREPARE" and len(h2.items) == 1 and h2.ms >= 0
    data.close()
    assert seen == [("LAND", 4, 1, True, None, True), ("PREPARE", 5, 1, True, None, True)]       # fired after done was set, with the kind and the items


def test_a_card_that_made_its_own_swap_stream_has_the_swap_thread_use_it(tmp_path):
    data, mb, ing, io, tm, x, d, sel, held, AR = _peer_swap_over_gguf_arena(tmp_path, {0: [0, 1], 1: [0, 1]})
    assert io.swap_stream is None and AR.OneCatArenaIO(ing, stream="S").swap_stream == "S"       # (cpu here: only the attribute the worker reads is pinned)
    import inspect

    assert 'getattr(self.io, "swap_stream", None)' in inspect.getsource(sc.PeerSwapData._worker)


def test_a_refused_cell_gives_back_what_the_job_already_landed_and_an_expert_in_the_named_row_is_reused(tmp_path):
    data, mb, ing, io, tm, x, d, sel, held, AR = _peer_swap_over_gguf_arena(tmp_path, {0: [0, 1], 1: [0, 1]})
    pay = ing.export_payload(0, 3)
    free = list(ing.free_slots(0))
    ing.ingest_payload(0, 0, pay)                                                  # one spare row taken ahead: only free[0] is left for the job
    mb.put_payload(0, sc.DOWN, 0, 6, 0, 5, pay)
    mb.put_payload(0, sc.DOWN, 1, 6, 0, 2, pay)
    # cell 1 lands in the free named row and uses it up, cell 2 finds no free row: the job is refused and cell 1 is given back (rows free again, nothing landed)
    cells = torch.tensor([[0, 5, 1, free[0], 0], [0, 2, 1, free[0] + 2, 1]], dtype=torch.int32).numpy()
    n_free = len(ing.free_slots(0))
    h = data.land_async(cells, 6)
    assert h.done.wait(30) and h.nack is not None and "no spare row" in h.nack and h.nack_detail[:2] == (0, 2)
    assert ing.local_of(0, 5) is None and ing.local_of(0, 2) is None and len(ing.free_slots(0)) == n_free and io.stats["rolled_back"] == 1
    # an expert already held whose map tier is NOT this one: reused where it stands (counted, nothing lands again)
    s5 = ing.ingest_payload(0, 5, pay)
    mb.put_payload(0, sc.DOWN, 2, 7, 0, 5, pay)
    data.land(torch.tensor([[0, 5, 1, s5, 2]], dtype=torch.int32).numpy(), 7)
    assert io.stats["reused"] == 1 and ing.local_of(0, 5) == s5
    # and once the map says the expert IS this tier's here: refused by name, never moved into another row
    tm.tier_of[0, 5] = data.my_tier
    mb.put_payload(0, sc.DOWN, 2, 8, 0, 5, pay)
    with pytest.raises(AR.ArenaRefused, match="already this tier's"):
        data.land(torch.tensor([[0, 5, 1, s5 + 1, 2]], dtype=torch.int32).numpy(), 8)
    assert ing.local_of(0, 5) == s5
    data.close()
