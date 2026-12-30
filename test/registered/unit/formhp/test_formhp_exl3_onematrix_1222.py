# SPDX-License-Identifier: Apache-2.0
"""formhp-422b-1222: EXL3 routed experts WITHOUT a gate (NemoChonk-Flash 422B: ``layers.<sublayer>.experts.<e>.w1|w2``, 3 bits, latent 1536 ->
7168 -> 1536, ff = (16 tanh(relu(w1 x) / 16))^2) through the format layer and the CPU stage -- CPU only, plain pytest.

A synthetic checkpoint directory (params.json of the family, the real tensor names, small widths) is read by the SAME detection, index and adapter code
a boot runs; the arithmetic is held to the float64 oracle of the reference codec."""

from __future__ import annotations

import json
import os

import numpy as np
import pytest
import torch

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from flliper.srt.expfmt import entry as EE  # noqa: E402
from flliper.srt.expfmt.formats import exl3 as FX  # noqa: E402
from flliper.srt.expfmt.kernel_impl import exl3_arena as XA  # noqa: E402
from flliper.srt.expfmt.kernel_impl import exl3_cpu as XC  # noqa: E402
from flliper.srt.expfmt.kernel_impl import exl3_rows as XR  # noqa: E402
from flliper.srt.expfmt.loaders import mxfp4 as M5  # noqa: E402
from flliper.srt.model_loader import exl3_dense as XD  # noqa: E402

H, I, K, E = 256, 384, 3, 4
NANO = "/srv/flliper/ext-ref/Mistral5-NemoChonk-Preview"


def _params():
    """The family's params.json cut to a five-sublayer pattern (mixer, dense, mixer, MoE, ...) -- the parser's own fields stay the checkpoint's."""
    from flliper.srt.configs import mistral_large_5 as C

    return C, "M-MEM*E"


def _tensors(g, n_in, n_out):
    tr = torch.randint(-32768, 32768, (n_in // 16, n_out // 16, 16 * K), generator=g, dtype=torch.int32).to(torch.int16)
    sg = lambda n: torch.where(torch.rand(n, generator=g) < 0.5, -1.0, 1.0)   # noqa: E731
    return {"trellis": tr, "suh": ((torch.rand(n_in, generator=g) + 0.5) * sg(n_in) * 0.05).to(torch.float16),
            "svh": ((torch.rand(n_out, generator=g) + 0.5) * sg(n_out)).to(torch.float16), "mul1": torch.tensor(1, dtype=torch.int32)}


@pytest.fixture()
def ckpt(tmp_path, monkeypatch):
    """-> (dir, {(ordinal, expert, 'w1' | 'w2'): tensors}); two MoE blocks at the mixer sublayers 2 and 5."""
    from safetensors.torch import save_file

    monkeypatch.setattr(M5, "_ml5_params", lambda d: {"stub": 1} if os.path.exists(os.path.join(str(d), "params.json")) else None)
    monkeypatch.setattr(M5, "ml5_moe_sublayers", lambda d: (2, 5))
    monkeypatch.setattr(M5, "detect_ml5", lambda d, c, h: (M5._ML5_KIND.__setitem__("clamp", 16.0), (M5.MXFP4_DESC, "stub"))[1]
                        if M5._ml5_params(d) else None)
    g = torch.Generator().manual_seed(5)
    raw, out = {}, {}
    for o, sub in enumerate((2, 5)):
        for e in range(E):
            for w, (a, b) in (("w1", (H, I)), ("w2", (I, H))):
                raw[(o, e, w)] = _tensors(g, a, b)
                out.update({f"layers.{sub}.experts.{e}.{w}.{p}": t for p, t in raw[(o, e, w)].items()})
        out.update({f"layers.{sub}.shared_experts.w1.{p}": t for p, t in _tensors(g, 512, I).items()})
    save_file({k: v.contiguous() for k, v in out.items()}, str(tmp_path / "model-00001-of-00001.safetensors"))
    q = {"quant_method": "exl3", "version": "1.7.1", "bits": 3.06, "codebook": "mul1"}
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "mistral_large5", "quantization_config": q}))
    (tmp_path / "params.json").write_text("{}")
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {k: "model-00001-of-00001.safetensors" for k in out}}))
    XD._BITS_CACHE.clear()
    prev = (EE._CURRENT, EE._BOOT_ADAPTER, dict(FX._BOOT))
    yield str(tmp_path), raw
    EE._CURRENT, EE._BOOT_ADAPTER = prev[0], prev[1]
    FX._BOOT.update(prev[2])
    XD._BITS_CACHE.clear()


def _boot(d):
    fmt, ev = EE.from_env_or_checkpoint(d)
    EE.set_current(fmt)
    return fmt, ev


def _expert(d, layer, e):
    return tuple(FX.EXL3.adapter().read(d, layer, e, p) for p in ("gate_proj", "up_proj", "down_proj"))


def _oracle(raw, layer, e, x):
    from flliper.srt.expfmt import exl3_codec as codec

    W = [codec.reconstruct_weight(*(raw[(layer, e, w)][p].numpy() for p in ("trellis", "suh", "svh")), "mul1").astype(np.float64) for w in ("w1", "w2")]
    u = x.double().numpy() @ W[0]
    return torch.from_numpy((16.0 * np.tanh(np.maximum(u, 0.0) / 16.0)) ** 2 @ W[1])


def test_detection_names_the_format_and_the_one_matrix_kind(ckpt):
    d, _raw = ckpt
    fmt, ev = _boot(d)
    assert fmt.name == "exl3" and "2 layers of routed experts 256 -> 384 at K [3]" in ev
    kind = EE.current_kind()
    assert not kind.gated and kind.clamp == 16.0 and EE.current_w13_shards() == 1
    assert XD.expert_bits(d) == {("lm", 0): (3, 3, 3, H, I), ("lm", 1): (3, 3, 3, H, I)}
    assert XD.is_routed_expert("layers.2.experts.0.w1.trellis") and not XD.is_routed_expert("layers.2.shared_experts.w1.trellis")
    assert XD.veto("layers.2.shared_experts.w1.trellis") and not XD.veto("layers.2.experts.0.w1.trellis") and XD.veto("layers.2.experts.0.w1.mul1")


def test_the_index_speaks_form_b_layers_and_the_adapter_reads_the_same_bytes(ckpt):
    d, raw = ckpt
    _boot(d)
    idx = XD.expert_tensor_index(d, [1])
    assert {k[0] for k in idx} == {1} and {k[2] for k in idx} == {"up", "down"} and len(idx) == E * 2 * 3
    path, off, nb = idx[(1, 3, "down", "trellis")]
    with open(path, "rb") as fh:
        assert os.pread(fh.fileno(), nb, off) == raw[(1, 3, "w2")]["trellis"].numpy().tobytes()
    g, u, dn = _expert(d, 1, 3)
    assert g is None and torch.equal(u[0], raw[(1, 3, "w1")]["trellis"]) and torch.equal(dn[0], raw[(1, 3, "w2")]["trellis"])


def test_arena_rows_and_payload_round_trip_the_bytes(ckpt):
    d, raw = ckpt
    _boot(d)
    blk = XA.block_from_projections([_expert(d, 0, e) for e in range(E)])
    assert blk.shards == 1 and tuple(blk.w13.shape) == (E, 1, H // 16, I // 16, 16 * K) and XA.check_block(blk, H) is None
    assert blk.nbytes() == E * XA.slot_bytes(H, I, K, K) == E * 2 * (H * I * K // 8 + 2 * (H + I))
    gu, dn = XR.rows_from_block(blk)
    back = XR.block_from_rows(gu, dn, H, I, K, K, "mul1")
    for f in XA.FIELDS:
        assert torch.equal(getattr(back, f), getattr(blk, f)), f
    row = XR.rows_from_projections(*_expert(d, 0, 2))
    assert row.shards == 1 and torch.equal(row.gu, gu[2]) and XR.projections_from_rows(row)[0] is None
    pay = XA.payload_to_projections({f: getattr(blk, f)[2:3] for f in XA.FIELDS}, "mul1")
    assert pay[0] is None and torch.equal(pay[1][0], raw[(0, 2, "w1")]["trellis"]) and torch.equal(pay[2][1], row_scales(raw, 0, 2, "w2"))
    assert XC.run_bytes(H, I, K, K) == XR.row_bytes(H, I, K, K) == (int(gu.shape[1]), int(dn.shape[1]))


def row_scales(raw, layer, e, w):
    return torch.cat([raw[(layer, e, w)]["suh"], raw[(layer, e, w)]["svh"]])


def test_the_x3_kernel_is_the_oracle_within_int16_and_blind_to_its_grouping(ckpt):
    d, raw = ckpt
    _boot(d)
    x = torch.randn(7, H, generator=torch.Generator().manual_seed(3)) * 6.0
    e = XR.rows_from_projections(*_expert(d, 1, 0))
    y, ref = XC.expert_forward(e, x), _oracle(raw, 1, 0, x)
    rel = float((y.double() - ref).norm() / ref.norm())
    assert rel < 1e-3, rel
    for t in range(7):
        assert torch.equal(XC.expert_forward(e, x[t:t + 1]), y[t:t + 1])
    ok, why = XC.selftest()
    assert ok and "one-matrix" in why, why


def test_the_tier_pool_computes_what_the_single_thread_computes(ckpt):
    """Through the engine: the format word without a gate, the row split of the pool, several experts and rows at once."""
    d, raw = ckpt
    _boot(d)
    from flliper.srt.layers.moe import formhp_cpu_tier as CT

    tier = CT.CpuTier()
    try:
        rows = [XR.rows_from_projections(*_expert(d, 0, e)) for e in range(E)]
        x = torch.randn(3, H, generator=torch.Generator().manual_seed(9)) * 4.0
        for e, r in enumerate(rows):
            want = XC.expert_forward(r, x)
            got = tier.run([(tier.place([r])[0], x)])[0]                     # cpu-input-1228: cut along the input, the threads' sums come in any order
            assert ((got - want).norm(dim=1) <= XC.X3_SPREAD * want.norm(dim=1)).all(), e
            tier.set_cuts(along=False)
            assert torch.equal(tier.run([(tier.place([r])[0], x)])[0], want), e
            tier.set_cuts(along=True)
        ok, why = CT.arith_selftest(tier)
        assert ok, why
    finally:
        close = getattr(tier, "close", None)
        if callable(close):
            close()


def test_the_reference_tier_call_sums_the_lanes(ckpt):
    d, raw = ckpt
    _boot(d)
    blk = XA.block_from_projections([_expert(d, 0, e) for e in range(E)])
    x = torch.randn(2, H, generator=torch.Generator().manual_seed(4)) * 5.0
    ids, w = torch.tensor([[0, 3, -1], [2, -1, 1]]), torch.tensor([[0.5, 0.25, 9.0], [1.5, 9.0, 0.75]])
    got = XA.masked_moe(x, blk, ids, w, out_fp32=True)
    want = sum(w[0, j] * _oracle(raw, 0, int(ids[0, j]), x[:1]) for j in (0, 1)), sum(w[1, j] * _oracle(raw, 0, int(ids[1, j]), x[1:]) for j in (0, 2))
    assert torch.allclose(got.double(), torch.cat(want), rtol=1e-5, atol=1e-5)


def test_a_gated_boot_keeps_its_shapes_and_words():
    """Without a two-matrix boot everything stays the gated form, byte for byte."""
    prev = (EE._CURRENT, EE._BOOT_ADAPTER)
    EE.set_current(None)
    try:
        assert FX.EXL3.adapter().name == "exl3-trellis"                   # without a boot the general reader answers, never the family's
        assert XA.field_shapes(H, I, 4, 4)["w13"][0] == (2, H // 16, I // 16, 64)
        assert XR.row_bytes(H, I, 4, 4) == XR.row_bytes(H, I, 4, 4, 2)
        assert XC.fmt_word(4, 4, "mul1") == XC.fmt_word(4, 4, "mul1", 2) != XC.fmt_word(4, 4, "mul1", 1)
    finally:
        EE._CURRENT, EE._BOOT_ADAPTER = prev


@pytest.mark.parametrize("runs", [False, True])
def test_the_v100_kernels_compute_the_one_matrix_expert(ckpt, runs):
    """The sm_70 kernel SOURCE on the host simulation (pre / gemv / mid1 / gemv / post) against the float64 oracle; other tiers' lanes add zero."""
    d, raw = ckpt
    _boot(d)
    from flliper.srt.layers.moe import formhp_v100_exl3 as V

    sim = V.Exl3SimLib()
    own = [2, 0]                                                   # local slots 0, 1 = experts 2, 0
    blk = XA.block_from_projections([_expert(d, 0, e) for e in own])
    fields = {f: getattr(blk, f) for f in XA.FIELDS}
    geom = V.check_fields(fields, H, I)
    assert geom == {"slots": 2, "k13": 3, "k2": 3, "shards": 1}
    g2l = torch.full((E,), -1, dtype=torch.int32)
    for l, e in enumerate(own):
        g2l[e] = l
    x = (torch.randn(2, H, generator=torch.Generator().manual_seed(8)) * 5.0).to(torch.bfloat16)
    ids, w = torch.tensor([[2, 1], [0, 2]], dtype=torch.int32), torch.tensor([[0.5, 7.0], [1.25, 0.25]])
    work = V.Exl3Work(2, 2, H, I, "cpu", runs_for=2 if runs else 0, shards=1)
    assert work.xu is None and work.nbytes == V.work_bytes(2, 2, H, I, runs_for=2 if runs else 0, shards=1)
    out = (V.layer_call_runs if runs else V.layer_call)(sim, work, fields, g2l, x, ids, w, "mul1", geom)
    want = torch.cat([0.5 * _oracle(raw, 0, 2, x[:1].float()), 1.25 * _oracle(raw, 0, 0, x[1:].float()) + 0.25 * _oracle(raw, 0, 2, x[1:].float())])
    rel = float((out.double() - want).norm() / want.norm())
    assert rel < 5e-3, rel
    with pytest.raises(V.Exl3KernelError, match="work area was made for 2"):
        V.layer_call(sim, V.Exl3Work(2, 2, H, I, "cpu"), fields, g2l, x, ids, w, "mul1", geom)


def test_a_v100_record_from_the_checkpoint_is_the_arena_slot(ckpt):
    d, _raw = ckpt
    _boot(d)
    from flliper.srt.layers.moe import formhp_v100_experts_exl3 as VE

    VE._INDEX.clear()
    rec, blk = VE.expert_record(d, 1, 3, H, I), XA.block_from_projections([_expert(d, 1, 3)])
    for f in XA.FIELDS:
        assert torch.equal(rec[f], getattr(blk, f)[0]), f


def test_the_fused_gpu_call_names_the_kind_and_refuses_an_old_extension(ckpt):
    """The argument lists of ExLlamaV3 1.7.5 (one limit more than 1.6.7), the gate-less words, and the refusal of an extension that has them not."""
    d, _raw = ckpt
    _boot(d)
    from flliper.srt.expfmt.descriptor import FormatStageRefused
    from flliper.srt.expfmt.kernel_impl import exl3_cuda as X

    seen = []

    class Ext:
        formhp_act_limit2 = True

        def exl3_moe_coop(self, *a):
            seen.append(a)
            a[-3][: a[0].shape[0]].zero_()

    blk = XA.block_from_projections([_expert(d, 0, e) for e in range(E)])
    x, ids, w = torch.randn(2, H).to(torch.bfloat16), torch.tensor([[0, 1], [2, -1]]), torch.ones(2, 2)
    keep = (X._EXT, dict(X._TABLES), dict(X._SCRATCH))
    try:
        X.set_ext(Ext())
        X.masked_moe(x, blk, ids, w)
        a = seen[0]
        assert len(a) == 37 and a[23:27] == (5, 16.0, 0.0, False)          # act word, limit, second limit, gated
        assert torch.equal(a[6], a[9]) and not torch.equal(a[9], a[12])     # the gate's table is the up table, never another expert's bytes
        old = Ext()
        old.formhp_act_limit2 = False
        X.set_ext(old)
        with pytest.raises(FormatStageRefused, match="1.7.5"):
            X.masked_moe(x, blk, ids, w)
    finally:
        X.set_ext(keep[0])
        X._TABLES.clear(), X._TABLES.update(keep[1])
        X._SCRATCH.clear(), X._SCRATCH.update(keep[2])


def test_the_v100_selects_its_exl3_kernels_for_the_one_matrix_kind():
    from flliper.srt.layers.moe import formhp_v100_forms as F

    sel = F.select("exl3", F.Geometry(1536, 7168, 512, 10, 36), env={}, kind="clamped_relu2:16")
    assert (sel.format, sel.form, sel.kind, sel.gated, sel.clamp) == ("exl3", "raw", "clamped_relu2:16", False, 16.0)
    assert F.select("exl3", F.Geometry(2560, 640, 512, 10, 48), env={}).gated


def test_a_partner_window_computes_from_the_staged_rows_themselves(ckpt):
    """formhp-422b-1222: the cold converter's ``views``: the same six fields, slot by slot, over the SAME memory (no second blob); the pointer tables and the
    tier call read them like the copy; the ring of a partner card then counts two blobs a row, not three -- a format without ``views`` keeps three."""
    from types import SimpleNamespace as NS

    from flliper.srt import formhp_expert_format as EF
    from flliper.srt.expfmt.kernel_impl import exl3_cuda as X
    from flliper.srt.layers.moe import formhp_peer_cold as PC

    d, raw = ckpt
    _boot(d)
    blk = XA.block_from_projections([_expert(d, 1, e) for e in range(3)])
    gu, dn = XR.rows_from_block(blk)
    conv = EF.current().cold_convert()
    copy, view = conv(gu, dn, layer=1), conv.views(gu, dn, layer=1)
    lo, hi = gu.data_ptr(), gu.data_ptr() + gu.numel()
    for f in XA.FIELDS:
        a, b = getattr(copy, f), getattr(view, f)
        assert torch.equal(a, b) and a.dtype == b.dtype and a.shape == b.shape
        base = (lo, hi) if f in ("w13", "su13", "sv13") else (dn.data_ptr(), dn.data_ptr() + dn.numel())
        assert base[0] <= b.data_ptr() < base[1] and not base[0] <= a.data_ptr() < base[1]
    tabs = X.pointer_tables(view)
    assert int(tabs[6][2] - tabs[6][1]) == int(dn.shape[1]) and int(tabs[0][0]) == view.w13.data_ptr()
    g = torch.Generator().manual_seed(2)
    x, w = torch.randn(5, H, generator=g), torch.rand(5, 2, generator=g)
    ids = torch.tensor([[0, 1], [2, -1], [1, 2], [-1, -1], [0, 2]], dtype=torch.int32)
    assert torch.equal(EF.current().ops.masked_moe(x, copy, ids, w), EF.current().ops.masked_moe(x, view, ids, w))
    assert PC.peer_ring_blobs() == 2 and PC.PEER_RING_BLOBS_PER_ROW == 3


def test_the_form_store_serves_records_from_the_checkpoint_without_a_second_copy(ckpt, tmp_path):
    """formhp-422b-1222: the index form file: a few KB, and every record equals the one a full form file holds -- through get and through prefetch; another
    checkpoint's index is refused by its fingerprint."""
    from flliper.srt.layers.moe import formhp_formstore as FS
    from flliper.srt.layers.moe import formhp_formstore_build as FB

    d, raw = ckpt
    d = str(d)
    _boot(d)
    said = []
    idx = FB.build_exl3_index(d, log=said.append)
    assert idx == FS.default_path(d, FS.FORM_PAYLOAD_EXL3) and any("byte-equal" in s for s in said)
    full = FB.build_exl3(d, str(tmp_path / "full.bin"), threads=2, log=lambda s: None)
    codec, table, rb, *_ = FB.exl3_codec_and_fields(d)
    kw = dict(form=FS.FORM_PAYLOAD_EXL3, geometry=FB.marlin_geometry(codec), fields=table, fingerprint=FS.checkpoint_fingerprint(d))
    a, b = FS.FormStore(idx, 1, **kw), FS.FormStore(full, 1, **kw)
    try:
        assert a.extents is not None and b.extents is None
        for l in range(a.L):
            for e in range(a.E):
                assert torch.equal(a.get(l, e)[:rb], b.get(l, e)[:rb]), (l, e)
                a.release_now(l, e), b.release_now(l, e)
        assert a.stats["misses"] == a.L * a.E or a.stats["hits"]
        with pytest.raises(FS.FormStoreError, match="fingerprint"):
            FS.FormStore(idx, 1, **{**kw, "fingerprint": "0" * 24})
    finally:
        a.ring.release(), b.ring.release()


def test_the_cpu_tier_is_read_straight_into_its_rows(ckpt, monkeypatch):
    """formhp-422b-1222: the CPU tier's build of an EXL3 checkpoint: every placed row equals the row built tensor by tensor; without a store to write no
    expert goes through the tensor reader."""
    monkeypatch.setenv("FLLIPER_FORMHP_CPU_DEFER_READ", "0")                    # (read at once: the deferred read has its own file, cpu_defer_read_1222)
    from types import SimpleNamespace as NS

    from flliper.srt.layers.moe import formhp_cpu_store as CS

    d, raw = ckpt
    d = str(d)
    _boot(d)
    plan = {0: [1, 3], 1: [0, 2, 3]}
    tables = NS(tier_of=np.zeros((2, E), dtype=np.int64), num_layers=2, num_experts=E)
    monkeypatch.setattr(CS, "_layer_rows", lambda t, l, standby: (list(plan[l]), {}))
    src = CS.ThreadShardSource(d)
    seen = []
    real = src.native_expert
    src.native_expert = lambda l, e: (seen.append((l, e)), real(l, e))[1]
    arenas, _h, rep = CS.build_cpu_tier(src, tables, store=None, threads=2)
    for l, es in plan.items():
        for row, e in zip(arenas[l], es):
            want = XR.rows_from_projections(*_expert(d, l, e))
            assert torch.equal(row.gu, want.gu) and torch.equal(row.down, want.down) and (row.k13, row.k2) == (want.k13, want.k2), (l, e)
    assert len(seen) == 0 and rep.misses == 5


def test_a_store_with_room_takes_nothing_from_rows_that_are_the_checkpoints_bytes(ckpt, tmp_path, monkeypatch):
    """MUTANT (the first boot whose disk had room): 80.7 GiB went through private rows into the store, 256 s instead of 2, 81 GB in the swap -- and a filled store
    would be read into private rows at every later boot."""
    from types import SimpleNamespace as NS

    from flliper.srt.layers.moe import formhp_cpu_store as CS

    d, _raw = ckpt
    d = str(d)
    _boot(d)
    plan = {0: [1, 3], 1: [0, 2, 3]}
    tables = NS(tier_of=np.zeros((2, E), dtype=np.int64), num_layers=2, num_experts=E)
    monkeypatch.setattr(CS, "_layer_rows", lambda t, l, standby: (list(plan[l]), {}))
    store = CS.CpuTierStore(str(tmp_path), "k", 2, E, min_free_frac=0.0)
    n = sum(map(len, plan.values()))

    def build(defer):
        monkeypatch.setattr(CS, "defer_reads_on", lambda: defer)
        arenas, _h, rep = CS.build_cpu_tier(CS.ThreadShardSource(d), tables, store=store, threads=2)
        waiting = sum(getattr(e, "_deferred", None) is not None for lst in arenas.values() for e in lst)
        CS.fill_deferred(arenas)
        for l, es in plan.items():
            for row, e in zip(arenas[l], es):
                want = XR.rows_from_projections(*_expert(d, l, e))
                assert torch.equal(row.gu, want.gu) and torch.equal(row.down, want.down), (l, e)
        return rep, waiting

    rep, waiting = build(True)
    assert (rep.written, rep.hits, waiting) == (0, 0, n) and "checkpoint's bytes" in rep.write_skip
    assert not list((tmp_path / "k").glob("*.bin"))
    assert build(False)[0].written > 0                                                      # no shared file to wait for: the store as before
    rep, waiting = build(True)                                                              # filled now: its rows still wait for their final place
    assert (rep.hits, waiting) == (0, n)
