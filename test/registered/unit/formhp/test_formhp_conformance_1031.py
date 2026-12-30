# SPDX-License-Identifier: Apache-2.0
"""formhp-conform-1031: the CONFORMANCE SET of Form B's expert-format layer -- the acceptance gate of the generic rebuild.

The rule 31.10.2026.
Form B is ONE path; the formats differ only in their weights. Every stage
that refuses a format, computes it wrongly or takes a special path for it is a DEFECT -- and turns a test of this file red.

Every test is parametrised over the same formats (formhp_conformance_synth_1031.CASES: NVFP4 ModelOpt, NVFP4 compressed-tensors (formhp-ctnv-1031), int4 g128 sym
compressed-tensors, int4 g32 asym with zero point = cyankiwi "AWQ", GPTQ g128 sym, GPTQ desc_act, int8, block-FP8, MXFP4, GGUF
IQ3_S / IQ4_XS / IQ4_NL / Q8_0 mixed per layer) and runs ONE stage of the Form B chain on CPU (small tensors, no GPU, no docker):

    registry   kernel library answers every stage with a kernel (no register_refusal, no MISSING)
    load       checkpoint on disk -> registry detection -> load adapter -> record -> descriptor; values == the integers written
    sources    the construction's readers (CheckpointExpertSource / ThreadShardSource of the CPU store) read the same record
    arena      record -> arena block: block.fields() == the format's fields, check_arena_block / check_marlin_block, format_of_arena
    readback   every arena slot reads back as the experts written (scale rounding of the arena named; a refusing inverse is red)
    codec      swap payload pack / unpack over the cascade codec (MarlinPayloadCodec), landed in a fresh arena, byte-exact
    mover      arena -> CPU row -> arena through ExpertLayoutMover (payload_to_native / native_to_ggml), bit-equal
    mover_card the swap mover has batched card-side converters (not the per-expert host path), bit-equal to the reference ones
    cpu        CPU tier (production kernel selection + CpuTier) against the float64 oracle within the format's tolerance
    cold       cold ring converter (ExpertFormat.cold_convert on the stacked CPU rows) == the arena of the same experts
    elastic    KV-elastic ArenaRows.relattice takes the arena ELASTICALLY (every field that matters, no "whole", no raise)
    slots      slot / byte planning per layer books the bytes of the built slots (formhp_plan / formhp_layer_slots)
    store      CPU store: first boot writes, second boot reads every row back bit for bit; layout key is the format's
    sniff      the construction's format of an expert (format_of_projection) is the boot's format, not a shape match

No test is xfail / skipped: a red test names its reason in the assertion message or in the exception of the stage that refuses.
Plain pytest, one file, never -n (``PYTHONPATH=python pytest test/registered/unit/formhp/test_formhp_conformance_1031.py -q``).
"""

from __future__ import annotations

import os
import sys
import tempfile

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")   # the NVFP4 layout kernels run on the CPU interpreter (same source)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

import formhp_conformance_synth_1031 as Y  # noqa: E402
from flliper.srt import expfmt as E  # noqa: E402
from flliper.srt.expfmt import entry as EN  # noqa: E402

CASES = Y.CASES
H, I, L, NE = Y.H, Y.I, Y.LAYERS, Y.EXPERTS


# =====================================================================================================================
# fixtures: one written checkpoint + its integers per case; one activated boot per test
# =====================================================================================================================
@pytest.fixture(scope="module")
def _datas(tmp_path_factory):
    out = {}
    for c in CASES:
        d = Y.Data(c)
        d.root = d.write(str(tmp_path_factory.mktemp("conf_" + c.id)))
        out[c.id] = d
    return out


@pytest.fixture(params=CASES, ids=Y.IDS)
def case(request):
    return request.param


@pytest.fixture
def data(case, _datas):
    return _datas[case.id]


@pytest.fixture
def boot(case, data):
    """The boot of this format: registry detection of the written checkpoint (the same call a boot makes); when detection itself
    refuses, the entry is built from the descriptor directly so later stages stay independently testable (the refusal is the
    ``load`` stage's red)."""
    from flliper.srt.expfmt.formats import gguf as fg
    from flliper.srt.layers.moe import formhp_cpu_nvfp4_avx2 as k

    os.environ.pop("FLLIPER_FORMHP_EXPERT_FORMAT", None)
    k._reset_tier_kernel_for_tests()
    err = None
    try:
        fmt = E.activate_from_checkpoint(data.root)
    except Exception as exc:  # noqa: BLE001
        err = exc
        fmt = _fallback_entry(case, data)
        E.set_current(fmt)
    yield fmt
    E.set_current(None)
    fg.set_boot_checkpoint(None)
    k._reset_tier_kernel_for_tests()


def _fallback_entry(case, data):
    from flliper.srt.expfmt.descriptor import FormatDescriptor
    from flliper.srt.expfmt.formats import gguf as fg
    from flliper.srt.expfmt.formats import grouped as G

    if case.id == "gguf":
        fg.set_boot_checkpoint(data.root)
        return E.FORMATS["gguf"]
    if case.entry == "grouped":
        return G.GROUPED.ops.entry_for(FormatDescriptor(**case.desc))
    return E.FORMATS[case.entry]


# =====================================================================================================================
# helpers
# =====================================================================================================================
def _bytes(t: torch.Tensor) -> torch.Tensor:
    t = t.detach().contiguous().cpu()
    return t.reshape(-1).view(torch.uint8) if t.dim() else t.reshape(1).view(torch.uint8)


def _f(p, i):
    return p[i] if len(p) > i else None


def proj_diff(a, b, round_scales_to=None, values=False):
    """None when two projections (record or plain tuple) carry the same values, else the first difference. ``values`` compares the
    scales as float32 numbers (a CPU row widens fp16 scales to fp32: same values, other dtype)."""
    if not torch.equal(_bytes(_f(a, 0)), _bytes(_f(b, 0))):
        return "codes differ"
    sa, sb = _f(a, 1), _f(b, 1)
    if sa is not None and sb is not None and sa.numel() and sb.numel():
        if values:
            if not torch.equal(_bytes(sa.to(torch.float32)), _bytes(sb.to(torch.float32))):
                return f"scale values differ ({sa.dtype} vs {sb.dtype})"
        elif round_scales_to is not None:
            x = sa.to(round_scales_to).to(torch.float32)
            y = sb.to(torch.float32)
            if not torch.equal(_bytes(x), _bytes(y)):
                return f"scales differ even after rounding to {round_scales_to}"
        elif sa.dtype != sb.dtype or not torch.equal(_bytes(sa), _bytes(sb)):
            return f"scales differ ({sa.dtype} vs {sb.dtype})"
    if float(_f(a, 2) if _f(a, 2) is not None else 1.0) != float(_f(b, 2) if _f(b, 2) is not None else 1.0):
        return f"factor {_f(a, 2)} != {_f(b, 2)}"
    for i, nm in ((3, "zeros"), (4, "g_idx")):
        za, zb = _f(a, i), _f(b, i)
        if (za is None) != (zb is None) or (za is not None and not torch.equal(za.to(torch.int64), zb.to(torch.int64))):
            return f"{nm} differ"
    xa, xb = _f(a, 5), _f(b, 5)
    if (xa is None) != (xb is None) or (xa is not None and int(xa) != int(xb)):
        return f"extra (ggml type) {xa} != {xb}"
    return None


def arena_scale_rounding(fmt):
    """The torch dtype a scale of this format is rounded to by the arena (None = the arena keeps the checkpoint's scale value)."""
    d = fmt.descriptor
    if d is None or d.packing == "gguf-block" or d.scale_dtype == fmt.marlin_scale_dtype:
        return None
    return getattr(torch, fmt.marlin_scale_dtype, None)


def build_arena(fmt, data, layer, ids=None):
    """record -> native block -> arena block through the format's own operations (what formhp_construct.build_marlin_arenas does)."""
    experts = data.experts(layer, ids)
    nb = fmt.native_block(experts)
    return experts, fmt.native_to_marlin(nb)


def _row_bytes(r):
    return [_bytes(getattr(r, a)) for a in ("gu", "down")] + [torch.tensor([float(getattr(r, a)) for a in ("sg", "su", "sd")])]


def blocked(stage, exc):
    pytest.fail(f"stage '{stage}' is blocked upstream: {type(exc).__name__}: {exc}", pytrace=True)


def arena_or_fail(fmt, data, layer, ids=None):
    try:
        return build_arena(fmt, data, layer, ids)
    except Exception as exc:  # noqa: BLE001
        raise AssertionError(f"arena build refused / failed ({type(exc).__name__}): {exc}") from exc


def block_fields_of(blk):
    fn = getattr(blk, "fields", None)
    return tuple(fn()) if callable(fn) else tuple(f for f in ("w13", "w2", "s13", "s2", "gs13", "gs2") if getattr(blk, f, None) is not None)


def block_bytes(blk, n_slots):
    """Bytes of the fields the arena really holds per slot (every field of ``fields()``; the side-car exact scales are host floats)."""
    tot = 0
    for f in block_fields_of(blk):
        t = getattr(blk, f)
        tot += t.numel() * t.element_size()
    assert tot % n_slots == 0, (tot, n_slots)
    return tot // n_slots


# =====================================================================================================================
# 1. registry: every stage answers with a kernel
# =====================================================================================================================
#: formhp-exl3-1121: stages of a format that are OPEN -- a named defect, not an accepted state (a stage that refuses a
#: format is a defect). The mark is STRICT: the day the stage is wired the test passes, the strict xfail turns red and the entry here
#: has to go. (main-1224: EXL3's zero-copy assist went, wired since 736aea127e.)
OPEN_STAGES: dict = {}


def _open_stage(request, case, stage=None):
    """``stage`` None = a test over every stage (open while any stage of the format is)."""
    opened = OPEN_STAGES.get(case.id, {})
    why = "; ".join(opened.values()) if stage is None else opened.get(stage)
    if why:
        request.applymarker(pytest.mark.xfail(strict=True, reason=why))


def test_registry_every_stage_has_a_kernel(case, data, boot, request):
    """The kernel library answers gpu_arena / cpu / zc / cold for the checkpoint's descriptor with a KERNEL: no ``MISSING``, no
    ``register_refusal`` (a stage that refuses a format is a defect)."""
    _open_stage(request, case)
    from flliper.srt.expfmt.registry import STAGES, kernels_for

    d = E.current().descriptor
    bad = {}
    for st in STAGES:
        got = kernels_for(st, d)
        if not got:
            bad[st] = "MISSING (no kernel registered)"
        elif got[0].refuses:
            bad[st] = f"refused: {got[0].note}"
    assert not bad, f"{case.id} ({d.key}): " + "; ".join(f"{k}: {v}" for k, v in bad.items())


# =====================================================================================================================
# 2. load: checkpoint -> detection -> adapter -> record -> descriptor
# =====================================================================================================================
def test_load_record_descriptor(case, data):
    """Registry detection picks the format's entry and descriptor; the adapter reads every expert projection of both layers into
    the canonical record with the values EXACTLY as shipped (codes / scales / zeros / g_idx / factor / ggml type) and the
    dequantised float64 weights equal the integers that were written."""
    from flliper.srt.expfmt.formats import gguf as fg

    os.environ.pop("FLLIPER_FORMHP_EXPERT_FORMAT", None)
    try:
        fmt = E.activate_from_checkpoint(data.root)
        assert fmt.name == case.entry, f"registry picked entry {fmt.name!r}, the format belongs to {case.entry!r}"
        assert case.descriptor_ok(fmt.descriptor), f"descriptor {fmt.descriptor.key} is not this format"
        bad = []
        for l in range(L):
            for e in range(NE):
                for pr in Y.PROJS:
                    got = fmt.load_projection(data.root, l, e, pr)
                    want = data.record(l, e, pr)
                    why = proj_diff(got, want)
                    if why:
                        bad.append(f"L{l} e{e} {pr}: record {why}")
                        continue
                    w = fmt.dequant_projection_float64(got)
                    t = data.truth(l, e, pr)
                    if not torch.allclose(w, t, rtol=1e-12, atol=0.0, equal_nan=True):
                        bad.append(f"L{l} e{e} {pr}: dequant max |diff| {float((w - t).abs().max())}")
        assert not bad, f"{len(bad)} projections wrong, first: {bad[:3]}"
        # the layer descriptors the stages ask (GGUF: the ggml type per layer and projection)
        for l in range(L):
            for role in ("gate", "up", "down"):
                d = fmt.layer_descriptor(l, role)
                assert d is not None and case.descriptor_ok(d), f"layer_descriptor({l},{role}) = {d}"
    finally:
        E.set_current(None)
        fg.set_boot_checkpoint(None)


def test_construction_sources_read_the_checkpoint(case, data, boot):
    """The two readers the construction and the CPU store build from -- ``CheckpointExpertSource`` (arenas) and
    ``ThreadShardSource`` (the CPU store's miss path, per-thread shard handles; it names the tensors from the entry's
    ``ckpt_suffixes``) -- return the experts as shipped: the same record as the load adapter, for every format."""
    from flliper.srt import formhp_construct as fc
    from flliper.srt.layers.moe import formhp_cpu_store as cs

    fmt = E.current()
    srcs = {"CheckpointExpertSource": lambda: fc.CheckpointExpertSource(data.root),
            "ThreadShardSource": lambda: cs.ThreadShardSource(data.root, fmt)}
    for name, mk in srcs.items():
        try:
            src = mk()
            for l, e in ((0, 0), (1, NE - 1)):
                ne = src.native_expert(l, e)
                for nm, a, b in zip(("gate", "up", "down"), data.expert(l, e), (ne.gate, ne.up, ne.down)):
                    why = proj_diff(a, b)
                    assert why is None, f"{name} L{l} e{e} {nm}: {why}"
        except AssertionError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise AssertionError(f"{name} refuses / fails on the {fmt.name} checkpoint ({type(exc).__name__}): {exc}") from exc


# =====================================================================================================================
# 3. arena block
# =====================================================================================================================
def test_arena_block_fields_check_and_format(case, data, boot):
    """record -> native block -> arena: ``block.fields()`` is the format's ``marlin_fields``, the arena check accepts it
    (check_arena_block for a non-Marlin arena / check_marlin_block) and the arena is recognised as this format's
    (``format_of_arena``: the Marlin call and the swap ask that, never the boot state)."""
    fmt = E.current()
    for l in range(L):
        _experts, blk = arena_or_fail(fmt, data, l)
        assert block_fields_of(blk) == tuple(fmt.marlin_fields), \
            f"layer {l}: block.fields() {block_fields_of(blk)} != format fields {tuple(fmt.marlin_fields)}"
        why = fmt.check_marlin_block(blk, H)
        assert why is None, f"layer {l}: arena check refuses a block the format just built: {why}"
        assert E.format_of_arena(blk) == fmt, f"layer {l}: format_of_arena -> {E.format_of_arena(blk).name}, not this boot's {fmt.name}"
        n = getattr(blk, "num_experts", None)
        assert n is None or int(n) == NE, f"layer {l}: arena holds {n} experts, {NE} were built"


def test_arena_reads_back_as_the_experts_written(case, data, boot):
    """Every slot of the arena reads back (``marlin_to_projections``) as the experts that were written: codes, zero points,
    g_idx and factor exactly, scales exactly or rounded to the arena's scale dtype (the 1030 decision: the Marlin arena
    holds bf16 scales like vLLM / sglang). An inverse that REFUSES takes the arena -> CPU row direction of the swap away."""
    fmt = E.current()
    rnd = arena_scale_rounding(fmt)
    for l in range(L):
        experts, blk = arena_or_fail(fmt, data, l)
        for s_, ex in enumerate(experts):
            try:
                back = fmt.marlin_to_projections(blk, s_)
            except Exception as exc:  # noqa: BLE001
                raise AssertionError(f"layer {l} slot {s_}: arena -> projection refused ({type(exc).__name__}): {exc}") from exc
            for nm, a, b in zip(("gate", "up", "down"), ex, back):
                why = proj_diff(a, b, round_scales_to=rnd)
                assert why is None, f"layer {l} slot {s_} {nm}: arena -> projection {why}"


# =====================================================================================================================
# 4. swap payload codec
# =====================================================================================================================
def test_swap_payload_codec_roundtrip_lands_exact(case, data, boot):
    """The cascade's payload codec (MarlinPayloadCodec.from_block): ``pack`` every slot, ``unpack`` it, ``block_write`` it into a
    fresh arena of the same shape -- every field of the format's arena comes back BYTE-exact (a field the codec does not carry
    is a lost weight)."""
    from flliper.srt.layers.moe import formhp_swap_cascade as sc

    fmt = E.current()
    _ex, blk = arena_or_fail(fmt, data, 0)
    try:
        codec = sc.MarlinPayloadCodec.from_block(blk)
    except Exception as exc:  # noqa: BLE001
        raise AssertionError(f"MarlinPayloadCodec.from_block refuses the arena ({type(exc).__name__}): {exc}") from exc
    want = tuple(fmt.marlin_fields)
    assert tuple(codec.fields) == want, f"codec carries {tuple(codec.fields)}, the arena has {want}: dropped {set(want) - set(codec.fields)}"
    fresh = _empty_like(blk)
    for s in range(NE):
        fields = sc.block_read(blk, s)
        exact = sc.block_exact(blk, s)
        buf = torch.zeros(codec.nbytes, dtype=torch.uint8)
        codec.pack(fields, exact, buf)
        got, ex2 = codec.unpack(buf)
        sc.block_write(fresh, s, got, ex2)
    for f in want:
        a, b = getattr(blk, f), getattr(fresh, f)
        assert a.dtype == b.dtype and torch.equal(_bytes(a), _bytes(b)), f"field {f} differs after pack / unpack / land"


def _empty_like(blk):
    """A fresh arena block of the same fields / shapes / dtypes (zeros), same class, same non-tensor attributes."""
    import copy

    out = copy.copy(blk)
    for f in block_fields_of(blk):
        t = getattr(blk, f)
        setattr(out, f, torch.zeros_like(t))
    for side in ("gs13_f32", "gs2_f32"):
        t = getattr(blk, side, None)
        if isinstance(t, torch.Tensor):
            setattr(out, side, torch.zeros_like(t))
    return out


# =====================================================================================================================
# 5. arena -> CPU row -> arena
# =====================================================================================================================
def test_mover_arena_to_cpu_row_to_arena_bit_equal(case, data, boot):
    """ExpertLayoutMover (the swap's converter; payload_to_native / native_to_ggml underneath): slots of the arena -> CPU rows ->
    arena payloads: every payload field equals the slot it came from, byte for byte (and the exact scales); where the arena
    keeps the checkpoint's scale values the CPU row equals the row built straight from the record."""
    from flliper.srt.layers.moe import formhp_swap_cascade as sc

    fmt = E.current()
    experts, blk = arena_or_fail(fmt, data, 1)
    mover = sc.ExpertLayoutMover(device="cpu", mode="cpu", batch=2)
    try:
        rows = mover.slots_to_cpu(blk, list(range(NE)))
    except Exception as exc:  # noqa: BLE001
        raise AssertionError(f"arena -> CPU row refused ({type(exc).__name__}): {exc}") from exc
    assert len(rows) == NE
    if arena_scale_rounding(fmt) is None:
        for s_, r in enumerate(rows):
            ref = fmt.ggml_from_native(*experts[s_])
            for p, q in zip(_row_bytes(r), _row_bytes(ref)):
                assert torch.equal(p, q), f"slot {s_}: the CPU row from the arena != the CPU row from the record"
    else:   # the arena holds rounded scales: the row must be what the arena itself reads back (an inverse that refuses: see the
        for s_, r in enumerate(rows):      # 'arena_reads_back' stage)
            try:
                inv = fmt.marlin_to_projections(blk, s_)
            except Exception:  # noqa: BLE001
                break
            for nm, a, b in zip(("gate", "up", "down"), inv, fmt.native_from_ggml(r)):
                why = proj_diff(a, b, values=True)
                assert why is None, f"slot {s_} {nm}: the CPU row from the arena != the arena's own read-back: {why}"
    try:
        pls = mover.cpu_to_marlin(rows)
    except Exception as exc:  # noqa: BLE001
        raise AssertionError(f"CPU row -> arena payload refused ({type(exc).__name__}): {exc}") from exc
    for s_, (fields, exact) in enumerate(pls):
        for f in fmt.marlin_fields:
            assert f in fields, f"slot {s_}: the payload from the CPU row has no field {f}"
            a = getattr(blk, f)[s_:s_ + 1]
            assert fields[f].dtype == a.dtype and torch.equal(_bytes(fields[f]), _bytes(a)), \
                f"slot {s_}: field {f} differs after arena -> CPU row -> arena"
        ref = sc.block_exact(blk, s_)
        assert all((x == y) or (x != x and y != y) for x, y in zip(exact, ref)), f"slot {s_}: exact scales {exact} != {ref}"


def test_swap_mover_card_side_converters(case, data, boot):
    """On the card the swap mover converts whole batches in one pass (formhp-swaplfu-1026: converting per expert on the host cost
    90-210 ms each): the format needs the Triton layout kernels (``gpu_layout_kernels``) or the device converters of its
    ExpertFormatOps (``device_rows_to_marlin`` / ``device_marlin_to_rows``) -- a format with neither takes the per-expert host
    path, a special path. The card-side converters (run here on CPU tensors / the Triton interpreter) give the reference
    converters' bytes."""
    from flliper.srt.layers.moe import formhp_swap_cascade as sc

    fmt = E.current()
    assert fmt.gpu_layout_kernels or fmt.device_mover, \
        f"{fmt.name}: gpu_layout_kernels={fmt.gpu_layout_kernels}, device_mover={fmt.device_mover} -- the swap mover converts per expert on the host"
    experts, blk = arena_or_fail(fmt, data, 0)
    ref = sc.ExpertLayoutMover(device="cpu", mode="cpu", batch=NE)
    card = sc.ExpertLayoutMover(device="cpu", mode="gpu", batch=NE)
    assert card.mode == "gpu" or card.fdev is not None, f"the card-side mover fell back to the host path: {card.why_cpu}"
    rows_ref = ref.slots_to_cpu(blk, list(range(NE)))
    rows_card = card.slots_to_cpu(blk, list(range(NE)))
    for s_, (a, b) in enumerate(zip(rows_ref, rows_card)):
        for p, q in zip(_row_bytes(a), _row_bytes(b)):
            assert torch.equal(p, q), f"slot {s_}: card-side arena -> CPU row differs from the reference converter"
    pl_ref, pl_card = ref.cpu_to_marlin(rows_ref), card.cpu_to_marlin(rows_ref)
    for s_, ((fa, ea), (fb, eb)) in enumerate(zip(pl_ref, pl_card)):
        for f in fmt.marlin_fields:
            assert torch.equal(_bytes(fa[f]), _bytes(fb[f])), f"slot {s_}: card-side CPU row -> arena field {f} differs from the reference"


# =====================================================================================================================
# 6. CPU stage
# =====================================================================================================================
def test_cpu_stage_vs_float64_oracle(case, data, boot, request):
    """The CPU tier as production runs it: the format's kernel selection (``tier_kernel``: self-test, no refusal) + ``CpuTier``
    placing the format's CPU rows and computing swiglu(gate x, up x) -> down against the float64 oracle of the integers within
    the format's arithmetic tolerance (GGUF: llama.cpp's q8 activations)."""
    _open_stage(request, case, "cpu")
    from flliper.srt.layers.moe import formhp_cpu_nvfp4_avx2 as k
    from flliper.srt.layers.moe import formhp_cpu_tier as ct

    if not k.cpu_has_avx2():
        pytest.fail("host without AVX2: the CPU tier kernel cannot run here (not a format result)")
    fmt = E.current()
    try:
        kern = k.tier_kernel()
    except Exception as exc:  # noqa: BLE001
        raise AssertionError(f"the CPU stage refuses the format ({type(exc).__name__}): {exc}") from exc
    x = Y.x_batch(3)
    worst = 0.0
    tol = case.cpu_tol
    if fmt.name == "exl3":
        # formhp-exl3-1121: with ExLlamaV3's own CPU kernels behind the stage (the fast kernel, where its library is built) the
        # activations are int8 as ExLlamaV3 computes them -- the stage's tolerance is that arithmetic's; the exact one is checked below
        from flliper.srt.expfmt.kernel_impl import exl3_cpu as xc

        if xc.active_kernel() == "fast":
            tol = xc.FAST_BOUND
    with ct.CpuTier(threads_per_ccd=1, knobs={"kernel": kern}) as tier:
        for l in range(L):
            for e in (0, NE - 1):
                try:
                    rows = fmt.ggml_from_native(*data.expert(l, e))
                    placed = tier.place([rows])[0]
                    out = tier.run([(placed, x)])[0]
                except Exception as exc:  # noqa: BLE001
                    raise AssertionError(f"L{l} e{e}: CPU rows / placement / kernel refused ({type(exc).__name__}): {exc}") from exc
                ref = data.oracle(l, e, x)
                rel = float((out.double() - ref).norm() / ref.norm())
                worst = max(worst, rel)
                assert rel <= tol, f"L{l} e{e}: CPU stage rel L2 {rel:.3e} > {tol:.1e} against the float64 oracle"
    print(f"CONF-CPU {case.id}: worst rel L2 {worst:.3e} (tolerance {tol:.1e}, kernel {kern})")
    if fmt.name == "exl3":
        # the int8 activations hide small weight errors under their own noise (as llama.cpp's q8 below): the scalar kernel (the same
        # rows, fp32 activations) must hit the oracle like every W*A16 format -- whichever kernel serves the stage
        for l in range(L):
            rows = fmt.ggml_from_native(*data.expert(l, 0))
            out = xc.expert_forward(rows, x, fast=False)
            ref = data.oracle(l, 0, x)
            rel = float((out.double() - ref).norm() / ref.norm())
            assert rel <= case.cpu_tol, (f"L{l}: EXL3 fp32 arithmetic rel L2 {rel:.3e} > {case.cpu_tol:.1e} against the float64 oracle "
                                         "(weights decoded wrongly)")
    if fmt.name == "gguf":
        # llama.cpp's q8 activations hide small weight errors under their own noise: the a16 measurement arithmetic (exact fp32
        # weights, no activation quantisation) must hit the oracle like every W*A16 format
        from flliper.srt.expfmt.kernel_impl import gguf_cpu as gc

        for l in range(L):
            rows = fmt.ggml_from_native(*data.expert(l, 0))
            out = gc.expert_forward(rows, x, arith=gc.ARITH_A16)
            ref = data.oracle(l, 0, x)
            rel = float((out.double() - ref).norm() / ref.norm())
            assert rel <= 1e-5, f"L{l}: GGUF a16 arithmetic rel L2 {rel:.3e} > 1e-5 against the float64 oracle (weights decoded wrongly)"


# =====================================================================================================================
# 7. cold ring converter
# =====================================================================================================================
def test_cold_convert_equals_arena(case, data, boot):
    """The cold ring stacks the CPU rows (``gu`` / ``down`` per expert + the two factors) and converts them on the card:
    ``ExpertFormat.cold_convert()`` of THOSE rows must give the same arena fields, byte for byte, as the arena built from the
    same experts (``native_to_marlin`` -- Arena = Kaltring)."""
    fmt = E.current()
    for l in range(L):
        experts, ref = arena_or_fail(fmt, data, l)
        try:
            rows = [fmt.ggml_from_native(*ex) for ex in experts]
            gu = torch.stack([r.gu for r in rows])
            dn = torch.stack([r.down for r in rows])
            sg = torch.tensor([float(r.sg) for r in rows], dtype=torch.float32)
            sd = torch.tensor([float(r.sd) for r in rows], dtype=torch.float32)
            conv = fmt.cold_convert()
            blk = conv(gu, dn, sg, sd, layer=l) if getattr(conv, "wants_layer", False) else conv(gu, dn, sg, sd)
        except Exception as exc:  # noqa: BLE001
            raise AssertionError(f"layer {l}: cold ring conversion refused / failed ({type(exc).__name__}): {exc}") from exc
        got, want = block_fields_of(blk), block_fields_of(ref)
        assert got == want, f"layer {l}: cold-ring block fields {got} != arena fields {want}"
        for f in want:
            a, b = getattr(blk, f), getattr(ref, f)
            assert a.dtype == b.dtype and tuple(a.shape) == tuple(b.shape) and torch.equal(_bytes(a), _bytes(b)), \
                f"layer {l}: field {f} of the cold-ring block differs from the arena"


# =====================================================================================================================
# 8. KV-elastic relattice
# =====================================================================================================================
class _Spans:
    """A span map that accepts everything and knows the allocation of every tensor registered (the saver's ``tms_alloc_info``)."""

    available = True

    def __init__(self):
        self.calls, self.sizes = [], {}

    def set_spans(self, ptr, spans, now):
        self.calls.append((int(ptr), tuple(spans)))
        return 0

    def info(self, ptr):
        from flliper.srt.pdflip import d_seat_vram as V

        n = self.sizes.get(int(ptr))
        return None if n is None else V.AllocInfo(size=n, mapped=n, planned=n, active=True)


#: the tier module's attribute of every arena field a format's ``layer_params`` does not name (grouped.marlin_block_from_layer reads
#: exactly these off the quant method's repack)
_EXTRA_PARAMS = {"g13idx": "w13_weight_g_idx", "g2idx": "w2_weight_g_idx", "sort13": "w13_g_idx_sort_indices",
                 "sort2": "w2_g_idx_sort_indices", "tt": "w_types"}
#: a per-slot field of at most this many bytes (the NVFP4 global scales: 2 bytes) is a scalar, not VRAM the elastic KV could return
_SCALAR_BYTES = 16


def test_kv_elastic_relattice_takes_the_arena_elastically(case, data, boot):
    """``ArenaRows.relattice`` over the host tier's experts modules (the format's own parameter names): EVERY arena field of more
    than a few bytes per slot becomes an ELASTIC row tensor (re-mapped at every row), the reason is empty -- no "whole", no
    raise (formhp_kv_elastic ARENA_FIELDS / WHOLE_ARENA_FIELDS are the NVFP4 / GGUF-whole names)."""
    import types

    from flliper.srt import formhp_kv_elastic as ke

    fmt = E.current()
    names = dict(fmt.module_params())
    mods, spans, need = [], _Spans(), {}
    for l in range(L):
        _ex, blk = arena_or_fail(fmt, data, l)
        ns = types.SimpleNamespace()
        for field in fmt.marlin_fields:
            t = getattr(blk, field, None)
            if t is None:
                continue
            param = names.get(field) or _EXTRA_PARAMS.get(field, field)
            p = torch.nn.Parameter(t.detach().clone(), requires_grad=False)
            setattr(ns, param, p)
            spans.sizes[int(p.data_ptr())] = p.numel() * p.element_size()
            if p.numel() * p.element_size() // NE > _SCALAR_BYTES:
                need.setdefault(l, []).append(field)
        mods.append(ns)
    try:
        ar = ke.ArenaRows.relattice(list(enumerate(mods)), spans=spans, granule=64, segments={})
    except Exception as exc:  # noqa: BLE001
        raise AssertionError(f"relattice raises on the {fmt.name} arena ({type(exc).__name__}): {exc}") from exc
    assert ar.reason == "", f"relattice leaves the arena out of the elastic lattice: {ar.reason}"
    for l, fields in need.items():
        have = {t.name for t in ar.tensors if t.layer == l and t.elastic}
        miss = set(fields) - have
        assert not miss, f"layer {l}: arena fields {sorted(miss)} are not elastic row tensors (elastic: {sorted(have)})"


# =====================================================================================================================
# 9. slot / byte planning
# =====================================================================================================================
def _plan_price(fmt, layer):
    """What the plan books for ONE expert of ``layer`` (formhp_construct._per_layer_expert_geometry: ``plan_layer_bytes`` when the
    format prices its layers, else the format's checkpoint bytes at the geometry -- formhp_plan.expert_layer_bytes)."""
    from flliper.srt import formhp_plan as P

    plb = getattr(fmt.ops, "plan_layer_bytes", None)
    if plb is not None:
        return int(plb(fmt, H, I, layer))
    import types

    return int(P.expert_layer_bytes(fmt, types.SimpleNamespace(hidden=H, moe_intermediate=I)))


#: bytes the plan may book above a built slot: checkpoint-only metadata (ModelOpt input_scale / weight_scale_2 fp32 per projection)
_PLAN_SLACK = 64


def test_slot_and_byte_planning_books_the_built_slot_bytes(case, data, boot):
    """The plan's price per expert-layer (``plan_layer_bytes`` / ``expert_layer_bytes``) is the bytes of the slot that is BUILT for
    that layer -- never below (an arena slot larger than booked is an unbooked VRAM peak), above by checkpoint-only metadata at
    most. The format's arena price (``marlin_layer_bytes``: the slot size one slot needs to hold ANY layer's expert) equals the
    largest built slot. The per-layer slot counts (``formhp_layer_slots.allocate_layer_slots`` at the plan's prices) book no card
    above its byte capacity when priced at the BUILT slot bytes."""
    from flliper.srt import formhp_layer_slots as ls
    from flliper.srt.formhp_placement import TIER_HOST, TIER_PEER1, TIER_PEER2

    fmt = E.current()
    built, price = [], []
    for l in range(L):
        _ex, blk = arena_or_fail(fmt, data, l)
        built.append(block_bytes(blk, NE))
        price.append(_plan_price(fmt, l))
    under = [(l, price[l], built[l]) for l in range(L) if price[l] < built[l]]
    assert not under, f"the plan UNDER-books built slots (layer, plan price, built slot bytes): {under}"
    over = [(l, price[l], built[l]) for l in range(L) if price[l] - built[l] > _PLAN_SLACK]
    assert not over, f"the plan books more than the slots it builds (layer, plan price, built): {over}"
    slot = int(fmt.marlin_layer_bytes(H, I))
    assert slot == max(built), f"marlin_layer_bytes (the slot size) {slot} != the largest built slot {max(built)} (bytes per layer {built})"
    rng = np.random.default_rng(3)
    heat = rng.gamma(0.6, size=(L, 64))
    heat = heat / heat.sum(axis=1, keepdims=True) * 1e6
    top = max(price)
    caps = {TIER_HOST: 18 * top, TIER_PEER1: 10 * top, TIER_PEER2: 9 * top}
    units = {t: caps[t] // top for t in caps}
    plan = ls.allocate_layer_slots(heat, units, num_experts=64, top_k=4, layer_bytes=price, cap_bytes=caps)
    for t, cap in caps.items():
        got = ls.booked_bytes(plan.counts[t], built)
        assert got <= cap, f"tier {t}: counts book {got} B at the built slot bytes, the card holds {cap} B"


# =====================================================================================================================
# 10. CPU store
# =====================================================================================================================
class _Source:
    """The ExpertSource duck type over the integers of one case (reads count how often the checkpoint is touched)."""

    def __init__(self, data):
        self.data, self.reads, self.done = data, 0, []

    def native_expert(self, layer, expert):
        from flliper.srt import formhp_construct as fc

        self.reads += 1
        g, u, d = self.data.expert(layer, expert)
        return fc.NativeExpert(g, u, d)

    def layer_done(self, layer):
        self.done.append(layer)


class _NoRead(_Source):
    def native_expert(self, layer, expert):
        raise AssertionError("the second boot must read the CPU store, not the checkpoint")


def _all_cpu_tables():
    from flliper.srt.formhp_placement import TIER_CPU, PlacementTables

    tier = np.full((L, NE), TIER_CPU, dtype=np.uint8)
    slot = np.full((L, NE), -1, dtype=np.int16)
    row = np.tile(np.arange(NE, dtype=np.int32), (L, 1))
    return PlacementTables(tier, slot, row, {t: 0 for t in (0, 1, 2)} | {TIER_CPU: NE}, "conformance")


def test_cpu_store_first_and_second_boot_bit_equal(case, data, boot, tmp_path):
    """formhp_cpu_store: boot 1 builds the CPU rows from the checkpoint and writes the store, boot 2 reads every row back from
    the store without touching the checkpoint; all rows equal the construction's rows (``build_cpu_arenas``) bit for bit and the
    store's layout key is the format's ``store_layout``."""
    import json

    from flliper.srt import formhp_construct as fc
    from flliper.srt.layers.moe import formhp_cpu_store as cs

    fmt = E.current()
    tables = _all_cpu_tables()
    try:
        ref = fc.build_cpu_arenas(_Source(data), tables)
        st = cs.CpuTierStore(str(tmp_path / "store"), "conf-" + case.id, L, NE)
        a1, _h, r1 = cs.build_cpu_tier(_Source(data), tables, store=st, threads=2)
    except Exception as exc:  # noqa: BLE001
        raise AssertionError(f"CPU tier build / store write refused ({type(exc).__name__}): {exc}") from exc

    def same(a, b, tag):
        assert sorted(a) == sorted(b), tag
        for l in a:
            assert len(a[l]) == len(b[l]), (tag, l)
            for i, (x, y) in enumerate(zip(a[l], b[l])):
                for p, q in zip(_row_bytes(x), _row_bytes(y)):
                    assert torch.equal(p, q), f"{tag}: layer {l} row {i} differs"

    same(a1, ref, "boot 1 vs construction")
    assert r1.hits == 0 and r1.misses == r1.experts
    meta = json.load(open(os.path.join(st.dir, "meta.json")))
    assert meta["layout"] == fmt.store_layout, f"store layout key {meta['layout']!r} != the format's {fmt.store_layout!r}"
    st2 = cs.CpuTierStore(str(tmp_path / "store"), "conf-" + case.id, L, NE)
    try:
        a2, _h2, r2 = cs.build_cpu_tier(_NoRead(data), tables, store=st2, threads=2)
    except Exception as exc:  # noqa: BLE001
        raise AssertionError(f"CPU store read-back refused ({type(exc).__name__}): {exc}") from exc
    assert r2.misses == 0 and r2.hits == r2.experts
    same(a2, ref, "boot 2 (store) vs construction")
    # the rows the store hands back convert back to the checkpoint's projections
    for l in range(L):
        for i, r in enumerate(a2[l]):
            back = fmt.native_from_ggml(r)
            for nm, a, b in zip(("gate", "up", "down"), data.expert(l, i), back):
                why = proj_diff(a, b, values=True)
                assert why is None, f"layer {l} row {i} {nm}: store row -> projection {why}"


# =====================================================================================================================
# 11. the format of a projection is the boot's format (no sniffing by shape)
# =====================================================================================================================
def test_format_of_an_expert_is_the_boot_format(case, data, boot):
    """The construction asks the format of the experts it reads (``formhp_construct._expert_fmt`` -> ``format_of_projection``):
    it must be THIS boot's format -- not the first registered entry whose group size and scale dtype happen to fit the shapes (a
    GPTQ act_order checkpoint is not the plain int4 g128 entry; the placeholder of ``grouped`` is not the boot's entry)."""
    from flliper.srt import formhp_construct as fc

    fmt = E.current()
    for l in range(L):
        ne = fc.NativeExpert(*data.expert(l, 0))
        try:
            got = fc._expert_fmt([ne])
        except Exception as exc:  # noqa: BLE001
            raise AssertionError(f"layer {l}: the construction cannot name the format of its experts ({type(exc).__name__}): {exc}") from exc
        if got != fmt:
            import dataclasses

            diff = [f.name for f in dataclasses.fields(fmt) if getattr(got, f.name) != getattr(fmt, f.name)]
            raise AssertionError(
                f"layer {l}: _expert_fmt picked the registered entry {got.name!r} ({got.descriptor.key if got.descriptor else None}), "
                f"the boot's entry is {fmt.name!r} ({fmt.descriptor.key}); differing entry fields: {diff}")
