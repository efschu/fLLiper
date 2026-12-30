# SPDX-License-Identifier: Apache-2.0
"""formhp-ggufident-1031: GGUF's CPU rows -> arena payload fields through the swap ENGINE (``ExpertFormat.layout_identity``), not the fdev chain.

GGUF CPU rows and arena payloads are the same ggml bytes: the mover's CPU -> arena leg is one engine job of COPY ops (per expert and
field) (the payload stack is plain: review7 dropped the guard rows of the transient stack), no conversion, no torch op per expert or field. Pinned here (CPU build of
the engine, the same plan the card's engine runs):
  * the flag: GGUF has it, NVFP4 / INT4 / grouped do not (their movers are untouched);
  * bit-equal to the fdev chain (clone + guarded_copy) on every layer (two type triples), through ``cpu_to_marlin_stacked`` and the
    payload entry ``cpu_to_marlin``, for the split field set (w1 / w3, flat rows of different gate / up types) and guard rows demanded by the arena still give a plain payload;
  * the PATH: with the fdev converter forbidden the engine plan still serves, with the Notaus ``FLLIPER_FORMHP_SWAP_IDENT_ENGINE=0``
    the fdev chain serves (and the forbidden converter is hit); the engine's ``convert_ident`` job counter proves which one ran;
  * a row the plan does not fit (non-contiguous) / the engine switched off -> the fdev chain, same bytes.
"""

from __future__ import annotations

import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402
import torch  # noqa: E402

import formhp_conformance_synth_1031 as Y  # noqa: E402
from flliper.srt import expfmt as E  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_engine as se  # noqa: E402

CASE = next(c for c in Y.CASES if c.id == "gguf")
NE = Y.EXPERTS


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    d = Y.Data(CASE)
    d.root = d.write(str(tmp_path_factory.mktemp("gguf_ident")))
    return d


@pytest.fixture
def fmt(data):
    from flliper.srt.expfmt.formats import gguf as fg

    os.environ.pop("FLLIPER_FORMHP_EXPERT_FORMAT", None)
    f = E.activate_from_checkpoint(data.root)
    yield f
    E.set_current(None)
    fg.set_boot_checkpoint(None)


@pytest.fixture(autouse=True)
def _engine():
    se.reset_for_tests()
    se.prepare(["cpu"], wait=True)
    yield
    se.reset_for_tests()


def _arena(fmt, data, layer):
    return fmt.native_to_marlin(fmt.native_block(data.experts(layer)))


def _b(t):
    return t.detach().contiguous().cpu().reshape(-1).view(torch.uint8)


def _movers():
    from flliper.srt.layers.moe import formhp_swap_cascade as sc

    return sc, sc.ExpertLayoutMover(device="cpu", mode="cpu", batch=2 * NE), sc.ExpertLayoutMover(device="cpu", mode="gpu", batch=2 * NE)


def _jobs() -> int:
    return int(se.stats.get("convert_ident", 0))


def _same_fields(a, b, msg=""):
    from flliper.srt.expfmt.kernel_impl import gguf_arena as ga

    assert list(a) == list(b), (msg, list(a), list(b))
    for f in a:
        assert tuple(a[f].shape) == tuple(b[f].shape) and a[f].dtype == b[f].dtype, f"{msg} {f}"
        assert torch.equal(_b(a[f]), _b(b[f])), f"{msg} field {f}"
        if a[f].dim() == 3:
            assert ga.slot_guard_bytes(a[f]) == ga.slot_guard_bytes(b[f]), f"{msg} guard of {f}"


def _chain(card, rows, monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_IDENT_ENGINE", "0")
    try:
        return card.cpu_to_marlin_stacked(rows)
    finally:
        monkeypatch.delenv("FLLIPER_FORMHP_SWAP_IDENT_ENGINE")


def test_the_flag_is_gguf_only(fmt):
    assert fmt.layout_identity is True
    for name in ("nvfp4", "int4g128"):
        assert E.FORMATS[name].layout_identity is False
    from flliper.srt.expfmt.entry import ExpertFormat  # the default of a new entry
    assert ExpertFormat.__dataclass_fields__["layout_identity"].default is False


@pytest.mark.parametrize("layer", [0, 1])
def test_identity_plan_equals_the_fdev_chain_byte_for_byte(fmt, data, layer, monkeypatch):
    _sc, ref, card = _movers()
    rows = ref.slots_to_cpu(_arena(fmt, data, layer), list(range(NE)))
    want = _chain(card, rows, monkeypatch)
    j0 = _jobs()
    got = card.cpu_to_marlin_stacked(rows)
    assert _jobs() == j0 + 1, "the engine plan did not run"
    _same_fields(want[0], got[0], f"layer {layer}")
    assert torch.equal(want[1].isnan(), got[1].isnan()) and tuple(want[1].shape) == tuple(got[1].shape)


def test_payload_entry_and_mixed_types_equal_the_reference(fmt, data, monkeypatch):
    _sc, ref, card = _movers()
    rows = ref.slots_to_cpu(_arena(fmt, data, 0), [0, 1]) + ref.slots_to_cpu(_arena(fmt, data, 1), [2, 3]) + ref.slots_to_cpu(_arena(fmt, data, 0), [3])
    j0 = _jobs()
    got, want = card.cpu_to_marlin(rows), ref.cpu_to_marlin(rows)
    assert _jobs() > j0
    for k, ((fa, _x), (fb, _y)) in enumerate(zip(want, got)):
        assert list(fa) == list(fb)
        for f in fa:
            assert torch.equal(_b(fa[f]), _b(fb[f])), f"mixed #{k} {f}"


def test_the_path_is_the_engine_not_fdev_and_the_notaus_is_fdev(fmt, data, monkeypatch):
    from flliper.srt.expfmt.formats import gguf as fg

    _sc, ref, card = _movers()
    rows = ref.slots_to_cpu(_arena(fmt, data, 0), list(range(NE)))

    def boom(*a, **k):
        raise AssertionError("fdev converter used")

    monkeypatch.setattr(fg._GgufOps, "device_rows_to_marlin", staticmethod(boom))
    j0 = _jobs()
    card.cpu_to_marlin_stacked(rows)  # the engine plan: the forbidden converter is never reached
    assert _jobs() == j0 + 1
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_IDENT_ENGINE", "0")
    with pytest.raises(AssertionError, match="fdev converter used"):
        card.cpu_to_marlin_stacked(rows)
    assert _jobs() == j0 + 1


def test_split_field_set_and_flat_rows_of_two_types(fmt, data, monkeypatch):
    from flliper.srt.expfmt.formats import gguf as fg
    from flliper.srt.expfmt.formats import gguf_types as gt
    from flliper.srt.expfmt.kernel_impl.gguf_cpu import GgufCpuRows
    from gguf.constants import GGMLQuantizationType as Q

    monkeypatch.setattr(fg, "split_gate_up", lambda: True)
    h, i = Y.H, Y.I
    tg, tu, td = int(Q.IQ4_XS), int(Q.IQ4_NL), int(Q.Q8_0)
    g = torch.Generator().manual_seed(7)
    rows = []
    for _ in range(3):
        gu = torch.randint(0, 256, (i * (gt.row_bytes(tg, h) + gt.row_bytes(tu, h)),), dtype=torch.uint8, generator=g)
        dn = torch.randint(0, 256, (h, gt.row_bytes(td, i)), dtype=torch.uint8, generator=g)
        rows.append(GgufCpuRows(gu, dn, tg, tu, td, h, i))
    _sc, ref, card = _movers()
    want = _chain(card, rows, monkeypatch)
    j0 = _jobs()
    got = card.cpu_to_marlin_stacked(rows)
    assert _jobs() == j0 + 1 and set(got[0]) == {"w1", "w3", "w2", "tt"}
    _same_fields(want[0], got[0], "split flat")
    # equal-type 3-d rows kept apart as w1 / w3 by the boot's field set
    blk_rows = ref.slots_to_cpu(_arena(fmt, data, 0), [0, 1])
    want = _chain(card, blk_rows, monkeypatch)
    got = card.cpu_to_marlin_stacked(blk_rows)
    assert set(got[0]) == {"w1", "w3", "w2", "tt"}
    _same_fields(want[0], got[0], "split equal-type")


def test_the_payload_stack_carries_no_guard_rows_even_where_the_arena_needs_them(fmt, data, monkeypatch):
    """formhp-review7-1031: the transient payload stack is plain and contiguous (the one-copy pack paths need it); the guard belongs to the
    arena slots it lands in. With guard rows demanded for K = I the plan still builds plain w2, bit-equal to the fdev chain, guard_bytes == 0."""
    from flliper.srt.expfmt.kernel_impl import gguf_arena as ga

    monkeypatch.setattr(ga, "guard_rows", lambda t, cols: 1 if int(cols) == Y.I else 0)
    _sc, ref, card = _movers()
    rows = ref.slots_to_cpu(_arena(fmt, data, 0), list(range(NE)))
    want = _chain(card, rows, monkeypatch)
    j0 = _jobs()
    got = card.cpu_to_marlin_stacked(rows)
    assert _jobs() == j0 + 1
    for f, t in got[0].items():
        assert ga.slot_guard_bytes(t) == 0 and t.is_contiguous(), f"{f} carries guard rows / is not contiguous"
    _same_fields(want[0], got[0], "payload, no guard")
    assert all(ga.slot_guard_bytes(t) == 0 for t in want[0].values())


def test_a_row_the_plan_does_not_fit_and_a_switched_off_engine_take_the_fdev_chain(fmt, data, monkeypatch):
    _sc, ref, card = _movers()
    rows = ref.slots_to_cpu(_arena(fmt, data, 0), list(range(NE)))
    want = _chain(card, rows, monkeypatch)
    j0 = _jobs()
    # a row that is not contiguous: the chain serves (stack of the strided rows), same bytes
    rows2 = list(rows)
    e = rows2[0]
    wide = torch.zeros((e.gu.shape[0], e.gu.shape[1] * 2), dtype=torch.uint8)
    wide[:, ::2] = e.gu[:, :]
    e2 = type(e)(wide[:, ::2], e.down, e.tg, e.tu, e.td, e.n_embd, e.n_ff) if hasattr(e, "tg") else None
    if e2 is not None:
        rows2[0] = e2
        got = card.cpu_to_marlin_stacked(rows2)
        assert _jobs() == j0
        _same_fields(want[0], got[0], "non-contiguous")
    monkeypatch.setattr(se, "enabled", lambda: False)
    got = card.cpu_to_marlin_stacked(rows)
    assert _jobs() == j0
    _same_fields(want[0], got[0], "engine off")
