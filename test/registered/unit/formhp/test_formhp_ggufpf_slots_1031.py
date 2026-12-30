# SPDX-License-Identifier: Apache-2.0
"""formhp-ggufpf-1031: card slots -> CPU rows of an identity format (GGUF) as ONE gather per field + ONE pinned D2H per mover batch.

The fdev mover (formhp-gguf-mover-1031) took card -> CPU through ``marlin_to_cpu`` -> ``_fdev_marlin_to_rows``: every expert's fields
copied one by one into a stack, the payloads' types read back to the host, the stack cloned again (``device_marlin_to_rows``) and
landed with a pageable ``.to("cpu")``; ``slots_to_cpu_into`` (KV-elastic grow / KV-AHEAD copy-down, formhp-perf-1027's pinned
staging) fell back to exactly that for every non-NVFP4 mover, and since f268ce8f2 the chunk room's grow runs its copy-down through
this mover without the 16-conversion cap. ``ExpertLayoutMover._fdev_slots_direct`` + ``ops.device_slots_to_rows``: the same bytes,
bit for bit (the reference converters and the old fdev path), in batches, the sink fed from the staging, the switch
FLLIPER_FORMHP_SWAP_FDEV_SLOTS_DIRECT=0 back to the old path, a non-GGUF block / a block whose slots carry other types -> old path.
CPU tensors only (device="cpu": the same code the card runs). One file, plain pytest, never -n."""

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
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

CASE = next(c for c in Y.CASES if c.id == "gguf")
NE = Y.EXPERTS


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    d = Y.Data(CASE)
    d.root = d.write(str(tmp_path_factory.mktemp("ggufpf_slots")))
    return d


@pytest.fixture
def fmt(data, monkeypatch):
    from flliper.srt.expfmt.formats import gguf as fg

    monkeypatch.delenv("FLLIPER_FORMHP_SWAP_FDEV_SLOTS_DIRECT", raising=False)
    os.environ.pop("FLLIPER_FORMHP_EXPERT_FORMAT", None)
    f = E.activate_from_checkpoint(data.root)
    yield f
    E.set_current(None)
    fg.set_boot_checkpoint(None)


def _b(t):
    return t.detach().contiguous().cpu().reshape(-1).view(torch.uint8)


def _same_rows(a, b, msg=""):
    assert a.types == b.types and (a.n_embd, a.n_ff) == (b.n_embd, b.n_ff), msg
    for f in ("gu", "down"):
        assert torch.equal(_b(getattr(a, f)), _b(getattr(b, f))), f"{msg} {f}"


def _movers(batch=2 * NE):
    from flliper.srt.layers.moe import formhp_swap_cascade as sc

    return sc, sc.ExpertLayoutMover(device="cpu", mode="cpu", batch=batch), sc.ExpertLayoutMover(device="cpu", mode="gpu", batch=batch)


def _arena(fmt, data, layer):
    return fmt.native_to_marlin(fmt.native_block(data.experts(layer)))


@pytest.mark.parametrize("layer", [0, 1])
def test_direct_rows_equal_the_reference_and_skip_the_per_expert_path(fmt, data, layer, monkeypatch):
    sc, ref, card = _movers(batch=2)  # batch 2 over 4 / 3 slots: the batch edge
    assert card.fdev is not None
    blk = _arena(fmt, data, layer)
    monkeypatch.setattr(card, "marlin_to_cpu", lambda *a, **k: (_ for _ in ()).throw(AssertionError("per-expert path taken")))
    for ids in (list(range(NE)), [3, 0, 2]):
        want = ref.slots_to_cpu(blk, ids)
        got = card.slots_to_cpu(blk, ids)
        assert len(got) == len(ids)
        for k, (a, b) in enumerate(zip(want, got)):
            _same_rows(a, b, f"layer {layer} ids {ids} #{k}")
    assert card.fdev_slots_direct == NE + 3


def test_direct_rows_equal_the_old_fdev_path(fmt, data, monkeypatch):
    _sc, _ref, card = _movers()
    blk = _arena(fmt, data, 0)
    ids = [2, 1, 3]
    new = card.slots_to_cpu(blk, ids)
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_FDEV_SLOTS_DIRECT", "0")
    old = card.slots_to_cpu(blk, ids)
    assert card.fdev_slots_direct == 3  # the second call took the old fdev path
    for k, (a, b) in enumerate(zip(old, new)):
        _same_rows(a, b, f"#{k}")


def test_into_feeds_the_sink_in_order_and_the_rows_are_independent(fmt, data):
    _sc, ref, card = _movers(batch=3)
    blk = _arena(fmt, data, 1)
    ids = list(range(NE))
    got = {}
    card.slots_to_cpu_into(blk, ids, lambda i, g: got.__setitem__(i, type(g)(g.gu.clone(), g.down.clone(), *g.types, g.n_embd, g.n_ff)))
    want = ref.slots_to_cpu(blk, ids)
    assert sorted(got) == list(range(NE))
    for i in range(NE):
        _same_rows(want[i], got[i], f"sink #{i}")
    # returned rows (no sink) own their bytes: a second call on other slots leaves the first rows unchanged
    first = card.slots_to_cpu(blk, [0, 1])
    snap = [(_b(r.gu).clone(), _b(r.down).clone()) for r in first]
    card.slots_to_cpu(blk, [2, 3])
    for r, (g, d) in zip(first, snap):
        assert torch.equal(_b(r.gu), g) and torch.equal(_b(r.down), d)


def test_non_gguf_block_and_foreign_slot_types_take_the_old_path(fmt, data):
    from flliper.srt.expfmt.formats import gguf as fg

    assert fg._GgufOps.device_slots_to_rows(object(), [0]) is None
    blk = _arena(fmt, data, 0)
    if getattr(blk, "tt", None) is not None:
        tt = blk.tt.clone()
        tt.view(-1)[0] += 1
        import dataclasses

        other = dataclasses.replace(blk, tt=tt) if dataclasses.is_dataclass(blk) else blk
        if other is not blk:
            assert fg._GgufOps.device_slots_to_rows(other, [0]) is None
    _sc, ref, card = _movers()
    for a, b in zip(ref.slots_to_cpu(blk, [0, 1]), card.slots_to_cpu(blk, [0, 1])):
        _same_rows(a, b)


def test_card_landing_reuses_the_staging_and_returned_rows_are_copies(fmt, data, monkeypatch):
    """The card branch, driven on CPU tensors: the gathered rows land in ONE reused staging pair per field; returned rows are copies
    of it (mutant "no clone" -> the first batch's rows change under the second), the sink path reads the staging itself."""
    sc, ref, card = _movers(batch=2)
    blk = _arena(fmt, data, 0)
    monkeypatch.setattr(sc, "_lands_from_card", lambda t: True)
    stages = {}

    def staging(key, like):
        t = stages.get(key)
        if t is None or tuple(t.shape[1:]) != tuple(like.shape[1:]) or t.shape[0] < like.shape[0]:
            t = torch.empty((max(like.shape[0], 2),) + tuple(like.shape[1:]), dtype=like.dtype)
            stages[key] = t
        return t[: like.shape[0]]

    monkeypatch.setattr(card, "_staging", staging)
    got = card.slots_to_cpu(blk, [0, 1, 2, 3])  # two batches through the same staging
    want = ref.slots_to_cpu(blk, [0, 1, 2, 3])
    assert len(stages) == 2
    for k, (a, b) in enumerate(zip(want, got)):
        _same_rows(a, b, f"landed #{k}")
    seen = []
    card.slots_to_cpu_into(blk, [3, 2], lambda i, g: seen.append((i, g.gu.data_ptr())))
    base = min(t.data_ptr() for t in stages.values())
    assert [i for i, _p in seen] == [0, 1] and all(p >= base for _i, p in seen)  # the sink reads the staging (no extra copy)


def test_concurrent_callers_never_share_a_staging_set(fmt, data, monkeypatch):
    """formhp-review5-1031: the KV-AHEAD copy-down (its own thread, slots_to_cpu_into) runs beside the cascade's host -> CPU lane
    (slots_to_cpu) on the SAME mover. Driven deterministically: a second call is made from inside the first call's sink, while the
    first call's rows are still views of its staging. Mutant "one shared staging pair" -> the second call's D2H lands in the first
    call's buffer and the first sink sees another expert's bytes."""
    sc, ref, card = _movers(batch=2)
    blk = _arena(fmt, data, 0)
    monkeypatch.setattr(sc, "_lands_from_card", lambda t: True)
    stages = {}

    def staging(key, like):
        t = stages.get(key)
        if t is None or tuple(t.shape[1:]) != tuple(like.shape[1:]) or t.shape[0] < like.shape[0]:
            t = torch.empty((max(like.shape[0], 2),) + tuple(like.shape[1:]), dtype=like.dtype)
            stages[key] = t
        return t[: like.shape[0]]

    monkeypatch.setattr(card, "_staging", staging)
    want = ref.slots_to_cpu(blk, [0, 1, 2, 3])
    seen = {}

    def sink(i, g):
        if i == 0:
            card.slots_to_cpu(blk, [2, 3])  # the other thread's call, while row 0 / 1 are still staging views
        seen[i] = (g.gu.clone(), g.down.clone())

    card.slots_to_cpu_into(blk, [0, 1], sink)
    for i in (0, 1):
        assert torch.equal(_b(seen[i][0]), _b(want[i].gu)) and torch.equal(_b(seen[i][1]), _b(want[i].down)), f"row {i}"
    assert len(stages) == 4  # two sets: the nested caller checked out its own
    card.slots_to_cpu(blk, [0, 1])
    assert len(stages) == 4  # released sets are reused, nothing grows per call
