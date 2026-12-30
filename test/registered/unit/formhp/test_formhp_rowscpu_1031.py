# SPDX-License-Identifier: Apache-2.0
"""formhp-rowscpu-1031: the non-NVFP4 swap-codec legs bundled as NVFP4's are (``FLLIPER_FORMHP_SWAP_FDEV_ROWS_BUNDLE``).

formhp-ggufpf-1031 bundled card slots -> CPU rows for GGUF (``_fdev_slots_direct``). The other fdev legs still copied per expert and field:
``rows_to_cpu`` (mailbox run -> CPU rows: per-expert field copies into a stack, the payload types read per row, a clone, a pageable
``.to("cpu")``; boot dkrnfawq ``up_mailbox_to_cpu_seat 0.02 GB/s``, ``down_host_to_cpu 0.01 GB/s``), ``slots_into_rows`` (card -> spare
rows through staging objects + a second host copy), ``slots_to_cpu_groups`` (a gather, two D2H and a sync per layer group), the grouped /
int4 formats' card -> CPU rows (no direct gather) and CPU rows -> card (a pageable host ``torch.stack``). Pinned here, per format (GGUF
with two type triples, AWQ g32 + zero point, GPTQ sym / act_order, int8, int4 g128 ...): the bundled legs give the bytes of the reference
converters AND of the per-expert path (Notaus 0), take no per-expert path, count their landings; the pinned staging is owned by the
calling thread (two threads landing rows of one shape never share a block; mutant: one shared block -> red). CPU tensors only (the same
code the card runs). One file, plain pytest, never -n."""

from __future__ import annotations

import copy
import os
import sys
import threading

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402
import torch  # noqa: E402

import formhp_conformance_synth_1031 as Y  # noqa: E402
from flliper.srt import expfmt as E  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

NE = Y.EXPERTS
LAYERS = Y.LAYERS
CASES = [c for c in Y.CASES if c.id != "nvfp4"]
BUNDLE = "FLLIPER_FORMHP_SWAP_FDEV_ROWS_BUNDLE"


@pytest.fixture(scope="module")
def _datas(tmp_path_factory):
    out = {}
    for c in CASES + [next(c for c in Y.CASES if c.id == "nvfp4")]:
        d = Y.Data(c)
        d.root = d.write(str(tmp_path_factory.mktemp("rowscpu_" + c.id)))
        out[c.id] = d
    return out


@pytest.fixture(params=CASES, ids=[c.id for c in CASES])
def case(request):
    return request.param


def _boot(case, data):
    from flliper.srt.layers.moe import formhp_cpu_nvfp4_avx2 as k

    os.environ.pop("FLLIPER_FORMHP_EXPERT_FORMAT", None)
    k._reset_tier_kernel_for_tests()
    return E.activate_from_checkpoint(data.root)


@pytest.fixture
def fmt(case, _datas, monkeypatch):
    from flliper.srt.expfmt.formats import gguf as fg

    monkeypatch.delenv(BUNDLE, raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_SWAP_FDEV_SLOTS_DIRECT", raising=False)
    f = _boot(case, _datas[case.id])
    yield f
    E.set_current(None)
    fg.set_boot_checkpoint(None)


@pytest.fixture
def data(case, _datas):
    return _datas[case.id]


def _arena(fmt, data, layer):
    return fmt.native_to_marlin(fmt.native_block(data.experts(layer)))


def _b(t):
    return t.detach().contiguous().cpu().reshape(-1).view(torch.uint8)


def _row_key(r):
    k = [_b(r.gu), _b(r.down), torch.tensor([float(r.sg), float(r.su), float(r.sd)])]
    if hasattr(r, "types"):  # GGUF rows carry their ggml types (and the geometry the kernels cut the bytes by)
        k.append(torch.tensor([int(x) for x in r.types] + [int(r.n_embd), int(r.n_ff)]))
    return k


def _same(a, b, msg=""):
    for x, y in zip(_row_key(a), _row_key(b)):
        assert x.shape == y.shape and torch.equal(x, y), msg


def _movers(batch=2 * NE):
    from flliper.srt.layers.moe import formhp_swap_cascade as sc

    ref = sc.ExpertLayoutMover(device="cpu", mode="cpu", batch=batch)
    card = sc.ExpertLayoutMover(device="cpu", mode="gpu", batch=batch)
    return sc, ref, card


def _need_fdev(card, fmt):
    if card.fdev is None:
        pytest.skip(f"{fmt.name}: no device converters on this mover ({card.why_cpu})")


def _blocks(fmt, data):
    return {l: _arena(fmt, data, l) for l in range(LAYERS)}


def _mailbox_run(sc, codec, blocks, items):
    """``items`` = [(layer, slot)] -> (rows [n, stride] with slot headers naming the layer, reference slot id order)."""
    stride = sc._align(sc._HDR_BYTES + codec.nbytes, sc._SLOT_ALIGN)
    rows = torch.zeros((len(items), stride), dtype=torch.uint8)
    sc.pack_rows_multi(codec, [(blocks[l], a, j) for j, (l, a) in enumerate(items)], rows)
    hdr = rows[:, :16].view(torch.int32)
    for j, (l, _a) in enumerate(items):
        hdr[j, 1] = int(l)
    return rows


def _spare(rows):
    out = []
    for r in rows:
        d = copy.copy(r)
        d.gu = torch.zeros_like(r.gu)
        d.down = torch.zeros_like(r.down)
        out.append(d)
    return out


# ---- card slots -> CPU rows: every fdev format takes the direct gather -----------------------------------------------------
def test_card_slots_to_cpu_rows_direct_for_every_format(fmt, data, monkeypatch):
    sc, ref, card = _movers(batch=2)
    _need_fdev(card, fmt)
    blocks = _blocks(fmt, data)
    monkeypatch.setattr(card, "marlin_to_cpu", lambda *a, **k: (_ for _ in ()).throw(AssertionError("per-expert path taken")))
    n = 0
    for l, blk in blocks.items():
        for ids in (list(range(NE)), [3, 0, 2]):
            want = ref.slots_to_cpu(blk, ids)
            got = card.slots_to_cpu(blk, ids)
            assert len(got) == len(ids)
            for k, (a, b) in enumerate(zip(want, got)):
                _same(a, b, f"layer {l} ids {ids} #{k}")
            n += len(ids)
    assert card.fdev_slots_direct == n
    # the Notaus: the per-payload path again, the same bytes
    monkeypatch.undo()
    monkeypatch.setenv(BUNDLE, "0")
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_FDEV_SLOTS_DIRECT", "0")
    old = card.slots_to_cpu(blocks[0], [1, 2])
    for a, b in zip(ref.slots_to_cpu(blocks[0], [1, 2]), old):
        _same(a, b, "notaus")


# ---- mailbox run -> CPU rows -----------------------------------------------------------------------------------------------
def test_rows_to_cpu_bundled_equals_reference_and_old_path(fmt, data, monkeypatch):
    sc, ref, card = _movers()
    _need_fdev(card, fmt)
    blocks = _blocks(fmt, data)
    codec = sc.MarlinPayloadCodec.from_blocks(blocks)
    # slots of both layers in an order that cuts a layered run into non-consecutive sub-runs (0 1 0 1 ...)
    items = [(0, 0), (1, 3), (0, 2), (1, 1), (0, 3)]
    rows = _mailbox_run(sc, codec, blocks, items)
    want = [ref.slots_to_cpu(blocks[l], [a])[0] for l, a in items]
    monkeypatch.setattr(card, "_fdev_marlin_to_rows", lambda *a, **k: (_ for _ in ()).throw(AssertionError("per-expert path taken")))
    got = card.rows_to_cpu(codec, rows) if codec.layered else card.rows_to_cpu(codec, rows, layer=None)
    assert len(got) == len(items)
    for k, (a, b) in enumerate(zip(want, got)):
        _same(a, b, f"bundled #{k} {items[k]}")
    # the run may also be a consecutive span of one layer
    one = _mailbox_run(sc, codec, blocks, [(1, 0), (1, 1), (1, 2)])
    for k, (a, b) in enumerate(zip([ref.slots_to_cpu(blocks[1], [s])[0] for s in (0, 1, 2)],
                                   card.rows_to_cpu(codec, one, layer=1 if not codec.layered else None))):
        _same(a, b, f"one layer #{k}")
    monkeypatch.undo()
    monkeypatch.setenv(BUNDLE, "0")
    old = card.rows_to_cpu(codec, rows)
    for k, (a, b) in enumerate(zip(want, old)):
        _same(a, b, f"old path #{k}")


def test_rows_to_cpu_counts_one_run_upload_not_one_copy_per_expert_and_field(fmt, data, monkeypatch):
    sc, _ref, card = _movers()
    _need_fdev(card, fmt)
    blocks = _blocks(fmt, data)
    codec = sc.MarlinPayloadCodec.from_blocks(blocks)
    rows = _mailbox_run(sc, codec, blocks, [(0, 0), (0, 1), (0, 2), (0, 3)])
    copies = []
    real = torch.Tensor.copy_

    def spy(self, src, *a, **k):
        copies.append(tuple(self.shape))
        return real(self, src, *a, **k)

    # the rows land through the thread's staging in the card branch: drive it on CPU tensors
    monkeypatch.setattr(sc, "_lands_from_card", lambda t: True)
    monkeypatch.setattr(torch.Tensor, "copy_", spy)
    card.rows_to_cpu(codec, rows, layer=0 if not codec.layered else None)
    monkeypatch.undo()
    # no [1, ...]-shaped destination of a per-expert field copy: every copy is a whole-batch one
    per_expert = [s for s in copies if len(s) >= 1 and s[0] == 1 and len(s) >= 2]
    assert not per_expert, per_expert[:3]
    assert card.d2h_pinned > 0 and card.d2h_calls >= 2


def test_gguf_payload_types_of_the_layer_win_over_a_wrong_slot_tt(_datas, monkeypatch):
    """formb222: a slot's tt that disagrees with its layer -> the layer's types are taken (as the per-expert path), same rows."""
    case = next(c for c in Y.CASES if c.id == "gguf")
    from flliper.srt.expfmt.formats import gguf as fg

    monkeypatch.delenv(BUNDLE, raising=False)
    f = _boot(case, _datas["gguf"])
    try:
        sc, ref, card = _movers()
        blocks = _blocks(f, _datas["gguf"])
        codec = sc.MarlinPayloadCodec.from_blocks(blocks)
        items = [(0, 0), (0, 1), (1, 2)]
        rows = _mailbox_run(sc, codec, blocks, items)
        off, nb = codec.for_layer(0).offsets["tt"]
        rows[0:2, sc._HDR_BYTES + off:sc._HDR_BYTES + off + 4].view(torch.int32).add_(1)  # the first slots' tt types are off by one
        want = [ref.slots_to_cpu(blocks[l], [a])[0] for l, a in items]
        got = card.rows_to_cpu(codec, rows)
        for k, (a, b) in enumerate(zip(want, got)):
            _same(a, b, f"#{k}")
        monkeypatch.setenv(BUNDLE, "0")
        for k, (a, b) in enumerate(zip(want, card.rows_to_cpu(codec, rows))):
            _same(a, b, f"old #{k}")
    finally:
        E.set_current(None)
        fg.set_boot_checkpoint(None)


# ---- card slots -> spare CPU rows ----------------------------------------------------------------------------------------
def test_slots_into_rows_lands_straight_in_the_spare_rows(fmt, data, monkeypatch):
    sc, ref, card = _movers(batch=2)
    _need_fdev(card, fmt)
    blocks = _blocks(fmt, data)
    groups = [(blocks[0], [0, 3]), (blocks[1], [2]), (blocks[0], [1])]
    want = [r for b, ids in groups for r in ref.slots_to_cpu(b, ids)]
    dsts = _spare(want)
    monkeypatch.setattr(card, "slots_to_cpu", lambda *a, **k: (_ for _ in ()).throw(AssertionError("staging row objects taken")))
    scs = card.slots_into_rows(groups, dsts)
    assert scs == [(float(r.sg), float(r.su), float(r.sd)) for r in want]
    for k, (a, d) in enumerate(zip(want, dsts)):
        _same(a, d, f"spare #{k}")
    monkeypatch.undo()
    monkeypatch.setenv(BUNDLE, "0")
    dsts2 = _spare(want)
    scs2 = card.slots_into_rows(groups, dsts2)
    assert scs2 == scs
    for k, (a, d) in enumerate(zip(want, dsts2)):
        _same(a, d, f"old spare #{k}")
    # a wrong count / shape is refused by name, nothing silently half written
    monkeypatch.delenv(BUNDLE)
    with pytest.raises(sc.FormhpControlError):
        card.slots_into_rows(groups, dsts[:-1])


def test_slots_into_rows_card_branch_uses_one_foreach_per_batch(fmt, data, monkeypatch):
    sc, ref, card = _movers(batch=3)
    _need_fdev(card, fmt)
    blocks = _blocks(fmt, data)
    groups = [(blocks[0], [0, 1, 2, 3])]
    want = ref.slots_to_cpu(blocks[0], [0, 1, 2, 3])
    dsts = _spare(want)
    monkeypatch.setattr(sc, "_lands_from_card", lambda t: True)
    calls = []
    real = torch._foreach_copy_

    def spy(dst, src, *a, **k):
        calls.append(len(dst))
        return real(dst, src, *a, **k)

    monkeypatch.setattr(torch, "_foreach_copy_", spy)
    card.slots_into_rows(groups, dsts)
    monkeypatch.undo()
    assert calls == [6, 2], calls  # 2 fields x (3 + 1) rows over two batches
    for k, (a, d) in enumerate(zip(want, dsts)):
        _same(a, d, f"#{k}")


# ---- the layers' groups as one landing ---------------------------------------------------------------------------------
def test_slots_to_cpu_groups_join_groups_of_one_shape_into_one_landing(fmt, data, monkeypatch):
    sc, ref, card = _movers(batch=8)
    _need_fdev(card, fmt)
    blocks = _blocks(fmt, data)
    groups = [(blocks[0], [0, 1]), (blocks[0], [3]), (blocks[1], [2]), (blocks[1], [0, 1]), (blocks[0], [2])]
    want = [r for b, ids in groups for r in ref.slots_to_cpu(b, ids)]
    lands = []
    real = card._fdev_land

    def spy(gu, dn, own, sset):
        lands.append(int(gu.shape[0]))
        return real(gu, dn, own, sset)

    monkeypatch.setattr(sc, "_lands_from_card", lambda t: True)
    monkeypatch.setattr(card, "_fdev_land", spy)
    got = card.slots_to_cpu_groups(groups)
    assert len(got) == len(want)
    for k, (a, b) in enumerate(zip(want, got)):
        _same(a, b, f"#{k}")
    shapes = {tuple(blocks[l].w2.shape[1:]) for l in blocks if hasattr(blocks[l], "w2")}
    # one row shape (every layer of a uniform model): ONE landing of all 7 experts; GGUF layers of different type triples: at most
    # one landing per run of equal shape (here the layer order 0 0 1 1 0 = three runs)
    if len(shapes) == 1:
        assert lands == [7], lands
    else:
        assert lands == [3, 3, 1], lands


def test_slots_to_cpu_groups_chunk_by_the_mover_batch(fmt, data, monkeypatch):
    sc, ref, card = _movers(batch=2)
    _need_fdev(card, fmt)
    blk = _arena(fmt, data, 0)
    groups = [(blk, [0, 1, 2]), (blk, [3])]
    want = [r for b, ids in groups for r in ref.slots_to_cpu(b, ids)]
    lands = []
    real = card._fdev_land

    def spy(gu, dn, own, sset):
        lands.append(int(gu.shape[0]))
        return real(gu, dn, own, sset)

    monkeypatch.setattr(sc, "_lands_from_card", lambda t: True)
    monkeypatch.setattr(card, "_fdev_land", spy)
    got = card.slots_to_cpu_groups(groups)
    assert lands == [2, 2], lands  # the pinned staging stays one batch big
    for k, (a, b) in enumerate(zip(want, got)):
        _same(a, b, f"#{k}")


def test_a_group_without_a_direct_form_takes_the_per_payload_path_alone(_datas, monkeypatch):
    case = next(c for c in Y.CASES if c.id == "gguf")
    from flliper.srt.expfmt.formats import gguf as fg

    monkeypatch.delenv(BUNDLE, raising=False)
    f = _boot(case, _datas["gguf"])
    try:
        sc, ref, card = _movers()
        blocks = _blocks(f, _datas["gguf"])
        import dataclasses

        tt = blocks[0].tt.clone()
        tt.view(-1)[0] += 1
        odd = dataclasses.replace(blocks[0], tt=tt)  # its slots carry other types than its own: no direct form
        groups = [(blocks[1], [0, 1]), (odd, [2]), (blocks[1], [3])]
        got = card.slots_to_cpu_groups(groups)
        assert len(got) == 4
        _same(ref.slots_to_cpu(blocks[1], [0])[0], got[0])
        _same(ref.slots_to_cpu(blocks[1], [1])[0], got[1])
        _same(ref.slots_to_cpu(blocks[1], [3])[0], got[3])
        # the single-group entry point still answers None for it (the caller's old path)
        assert card._fdev_slots_direct(odd, [0], None) is None
    finally:
        E.set_current(None)
        fg.set_boot_checkpoint(None)


# ---- CPU rows -> card stacks -----------------------------------------------------------------------------------------------
def test_rows_to_stack_without_the_host_stack_is_the_same_bytes(fmt, data):
    sc, ref, card = _movers()
    _need_fdev(card, fmt)
    blk = _arena(fmt, data, 0)
    rows = ref.slots_to_cpu(blk, list(range(NE)))
    dev = torch.device("cpu")
    gu, dn = card._stack_rows_on(dev, rows)
    assert torch.equal(_b(gu), _b(torch.stack([r.gu for r in rows]))) and torch.equal(_b(dn), _b(torch.stack([r.down for r in rows])))
    assert gu.shape[0] == NE and dn.shape[0] == NE
    odd = copy.copy(rows[1])
    odd.gu = torch.zeros(3, dtype=torch.uint8)
    with pytest.raises(sc.FormhpControlError):
        card._stack_rows_on(dev, [rows[0], odd])
    # the whole CPU -> payload conversion still gives the reference's bytes
    for s_, ((fa, _x), (fb, _y)) in enumerate(zip(ref.cpu_to_marlin(rows), card.cpu_to_marlin(rows))):
        for f in fa:
            assert torch.equal(_b(fa[f]), _b(fb[f])), f"slot {s_} {f}"


# ---- the staging: lifetime and concurrency ---------------------------------------------------------------------------------
def test_staging_sets_are_checked_out_per_call_and_the_pool_is_bounded_by_concurrent_callers():
    from flliper.srt.layers.moe import formhp_swap_cascade as sc

    mv = sc.ExpertLayoutMover(device="cpu", mode="cpu", batch=2)
    a = mv._fds_checkout()
    b = mv._fds_checkout()  # a concurrent caller: its own set
    assert a != b
    mv._fds_release(a)
    assert mv._fds_checkout() == a  # a released set is reused
    mv._fds_release(a)
    mv._fds_release(b)
    assert sorted(mv._fds_free) == sorted([a, b]) and mv._fds_n == 2


def _kv_ahead_vs_cascade(fmt, data, monkeypatch, other):
    """The KV-AHEAD copy-down (``slots_to_cpu_into`` with a sink, its own thread) and a cascade job (the other leg) on ONE mover. Both
    threads copy their batch into a staging set and reach the sync; only then does either go on (the clone / the sink) -- every
    shared buffer is overwritten by the other thread by then. Deterministic: ``_sync`` is the barrier."""
    sc, ref, card = _movers(batch=2)
    _need_fdev(card, fmt)
    blocks = _blocks(fmt, data)
    blk = blocks[0]
    codec = sc.MarlinPayloadCodec.from_blocks(blocks)
    run = _mailbox_run(sc, codec, blocks, [(0, 2), (0, 3)])
    monkeypatch.setattr(sc, "_lands_from_card", lambda t: True)
    bar = threading.Barrier(2, timeout=20)
    real_sync = sc._sync

    def sync(dev):
        real_sync(dev)
        bar.wait()

    monkeypatch.setattr(sc, "_sync", sync)
    want_k = ref.slots_to_cpu(blk, [0, 1])
    want_c = ref.slots_to_cpu(blk, [2, 3])
    got_k, got_c, errs = {}, {}, []

    def kv_ahead():
        try:
            card.slots_to_cpu_into(blk, [0, 1], lambda i, g: got_k.__setitem__(i, [t.clone() for t in _row_key(g)]))
        except BaseException as exc:  # noqa: BLE001
            errs.append(exc)

    def cascade():
        try:
            if other == "slots_to_cpu_groups":
                rows = card.slots_to_cpu_groups([(blk, [2, 3])])
            elif other == "slots_to_cpu":
                rows = card.slots_to_cpu(blk, [2, 3])
            else:
                rows = card.rows_to_cpu(codec, run)
            for i, g in enumerate(rows):
                got_c[i] = [t.clone() for t in _row_key(g)]
        except BaseException as exc:  # noqa: BLE001
            errs.append(exc)

    ts = [threading.Thread(target=kv_ahead), threading.Thread(target=cascade)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert not errs, errs
    for i in range(2):
        assert all(torch.equal(x, y) for x, y in zip(got_k[i], _row_key(want_k[i]))), f"KV-AHEAD row {i}"
        assert all(torch.equal(x, y) for x, y in zip(got_c[i], _row_key(want_c[i]))), f"cascade row {i}"
    assert card._fds_n == 2 and len(card._fds_free) == 2  # one set per concurrent caller, all returned


@pytest.mark.parametrize("other", ["slots_to_cpu_groups", "slots_to_cpu", "rows_to_cpu"])
def test_kv_ahead_thread_beside_a_cascade_job_never_shares_a_staging_block(fmt, data, monkeypatch, other):
    _kv_ahead_vs_cascade(fmt, data, monkeypatch, other)


def test_returned_rows_survive_the_next_landing_of_the_same_thread(fmt, data, monkeypatch):
    sc, ref, card = _movers(batch=2)
    _need_fdev(card, fmt)
    blk = _arena(fmt, data, 0)
    monkeypatch.setattr(sc, "_lands_from_card", lambda t: True)
    first = card.slots_to_cpu_groups([(blk, [0, 1])])
    snap = [[t.clone() for t in _row_key(r)] for r in first]
    card.slots_to_cpu_groups([(blk, [2, 3])])
    for r, s in zip(first, snap):
        assert all(torch.equal(x, y) for x, y in zip(_row_key(r), s))


# ---- NVFP4 stays on its path ----------------------------------------------------------------------------------------------
def test_nvfp4_takes_none_of_the_fdev_legs(_datas, monkeypatch):
    from flliper.srt.expfmt.formats import gguf as fg
    from flliper.srt.layers.moe import formhp_swap_cascade as sc

    case = next(c for c in Y.CASES if c.id == "nvfp4")
    f = _boot(case, _datas["nvfp4"])
    try:
        card = sc.ExpertLayoutMover(device="cpu", mode="gpu", batch=4)
        assert card.fdev is None and f.gpu_layout_kernels
        for name in ("_fdev_direct_groups", "_fdev_rows_to_cpu", "_fdev_slots_into_rows", "_fdev_stack_to_rows"):
            monkeypatch.setattr(card, name, lambda *a, _n=name, **k: (_ for _ in ()).throw(AssertionError(f"{_n} taken by NVFP4")))
        blk = _arena(f, _datas["nvfp4"], 0)
        got = card.slots_to_cpu(blk, [0, 1])
        assert len(got) == 2
    finally:
        E.set_current(None)
        fg.set_boot_checkpoint(None)
