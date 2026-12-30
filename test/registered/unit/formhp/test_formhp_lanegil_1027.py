"""formhp-lanegil-1027 -- the swap run copies with ONE GIL hand-over per call, CPU only.

formb111 bs6 (bfd0ecd62b): scheduler offcpu 16.6 ms per 58.1-ms round (best boot 5e3fb5873b: 5.7 of 48.2) while the
swap threads ran 56 ms CPU per round; the old run gather / scatter made ~35-45 GIL-releasing torch calls per (seat, layer)
run plus an ``as_tensor(list, device=cuda)`` stream sync. These tests pin the replacement:

* ``pack_rows_multi`` / ``scatter_rows_multi`` / ``pack_fields_rows`` are bit-identical to the kept legacy paths (fp8 and
  bf16 fields, sidecar None / float32, NaN exact keeps the sidecar, finite replaces it, many layers in one call);
* the number of GIL-releasing torch calls of one call does not grow with the layers it spans and is far below the legacy
  count (TorchFunctionMode census; plain indexing keeps the GIL and is not counted);
* the BAR1 / mailbox callers (``put_runs``, ``put_block_runs``, ``land_run``, the peer's LAND ``_copy_in``) move the same
  bytes as before.
"""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import math

import pytest
import torch
from torch.overrides import TorchFunctionMode

from flliper.srt.layers.moe import formhp_swap_cascade as sc
from flliper.srt.layers.quantization import nvfp4_expert_layouts as nl
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

E = 6


def _block(seed: int, sidecar: str = "f32") -> nl.MarlinExpertBlock:
    g = torch.Generator().manual_seed(seed)

    def ri(*shape):
        return torch.randint(-2**31, 2**31 - 1, shape, generator=g, dtype=torch.int32)

    def f8(*shape):
        return torch.randint(0, 255, shape, generator=g, dtype=torch.uint8).view(torch.float8_e4m3fn)

    gs13 = torch.randn((E, 1), generator=g).to(torch.bfloat16)
    gs2 = torch.randn((E, 1), generator=g).to(torch.bfloat16)
    s13 = s2 = None
    if sidecar == "f32":
        s13, s2 = torch.randn(E, generator=g), torch.randn(E, generator=g)
    elif sidecar == "f32col":
        s13, s2 = torch.randn((E, 1), generator=g), torch.randn((E, 1), generator=g)
    return nl.MarlinExpertBlock(ri(E, 2, 24), ri(E, 3, 8), f8(E, 2, 12), f8(E, 3, 5), gs13, gs2, s13, s2)


def _clone(b):
    return nl.MarlinExpertBlock(*[None if t is None else t.clone() for t in
                                  (b.w13, b.w2, b.s13, b.s2, b.gs13, b.gs2, b.gs13_f32, b.gs2_f32)])


def _same_block(a, b):
    for f in sc.MARLIN_FIELDS + ("gs13_f32", "gs2_f32"):
        x, y = getattr(a, f), getattr(b, f)
        if x is None or y is None:
            assert x is None and y is None, f
            continue
        assert torch.equal(x.contiguous().view(torch.uint8), y.contiguous().view(torch.uint8)), f


def _codec():
    return sc.MarlinPayloadCodec.from_block(_block(0))


def _rows(codec, n, fill=0):
    st = sc._align(sc._HDR_BYTES + codec.nbytes, sc._SLOT_ALIGN)
    return torch.full((n, st), fill, dtype=torch.uint8)


class _Census(TorchFunctionMode):
    """GIL-releasing torch calls: everything but plain indexing and attribute / property reads."""

    KEEP = {"__getitem__", "__get__", "dim", "is_contiguous", "size", "numel", "element_size", "data_ptr", "is_pinned",
            "__len__", "__index__", "__int__", "__float__", "__bool__", "__iter__", "__eq__", "__hash__", "__format__",
            "__repr__",
            # formhp-cppswap-1027: the C++ engine's plan builder reads strides and the host rows' numpy view -- metadata reads
            # (THPVariable_stride / tensor_to_numpy hold the GIL, no dispatch), like data_ptr / size above
            "stride", "numpy"}

    def __init__(self):
        super().__init__()
        self.n = 0
        self.names = {}

    def __torch_function__(self, func, types, args=(), kwargs=None):
        name = getattr(func, "__name__", str(func))
        if name not in self.KEEP:
            self.n += 1
            self.names[name] = self.names.get(name, 0) + 1
        return func(*args, **(kwargs or {}))


def _items(blocks, per_layer):
    out, j = [], 0
    for l, b in enumerate(blocks):
        for a in per_layer[l]:
            out.append((b, a, j))
            j += 1
    return out


@pytest.mark.parametrize("sidecar", ["f32", "none", "f32col"])
def test_pack_multi_equals_legacy(sidecar):
    codec = _codec()
    blocks = [_block(10 + l, sidecar if l % 2 == 0 else "f32") for l in range(5)]
    per_layer = [[3, 0], [5], [1, 2, 4], [0], [5, 3]]
    items = _items(blocks, per_layer)
    new, old = _rows(codec, len(items)), _rows(codec, len(items))
    sc.pack_rows_multi(codec, items, new)
    j = 0
    for l, b in enumerate(blocks):
        n = len(per_layer[l])
        sc._pack_block_rows_legacy(codec, b, per_layer[l], old[j:j + n])
        j += n
    assert torch.equal(new, old)
    one, oneo = _rows(codec, 2), _rows(codec, 2)
    sc.pack_block_rows(codec, blocks[0], [3, 0], one)
    sc._pack_block_rows_legacy(codec, blocks[0], [3, 0], oneo)
    assert torch.equal(one, oneo)


@pytest.mark.parametrize("sidecar", ["f32", "none", "f32col"])
def test_scatter_multi_equals_legacy_nan_rule(sidecar):
    codec = _codec()
    src = [_block(40 + l, "f32") for l in range(4)]
    per_layer = [[1, 4], [0], [2, 3, 5], [5]]
    items_src = _items(src, per_layer)
    rows = _rows(codec, len(items_src))
    sc._pack_block_rows_legacy(codec, src[0], per_layer[0], rows[0:2])
    sc.pack_rows_multi(codec, items_src, rows)
    ex = sc.exact_view(codec, rows, sc._HDR_BYTES)
    ex[0, 0] = float("nan")  # NaN keeps the sidecar value
    ex[2, 1] = float("nan")
    ex[3, 0] = float("inf")  # not finite: keeps too
    dst_new = [_block(70 + l, sidecar) for l in range(4)]
    dst_old = [_clone(b) for b in dst_new]
    sc.scatter_rows_multi(codec, [(dst_new[l], a, j) for (b, a, j), l in
                                  zip(items_src, [l for l, p in enumerate(per_layer) for _ in p])], rows)
    j = 0
    for l, b in enumerate(dst_old):
        n = len(per_layer[l])
        sc._scatter_rows_to_block_legacy(codec, b, per_layer[l], rows[j:j + n])
        j += n
    for a, b in zip(dst_new, dst_old):
        _same_block(a, b)
    if sidecar == "f32":  # the rule itself, not only the equality
        assert dst_new[0].gs13_f32[1].item() == pytest.approx(dst_old[0].gs13_f32[1].item())
        assert math.isfinite(float(dst_new[1].gs13_f32[0]))


def test_scatter_single_and_reordered_rows():
    codec = _codec()
    src = _block(5)
    rows = _rows(codec, 4)
    sc.pack_block_rows(codec, src, [0, 1, 2, 3], rows)
    a, b = _block(6), _block(6)
    sc.scatter_rows_multi(codec, [(a, 5, 2), (a, 0, 0)], rows)  # a pick of rows (``_land_inner``)
    sc._scatter_rows_to_block_legacy(codec, b, [5, 0], rows[[2, 0]])
    _same_block(a, b)
    c, d = _block(8), _block(8)
    sc.scatter_rows_to_block(codec, c, [3, 1], rows[1:3])
    sc._scatter_rows_to_block_legacy(codec, d, [3, 1], rows[1:3])
    _same_block(c, d)


def test_pack_fields_rows_equals_legacy():
    codec = _codec()
    b = _block(9)
    n = 4
    fields = {f: getattr(b, f)[:n].clone() for f in sc.MARLIN_FIELDS}
    exact = torch.tensor([[1.5, float("nan")], [2.0, 3.0], [float("inf"), -1.0], [0.25, 0.5]])
    new, old = _rows(codec, n), _rows(codec, n)
    sc.pack_fields_rows(codec, fields, exact, new)
    sc._pack_fields_rows_legacy(codec, fields, exact, old)
    assert torch.equal(new, old)
    new2, old2 = _rows(codec, n), _rows(codec, n)  # flat exact [2n]
    sc.pack_fields_rows(codec, fields, exact.reshape(-1).to(torch.float64), new2)
    sc._pack_fields_rows_legacy(codec, fields, exact.reshape(-1).to(torch.float64), old2)
    assert torch.equal(new2, old2)
    with pytest.raises(sc.FormhpControlError):
        bad = dict(fields)
        bad["w13"] = bad["w13"].to(torch.float32)
        sc.pack_fields_rows(codec, bad, exact, _rows(codec, n))


def test_strided_block_falls_back_to_legacy():
    codec = _codec()
    b = _block(11)
    wide = torch.zeros((E, 2, 48), dtype=torch.int32)
    wide[:, :, ::2] = b.w13
    b.w13 = wide[:, :, ::2]  # non-contiguous arena
    assert not b.w13.is_contiguous()
    new, old = _rows(codec, 2), _rows(codec, 2)
    sc.pack_block_rows(codec, b, [4, 1], new)
    sc._pack_block_rows_legacy(codec, b, [4, 1], old)
    assert torch.equal(new, old)


def _census(fn):
    with _Census() as c:
        fn()
    return c.n


def test_gil_calls_constant_in_layers_and_below_legacy():
    codec = _codec()
    for sidecar in ("f32", "none"):
        res = {}
        for L in (1, 30):
            blocks = [_block(100 + l, sidecar) for l in range(L)]
            per_layer = [[l % E, (l + 2) % E] for l in range(L)]
            items = _items(blocks, per_layer)
            rows = _rows(codec, len(items))
            new = _census(lambda: sc.pack_rows_multi(codec, items, rows))

            def legacy():
                j = 0
                for l, b in enumerate(blocks):
                    sc._pack_block_rows_legacy(codec, b, per_layer[l], rows[j:j + 2])
                    j += 2

            old = _census(legacy)
            dst = [_block(200 + l, sidecar) for l in range(L)]
            snew = _census(lambda: sc.scatter_rows_multi(codec, [(dst[i // 2], a, i) for i, (_b, a, _j) in
                                                                   enumerate(items)], rows))

            def slegacy():
                j = 0
                for l, b in enumerate(dst):
                    sc._scatter_rows_to_block_legacy(codec, b, per_layer[l], rows[j:j + 2])
                    j += 2

            sold = _census(slegacy)
            res[L] = (new, old, snew, sold)
        n1, o1, s1, so1 = res[1]
        n30, o30, s30, so30 = res[30]
        assert n1 == n30, res  # one call per chunk, whatever the layer count
        assert s1 == s30, res
        assert n1 <= 20 and s1 <= 20, res
        assert o30 >= 30 * 15 and so30 >= 30 * 15, res  # the legacy path: per layer run
        assert n30 * 20 < o30 and s30 * 20 < so30, res


def test_bar1_put_runs_land_run_and_copy_in_bytes():
    codec = _codec()
    host = {l: _block(300 + l) for l in range(4)}
    bar = sc.SwapBar1Lanes.in_process(codec, slots=8, n_seats=2)
    items = [(0, 2, 7, 1), (1, 0, 3, 4), (2, 0, 9, 0), (3, 3, 1, 5), (4, 1, 2, 2)]
    moved = bar.put_runs(1, job=17, items=items, blocks=host)
    assert moved == len(items) * bar.stride
    own = bar.rows(1, sc.DOWN, 0, len(items))
    ref = _rows(codec, len(items))
    for j, (_k, l, _e, a) in enumerate(items):
        sc._pack_block_rows_legacy(codec, host[l], [a], ref[j:j + 1])
    assert torch.equal(own[:, sc._HDR_BYTES:], ref[:, sc._HDR_BYTES:])
    hdr = own[:, :16].contiguous().view(torch.int32).reshape(-1, 4).tolist()
    assert hdr == [[17, l, e, 1] for _k, l, e, _a in items]
    # land_run reads those slots back (as if they were UP slots of a peer) into a 5090 block of layer 0
    up = bar.rows(1, sc.UP, 0, 2)
    up.copy_(own[1:3])
    dst, ref_dst = _block(400), _block(400)
    bar.land_run(1, [0, 1], 17, 0, [3, 9], dst, [5, 2])
    sc._scatter_rows_to_block_legacy(codec, ref_dst, [5, 2], own[1:3].clone())
    _same_block(dst, ref_dst)
    with pytest.raises(sc.FormhpControlError):
        bar.land_run(1, [0, 1], 18, 0, [3, 9], _block(401), [5, 2])  # wrong job in the header


def test_mailbox_put_block_runs_bytes():
    codec = _codec()
    host = {l: _block(500 + l) for l in range(3)}
    mb = sc.SwapMailbox(torch.zeros(sc.SwapMailbox.bytes_needed(codec, 8), dtype=torch.uint8), codec, 8)
    items = [(2, 0, 4, 1), (3, 2, 5, 3), (4, 1, 0, 0), (5, 1, 2, 5)]
    mb.put_block_runs(0, sc.DOWN, 9, items, host)
    rows = mb.rows(0, sc.DOWN, 2, 4)
    ref = _rows(codec, 4)
    for j, (_k, l, _e, a) in enumerate(items):
        sc._pack_block_rows_legacy(codec, host[l], [a], ref[j:j + 1])
    assert torch.equal(rows[:, sc._HDR_BYTES:sc._HDR_BYTES + codec.nbytes],
                       ref[:, sc._HDR_BYTES:sc._HDR_BYTES + codec.nbytes])


# -- the direct paths (no device staging: the 3080 peers' normal PREPARE path, formb113 prepare direct=46 staged=0) --------
@pytest.mark.parametrize("sidecar", ["f32", "none", "f32col"])
def test_pack_direct_multi_equals_legacy(sidecar):
    codec = _codec()
    blocks = [_block(600 + l, sidecar if l else "f32") for l in range(4)]
    per_layer = [[2, 5], [0], [4, 1, 3], [5]]
    items = _items(blocks, per_layer)
    new, old = _rows(codec, len(items), fill=7), _rows(codec, len(items), fill=7)
    nb_new = sc.pack_rows_direct_multi(codec, items, new)
    nb_old, j = 0, 0
    for l, b in enumerate(blocks):
        n = len(per_layer[l])
        nb_old += sc._pack_block_rows_direct_legacy(codec, b, per_layer[l], old[j:j + n])
        j += n
    assert nb_new == nb_old
    assert torch.equal(new, old)
    one, oneo = _rows(codec, 2, 9), _rows(codec, 2, 9)
    assert sc.pack_block_rows_direct(codec, blocks[1], [0, 3], one) == \
        sc._pack_block_rows_direct_legacy(codec, blocks[1], [0, 3], oneo)
    assert torch.equal(one, oneo)


def test_pack_fields_direct_equals_legacy():
    codec = _codec()
    b = _block(700)
    fields = {f: getattr(b, f)[1:5].clone() for f in sc.MARLIN_FIELDS}
    exact = torch.tensor([[1.0, float("nan")], [2.0, 3.0], [4.0, 5.0], [float("inf"), 6.0]])
    new, old = _rows(codec, 4, 3), _rows(codec, 4, 3)
    assert sc.pack_fields_rows_direct(codec, fields, exact, new) == \
        sc._pack_fields_rows_direct_legacy(codec, fields, exact, old)
    assert torch.equal(new, old)


@pytest.mark.parametrize("sidecar", ["f32", "none", "f32col"])
def test_land_direct_multi_equals_legacy_nan_rule(sidecar):
    codec = _codec()
    src = _block(800)
    rows = _rows(codec, 5)
    sc.pack_block_rows(codec, src, [0, 1, 2, 3, 4], rows)
    ex = sc.exact_view(codec, rows, sc._HDR_BYTES)
    ex[1, 0] = float("nan")
    ex[3, 1] = float("-inf")
    dst = [_block(810 + l, sidecar) for l in range(2)]
    ref = [_clone(b) for b in dst]
    items = [(dst[0], 4, 0), (dst[1], 2, 1), (dst[0], 1, 2), (dst[1], 5, 3), (dst[0], 0, 4)]
    nb = sc.land_rows_direct_multi(codec, items, rows)
    nb_old = 0
    for b, a, j in [(ref[0], 4, 0), (ref[1], 2, 1), (ref[0], 1, 2), (ref[1], 5, 3), (ref[0], 0, 4)]:
        nb_old += sc._land_rows_direct_legacy(codec, b, [a], rows[j:j + 1])
    assert nb == nb_old
    for a, b in zip(dst, ref):
        _same_block(a, b)


def test_direct_gil_calls_constant_in_layers():
    codec = _codec()
    res = {}
    for L in (1, 30):
        blocks = [_block(900 + l) for l in range(L)]
        items = [(b, (l + j) % E, 2 * l + j) for l, b in enumerate(blocks) for j in range(2)]
        rows = _rows(codec, len(items))
        new = _census(lambda: sc.pack_rows_direct_multi(codec, items, rows))
        land = _census(lambda: sc.land_rows_direct_multi(codec, items, rows))

        def legacy():
            for l, b in enumerate(blocks):
                sc._pack_block_rows_direct_legacy(codec, b, [l % E, (l + 1) % E], rows[2 * l:2 * l + 2])

        res[L] = (new, land, _census(legacy))
    assert res[1][0] == res[30][0] and res[1][1] == res[30][1], res
    assert res[30][0] * 20 < res[30][2], res
