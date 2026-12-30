# SPDX-License-Identifier: Apache-2.0
"""v100-1224 (FLLIPER_FORMHP_KVS_MANY): a decode round's K/V cells found on many blocks and stored in one launch (layers/moe/formhp_csrc/formhp_kvstream_many.cuh, after Basalt v0.10.0's
``resolve_part``).

A wrong hit would be silent, so the cells themselves are compared, not an attention's output. First the kernels' own source with its blocks REALLY beside each other
(cuda_block_sim/kv_cells_sim.cpp: a process a block, in the order the dice choose; selections and checks from Basalt's kv_stream_parity.cpp), on a pool several sessions share: a block that comes
late, a common beginning, the card's pages just full, a session that ends inside the round while another stream already writes its rows. Planted faults have to show. Then the Python side."""
from __future__ import annotations

import os
import shutil
import subprocess

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")

import pytest
import torch

from flliper.srt import formhp_kvint8 as ki
from flliper.srt import formhp_kvstream as ks
from flliper.srt.layers.moe import formhp_zc

HERE = os.path.dirname(os.path.abspath(__file__))
CSRC = formhp_zc.CSRC_DIR
has_gxx = pytest.mark.skipif(shutil.which("g++") is None, reason="no g++")


# ------------------------------------------------------------------------------------------------------------------------------------ the blocks beside each other
def bench(d, swap=()):
    src = open(os.path.join(CSRC, "formhp_kvstream_many.cuh"), encoding="utf-8").read()
    for a, b in swap:
        assert src.count(a) == 1, (src.count(a), a)
        src = src.replace(a, b)
    with open(os.path.join(d, "formhp_kvstream_many.cuh"), "w", encoding="utf-8") as f:
        f.write(src)
    exe = os.path.join(d, "kv_cells_sim")
    subprocess.run(["g++", "-std=c++20", "-O2", "-w", f"-I{d}", f"-I{os.path.join(HERE, 'cuda_block_sim')}", f"-I{CSRC}", "-o", exe, os.path.join(HERE, "cuda_block_sim", "kv_cells_sim.cpp")],
                   check=True, timeout=300)
    return exe


def go(exe, seed, resident, calls, what, patience=20):
    r = subprocess.run([exe, str(seed), str(resident), str(calls), what], capture_output=True, text=True, timeout=900, env={**os.environ, "SIM_PATIENCE": str(patience)})
    return r.returncode, (r.stdout + r.stderr)[-1500:]


@pytest.fixture(scope="module")
def exe(tmp_path_factory):
    return bench(str(tmp_path_factory.mktemp("cells")))


#: what is asked at every call; "all" = everything by turns
HARD = ["all", "full", "over", "live", "drop", "end", "rows", "old", "flood"]


@has_gxx
@pytest.mark.parametrize("what", HARD)
@pytest.mark.parametrize("resident", [1, 5, 40])
def test_every_selected_cell_is_its_rows(exe, what, resident):
    """``resident`` 1: a block after the other (nobody may wait for one that is not on the card); 40: all of them at once."""
    rc, out = go(exe, 11 * resident + HARD.index(what), resident, 26 if what == "all" else 10, what)
    assert rc == 0, out
    n = {k: int(v) for v, k in __import__("re").findall(r"(\d+) (selected cells|on the card|misses|own rows|sessions ended|calls that take every page|beyond them|maps dropped|rounds with)", out)}
    assert n["selected cells"] > 5000 and n["on the card"] > 5000 and n["misses"] > 200, out
    want = {"full": "calls that take every page", "over": "beyond them", "drop": "maps dropped", "end": "sessions ended", "all": "sessions ended"}.get(what)
    assert want is None or n[want] >= 3, (want, out)
    assert n["rounds with"] >= 3, out                                      # two sessions with a common beginning in one call


#: (what is broken, the source's words, what stands there instead, the case that must show it)
FAULTS = {
    "the others do not wait for the drain": ("            while (*(volatile int32_t*) (m.ctl + kCtlGo) != epoch) { FORMHP_LOOK(); }\n", "", "all"),
    "told before the last entries were read": ("if (threadIdx.x == 0 && !s_flag && base + RT >= n_ent) {", "if (threadIdx.x == 0 && !s_flag) {", "flood"),
    "the last but one block sums up": ("== (int) gridDim.x - 1;", "== (int) gridDim.x - 2;", "all"),
    "missing blocks counted on": ("        m.ctl[kCtlMiss] = 0;\n", "", "all"),
    "used pages counted on": ("        m.ctl[kCtlSet] = 0;\n", "", "all"),
    "tickets run on": ("        m.ctl[kCtlTicket] = 0;", "        ;", "all"),
    "old bytes of a row somebody has written since": ("at >= 0 && s_seen[at] == 1 ?", "at >= 0 ?", "end"),
    "another own row's bytes": ("(long long) at * rbytes)[w]", "(long long) (at ? at - 1 : at + 1) * rbytes)[w]", "all"),
    "own rows not refreshed": ("items = nref * 2 * words;", "items = 0 * nref * words;", "all"),
    "V from the place of K": ("(a ? own.src[1] : own.src[0])", "own.src[0]", "all"),
    "a claim beyond the pages stays": ("            else m.page_table[b] = -1;                                // more distinct", "            else ;                                // more distinct", "over"),
    "a page of this call is taken away": ("        const bool mine = __ldcg(&m.slot_stamp[j]) == epoch;\n", "        const bool mine = false;\n", "full"),
    "the block that lost its page still names it": ("            m.page_table[old] = -1;\n", "", "all"),
    "cells behind a row's end": ("row = row >= 0 && row < len ?", "row = row >= 0 ?", "all"),
    "a page used by two rows counted twice": ("if (m.slot_stamp[s] != epoch && atomicExch(&m.slot_stamp[s], epoch) != epoch)", "if (atomicExch(&m.slot_stamp[s], epoch) != epoch + 1)", "all"),
    "neighbours of one block looked up each": ("        if (left >= 0 && (left >> kCellShift) == b) continue;", "        if (left < -9) continue;", "all"),
    "a row outside the pool": ("        if (b >= m.n_blocks) { ++bad; continue; }", "        if (b >= m.n_blocks) { continue; }", "all"),
    "an eviction passed over": ("                } else if (sl >= 0) {\n                    m.slot_block[sl] = -1;", "                } else if (sl < -9) {\n                    m.slot_block[sl] = -1;", "all"),
    "a dropped map kept": ("            m.page_table[i] = -1;\n            if (was >= 0", "            if (was >= 0", "drop"),
    "the store tells nobody": ("        if (threadIdx.x == 0 && ok) ring_push(m, (int32_t) (row + 1));\n        __syncthreads();\n    }\n}\n\n}  // namespace", "    }\n}\n\n}  // namespace", "all"),
    "the store's scale is one value's": ("            for (int o = 8; o > 0; o >>= 1) {\n                const float y", "            for (int o = 0; o > 0; o >>= 1) {\n                const float y", "all"),
    "the store reads the heads without their gap": ("+ h * head_step + (g", "+ h * c.head_dim + (g", "all"),
}


@has_gxx
@pytest.mark.parametrize("fault", FAULTS)
def test_planted_faults_show(tmp_path, fault):
    a, b, what = FAULTS[fault]
    broken, seen = bench(str(tmp_path), [(a, b)]), []
    for seed in range(1, 6):
        rc, out = go(broken, seed, 12, 24, what, patience=3)
        seen.append((rc, out[-300:]))
        if rc:
            return
    raise AssertionError((fault, seen))


# ------------------------------------------------------------------------------------------------------------------------------------ the stream, the pool, the reader
H, D, GEO = 2, 256, ki.geometry(2, 256)


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    from flliper.test.triton_interpret import interpreted_kernels

    monkeypatch.setattr(ks, "_MANY_OFF", [None])
    with interpreted_kernels():
        yield
    ks._reset_for_tests()


def many(monkeypatch, on):
    monkeypatch.setenv("FLLIPER_FORMHP_KVS_MANY", "1" if on else "0")
    assert ks.many_on() == on


def cells(n, seed, wide=False):
    """K and V as a layer hands them over: views of a wider tensor when ``wide``, some large, some zero groups."""
    g = torch.Generator().manual_seed(seed)
    x = torch.randn((2, n, H, D + (16 if wide else 0)), generator=g)
    x[:, ::3, :, :64] *= 40.0
    x[:, 1::4, 1, 64:128] = 0.0
    return tuple(t[..., :D] for t in x.to(torch.bfloat16))


def same(a, b):
    """Packed cells but for a rounding step of a code or a scale."""
    a, b = a.reshape(-1, GEO.row_bytes), b.reshape(-1, GEO.row_bytes)
    codes = (a[:, : H * D].view(torch.int8).int() - b[:, : H * D].view(torch.int8).int()).abs().max()
    scales = (a[:, H * D:].contiguous().view(torch.int16).int() - b[:, H * D:].contiguous().view(torch.int16).int()).abs().max()
    return int(codes) <= 1 and int(scales) <= 1


def stream(slots=1100, rows=1200 * 4, seed=1):
    g = torch.Generator().manual_seed(seed)
    host = [torch.randint(0, 251, (rows, GEO.row_bytes), dtype=torch.uint8, generator=g) for _ in range(2)]
    return ks.LayerStream(*host, *(torch.zeros(slots * 4, GEO.row_bytes, dtype=torch.uint8) for _ in range(2)), slots), host


@pytest.mark.parametrize("wide,dtype", [(False, torch.int64), (True, torch.int32)])
def test_the_one_store_does_what_the_quantiser_and_the_append_did(wide, dtype):
    rows = 1200 * 4
    loc = torch.tensor([5, 4000, 77, -1, 4799, rows + 9, 1023, 0], dtype=dtype)               # one nobody has, one outside the pool, the padding row
    k, v = cells(8, 3, wide)
    (new, host_n), (old, host_o) = stream(), stream()
    kb, vb = new.store(loc, k, v, GEO)
    old.append(loc, *(ki.pack_rows(t, H, D).reshape(8, -1) for t in (k, v)))
    ok = (loc >= 0) & (loc < rows)
    for got, a, b, x in ((kb, host_n[0], host_o[0], k), (vb, host_n[1], host_o[1], v)):
        assert same(a[loc[ok].long()], b[loc[ok].long()]) and torch.equal(got[ok], a[loc[ok].long()]) and same(got, ki.quantize_rows(x))
        rest = torch.ones(rows, dtype=torch.bool); rest[loc[ok].long()] = False
        assert torch.equal(a[rest], b[rest]), "a cell nobody named was written"
    n, o = new.counters(), old.counters()
    assert {x: n[x] for x in ("append_oob", "oob_row", "oob_t")} == {x: o[x] for x in ("append_oob", "oob_row", "oob_t")} and n["append_oob"] == 1
    tail = lambda s: int(s.ctl[16:18].contiguous().view(torch.int64)[0])  # noqa: E731
    assert tail(new) == tail(old) == int(ok.sum()) and sorted(new.ring[: tail(new)].tolist()) == sorted(old.ring[: tail(old)].tolist())


@pytest.mark.parametrize("heads,dim,align", [(1, 256, 16), (2, 128, 16), (4, 256, 1)])
def test_the_one_store_with_other_cells(heads, dim, align):
    """The Mistral's cell (one head, a row padded to 272 bytes) keeps two of a half's four warps idle; four heads take two turns."""
    g = ki.geometry(heads, dim, align)
    host = [torch.full((1200 * 4, g.row_bytes), 7, dtype=torch.uint8) for _ in range(2)]
    s = ks.LayerStream(*host, *(torch.zeros(1100 * 4, g.row_bytes, dtype=torch.uint8) for _ in range(2)), 1100)
    x = torch.randn((2, 3, heads, dim), generator=torch.Generator().manual_seed(4)).to(torch.bfloat16)
    loc = torch.tensor([9, 100, 4000])
    kb, vb = s.store(loc, x[0], x[1], g)
    for got, h, one in ((kb, host[0], x[0]), (vb, host[1], x[1])):
        want, n = ki.quantize_rows(one, align).reshape(3, -1), heads * dim
        assert torch.equal(h[loc], got) and int((got[:, :n].view(torch.int8).int() - want[:, :n].view(torch.int8).int()).abs().max()) <= 1
        words = 2 * heads * g.groups
        assert int((got[:, n: n + words].contiguous().view(torch.int16).int() - want[:, n: n + words].contiguous().view(torch.int16).int()).abs().max()) <= 1
        assert not bool(got[:, n + words:].any()), "the pad is zero"


def test_what_the_one_store_does_not_take():
    s, _ = stream()
    loc = torch.arange(4)
    k, v = cells(4, 1)
    assert s.store(loc, k.float(), v.float(), GEO) is None and s.store(loc, k.transpose(1, 2), v.transpose(1, 2), GEO) is None
    assert s.store(loc[:2], k, v, GEO) is None and s.store(loc, k, v, ki.geometry(2, 128)) is None and s.store(loc, k[..., ::2], v[..., ::2], GEO) is None
    one = ks.LayerStream(*(torch.zeros(1200 * 4, 80, dtype=torch.uint8) for _ in range(2)), *(torch.zeros(1100 * 4, 80, dtype=torch.uint8) for _ in range(2)), 1100)
    assert one.store(loc, k[:, :1, :64].contiguous(), v[:, :1, :64].contiguous(), ki.geometry(1, 64, 16)) is None, "one group: half a warp"
    assert s.store(loc[:0], k[:0], v[:0], GEO) is None and s.counters()["append_oob"] == 0 and int(s.ring.abs().sum()) == 0


def selection(seed, n_q=9, cap=700, n=3000, lines=3):
    g = torch.Generator().manual_seed(seed)
    r2t = torch.zeros((lines, n), dtype=torch.int32)
    pages = torch.randperm(1200 * 4 // 64, generator=g)
    at = (pages.unsqueeze(1) * 64 + torch.arange(64)).reshape(-1).int()
    r2t[0, :1600], r2t[1, :900], r2t[1, 900:1500], r2t[2, :1000] = at[:1600], at[:900], at[1600:2200], at[2200:3200]     # lines 0 and 1 begin alike
    lens = torch.tensor([1600, 1599, 1500, 1498, 1000, 0, 1600, 3, 999][:n_q], dtype=torch.int64)
    req = torch.tensor([0, 0, 1, 1, 2, 2, 0, 1, 2][:n_q], dtype=torch.int32)
    top = torch.full((n_q, cap), -1, dtype=torch.int32)
    for q in range(n_q):
        ln = int(lens[q]) or 500
        b = torch.randperm(ln // 4 + 1, generator=g)[: cap // 4 - 3].sort().values
        p = torch.cat(((b.unsqueeze(1) * 4 + torch.arange(4)).reshape(-1), torch.arange(ln, ln + 5)))[:cap]                   # some lie behind the row's end
        top[q, : len(p)] = p.int()
    return top, lens, req, r2t


def test_positions_find_what_rows_found():
    from flliper.srt.layers.attention.qsa.rows_resolve import qsa_rows_resolve

    (new, host), (old, _) = stream(), stream()
    for turn in range(4):
        top, lens, req, r2t = selection(turn)
        if turn == 2:                                                                          # both forms on ONE map, by turns
            rows, _ = qsa_rows_resolve(top, torch.arange(len(lens), dtype=torch.int32), lens, req, r2t)
            new.resolve(rows, translate=False, one_block=True)
            old.resolve_lanes(top, lens, req, r2t)
        else:
            new.resolve_lanes(top, lens, req, r2t)
            rows, _ = qsa_rows_resolve(top, torch.arange(len(lens), dtype=torch.int32), lens, req, r2t)
            old.resolve(rows, translate=False, one_block=True)
        live = (top >= 0) & (top < lens.unsqueeze(1))
        want = torch.gather(r2t[req.long()], 1, top.clamp(0, r2t.shape[1] - 1).long())[live].long()
        assert sorted(want.unique().tolist()) == sorted(rows[rows >= 0].unique().tolist())
        for s in (new, old):
            page = s.page_table[want // 4].long()
            assert int(page.min()) >= 0 and s.consistent()
            assert torch.equal(s.arena_k[page * 4 + want % 4], host[0][want]) and torch.equal(s.arena_v[page * 4 + want % 4], host[1][want])
        a, b = new.counters(), old.counters()
        assert all(a[x] == b[x] for x in ("calls", "lookups", "max_set", "wset_sum", "overflow", "bad_ids")), (turn, a, b)
        assert abs(a["misses"] - b["misses"]) <= 0.03 * b["misses"], "whose page is taken follows the order the misses are found in, no more"


def test_refused_before_anything_is_started():
    s, _ = stream()
    top, lens, req, r2t = selection(1)
    for bad in ((top.long(), lens, req, r2t), (top, lens[:3], req, r2t), (top, lens, req.float(), r2t), (top, lens, req, r2t.long()), (top[:, ::2], lens, req, r2t)):
        with pytest.raises(ValueError):
            s.resolve_lanes(*bad)
    assert s.counters()["calls"] == 0


class _Layer:
    layer_id = 0
    scaling = 0.0625


def pool(layers=2, size=1200 * 4 - 64):
    ks._reset_for_tests()
    ks.configure(8, 2051, int8_geometry=GEO)
    return ks.pool_class()(size=size, page_size=64, dtype=torch.uint8, head_num=1, head_dim=GEO.row_bytes, layer_num=layers, device="cpu", enable_memory_saver=False)


def test_a_passs_own_rows_serve_one_resolve_and_never_go_stale(monkeypatch):
    many(monkeypatch, True)
    p = pool()
    s, loc = p.stream(0), torch.arange(64, 80)
    rows = loc.int().unsqueeze(0)
    read = lambda: s.arena_k[(s.page_table[loc // 4] * 4 + loc % 4).long()]  # noqa: E731
    for seed in (1, 2):
        k, v = cells(16, seed)
        p.set_kv_buffer(_Layer(), loc, k, v)
        assert s.own is not None and s.own[0].data_ptr() == loc.data_ptr()
        s.resolve(rows, translate=False)
        assert s.own is None and same(read(), ki.quantize_rows(k))
    k, v = cells(16, 3)
    p.set_kv_buffer(_Layer(), loc, k, v)                                                       # a pass that reads nothing: its rows wait
    k2, v2 = cells(16, 4)
    s.append(loc, *(ki.quantize_rows(t).reshape(16, -1) for t in (k2, v2)))                    # ... and somebody else writes them anew
    s.resolve(rows, translate=False)
    assert same(read(), ki.quantize_rows(k2)), "the bytes of an older pass were handed out"
    p.set_kv_buffer(_Layer(), loc, k, v)
    n = ks.OWN_ROWS + 1
    monkeypatch.setattr(ks, "SIM_STORE_ROWS", n)
    p.set_kv_buffer(_Layer(), torch.arange(1000, 1000 + n), *cells(n, 5))
    assert s.own is None, "a wide pass keeps nothing on the card, and what an earlier pass kept is gone"
    s.resolve(rows, translate=False)
    assert same(read(), ki.quantize_rows(k)) and p.stream(1).own is None
    many(monkeypatch, False)
    p.set_kv_buffer(_Layer(), loc, k2, v2)
    assert s.own is None
    s.resolve(rows, translate=False)
    assert same(read(), ki.quantize_rows(k2))


def test_the_attention_reads_the_same_either_way(monkeypatch):
    """The backend's own way (``_forward_verify_int8_direct``: the resolve, then the reader kernel through the map) with the switch on and off, and on a whole pool."""
    import types

    from flliper.srt.layers.attention import qwen_sparse_attn_backend as be
    from flliper.srt.layers.attention.qsa import oob_door, verify_direct as vd

    drops = []
    monkeypatch.setattr(be.QwenSparseAttnBackend, "_kvs_drop_unplaced", lambda self, ls, topk, *a: (drops.append(1), topk)[1])
    top, lens, req, r2t = selection(3, cap=96)
    n = 1200 * 4 - 64
    k, v = cells(n, 8)
    q = torch.randn(9, 4, D, generator=torch.Generator().manual_seed(2)).to(torch.bfloat16)
    meta = types.SimpleNamespace(row_req_pool_indices=req, sequence_lengths=lens)
    out = {}
    for on in (True, False):
        many(monkeypatch, on)
        p = pool(1)
        p.stream(0).append(torch.arange(n), *(ki.quantize_rows(t).reshape(n, -1) for t in (k, v)))
        b = object.__new__(be.QwenSparseAttnBackend)
        b.token_to_kv_pool, b.req_to_token_pool = p, types.SimpleNamespace(req_to_token=r2t)
        for turn in range(2):                                                                   # a second round: new cells first, then the same selection
            if turn:
                loc = r2t[req.long(), (lens - 1).clamp(min=0)].long()
                p.set_kv_buffer(_Layer(), loc, *cells(9, 20))
            y = b._forward_verify_int8_direct(q, p.get_key_buffer(0), p.get_value_buffer(0), _Layer(), types.SimpleNamespace(), meta, top, GEO)
            whole = vd.qsa_verify_int8_direct(q, p.k_buffer[0].reshape(-1, 1, GEO.row_bytes), p.v_buffer[0].reshape(-1, 1, GEO.row_bytes), r2t, req, top, lens, _Layer.scaling, GEO)
            assert torch.equal(y, whole.reshape(9, -1)) and float(y.abs().sum()) > 0
            out[(on, turn)] = y
        assert drops == ([] if on else [1, 1]), "a reader that masks a lane by itself gets its selection as it is"
    assert all(torch.allclose(out[(True, t)].float(), out[(False, t)].float(), atol=2e-2, rtol=2e-2) for t in range(2))
    assert not torch.equal(out[(True, 0)], out[(True, 1)]) and oob_door is not None


def test_the_boots_check_and_what_a_fault_costs(monkeypatch, caplog):
    import logging

    many(monkeypatch, True)
    p = pool()
    with caplog.at_level(logging.INFO):
        p.selftest_many()
    assert "MANY=1 selftest=PASSED: 2 layers" in caplog.text and ks.many_on()
    for s in p.layer_streams:                                                                  # it leaves nothing behind
        c = s.counters()
        assert c["calls"] == 0 and int(s.page_table.max()) == -1 and s.own is None and not bool(s.host_k.any()) and not bool(s.host_v.any())
    real = ks.sim_lib()

    class Broken:
        """The library with one page's bytes wrong after every resolve."""
        def __getattr__(self, name):
            f = getattr(real, name)
            if name != "formhp_kvs_sim_resolve_many":
                return f

            def run(*a):
                rc = f(*a)
                s = p.stream(1)
                used = (s.slot_block >= 0).nonzero().flatten()
                if len(used):
                    s.arena_v[int(used[len(used) // 2]) * 4 + 1] ^= 0x55
                return rc
            return run
    monkeypatch.setattr(ks, "sim_lib", lambda: Broken())
    caplog.clear()
    with caplog.at_level(logging.INFO):
        p.selftest_many()
    assert "MANY=0, selftest FAILED" in caplog.text and "layer 1" in caplog.text and "other bytes for V" in caplog.text and not ks.many_on()
    monkeypatch.setattr(ks, "sim_lib", lambda: real)
    k, v = cells(4, 1)
    p.set_kv_buffer(_Layer(), torch.arange(64, 68), k, v)                                      # the kernels of 02.11. serve
    out = p.stream(0).resolve(torch.arange(64, 68, dtype=torch.int32).unsqueeze(0))
    assert p.stream(0).own is None and same(p.stream(0).arena_k[out[0].long()], ki.quantize_rows(k))
    caplog.clear()
    monkeypatch.setattr(ks, "_MANY_OFF", [None])
    many(monkeypatch, False)
    with caplog.at_level(logging.INFO):
        p.selftest_many()
    assert "MANY=0 (FLLIPER_FORMHP_KVS_MANY)" in caplog.text, "switched off is said, not silent"


@pytest.mark.skipif(not os.path.exists("/usr/local/cuda/bin/nvcc"), reason="no nvcc")
def test_the_device_library_compiles_with_the_new_kernels(tmp_path):
    r = subprocess.run(["make", "-C", CSRC, f"KVS_SO={tmp_path}/k.so", f"{tmp_path}/k.so"], capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-1500:]
    names = subprocess.run(["nm", "-D", f"{tmp_path}/k.so"], capture_output=True, text=True).stdout
    assert all(n in names for n in ("formhp_kvs_resolve_many", "formhp_kvs_store", "formhp_kvs_many_abi", "formhp_kvs_resolve"))
