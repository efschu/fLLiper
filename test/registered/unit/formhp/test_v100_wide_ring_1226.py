# SPDX-License-Identifier: Apache-2.0
"""The wide round (speculative/formhp_wide_round: up to 64 rows of ONE request in a launch) and the K/V ring, which is mapped for the seats in use: eight rows' blocks for each, two seats at the least.

1. the Qwen's real attention over the real ring (its pools and writers, the ring's kernels in the processor's simulation, the readers in Triton's interpreter; this file runs itself in a process of its own):
   64 rows that name more blocks than two seats hold give what the prompt pass gives and no block is left out: in rounds of eight, and in one round whose attention goes by as many rows as two seats have;
   the same rows in one call without either are seen by the same comparison;
2. what is offered: the wide round only where the ring holds all that a call can name; else the round's own width or the pass, with its reason, and never a long rest in many small rounds to learn a price;
3. every call that finds too few places is counted, and every look that finds new ones says so in a line of its own."""

from __future__ import annotations

import contextlib
import json
import os
import random
import subprocess
import sys
import types

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import torch  # noqa: E402

#: a row names 262 cells (65 blocks of the selection and the open one), i.e. at most 68 blocks: two seats hold 16 x 68 = 1 088, the context has 1 500, and 64 rows name some 1 400 of them
ROWS, OWN, CAP, CONTEXT, SEAT = 64, 8, 262, 6000, 8 * 68


def _case(seats, way):
    """64 rows behind 6 000 cells, read through the ring as it is mapped for ``seats`` seats, against the prompt pass of the same rows. ``way``: look = whole, and in one round only where the ring holds that |
    steps = as the wide round has it for a ring that is never smaller than two seats' | blind = whole and in one round whatever the ring holds."""
    import kvstream_e2e_driver_1102 as D
    from flliper.srt import formhp_kvint8 as ki
    from flliper.srt import formhp_kvstream as ks
    from flliper.srt import formhp_seats
    from flliper.srt.layers.attention.qsa import phase_kernels as pk
    from flliper.srt.speculative import formhp_wide_round as WR

    torch.manual_seed(7)
    rng, heads, kv_heads, dim, layer = random.Random(7), 2, 2, 256, D.layer_obj(D.GLOBAL_IDS[0], 2, 256)
    geo = ki.configure(kv_heads, dim)
    ks.configure(ROWS, CAP, int8_geometry=geo)
    full = ks.pool_class()(size=8192, page_size=64, dtype=torch.uint8, head_num=1, head_dim=geo.row_bytes, layer_num=len(D.GLOBAL_IDS), device="cpu", enable_memory_saver=False)
    pool, stream, cells = D.Hybrid(full), full.layer_streams[0], CONTEXT + ROWS
    pages = list(range(1, 128))
    rng.shuffle(pages)
    r2t = torch.zeros((2, 6144), dtype=torch.int32)
    for i, p in enumerate(pages[:96]):
        r2t[1, 64 * i: 64 * i + 64] = torch.arange(64 * p, 64 * p + 64, dtype=torch.int32)
    os.environ["FLLIPER_QSA_VERIFY_INT8_DIRECT"] = "1"
    D.be._resolve_trtllm_sparse_decode = lambda: D.xqa_standin                   # (there, and never called: the verify reads the packed cells)
    back = D.make_backend(pool, r2t, pk.resolve_plan(pk.request_from_env(), xqa_available=True, rows_armed=True, dcp_size=1, fa_available=False))
    kv = lambda n: (torch.randn(n, kv_heads, dim).to(torch.float16) * 1.3, torch.randn(n, kv_heads, dim).to(torch.float16))  # noqa: E731
    pool.set_kv_buffer(layer, r2t[1, :CONTEXT].long(), *kv(CONTEXT))
    (k, v), q = kv(ROWS), torch.randn(ROWS, heads, dim).to(torch.float16)
    picks = torch.stack([D.topk_for(CONTEXT + j, cells, rng, CAP - 3, density=1.0) for j in range(ROWS)]).to(torch.int32)

    def rows(kind, a, b, top, new=(k, v)):
        fb = types.SimpleNamespace(out_cache_loc=r2t[1, CONTEXT + a: CONTEXT + b].long(), forward_mode=D.Mode(kind), extend_seq_lens_cpu=[b - a], extend_seq_lens=torch.tensor([b - a], dtype=torch.int32),
                                   seq_lens_cpu=torch.tensor([CONTEXT + b]), seq_lens=torch.tensor([CONTEXT + b]), req_pool_indices=torch.tensor([1]))
        n, whole = b - a, kind == "extend"
        back.forward_metadata = D.be.QwenSparseAttnMetadata(
            sequence_lengths=torch.arange(CONTEXT + (b if whole else a + 1), CONTEXT + b + 1, dtype=torch.int32), token_to_batch_idx=torch.zeros(n, dtype=torch.int32) if whole else torch.arange(n, dtype=torch.int32),
            token_slot_table=r2t[1:2] if whole else r2t[torch.ones(n, dtype=torch.long)], indexer_metadata=None, row_req_pool_indices=torch.ones(1 if whole else n, dtype=torch.int32), is_cuda_graph=False)
        return D.plain(back._forward_extend_impl(D.cl(q[a:b]), new[0][a:b].clone(), new[1][a:b].clone(), layer, fb, topk_indices=top[a:b].clone())).reshape(n, -1).double()

    formhp_seats.SeatRing(full.layer_streams, [], OWN, CAP).set_live(seats)
    wide = object.__new__(WR.Wide)
    wide.kv, wide.W = pool, ROWS
    back.query_chunk = 2 * OWN if way == "steps" else 0
    rows("verify", 0, ROWS, torch.full_like(picks, -1), kv(ROWS))                # the recording: rows that name nothing yet, and leave K / V behind that are not these rows'
    wide.asks = stream.asked
    one = wide.fits(cells) if way != "blind" else True
    # the round behind the first one begins inside a block, as behind a rest that is no multiple of four: that block lies in the ring already and gets the round's new cells
    first, width = (ROWS if way == "blind" else 37, ROWS) if one else (5, OWN)
    cuts = [0, *range(first, ROWS, width), ROWS]
    got = torch.cat([rows("verify", a, b, picks) for a, b in zip(cuts, cuts[1:])])
    want = rows("extend", 0, ROWS, picks)
    c = stream.counters()
    return dict(one=bool(one), asks=int(wide.asks), places=int(stream.live_slots), most=c["max_set"], calls=c["calls"], overflow=c["overflow"], off=float((got - want).abs().max()), size=float(want.abs().max()))


if __name__ == "__main__":
    print("RES " + json.dumps(_case(int(sys.argv[1]), sys.argv[2])), flush=True)
    sys.exit(0)

import pytest  # noqa: E402

import test_formhp_wide_round_1223 as base  # noqa: E402
from flliper.srt import formhp_kvstream as ks  # noqa: E402
from flliper.srt.speculative import formhp_short_read as SR  # noqa: E402
from flliper.srt.speculative import formhp_wide_round as WR  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=300, suite="stage-a-test-cpu")
_env, _mask = base._env, base._mask


# ---------------------------------------------------------------------------------------------------------------------
# 1. the attention
# ---------------------------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def reads():
    env = dict(os.environ, TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES="", PYTHONPATH=os.pathsep.join(p for p in sys.path if p))
    runs = {k: subprocess.Popen([sys.executable, os.path.abspath(__file__), *k], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) for k in (("2", "look"), ("2", "steps"), ("2", "blind"), ("8", "look"))}
    out = {}
    try:
        for k, p in runs.items():
            stdout, stderr = p.communicate(timeout=1800)
            said = [x[4:] for x in stdout.splitlines() if x.startswith("RES ")]
            assert said, stdout[-1500:] + stderr[-3000:]
            out[k] = json.loads(said[0])
    finally:
        for p in runs.values():
            if p.poll() is None:
                p.kill()
    return out


def _is_the_pass(r):
    assert r["overflow"] == 0 and r["most"] <= r["places"], f"blocks without a place: {r}"
    assert r["off"] <= 5e-3 * max(1.0, r["size"]), f"not what the prompt pass gives: {r}"


def test_more_blocks_than_two_seats_hold_and_the_result_is_the_prompt_pass(reads):
    r = reads["2", "look"]
    assert r["places"] == 2 * SEAT and not r["one"] and r["asks"] == 8 * SEAT
    _is_the_pass(r)


def test_in_steps_of_two_seats_rows_one_round_reads_them_all(reads):
    r = reads["2", "steps"]
    assert r["one"] and r["asks"] == r["places"] == 2 * SEAT and r["calls"] == 4 + 3 + 2      # sixteen rows a step: the recording's 64, then 37 and 27
    _is_the_pass(r)


def test_the_same_rows_in_one_call_without_the_look_are_seen(reads):
    r = reads["2", "blind"]
    assert r["one"] and r["most"] > r["places"] == 2 * SEAT and r["overflow"] == 1
    with pytest.raises(AssertionError, match="blocks without a place"):
        _is_the_pass(r)
    assert r["off"] > 0.05 * r["size"], f"and it is no small thing: {r}"


def test_eight_seats_hold_them_in_one_call(reads):
    r = reads["8", "look"]
    assert r["one"] and r["most"] > 2 * SEAT and r["places"] == 8 * SEAT
    _is_the_pass(r)


# ---------------------------------------------------------------------------------------------------------------------
# 2. what is offered
# ---------------------------------------------------------------------------------------------------------------------
def _ring(w, places, asks=64 * 515, page=64):
    w.m.p.kvp.full_kv_pool = types.SimpleNamespace(kv_streamed=True, page_size=page, layer_streams=[types.SimpleNamespace(live_slots=x) for x in (1 << 20, places)])
    WR.of(w.target_worker.model_runner).asks = asks
    return w


def _kinds(w, b):
    return [[k for k, _p in way] for way in SR.ways(w, b)]


@pytest.mark.parametrize("places, asks, page, offered", [
    (57, 64 * 515, 64, True), (56, 64 * 515, 64, False),        # 132 + 25 rows and 64 behind: 57 blocks can be named, whatever a row may name
    (40, 40, 64, True), (39, 40, 64, False),                    # .. or what the recording asked for, where that is less (the 95B goes by its own round's rows)
    (221, 64 * 515, 1, True), (220, 64 * 515, 1, False),        # cells one by one: each may lie in a block of its own
])
def test_the_wide_round_is_offered_where_the_ring_holds_all_it_can_name(monkeypatch, places, asks, page, offered):
    w, b = base._world(monkeypatch, [25], 8, True, prefix=(132,))
    kinds = _kinds(_ring(w, places, asks, page), b)
    assert (["wide"] in kinds) is offered and ["window"] * 4 in kinds
    monkeypatch.setenv(SR.WAY_ENV, "wide")
    assert _kinds(w, b) == ([["wide"]] if offered else [])


def test_without_room_the_rest_is_read_in_own_rounds_and_is_the_prompt_pass(monkeypatch):
    (wa, ba), (wb, bb) = (base._world(monkeypatch, [25], 8, True, prefix=(132,)) for _ in range(2))
    wb.batch = bb
    _ring(wb, 56)
    assert SR.refusal(wb, bb) is None
    ra, rb = wa._target(ba), SR.read(wb, bb)
    assert wb.passes == 0 and len(wb.windows) == 4
    base._same(wa, wb, ba, ra, rb)


def test_the_reason_is_the_ring_and_a_long_rest_is_no_way_to_learn_a_price(monkeypatch):
    for rest, places, want in ((3, 50, SR.RING), (3, 51, None), (64, 60, None), (65, 60, SR.RING), (200, 60, SR.RING), (200, 200, None)):
        monkeypatch.setattr(SR, "COST", SR._Cost())                             # nothing has been timed yet
        w, b = base._world(monkeypatch, [rest], 8, True, prefix=(132,))
        assert SR.refusal(_ring(w, places), b) == want, (rest, places)
    c = SR._Cost()
    for kind, ms in ((("window", 1), 26.0), (("wide", 1), 30.0), (("pass", 64), 180.0)):
        c.ms[kind].extend([ms] * SR.LEARN)
    monkeypatch.setattr(SR, "COST", c)
    for places, want in ((60, SR.RING), (200, None)):                           # 60 rows: eight rounds of its own take longer than the pass, a wide one does not
        w, b = base._world(monkeypatch, [60], 8, True, prefix=(132,))
        assert SR.refusal(_ring(w, places), b) == want
    w, b = base._world(monkeypatch, [60], 8, True, prefix=(132,), wide=False)
    assert SR.refusal(w, b) == SR.PRICE                                         # (a server without it: as ever)


def test_the_k_v_on_the_card_need_no_ring(monkeypatch):
    w, b = base._world(monkeypatch, [25], 8, True, prefix=(132,))
    assert ks.pool_streams(w.m.p.kvp) is None and ["wide"] in _kinds(w, b)


@pytest.mark.parametrize("floor, armed, chunk", [(2, True, 16), (1, True, 8), (None, True, 0), (2, False, 0)])
def test_its_attention_goes_by_as_many_rows_as_the_fewest_seats_have(monkeypatch, floor, armed, chunk):
    from flliper.srt import formhp_seats

    monkeypatch.setattr(formhp_seats, "ring_floor_seats", lambda: floor)
    monkeypatch.setattr(formhp_seats, "ring_armed", lambda env=None: armed)
    w, _b = base._world(monkeypatch, [25], 8, True)
    back = w.target_worker.model_runner.attn_backend
    with WR.Wide(w.graphs, 64).shape():
        assert not hasattr(back, "query_chunk")                                 # (a backend that has no such steps: the 95B's)
    monkeypatch.setattr(type(back), "query_chunk", 0, raising=False)
    with WR.Wide(w.graphs, 64).shape():
        assert back.query_chunk == chunk
    assert "query_chunk" not in back.__dict__ and back.query_chunk == 0         # a round of its own: all rows at once, as ever


def test_the_qwen_s_backend_has_these_steps():
    from flliper.srt.layers.attention.qwen_sparse_attn_backend import QwenSparseAttnBackend

    assert QwenSparseAttnBackend.query_chunk == 0


def _streams(layers, slots, live):
    host = lambda: torch.zeros((16384, 512), dtype=torch.uint8)  # noqa: E731
    out = [ks.LayerStream(host(), host(), *(torch.zeros((slots * 4, 512), dtype=torch.uint8) for _ in range(2)), slots, layer=i) for i in range(layers)]
    for ls in out:
        ls.set_live_slots(live)
    return out


def test_the_boot_learns_what_a_call_of_its_recording_can_ask_for(monkeypatch):
    from flliper.srt import formhp_worker_forward as wf
    from flliper.srt.model_executor.runner import decode_cuda_graph_runner as DG

    w, _b = base._world(monkeypatch, [25], 8, True, wide=False)
    g, r, rings = w.graphs, w.graphs.model_runner, _streams(2, 8 * SEAT, 2 * SEAT)
    w.m.p.kvp.full_kv_pool = types.SimpleNamespace(kv_streamed=True, page_size=64, layer_streams=rings)
    r.spec_algorithm, r.model, r.tp_group, r.device = types.SimpleNamespace(is_speculative=lambda: True), torch.nn.Identity(), None, torch.device("cpu")
    r.attn_backend.linear_attn_backend.forward_metadata = base.Metadata(torch.tensor([1]))
    monkeypatch.setattr(wf, "formhp_graph_hooks", lambda runner: types.SimpleNamespace(max_rows=64))
    monkeypatch.setattr(DG.torch_compile_decoration, "patch_model", lambda *a, **k: contextlib.nullcontext("forward"))
    named = lambda rows, cap: torch.full((rows, cap), -1, dtype=torch.int32)  # noqa: E731
    for ls in rings:
        ls.resolve(named(80, CAP))                                              # an earlier recording's calls: not its own
    g.capture_one_shape = lambda *a: [ls.resolve(named(rows, CAP)) for rows in (64, 16) for ls in rings[:1]]
    WR.capture(g, None)
    wide = WR.of(r)
    assert wide.asks == 8 * SEAT and not wide.fits(CONTEXT) and wide.fits(4 * (2 * SEAT - 2) + 3) and not wide.fits(4 * (2 * SEAT - 1))
    for ls in rings:
        ls.set_live_slots(8 * SEAT)
    assert wide.fits(1 << 20)
    rings[1].set_live_slots(8 * SEAT - 1)                                       # the smallest layer decides
    assert not wide.fits(1 << 20)
    delattr(g, WR.ATTR)
    g.capture_one_shape = lambda *a: None                                       # a recording that went past the ring: nobody knows what its calls ask for
    WR.capture(g, None)
    assert WR.of(r) is not wide and not WR.of(r).fits(1 << 20) and WR.of(r).fits(CONTEXT)


# ---------------------------------------------------------------------------------------------------------------------
# 3. the count and its line
# ---------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("many", ["0", "1"])
def test_every_call_without_room_is_counted_and_said(monkeypatch, caplog, many):
    monkeypatch.setenv("FLLIPER_FORMHP_KVS_MANY", many)
    ks._reset_for_tests()
    ks.configure(8, CAP, n_slots=2048)
    pool = ks.pool_class()(size=16384, page_size=64, dtype=torch.float8_e4m3fn, head_num=2, head_dim=64, layer_num=2, device="cpu", enable_memory_saver=False)
    a, b = pool.layer_streams
    for ls in (a, b):
        ls.set_live_slots(1024)
    lanes = lambda blocks: (4 * (torch.arange(24 * CAP, dtype=torch.int32) % blocks)).view(24, CAP).contiguous()  # noqa: E731

    def look():
        caplog.clear()
        pool.counters_read()
        return [r.getMessage() for r in caplog.records if r.levelname == "ERROR" and "FORMHP-KVSTREAM OVERFLOW #" in r.getMessage()]

    a.resolve(lanes(1024))
    assert look() == []                                                         # as many blocks as places
    out = a.resolve(lanes(1500))
    assert int((out < 0).sum()) > 0 and a.counters()["overflow"] == 1           # some are left out ..
    first = look()
    assert len(first) == 1 and "OVERFLOW #1: 1 call(s)" in first[0] and "places now 1024" in first[0] and look() == []      # .. said once
    for ls in (a, b, b):
        ls.resolve(lanes(1500))
    more = look()
    assert len(more) == 1 and "OVERFLOW #4: 3 call(s)" in more[0] and (a.counters()["overflow"], b.counters()["overflow"]) == (2, 2)
    with monkeypatch.context() as mp:                                           # a card's words are read another way: a copy of them, then the numbers
        mp.setattr(torch.cuda, "stream", lambda st: contextlib.nullcontext())
        for ls in (a, b):
            mp.setattr(ls, "sim", False)
            mp.setattr(ls, "poll_buffers", lambda: None)
            ls._side, ls._ctl_host = types.SimpleNamespace(synchronize=lambda: None), torch.zeros_like(ls.ctl)
            assert ls.counters_async()["overflow"] == 2
    for ls in (a, b):
        ls.reset(force=True)                                                    # the boot, behind its recordings
        ls.resolve(lanes(100))
    assert look() == []
    b.resolve(lanes(1500))
    assert "OVERFLOW #1: 1 call(s)" in look()[0]
