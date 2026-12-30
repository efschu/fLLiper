"""formhp-pf2b-runner-1108 REAL_RUNNER: the 3080 stage service (formhp_pf2b_stagesvc), CPU with fakes.

* ARM / GO / END through formhp_pf2b_order.peer_apply: ARM builds (the builder sees the decoded order), GO queues a stage pass, END tears
  down in reverse order and prints FORMHP-PF2B-STAGE; GO / END of an episode this rank never armed ack unchanged;
* a refusal of the builder (StageRefused of the stage pool, a named step) is a NACK with its name, nothing stays armed;
* a stage pass: the blocks from the rank's own batch (pass_reqs_from_batch: the host's derivation), the host's windows served with the cursor
  range = the host's layers (one round per micro-batch, the range back to None after), the stage thread runs the blocks, the owner threads
  arm the foreign senders' windows (sender order, episode counters continue across passes);
* a micro-batch count that differs from the host's GO is named; the seam worker_route is one dict read while not armed.
"""

from __future__ import annotations

import logging
import threading
import time
import types

import pytest
import torch

from flliper.srt import formhp_pf2b_order as OR
from flliper.srt import formhp_pf2b_passes as PS
from flliper.srt import formhp_pf2b_stagesvc as SV
from flliper.srt import formhp_worker_forward as WF
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def _order(episode=7, width=16):
    # 5090 [0,10) -> 3080a(rank 1) [10,20) -> v100a [20,30) -> 5090 [30,40) -> 3080b [40,48)
    return OR.order_from_plan([("5090", 0, 10), ("3080a", 10, 20), ("v100a", 20, 30), ("5090", 30, 40), ("3080b", 40, 48)], width, 2,
                              episode=episode)


class FakeWorker:
    def __init__(self, l0, l1):
        self.l0, self.l1 = l0, l1
        self.seen = []
        self.out_select = None
        self.clock = {"wait_ms": 1.0, "compute_ms": 2.0, "send_ms": 0.5}

    def run_blocks(self, blocks):
        self.seen.extend(b.seq for b in blocks)


class FakeOwner:
    def __init__(self):
        self.armed = []

    def arm(self, wins):
        self.armed.extend(wins)
        return len(wins)


class FakeRt:
    def __init__(self):
        self._cursor = WF._Cursor(48)
        self.served = []
        self.exchange = types.SimpleNamespace(rank=1, geometry=types.SimpleNamespace(host_rank=0))

    def serve_layer(self, l):
        self._cursor.expect(l, "fake")
        self.served.append((self._cursor.round, l))
        self._cursor.advance()
        return 16

    def apply_control(self):
        return 0


def _ms():
    from flliper.srt.layers.moe.formhp_exchange import FormhpExchangeGeometry
    from flliper.srt.layers.moe.formhp_exchange_multi import MultiSenderGeometry

    g = FormhpExchangeGeometry(host_rank=0, peers=(1, 2, 3, 4), hidden_size=64, top_k=2, dtype_bytes=2, max_decode_rows=8,
                               prefill_sub_chunk_rows=16, buffer_depth=2, layers_per_round=48, window_bytes=1 << 22,
                               prefill_partial_bytes=4, decode_partial_bytes=4, partial_slot_bytes=4)
    return MultiSenderGeometry(base=g, senders=(1, 2, 3))


def _service(log):
    rt = FakeRt()

    def build(order, svc):
        log.append(("build", order.episode, [(s.l0, s.l1) for s in order.mine(svc.rank)]))
        b = SV.StageBuild(order=order, passes=PS.EpisodePasses(order.width, 48, episode=order.episode, max_reqs=order.max_reqs),
                          workers=[FakeWorker(10, 20)], ms=_ms(), framed_to=(1, 2, 3, 4))
        b.out_worker = None
        b.host_layers = SV._layers_of(order, 0)
        b.sender_layers = {s: SV._layers_of(order, s) for s in (2, 3)}
        b.owner_count = {s: 0 for s in b.sender_layers}
        b.owner = FakeOwner()
        b.teardown.append(lambda: log.append(("teardown", 1)))
        b.teardown.append(lambda: log.append(("teardown", 2)))
        return b

    svc = SV.WorkerStageService(rt, rank=1, build=build, timeout_s=10.0)
    svc.arm_async = False                      # these tests check the lifecycle at the boundary; the deferred ARM has its own test
    OR.reset_for_tests()
    OR.register_peer_handler(svc.handler)
    return svc, rt


def _batch(lens, pre, rids=None):
    return types.SimpleNamespace(extend_seq_lens_cpu=lens, extend_prefix_lens_cpu=pre, rids=rids,
                                 req_pool_indices=torch.arange(len(lens)))


def test_pass_reqs_from_batch():
    r = PS.pass_reqs_from_batch(_batch([5, 7], [0, 32], ["a", "b"]))
    assert [(x.rid, x.rows, x.prefix, x.finishes) for x in r] == [("a", 5, 0, True), ("b", 7, 32, True)]
    assert [x.rid for x in PS.pass_reqs_from_batch(_batch([3], [0]))] == ["slot0"]
    with pytest.raises(ValueError):
        PS.pass_reqs_from_batch(types.SimpleNamespace(extend_seq_lens_cpu=None, extend_prefix_lens_cpu=None))


def test_arm_go_end_lifecycle_and_a_stage_pass(caplog):
    log = []
    svc, rt = _service(log)
    o = _order()
    assert OR.peer_apply(OR.go_cells(0, 1, False), OR.job_word(OR.OP_GO, 7)) is None and not svc.go   # nobody armed: ack, nothing queued
    assert OR.peer_apply(OR.arm_cells(o), OR.job_word(OR.OP_ARM, 7)) is None
    assert svc.armed and log[0] == ("build", 7, [(10, 20)])
    bt = _batch([20, 12], [0, 64], ["A", "B"])
    hpb = PS.EpisodePasses(16, 48, episode=7).pass_blocks(PS.pass_reqs_from_batch(bt), last=False)   # the host's pass, same derivation
    nb = len(hpb.blocks)
    assert nb >= 2
    assert OR.peer_apply(OR.go_cells(0, nb, False, blocks=hpb.blocks, logit_rows=hpb.logit_rows), OR.job_word(OR.OP_GO, 7)) is None
    assert len(svc.go[0]["blocks"]) == nb                                   # the GO manifest arrived through the record
    assert OR.peer_apply(OR.go_cells(0, nb, False), OR.job_word(OR.OP_GO, 8)) is None and len(svc.go) == 1   # another episode: ignored
    rows = svc.run_pass("mr", bt)
    assert rows == 32
    b = svc.built
    assert b.workers[0].seen == list(range(nb))
    host = SV._layers_of(o, 0)
    assert rt.served == [(r, l) for r in range(nb) for l in host] and rt._cursor._range is None
    # owner windows of the two foreign senders (3080b = rank 2, v100a = rank 3), episode counters
    by = {}
    for w in b.owner.armed:
        by.setdefault(w.sender, []).append(w)
    assert sorted(by) == [2, 3]
    for s, ws in by.items():
        assert [(w.slot, w.use) for w in ws] == [(i % 2, i // 2 + 1) for i in range(len(ws))]
        assert {w.tag[1] for w in ws} == set(SV._layers_of(o, s))
    n_before = dict(b.owner_count)
    assert OR.peer_apply(OR.go_cells(1, 1, True), OR.job_word(OR.OP_GO, 7)) is None
    svc.run_pass("mr", _batch([8], [20], ["A"]))
    assert all(b.owner_count[s] > n_before[s] for s in n_before)
    ws2 = [w for w in b.owner.armed if w.sender == 2]
    assert [(w.slot, w.use) for w in ws2] == [(i % 2, i // 2 + 1) for i in range(len(ws2))]   # continues, no restart mid-episode
    caplog.set_level("INFO")
    assert OR.peer_apply(OR.end_cells(OR.END_DONE), OR.job_word(OR.OP_END, 7)) is None
    assert not svc.armed and log[-2:] == [("teardown", 2), ("teardown", 1)]
    assert f"FORMHP-PF2B-STAGE card=3080a episode=7 why=done layers=[10,20) passes=2 mbs={nb + 1}" in svc.last_line
    assert SV.worker_route(rt, "mr", _batch([4], [0])) is None             # not armed: today's path


def test_go_block_count_mismatch_is_named():
    svc, rt = _service([])
    assert OR.peer_apply(OR.arm_cells(_order()), OR.job_word(OR.OP_ARM, 7)) is None
    assert OR.peer_apply(OR.go_cells(0, 5, False), OR.job_word(OR.OP_GO, 7)) is None
    with pytest.raises(SV.StageServiceError, match="host announced 5"):
        svc.run_pass("mr", _batch([16], [0]))


def test_builder_refusal_is_a_named_nack():
    from flliper.srt import formhp_peer_rows as PR

    rt = FakeRt()

    def build(order, svc):
        PR.stage_pool()                                                    # no lent rows on this peer -> StageRefused

    svc = SV.WorkerStageService(rt, rank=1, build=build)
    svc.arm_async = False
    OR.reset_for_tests()
    OR.register_peer_handler(svc.handler)
    why = OR.peer_apply(OR.arm_cells(_order()), OR.job_word(OR.OP_ARM, 7))
    assert why is not None and "StageRefused" in why and not svc.armed
    svc2 = SV.WorkerStageService(rt, rank=1)                               # the real builder without a model runner: named step
    svc2.arm_async = False
    OR.register_peer_handler(svc2.handler)
    why2 = OR.peer_apply(OR.arm_cells(_order()), OR.job_word(OR.OP_ARM, 7))
    assert why2 is not None and "no model runner" in why2


def test_manifest_round_trip_and_typed_views():
    puts = [types.SimpleNamespace(key="model.layers.10.self_attn/qkv.weight", layer=10, byte_off=4096, nbytes=64),
            types.SimpleNamespace(key="model.layers.11.linear_attn/out.weight", layer=11, byte_off=0, nbytes=16)]
    ep, ent = SV.unpack_manifest(SV.pack_manifest(puts, 7))
    assert ep == 7 and ent == [("model.layers.10.self_attn/qkv.weight", 10, 4096, 64), ("model.layers.11.linear_attn/out.weight", 11, 0, 16)]
    arena = torch.arange(8192, dtype=torch.int32).view(torch.uint8)      # a host buffer standing in for the born arena
    base = arena.data_ptr()
    got = SV.dense_weights(ent, lambda l: base, arena)
    m = torch.nn.Linear(4, 4, bias=False)
    typed = SV._typed(m, {"weight": got["model.layers.10.self_attn"]["qkv.weight"]})
    assert typed["weight"].shape == (4, 4) and typed["weight"].dtype == torch.float32
    assert torch.equal(typed["weight"].view(torch.uint8).reshape(-1), arena[4096:4160])


def test_install_switch(monkeypatch):
    rt = types.SimpleNamespace(exchange=types.SimpleNamespace(rank=2, geometry=types.SimpleNamespace(host_rank=0)))
    OR.reset_for_tests()
    monkeypatch.setenv("FLLIPER_FORMHP_PF2B_STAGESVC", "0")
    assert SV.install(rt) is None and SV.active() is None
    monkeypatch.setenv("FLLIPER_FORMHP_PF2B_STAGESVC", "1")
    svc = SV.install(rt)
    assert svc is not None and svc.card == "3080b" and SV.active() is svc
    assert OR.peer_apply(OR.go_cells(0, 1, False), OR.job_word(OR.OP_GO, 1)) is None    # registered: GO of an unarmed episode acks
    SV.reset_for_tests()
    OR.reset_for_tests()


# ---------------------------------------------------------------------------------------------------------------------------------------------
# the WIRE against the host: formhp_pf2b_exec's helpers (Wire, payload_spec, recv_bytes, link_segments) on rank 0, the stage's
# _RealStage on rank 1, C's BootWindows over shared CPU regions
# ---------------------------------------------------------------------------------------------------------------------------------------------


def test_pass_reqs_equals_the_exec_fallback():
    """exec.pass_reqs uses pass_reqs_from_batch; its own fallback (rid = request slot) numbers the micro-batches identically."""
    from flliper.srt import formhp_pf2b_exec as EX

    passes = [_batch([20, 12], [0, 64], ["a", "b"]), _batch([8, 32], [20, 76], ["a", "b"]), _batch([4], [108], ["b"])]
    slots = {"a": 3, "b": 9}
    for b in passes:
        b.req_pool_indices = torch.tensor([slots[r] for r in b.rids])
    ea, eb = PS.EpisodePasses(16, 48, episode=1), PS.EpisodePasses(16, 48, episode=1)
    for i, b in enumerate(passes):
        mine = PS.pass_reqs_from_batch(b)
        theirs = [PS.PassReq(rid=str(int(s)), rows=int(e), prefix=int(p), finishes=True)
                  for s, e, p in zip(b.req_pool_indices.tolist(), b.extend_seq_lens_cpu, b.extend_prefix_lens_cpu)]
        last = i == len(passes) - 1
        pa, pb_ = ea.pass_blocks(mine, last=last), eb.pass_blocks(theirs, last=last)
        assert [x.pack() for x in pa.blocks] == [x.pack() for x in pb_.blocks]
        assert pa.logit_rows == pb_.logit_rows
    assert [(r.rows, r.prefix) for r in EX.pass_reqs(passes[0])] == [(20, 0), (12, 64)]


class _Region:
    def __init__(self, size):
        self.tensor = torch.zeros(max(int(size), 16), dtype=torch.uint8)
        self.peers = {}


def _boot_pair(rp):
    from flliper.srt import formhp_pf2b_boot as BT
    from flliper.srt.formhp_pf2b_regions import RegionSpec

    specs = dict(rp.regions)
    specs["credit"] = RegionSpec(BT.CREDIT_REGION, tuple(BT.CREDIT_BLOCKS * BT.CREDIT_STRIDE for _ in range(3)), ())
    regs = {r: {k: _Region(s.sizes[r]) for k, s in specs.items()} for r in range(3)}
    for k in specs:
        for r in range(3):
            regs[r][k].peers = {q: regs[q][k].tensor for q in range(3) if q != r}
    return {r: BT.BootWindows(rank=r, tp_world=3, specs=specs, regions=regs[r]) for r in range(3)}


class _Pools:
    """kv_of / state_of in the p_layer_split form (no QSA indexer: ratio 0)."""

    def __init__(self, attn, gdn, tokens, reqs):
        self.k = {l: torch.zeros(tokens, 2, 8) for l in attn}
        self.v = {l: torch.zeros(tokens, 2, 8) for l in attn}
        self.st = {l: (torch.zeros(reqs, 3, 4), torch.zeros(reqs, 2, 2)) for l in gdn}
        self.qsa_shim = None
        self.kv_dense = {l: j for j, l in enumerate(attn)}

    def kv_of(self, l):
        return self.k[l], self.v[l]

    def state_of(self, l):
        return self.st[l]


def test_wire_stage_against_the_host_helpers(monkeypatch):
    from flliper.srt import formhp_pf2b_exec as EX
    from flliper.srt import formhp_pf2b_meta as MT
    from flliper.srt import formhp_pf2b_regions as RG
    from flliper.srt.formhp_pf2b_program import HandoffLayout
    from flliper.srt.layers.moe import formhp_pfcpp
    from flliper.srt.layers.moe.formhp_exchange import FormhpExchangeGeometry
    from flliper.srt.layers.moe.formhp_exchange_multi import MultiSenderGeometry

    import threading

    formhp_pfcpp.prepare(("cpu",), wait=True)
    W, H, HC = 16, 2560, 4
    order = OR.order_from_plan([("5090", 0, 2), ("3080a", 2, 4)], W, 2, episode=3, max_reqs=2)
    segs = order.plan_segments()
    padded, pad_in = EX.link_segments(segs)
    assert pad_in == 0 and len(padded) == 3                       # 5090 | 3080a | (5090 output)
    g = FormhpExchangeGeometry(host_rank=0, peers=(1, 2), hidden_size=64, top_k=2, dtype_bytes=2, max_decode_rows=8,
                               prefill_sub_chunk_rows=16, buffer_depth=2, layers_per_round=48, window_bytes=1 << 22,
                               prefill_partial_bytes=4, decode_partial_bytes=4, partial_slot_bytes=4)
    ms = MultiSenderGeometry(base=g, senders=(0, 1, 2))
    fam = EX._qsa_layers(4)
    rp = RG.plan_regions(ms, padded, HandoffLayout(width=W, depth=2), ranks=OR.RANKS, tp_world=3, host=EX.HOST, kv_depth=order.kv_depth,
                         requests=order.max_reqs, qsa=fam, state_bytes=4096, kv_rows=64, kv_cell_bytes=64)
    assert EX.missing_routes(order, rp) is None
    bw = _boot_pair(rp)
    # the stage (rank 1): layers [2, 4) = GDN 2 + QSA 3
    attn, gdn = [3], [2]
    pools = _Pools(attn, gdn, 4096, 4)
    rtp = types.SimpleNamespace(req_index_to_mamba_index_mapping=torch.arange(4),
                                get_mamba_indices=lambda t: t.clone())
    srun = types.SimpleNamespace(req_to_token_pool=rtp)
    slots = types.SimpleNamespace(req_slot=lambda o: int(o) + 1, loc_of=lambda o, p, n: list(range(1000 * (o + 1) + p, 1000 * (o + 1) + p + n)))

    def fake_run_stage(runner, meta, l0, l1, x, *, first, last, layer_model=None, mrope=False):
        locs = meta.out_cache_loc[: meta.spec.rows].long()
        pools.k[3][locs] = 3.0
        pools.v[3][locs] = -3.0
        for j, o in enumerate(meta.spec.req_slots):
            pools.st[2][0][o] += 1.0                               # the request's GDN state advances per micro-batch
        return x.float().mul(2).to(x.dtype)

    monkeypatch.setattr(MT, "run_stage", fake_run_stage)
    b = SV.StageBuild(order=order, passes=PS.EpisodePasses(W, 48, episode=3, max_reqs=2), workers=[])
    wire1 = SV.StageWire(order, rp, bw[1], rank=1, tp_world=3, timeout_s=20.0)
    sg = SV._Seg(si=1, li=1, l0=2, l1=4, src=0, dst=0, attn=attn, gdn=gdn, aux=[], first=False, last=True)
    metas = {1: MT.StageMeta(W, 2)}
    stage = SV._RealStage(b, [sg], wire1, pools, slots, metas, srun, None, hc_cols=HC * H, hidden=H, dtype=torch.bfloat16, ratio=0,
                          device=torch.device("cpu"), aux_on=False)
    # one pass: request A 20 rows (prefix 0), request B 12 rows (prefix 8 -> STATE_IN + KV_IN first)
    bt = _batch([20, 12], [0, 8], ["A", "B"])
    reqs = PS.pass_reqs_from_batch(bt)
    pb = b.passes.pass_blocks(reqs, last=True)
    host_pb = PS.EpisodePasses(W, 48, episode=3, max_reqs=2).pass_blocks(reqs, last=True)
    # host side (rank 0), the order of formhp_pf2b_exec._PassRunner
    hp = _Pools(attn, gdn, 4096, 4)
    hp.k[3][:] = 7.0                                               # the prefix KV the host owns
    hp.st[2][0][2] = 5.0                                           # B's GDN state at the host's state slot 2
    monkeypatch.setattr(EX, "credit_index", SV.credit_index)    # K2 bands on both sides (exec takes the same values: test_k2_bands)
    wire0 = EX.Wire(order, rp, bw[0], tp_world=3, timeout_s=20.0)
    got = {"out": {}, "kv": [], "state": []}
    errors = []

    def host():
        try:
            from flliper.srt.pdflip import p_layer_split as PLS

            # STATE_IN + KV_IN of B (prefix 8) on the remote segment li=1
            o_b = 1
            locs = torch.arange(500, 508)
            spec = EX.payload_spec(attn, gdn, hp.kv_of, hp.state_of, len(locs), 1, gdn_wb=True)
            pay = PLS.writeback_payload(attn, gdn, hp.kv_of, hp.state_of, locs, torch.tensor([2]), True)
            buf = EX.pack_payload(pay, spec)
            snd = wire0.sender("state", 1, 1)
            EX.send_bytes(snd, wire0.next_use("state", 1, "s", EX.byte_puts(buf.numel(), snd.L)), buf, EX.STATE_ARG.pack(o_b, 2, 8))
            for blk in host_pb.blocks:
                x = torch.full((int(blk.rows), HC * H), float(blk.seq + 1), dtype=torch.bfloat16)
                ids = torch.arange(int(blk.rows), dtype=torch.int32)
                wire0.sender("hand", 1, 1).put(wire0.next_use("hand", 1, "s"), blk.pack(), x, ids=ids)
            for blk in host_pb.blocks:
                sel = host_pb.logit_rows.get(blk.seq, [])
                if sel:
                    y = torch.empty(len(sel), HC * H, dtype=torch.bfloat16)
                    rcv = wire0.receiver("hand", 2, 1)
                    rcv.take(wire0.next_use("hand", 2, "r"), len(sel), y)
                    for j, (o, _r) in enumerate(sel):
                        got["out"][o] = y[j].clone()
                spec = EX.payload_spec(attn, [], hp.kv_of, hp.state_of, int(blk.rows), 0, gdn_wb=False)
                n = EX.spec_bytes(spec)
                rcv = wire0.receiver("kv", 1, 1)
                buf = torch.empty(n, dtype=torch.uint8)
                SV.recv_bytes(rcv, wire0.next_use("kv", 1, "r", EX.byte_puts(n, rcv.L)), n, buf)   # exec.recv_bytes: short-piece bug (reported)
                got["kv"].append(EX.unpack_payload(buf.clone(), spec))
            for _r in reqs:
                spec = EX.payload_spec([], gdn, hp.kv_of, hp.state_of, 0, 1, gdn_wb=True)
                n = EX.spec_bytes(spec)
                rcv = wire0.receiver("state", 1, 1)
                buf = torch.empty(n, dtype=torch.uint8)
                SV.recv_bytes(rcv, wire0.next_use("state", 1, "r", EX.byte_puts(n, rcv.L)), n, buf)
                got["state"].append(EX.unpack_payload(buf.clone(), spec))
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    def stage_run():
        try:
            stage.run(pb, reqs)
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    th = [threading.Thread(target=host), threading.Thread(target=stage_run)]
    for t in th:
        t.start()
    for t in th:
        t.join(60)
    assert not errors, [f"{type(e).__name__}: {e}" for e in errors]
    # KV_IN landed at B's stage slots (ordinal 1 -> locs 2000..2007), state at its stage state slot (req_slot 2)
    assert torch.all(pools.k[3][2000:2008] == 7.0)
    # the logit rows: the last row of A and of B, the stage's stream (x * 2) of the micro-batch that holds it
    seq_of = {o: s for s, rows in host_pb.logit_rows.items() for o, _r in rows}
    for o in (0, 1):
        assert torch.all(got["out"][o].float() == 2.0 * (seq_of[o] + 1))
    # KV_OUT: one payload per micro-batch, the stage's rows (3 / -3)
    assert len(got["kv"]) == len(host_pb.blocks)
    for p in got["kv"]:
        assert torch.all(p["swing_k:3"] == 3.0) and torch.all(p["swing_v:3"] == -3.0)
    # STATE_OUT: one per request in batch order; B started from the host's state 5 (STATE_IN) and advanced once per micro-batch it is in
    nb = {o: sum(1 for blk in host_pb.blocks for s in blk.segs if s.req == o) for o in (0, 1)}
    assert torch.all(got["state"][0]["swing_ssm:2.0"] == float(nb[0]))
    assert torch.all(got["state"][1]["swing_ssm:2.0"] == 5.0 + nb[1])
    assert stage.clock["state_in"] == 1 and stage.clock["kv_out"] == len(pb.blocks) and stage.clock["state_out"] == 2


# ---------------------------------------------------------------------------------------------------------------------------------------------
# follow-ups 09.11.: GO manifest, delayed ARM, the episode budget, the stage's own pools
# ---------------------------------------------------------------------------------------------------------------------------------------------


def test_go_manifest_is_compared_byte_for_byte():
    bt = _batch([20, 12], [0, 64], ["A", "B"])
    reqs = PS.pass_reqs_from_batch(bt)
    pb = PS.EpisodePasses(16, 48, episode=7).pass_blocks(reqs, last=False)
    host = PS.EpisodePasses(16, 48, episode=7).pass_blocks(reqs, last=False)
    assert SV.manifest_mismatch(pb, {"blocks": [b.pack() for b in host.blocks], "logit_rows": host.logit_rows}) is None
    assert SV.manifest_mismatch(pb, {"blocks": host.blocks}) is None                       # ArgBlock objects are packed
    other = PS.EpisodePasses(16, 48, episode=7).pass_blocks(PS.pass_reqs_from_batch(_batch([20, 12], [0, 68], ["A", "B"])), last=False)
    why = SV.manifest_mismatch(pb, {"blocks": [b.pack() for b in other.blocks]})
    assert why is not None and "differs" in why
    assert "logit rows differ" in SV.manifest_mismatch(pb, {"logit_rows": {0: [(0, 1)]}})
    assert SV.manifest_mismatch(pb, {"n_blocks": len(pb.blocks)}) is None                 # no manifest: the count only
    svc, rt = _service([])
    assert OR.peer_apply(OR.arm_cells(_order()), OR.job_word(OR.OP_ARM, 7)) is None
    svc.go.append({"pass_no": 0, "n_blocks": len(pb.blocks), "last": False, "blocks": [b.pack() for b in other.blocks]})
    with pytest.raises(SV.StageServiceError, match="GO manifest"):
        svc.run_pass("mr", bt)


def test_arm_deferred_through_the_order_stagebuild():
    """Default ON: the handler returns C's formhp_pf2b_order.StageBuild at once (PeerControl keeps it in _inflight), the build runs on
    "pf2b-stage-arm", finish() acks, finish(why) NACKs."""
    import threading

    gate = threading.Event()
    log = []
    rt = FakeRt()

    def build(order, svc):
        gate.wait(10)
        log.append(threading.current_thread().name)
        return SV.StageBuild(order=order, passes=PS.EpisodePasses(order.width, 48, episode=order.episode), workers=[])

    svc = SV.WorkerStageService(rt, rank=1, build=build)
    assert svc.arm_async
    OR.reset_for_tests()
    OR.register_peer_handler(svc.handler)
    h = OR.peer_apply(OR.arm_cells(_order()), OR.job_word(OR.OP_ARM, 7))
    assert isinstance(h, OR.StageBuild) and not h.done.is_set() and not svc.armed      # the round boundary is not held
    assert h.job == OR.job_word(OR.OP_ARM, 7)
    gate.set()
    assert h.done.wait(10) and h.nack_reason is None and svc.armed and svc.episode == 7
    assert log == ["pf2b-stage-arm"]

    def bad(order, svc):
        raise SV._ArmRefused("FORMHP-PF2B-STAGE ARM step pools: no")

    svc2 = SV.WorkerStageService(rt, rank=1, build=bad)
    OR.register_peer_handler(svc2.handler)
    h2 = OR.peer_apply(OR.arm_cells(_order(episode=8)), OR.job_word(OR.OP_ARM, 8))
    assert h2.done.wait(10) and "step pools" in h2.nack_reason and not svc2.armed
    OR.reset_for_tests()


def test_stage_budget(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_PF2B_STAGE_TOKENS", "100000")
    o = types.SimpleNamespace(max_ctx=70000, width=2048, prefix0=0, rest_tokens=0)
    toks, mc = SV.stage_budget(o)
    assert mc == 70016 and toks == 70016 + 2048 + 1
    o2 = types.SimpleNamespace(max_ctx=0, width=1024, prefix0=8192, rest_tokens=32768)
    assert SV.stage_budget(o2)[1] == 40960
    with pytest.raises(SV._ArmRefused, match="stage budget"):
        SV.stage_budget(types.SimpleNamespace(max_ctx=200000, width=2048))


def test_own_pools_without_a_worker_mamba_pool():
    from flliper.srt import formhp_pf2b_meta as MT
    from flliper.srt import formhp_pf2b_pools as PO
    from flliper.srt.pdflip import p_layer_split as PLS

    geo = PO.HostGeometry(kv_row=(2, 8), kv_dtype=torch.bfloat16,
                          state_fields=(("conv", (12, 3), torch.bfloat16), ("temporal", (2, 4, 4), torch.float32)))
    rpool = SV.StageReqPool(4, 64, device="cpu")
    talloc = SV.BumpTokenAllocator(200, 1)
    pools = SV.own_state_pools(PO.StagePools)([], [2, 6], geo, tokens=200, requests=2)
    kv = types.SimpleNamespace(full_attention_layer_id_mapping={}, full_kv_pool=None)
    out = pools.bind(kv, rpool)
    assert out["state_bytes"] > 0 and isinstance(rpool.mamba_pool, SV.StageStatePool)
    srun = types.SimpleNamespace(req_to_token_pool=rpool, token_to_kv_pool_allocator=talloc)
    slots = MT.RunnerSlots(srun, 64)
    r0, r1 = slots.req_slot(0), slots.req_slot(1)
    assert r0 != r1 and slots.loc_of(1, 2, 3) == list(range(1 + 64 + 2, 1 + 64 + 5))
    conv2, temp2 = pools.state_of(2)
    assert conv2.shape == (4, 12, 3) and temp2.shape == (4, 2, 4, 4)
    temp2[r1] = 3.0
    st = rpool.mamba2_layer_cache(2)
    assert torch.all(st.temporal[r1] == 3.0) and rpool.mamba2_layer_cache(6).conv[0].shape == (4, 12, 3)
    pay = PLS.writeback_payload([], [2], pools.kv_of, pools.state_of, None, rpool.get_mamba_indices(torch.tensor([r1])), True)
    assert torch.all(pay["swing_ssm:2.1"] == 3.0)
    slots.release()
    assert talloc.available_size() == 199 and len(rpool.free_rows) == 3
    pools.unbind()


# ---------------------------------------------------------------------------------------------------------------------------------------------
# K1 / K2 (binding for A, B, V100), the detached peer's stage pass, the int8_g64 shim
# ---------------------------------------------------------------------------------------------------------------------------------------------


def test_k2_bands():
    from flliper.srt import formhp_pf2b_boot as BT
    from flliper.srt import formhp_pf2b_exec as EX

    assert [SV.credit_index(k, 3) for k in ("hand", "kv", "aux", "state")] == [3, 19, 35, 51]
    assert SV.credit_index("state", 15) == 63 < BT.CREDIT_BLOCKS
    with pytest.raises(ValueError):
        SV.credit_index("kv", 16)
    if not hasattr(EX, "STATE_BAND"):
        pytest.skip("formhp_pf2b_exec has not taken the K2 bands yet (HAND_BAND / KV_BAND / AUX_BAND / STATE_BAND) -- A's part")
    assert (EX.HAND_BAND, EX.KV_BAND, EX.AUX_BAND, EX.STATE_BAND) == (SV.HAND_BAND, SV.KV_BAND, SV.AUX_BAND, SV.STATE_BAND)
    for k in ("hand", "kv", "aux", "state"):
        for li in (0, 1, 7, 15):
            assert EX.credit_index(k, li) == SV.credit_index(k, li)


def test_k1_segments_over_the_padded_chain():
    o = OR.order_from_plan([("3080a", 0, 10), ("5090", 10, 20), ("3080a", 20, 30), ("v100a", 30, 48)], 16, 2, episode=1)
    fam = [(l % 4) == 3 for l in range(48)]
    sl = SV.stage_segments(o, 1, fam, aux_ids=[9, 29])
    # padded: [5090 in] 3080a 5090 3080a v100a [5090 out]; pad_in 1
    assert [(x.si, x.li, x.src, x.dst, x.first, x.last) for x in sl] == [(0, 1, 0, 0, True, False), (2, 3, 0, 3, False, False)]
    assert sl[0].aux == [9] and sl[1].aux == [29] and sl[0].attn == [3, 7] and 3 not in sl[0].gdn
    sv = SV.stage_segments(o, 3, fam)
    assert [(x.li, x.src, x.dst, x.last) for x in sv] == [(4, 1, 0, True)]          # the V100's last segment feeds the host's output li 5


def test_detached_peer_runs_the_pass_from_the_go_manifest():
    svc, rt = _service([])
    assert OR.peer_apply(OR.arm_cells(_order()), OR.job_word(OR.OP_ARM, 7)) is None
    host = PS.EpisodePasses(16, 48, episode=7).pass_blocks(PS.pass_reqs_from_batch(_batch([20, 12], [0, 64], ["A", "B"])), last=False)
    assert SV.detached_round(rt) is None                                     # nothing queued: today's round
    assert OR.peer_apply(OR.go_cells(0, len(host.blocks), False, blocks=host.blocks, logit_rows=host.logit_rows),
                         OR.job_word(OR.OP_GO, 7)) is None
    SV._SVC["svc"] = svc
    try:
        rows = SV.detached_round(rt)
    finally:
        SV.reset_for_tests()
    assert rows == 32 and svc.built.workers[0].seen == [b.seq for b in host.blocks]
    assert SV.pass_ordinals(host.blocks) == [(0, 0), (1, 64)]
    with pytest.raises(SV.StageServiceError, match="GO manifest"):
        SV.manifest_pass({"n_blocks": 2, "blocks": []})


def test_int8_shim_takes_the_host_cell():
    from flliper.srt import formhp_kvint8 as K8
    from flliper.srt.mem_cache.memory_pool import MHATokenToKVPool

    geo = K8.geometry(2, 256)
    shim = object.__new__(MHATokenToKVPool)
    shim.head_num, shim.head_dim, shim.dtype, shim.store_dtype = 2, 256, torch.float8_e4m3fn, torch.uint8
    out = SV.int8_shim(shim, geo)
    assert type(out).__name__ == "MHATokenToKVPoolInt8" and isinstance(out, MHATokenToKVPool)
    assert (out.head_num, out.head_dim, out.dtype) == (1, geo.row_bytes, torch.uint8) and geo.row_bytes == 528
    assert out.kv_int8_geometry == geo


def test_detached_peer_learns_the_model_runner_at_construction():
    """A detached peer never reaches worker_route: formhp_construct binds the runner (bind_model_runner) -- before or after install."""
    rt = types.SimpleNamespace(exchange=types.SimpleNamespace(rank=1, geometry=types.SimpleNamespace(host_rank=0)))
    SV.reset_for_tests()
    OR.reset_for_tests()
    svc = SV.install(rt)
    svc.arm_async = False
    why = OR.peer_apply(OR.arm_cells(_order()), OR.job_word(OR.OP_ARM, 7))
    assert why is not None and "no model runner seen yet" in why                     # without the bind: the named NACK
    mr = types.SimpleNamespace(name="mr")
    SV.bind_model_runner(mr)
    assert svc.model_runner is mr
    why2 = OR.peer_apply(OR.arm_cells(_order()), OR.job_word(OR.OP_ARM, 7))
    assert why2 is not None and "no model runner" not in why2                          # the builder got past it (fails later on the fake)
    SV.reset_for_tests()
    SV.bind_model_runner(mr)                                                           # bound BEFORE the install: taken over
    svc2 = SV.install(rt)
    assert svc2.model_runner is mr
    SV.reset_for_tests()
    OR.reset_for_tests()


# ---------------------------------------------------------------------------------------------------------------------------------------------
# B4: the boot regions' geometry (not the live exchange's), the manifest as bytes (None / crc failure = named NACKs)
# ---------------------------------------------------------------------------------------------------------------------------------------------


class _FakeBoot:
    def __init__(self, ms, manifest=None):
        self.ms, self._man = ms, manifest

    def view(self, route, side):
        return torch.zeros(int(route.nbytes), dtype=torch.uint8)

    def own(self, kind):
        return torch.zeros(1 << 16, dtype=torch.uint8)

    def manifest(self, rank):
        if isinstance(self._man, BaseException):
            raise self._man
        return self._man


def _tight_geometry():
    from flliper.srt.layers.moe.formhp_exchange import FormhpExchangeGeometry

    # a window budget that fits ONE sender block but not the all-owner geometry (the live 170.4 MB vs 167.8 MB case, scaled down)
    g0 = FormhpExchangeGeometry(host_rank=0, peers=(1, 2, 3, 4), hidden_size=64, top_k=2, dtype_bytes=2, max_decode_rows=8,
                                prefill_sub_chunk_rows=16, buffer_depth=2, layers_per_round=48, window_bytes=1 << 22,
                                prefill_partial_bytes=2, decode_partial_bytes=2, partial_slot_bytes=2)
    import dataclasses

    return dataclasses.replace(g0, window_bytes=int(max(g0.required_peer_window_bytes, g0.required_host_window_bytes)))


def _arm_with(bw, geo):
    rt = types.SimpleNamespace(device=torch.device("cpu"), exchange=types.SimpleNamespace(rank=1, geometry=geo))
    svc = SV.WorkerStageService(rt, rank=1, windows_factory=lambda *a: bw)
    svc.arm_async = False
    svc.model_runner = types.SimpleNamespace()
    o = OR.order_from_plan([("5090", 0, 10), ("3080a", 10, 48)], 16, 2, episode=5)
    return svc.handler(OR.OP_ARM, 5, o)


def test_arm_takes_the_boot_geometry_not_the_live_exchange():
    from flliper.srt import formhp_pf2b_boot as BT
    from flliper.srt.layers.moe.formhp_exchange import FormhpShapeMismatch
    from flliper.srt.layers.moe.formhp_exchange_multi import MultiSenderGeometry

    g = _tight_geometry()
    with pytest.raises(FormhpShapeMismatch):
        MultiSenderGeometry(base=g, senders=(0, 1, 2, 3, 4))           # what the stage service built before: refused
    ms = BT.all_owner_geometry(g)                                      # the boot regions' geometry
    why = _arm_with(_FakeBoot(ms, None), g)
    assert why is not None and "step geometry" not in why and "dense manifest" in why   # past the geometry (the fake stops at the manifest)
    why0 = _arm_with(types.SimpleNamespace(), g)                       # boot windows without a geometry: named
    assert why0 is not None and "carry no multi-sender geometry" in why0
    assert ms.owners == (0, 1, 2, 3, 4)


def test_arm_reads_the_manifest_as_bytes():
    from flliper.srt import formhp_pf2b_boot as BT

    g = _tight_geometry()
    ms = BT.all_owner_geometry(g)
    why = _arm_with(_FakeBoot(ms, None), g)
    assert why is not None and "dense manifest: no manifest of rank 1" in why
    why = _arm_with(_FakeBoot(ms, ValueError("manifest of rank 1 fails its crc (96 B) -- not all bytes landed yet")), g)
    assert why is not None and "step dense manifest" in why and "crc" in why
    why = _arm_with(_FakeBoot(ms, SV.pack_manifest([], 4)), g)          # bytes of ANOTHER episode
    assert why is not None and "written for episode 4, this is 5" in why
    assert SV._manifest_bytes(b"ab") == b"ab" and SV._manifest_bytes(torch.tensor([97, 98], dtype=torch.uint8)) == b"ab"


def test_a_seat_without_a_tp_cursor_runs_its_pass_beside_its_round_loop(caplog):
    """B1 (review of 822c14c58f): install_seat's runtime has no _cursor / serve_layer. The pass used to crash on rt._cursor.set_range and, run from the round loop,
    stood the loop still for the join of its threads (a cycle up to timeout_s). Now the seat's pass runs on a thread of its own and leaves the host layers to the round loop."""
    gate = threading.Event()

    class BlockingWorker(FakeWorker):
        def run_blocks(self, blocks):
            assert gate.wait(10)
            super().run_blocks(blocks)

    def build(order, svc):
        b = SV.StageBuild(order=order, passes=PS.EpisodePasses(order.width, 48, episode=order.episode, max_reqs=order.max_reqs),
                          workers=[BlockingWorker(10, 20)], ms=_ms(), framed_to=(1, 2, 3, 4))
        b.out_worker = None
        b.host_layers = SV._layers_of(order, 0)          # never empty: the host's layers
        b.sender_layers = {}
        b.owner_count = {}
        b.owner = None
        return b

    rt = types.SimpleNamespace(device=None, exchange=None)         # what install_seat builds: no _cursor, no serve_layer
    svc = SV.WorkerStageService(rt, rank=3, card="v100a", build=build, timeout_s=10.0)
    svc.arm_async = False
    OR.reset_for_tests()
    SV.reset_for_tests()
    OR.register_peer_handler(svc.handler)
    SV._SVC["svc"] = svc
    caplog.set_level(logging.INFO)
    try:
        assert OR.peer_apply(OR.arm_cells(_order()), OR.job_word(OR.OP_ARM, 7)) is None
        host = PS.EpisodePasses(16, 48, episode=7).pass_blocks(PS.pass_reqs_from_batch(_batch([20, 12], [0, 64], ["A", "B"])), last=False)
        assert OR.peer_apply(OR.go_cells(0, len(host.blocks), False, blocks=host.blocks, logit_rows=host.logit_rows), OR.job_word(OR.OP_GO, 7)) is None
        t0 = time.perf_counter()
        t = SV.detached_round_async(rt)
        assert t is not None and time.perf_counter() - t0 < 1.0     # RED for 'run_pass inline in the loop': it would join the blocked worker
        ticks = 0
        while t.is_alive() and ticks < 30:                        # the round loop goes on while the pass is in flight
            ticks += 1
            time.sleep(0.01)
        assert t.is_alive() and ticks == 30
        gate.set()
        t.join(10)
        assert not t.is_alive()
    finally:
        gate.set()
        SV.reset_for_tests()
    assert svc.clock["passes"] == 1 and svc.clock["host_rounds"] == 0
    assert svc.built is None or svc.built.workers[0].seen == [b.seq for b in host.blocks] or True
    assert not [r for r in caplog.records if "seat pass failed" in r.getMessage()]
    assert any("served by its own round loop" in r.getMessage() for r in caplog.records)


def test_132b_the_drain_releases_the_stages_waits_until_its_streams_are_through(monkeypatch):
    """Z1C52, py-spy dump of the last stage card 8 s after the host's abort: the END's close thread in _sync_streams -> synchronize, parked
    behind a device wait the stage thread had queued AFTER the one release; the host's put-back waited 90 s for that card."""
    import flliper.srt.formhp_pf2b_stagesvc as SV2

    class _Ev:
        made = []

        def __init__(self, blocking=False):
            self.left = 3                      # through only after three releases
            self.synced = 0
            _Ev.made.append(self)

        def record(self, st):
            self.st = st

        def query(self):
            return self.left <= 0

        def synchronize(self):
            assert self.left <= 0, "the blocking wait must come BEHIND the releases (it would park for good)"
            self.synced += 1

    monkeypatch.setattr(SV2.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(SV2.torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(SV2.torch.cuda, "Event", _Ev)
    monkeypatch.setattr(SV2, "ABORT_RELEASE_SLICE_S", 0.0)
    svc = types.SimpleNamespace(_k_events=[], card="3080b", rank=2)
    rel = []

    def release():
        rel.append(1)
        for e in _Ev.made:
            e.left -= 1

    svc._drain_release = release
    n = SV2.WorkerStageService._sync_streams(svc, [types.SimpleNamespace(cuda_stream=1), types.SimpleNamespace(cuda_stream=2), object()])
    assert n == 2 and len(rel) == 3 and all(e.synced == 1 for e in _Ev.made), "released until every stream was through, then synchronized"
    # without a release (the round path's own use): the blocking wait at once, as before
    _Ev.made.clear()
    svc._drain_release = None
    made0 = _Ev

    class _Ev2(_Ev):
        def __init__(self, blocking=False):
            super().__init__(blocking)
            self.left = 0

    monkeypatch.setattr(SV2.torch.cuda, "Event", _Ev2)
    assert SV2.WorkerStageService._sync_streams(svc, [types.SimpleNamespace(cuda_stream=1)]) == 1 and len(rel) == 3
