"""formhp-pf2b-runner-1108 REAL_RUNNER step 1: the host pass executor (formhp_pf2b_exec) on the CPU with fakes.

* the episode's life as events: plan ready -> booking -> place swap -> regions -> V100 capability -> ARM -> ack -> GO per pass -> END;
* every refusal by name, today's path (None) and the booking / swap back: not ready, planner verdict, booking refused, V100 household
  missing, swap not ready / refused, regions do not fit, V100 without STAGE, ARM NACK, a forward that is no stage pass (END BREAK);
* a stage pass: blocks from the batch, the host's segment, hand-offs to / from a fake remote stage, the output link, KV landing, STATE home,
  the logit rows in the scheduler's order; the input link when the chain starts on another card;
* an error mid-pass is a NAMED abort (StageAbort, END ABORT), never a silent re-run;
* the seam without an episode is untouched; the FORMHP-PF2B-RUN line.
"""

from __future__ import annotations

import types

import pytest
import torch

from flliper.srt import formhp_pf2b_book as B
from flliper.srt import formhp_pf2b_boot as BT
from flliper.srt import formhp_pf2b_exec as X
from flliper.srt import formhp_pf2b_order as OR
from flliper.srt import formhp_pf2b_regions as RG
from flliper.srt import formhp_vram_haus as VH
from flliper.srt.formhp_pf2b_stages import Stage
from flliper.srt.layers.moe import formhp_control as FC
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

H, HC = 4, 2


class FakeHaus:
    def __init__(self, ok=True):
        self.ok, self.asks, self.ends = ok, [], []

    def pass_start(self, ask):
        self.asks.append(ask)
        return VH.Grant(ok=self.ok, room_delta_mib=ask.need_mib, room_target_mib=ask.need_mib, from_free_mib=0.0, from_pool_mib=0.0,
                        lend_slots=7, to_partner=7, to_cpu=0, wait="", max_wait_ms=0.0, reason="fits" if self.ok else "min does not fit")

    def pass_end(self, next_admitted, event=-1, why="", room_mib=None):
        self.ends.append(why)


class FakeControl:
    def __init__(self, nack_ops=()):
        self.sent, self.nack_ops, self.acked = [], set(nack_ops), True

    def preflight(self, n):
        return None

    def send(self, cells, fp, *, kind, job):
        assert kind == FC.KIND_STAGE
        self.sent.append((OR.split_job(job)[0], cells.copy()))
        return len(self.sent)

    def verify(self, block=False):
        return self.acked

    def take_nacks(self, job):
        return [{"peer": 1}] if OR.split_job(job)[0] in self.nack_ops else []

    def ops(self):
        return [OR.OP_NAME[o] for o, _c in self.sent]


class FakeSwap:
    def __init__(self, ready_after=1):
        self.n, self.after, self.ended = 0, ready_after, False

    def step(self):
        self.n += 1
        return True

    @property
    def ready(self):
        return self.n >= self.after and not self.ended

    def request_end(self):
        self.ended = True


class FakeEp:
    def __init__(self, plan, ready=True, verdict="stages"):
        self.plan, self._ready, self.verdict = plan, ready, verdict
        self.ended, self.booking, self.cascade, self.prefix0, self.rest_rows = False, None, None, 0, 4096

    @property
    def ready(self):
        return self._ready and not self.ended


def plan_of(stages, need=None):
    st = [Stage(c, a, b, 0) for c, a, b in stages]
    nm = need or {c: 100.0 for c, _a, _b in stages}
    return types.SimpleNamespace(verdict="stages", width=8, stages=st, need_mib=nm, wall_ms=100.0)


class Mode:
    def __init__(self, extend=True, verify=False):
        self.e, self.v = extend, verify

    def is_extend(self):
        return self.e

    def is_target_verify(self):
        return self.v


def batch(lens, prefix=None, slots=None, extend=True, logprob=False):
    prefix = prefix or [0] * len(lens)
    slots = slots or list(range(1, len(lens) + 1))
    T = sum(lens)
    return types.SimpleNamespace(forward_mode=Mode(extend), extend_seq_lens_cpu=list(lens), extend_prefix_lens_cpu=list(prefix),
                                 req_pool_indices=torch.tensor(slots), input_ids=torch.arange(T) + 100, return_logprob=logprob,
                                 batch_size=len(lens), out_cache_loc=torch.zeros(T, dtype=torch.int64))


class FakePools:
    """2 attention-free toy layers per segment: GDN state = one fp32 [1, 3] per layer; KV of layer 3 (QSA) = [n, 2]."""

    def __init__(self):
        self.k = torch.zeros(64, 2)
        self.v = torch.zeros(64, 2)
        self.st = {l: torch.zeros(8, 3) for l in range(8)}
        self.ratio = 0

    def kv_of(self, l):
        return self.k, self.v

    def state_of(self, l):
        return (self.st[l],)

    def qsa_ck(self, l):
        return None

    def has_qsa(self):
        return False

    def locs(self, slot, pos0, n):
        return torch.arange(pos0, pos0 + n, dtype=torch.int64) + 16 * int(slot) % 48

    def state_idx(self, slot):
        return torch.tensor([int(slot)])


def toy(x, l0, l1):
    return x + float(l1 - l0)


class FakeSender:
    def __init__(self, wire, kind, li, dst):
        self.wire, self.kind, self.li, self.dst = wire, kind, li, dst
        self.L = X.byte_layout(1 << 16) if kind != "hand" else types.SimpleNamespace(hc_row_bytes=HC * H * 2)

    def put(self, seq, arg, hc, ids=None):
        self.wire.log.append(("put", self.kind, self.li, self.dst, seq, tuple(hc.shape)))
        if self.kind == "hand":
            self.wire.remote(self.li, seq, hc)


class FakeReceiver:
    def __init__(self, wire, kind, li, src):
        self.wire, self.kind, self.li, self.src = wire, kind, li, src
        self.L = X.byte_layout(1 << 16) if kind != "hand" else types.SimpleNamespace(hc_row_bytes=HC * H * 2)

    def take(self, seq, rows, out_hc, out_arg=None, out_ids=None):
        self.wire.log.append(("take", self.kind, self.li, self.src, seq, rows))
        if self.kind == "hand":
            out_hc.copy_(self.wire.inbox[(self.li, seq)][:rows])
        elif self.kind == X.AUX_KIND:
            out_hc.view(torch.uint8).fill_(0x3F)
        else:
            out_hc.zero_()


class FakeWire:
    """The remote stages as a toy: a hand-off into remote segment si runs it and lands its output in the next link's inbox."""

    def __init__(self, run, fail_at=None):
        self.run, self.log, self.inbox, self.use = run, [], {}, {}
        self.segs = run.order.plan_segments()
        self.padded, self.pad_in = X.link_segments(self.segs)
        self._pb_id, self._blocks = None, []

    def next_use(self, kind, li, side, n=1):
        k = (kind, li, side)
        u = self.use.get(k, 0)
        self.use[k] = u + n
        return u

    def sender(self, kind, li, dst):
        return FakeSender(self, kind, li, dst)

    def receiver(self, kind, li, src):
        return FakeReceiver(self, kind, li, src)

    def remote(self, li, u, x):
        """li = the receiving padded index, u = the link's use (every block crosses a hand link into a remote segment); run every remote
        segment from there until the host again."""
        pb = self.run.current_pb
        if id(pb) != self._pb_id:
            self._pb_id = id(pb)
            self._blocks.extend(pb.blocks)
        blk = self._blocks[u]
        j = li
        if x.shape[1] == H:   # the input link: embedding rows -> the stream
            x = x.repeat(1, HC)
        while j < len(self.padded) and self.padded[j][0] != X.HOST:
            c, a, b = self.padded[j]
            x = toy(x, a, b)
            j += 1
        k = self.use.get(("hand", j, "out"), 0)
        if j == len(self.padded) - 1 and self.padded[j][1] == self.padded[j][2]:   # the output link: only the logit rows
            sel = pb.logit_rows.get(blk.seq, [])
            if not sel:
                return
            x = x[[r for _o, r in sel]]
        self.use[("hand", j, "out")] = k + 1
        self.inbox[(j, k)] = x


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    X.reset_for_tests()
    OR.reset_for_tests() if hasattr(OR, "reset_for_tests") else None
    B._HOST_EXTRA["mib"] = 0.0
    monkeypatch.setattr(FC, "tier_map_digest", lambda m, prefer_host=False: b"fp000000")
    monkeypatch.setattr(RG, "plan_regions", lambda ms, segs, ho, **kw: types.SimpleNamespace(routes=_all_routes(segs), regions={}))
    monkeypatch.setattr(BT, "fits", lambda rp, specs: None)
    yield
    X.reset_for_tests()


def _all_routes(segs):
    from flliper.srt.formhp_pf2b_regions import Route

    keys = []
    for li in range(1, len(segs)):
        keys.append(("hand", OR.RANKS[segs[li - 1][0]], OR.RANKS[segs[li][0]], li))
    for li, (c, _a, _b) in enumerate(segs):
        r = OR.RANKS[c]
        if r:
            keys.extend([("kv", r, 0, li), ("state", 0, r, li), ("state", r, 0, li), ("part", 0, r, -1), ("aux", r, 0, li)])
    return {k: Route(k[0], k[1], k[2], "formhp-pf2b-" + k[0], 0, 1024)      # S5a: a V100 owner's windows are region parts like every other (no external window)
            for k in keys}


class FakeBoot:
    def __init__(self, writer=True, state_reqs=16, zero=True, zero_ready=True):
        self.specs, self.written = {}, {}
        self.capacity = types.SimpleNamespace(state_reqs=state_reqs)
        self.zero_calls, self.zero_event = [], None
        self._zero_ready = [bool(zero_ready)]
        if not writer:
            self.write_manifest = None
        if not zero:
            self.zero_own = None

    def zero_own(self, rank=None, *, sync=True):
        self.zero_calls.append(bool(sync))
        rd = self._zero_ready
        self.zero_event = types.SimpleNamespace(query=lambda: rd[0])
        return 0

    def write_manifest(self, rank, data):
        self.written[int(rank)] = bytes(data)
        return len(data)


def make(stages, *, haus=None, swap=None, control=None, v100_seats=0, replies=None, stage_fn=None, wire_fail=None, boot=None, host_rt=None,
         mr=None, v100_starter=None):
    haus = haus if haus is not None else {c: FakeHaus() for c in range(5)}
    ctl = control or FakeControl()
    bw = boot if boot is not None else FakeBoot()
    finals = []

    def final(mr, fb, rows, reqs, aux, pr):
        out = [rows[pr.run.passes.ordinal[r.rid]] for r in reqs]
        finals.append(out)
        return out

    def sfn(mr, fb, blk, l0, l1, x, first, pr):
        if stage_fn is not None:
            stage_fn(blk, l0, l1)
        rt = pr.env.host_rt
        if rt is not None:   # the host MoE of every host layer: one window each, through the host runtime's cursor
            for l in range(l0, l1):
                rt._cursor.expect(l, "test")
                rt._cursor.advance()
        if first:
            rows = pr._rows_of(blk)
            x = fb.input_ids[rows].float().unsqueeze(1).repeat(1, HC * H)
        return toy(x, l0, l1)

    env = X.HostEnv(control=ctl, live_map=object(), v100_seats=v100_seats, v100_replies=(lambda: replies) if replies is not None else None,
                    boot=lambda: bw, swap_builder=(lambda p, b, mr: swap) if swap is not False else None,
                    haus_get=lambda c: haus.get(c), ms=None, tp_world=3, stage_fn=sfn, pools=FakePools(), final_fn=final, host_rt=host_rt,
                    v100_starter=v100_starter, weight_bytes=lambda kinds: len(kinds) << 20)

    def wf(run, mr):
        w = FakeWire(run)
        run._wire_obj = w
        return w

    ex = X.HostPassExecutor(env_factory=lambda: env, ep_source=lambda: holder["ep"], wire_factory=wf)
    holder = {"ep": None}
    ep = FakeEp(plan_of(stages))
    holder["ep"] = ep
    return ex, ep, ctl, holder, finals, haus


MR = types.SimpleNamespace(model=types.SimpleNamespace(model=types.SimpleNamespace(hc_count=HC, hidden_size=H, embed_tokens=lambda ids: ids.float().unsqueeze(1).repeat(1, H))),
                          dtype=torch.float32)


def _expected(lens, stages):
    L = sum(b - a for _c, a, b in stages)
    out, o = [], 0
    for n in lens:
        o += n
        out.append(float(100 + o - 1 + L))
    return out


def test_life_ready_pass_and_end():
    stages = [("5090", 0, 3), ("3080a", 3, 8)]
    ex, ep, ctl, holder, finals, haus = make(stages, swap=FakeSwap())
    fb = batch([12, 6])
    out = ex.on_forward(MR, fb)          # plan -> book -> swap step (ready after 1) -> ARM -> ack -> READY -> a stage pass at once
    assert ex.run.phase == "ready" and ex.run.went
    assert ctl.ops()[:2] == ["ARM", "GO"]
    got = [float(r[0]) for r in out]
    assert got == _expected([12, 6], stages)
    assert haus[1].asks and ep.booking is not None
    # KV landing for the remote QSA segment (layers 3 and 7) and STATE home (GDN layers) per request
    kinds = {(k, op) for op, k, *_ in ex.run.wire.log}
    assert ("kv", "take") in kinds and ("state", "take") in kinds and ("hand", "take") in kinds
    ep.ended = True
    assert ex.on_forward(MR, batch([5])) is None
    assert ctl.ops()[-1] == "END" and int(ctl.sent[-1][1][0][1]) == OR.END_DONE
    assert ex.lines and "FORMHP-PF2B-RUN episode=1" in ex.lines[-1] and "stages=5090:[0,3),3080a:[3,8)" in ex.lines[-1] and "fallback=-" in ex.lines[-1]
    assert "layers_per_card=5090:3,3080a:5" in ex.lines[-1]


def test_input_link_when_the_chain_starts_elsewhere():
    stages = [("3080a", 0, 4), ("5090", 4, 8)]
    ex, ep, ctl, holder, finals, haus = make(stages, swap=FakeSwap())
    fb = batch([8, 4])
    ex2_out = ex.on_forward(MR, fb)
    puts = [l for l in ex.run.wire.log if l[0] == "put" and l[1] == "hand"]
    assert puts and puts[0][2] == 1 and puts[0][3] == OR.RANKS["3080a"] and puts[0][5][1] == H   # embedding rows into padded link 1
    assert [float(r[0]) for r in ex2_out] == _expected([8, 4], stages)


def _ready_then_pass(stages, **kw):
    ex, ep, ctl, holder, finals, haus = make(stages, **kw)
    fb = batch([8])
    return ex, ep, ctl, fb


@pytest.mark.parametrize("case,expect", [
    ("not_ready", None), ("verdict", "planner verdict pf2a"), ("book", "booking refused"), ("v100", "v100 household missing"),
    ("swap_none", "no place-swap builder"), ("fits", "regions do not fit"), ("cap", "not used by this plan"),
    ("cap_src", "no peer replies registered"), ("nack", "ARM refused"),
])
def test_refusals_run_todays_path(case, expect, monkeypatch):
    stages = [("5090", 0, 4), ("3080a", 4, 8)]
    kw = {"swap": FakeSwap()}
    if case == "book":
        kw["haus"] = {c: FakeHaus(ok=(c != 1)) for c in range(5)}
    if case == "v100":
        stages = [("5090", 0, 4), ("v100a", 4, 8)]
        kw["haus"] = {0: FakeHaus(), 1: FakeHaus(), 2: FakeHaus()}
    if case == "swap_none":
        kw["swap"] = False
    if case == "fits":
        monkeypatch.setattr(BT, "fits", lambda rp, specs: "hand too large")
    if case == "cap":
        kw.update(v100_seats=2, replies=[{"pf2b_stage": 1}, {"pf2b_stage": 0, "rank": 4}])
    if case == "cap_src":
        kw.update(v100_seats=2)
    if case == "nack":
        kw["control"] = FakeControl(nack_ops={OR.OP_ARM})
    ex, ep, ctl, holder, finals, haus = make(stages, **kw)
    if case == "not_ready":
        ep._ready = False
    if case == "verdict":
        ep._ready, ep.verdict = False, "pf2a"
    assert ex.on_forward(MR, batch([8])) is None
    if case == "not_ready":
        assert ex.run.phase == "plan" and not ctl.sent
        return
    assert ex.run.phase == "ended" and expect in ex.run.reason, ex.run.reason
    assert ex.on_forward(MR, batch([8])) is None           # the rest of the episode: today's path, no new attempt
    assert "GO" not in ctl.ops()
    if case == "nack":
        assert ctl.ops() == ["ARM", "END"] and int(ctl.sent[-1][1][0][1]) == OR.END_CANCEL
    if case == "book":
        # D4 + F4 (review 12.11.): the host's extra is DECIDED in the same decision but never booked -- a stand-in's answer is returned at once, a stage card's
        # refusal afterwards unwinds nothing on card 0 (the real-class pin: test_formhp_pf2b_d4_1111)
        assert haus[0].ends == ["pf2b dry host decision"] and B._HOST_EXTRA["mib"] == 0.0
    ep.ended = True
    ex.on_forward(MR, batch([8]))
    assert expect in ex.lines[-1]


def test_swap_not_ready_waits_for_the_next_event():
    sw = FakeSwap(ready_after=3)
    ex, ep, ctl, holder, finals, haus = make([("5090", 0, 4), ("3080a", 4, 8)], swap=sw)
    assert ex.on_forward(MR, batch([8])) is None and ex.run.phase == "swap" and not ctl.sent
    assert ex.on_forward(MR, batch([8])) is None and ex.run.phase == "swap"
    _ = ex.on_forward(MR, batch([8]))      # third step: ready -> ARM -> ack -> ready (and the pass may run)
    assert ctl.ops()[0] == "ARM"


def test_no_stage_pass_ends_the_episode_with_break():
    ex, ep, ctl, holder, finals, haus = make([("5090", 0, 4), ("3080a", 4, 8)], swap=FakeSwap())
    fb = batch([8])
    out = ex.on_forward(MR, fb)
    assert out is not None and ex.run.went
    assert ex.on_forward(MR, batch([8], logprob=True)) is None
    assert ctl.ops()[-1] == "END" and int(ctl.sent[-1][1][0][1]) == OR.END_BREAK
    assert ex.run.phase == "ended" and "logprob" in ex.run.reason
    assert "fallback=break: logprob rows wanted" in ex.lines[-1]
    assert sw_restored(ex)


def sw_restored(ex):
    return ex.run.swap is None or ex.run.swap.ended


def test_mid_pass_error_is_a_named_abort_at_the_pass_boundary():
    """S3 (decision: the server stays up -- a runtime hitch never stops it): the error of a stage pass is caught AT THE PASS BOUNDARY in exec.
    The Scheduler caller sees NO exception; the episode ends NAMED; END_ABORT + the release give the room back; every request of the batch goes
    through the scheduler's existing per-request abort; the batch is not replayed."""
    calls = {"n": 0}

    def boom(blk, l0, l1):
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("cuda says no")

    class Rq:                                                              # the scheduler's Req stand-in: the in-flight abort is the flag + to_finish (nan_purge pattern)
        def __init__(self, rid):
            self.rid, self.skip_radix_cache_insert, self.to_finish, self.origin_input_ids = rid, False, None, [1, 2, 3]

        @property
        def msgs(self):
            return [] if self.to_finish is None else [self.to_finish.message]

    ex, ep, ctl, holder, finals, haus = make([("5090", 0, 4), ("3080a", 4, 8)], swap=FakeSwap(), stage_fn=boom)
    fb = batch([12, 6])
    rqs = [Rq("r0"), Rq("r1")]
    fb.reqs = rqs
    assert ex.on_forward(MR, fb) is None                                   # never raises into the caller: the server keeps running
    assert ctl.ops()[-1] == "END" and int(ctl.sent[-1][1][0][1]) == OR.END_ABORT
    assert ex.run.phase == "ended" and ex.run.reason and "cuda says no" in ex.run.reason, ex.run.reason   # named
    assert ex.run.booking is None and sw_restored(ex)                      # the booking / swap went back, nothing occupies the cards anymore
    assert "fallback=abort" in ex.lines[-1]
    assert all(len(r.msgs) == 1 and "cuda says no" in r.msgs[0] for r in rqs), [r.msgs for r in rqs]       # every request ends aborted, named
    assert all(r.skip_radix_cache_insert is True and r.origin_input_ids == [1, 2, 3] for r in rqs)          # NOTHING of the aborted pass enters the radix tree; the in-flight request is not rewritten
    assert calls["n"] == 2 and len(finals) == 0                            # the batch ran ONCE into the abort: no replay, no finished forward


def test_stage_abort_is_caught_at_the_pass_boundary_not_at_the_scheduler():
    """S3 companion: the pass raises a StageAbort of its own (the named-mid-pass refusal form). The boundary handler in exec catches it --
    the caller of on_forward never sees the exception -- END_ABORT goes out, the booking is released, every request goes through the
    scheduler's existing per-request abort, and the reason stands on the line named."""
    calls = {"n": 0}

    def aborting(blk, l0, l1):
        calls["n"] += 1
        if calls["n"] == 2:
            raise X.StageAbort("host pool empty (test)")

    class Rq:
        def __init__(self, rid):
            self.rid, self.skip_radix_cache_insert, self.to_finish, self.origin_input_ids = rid, False, None, [1, 2, 3]

        @property
        def msgs(self):
            return [] if self.to_finish is None else [self.to_finish.message]

    ex, ep, ctl, holder, finals, haus = make([("5090", 0, 4), ("3080a", 4, 8)], swap=FakeSwap(), stage_fn=aborting)
    fb = batch([12, 6])
    rqs = [Rq("r0"), Rq("r1")]
    fb.reqs = rqs
    assert ex.on_forward(MR, fb) is None                                   # no exception reaches the caller: the server keeps running
    assert ctl.ops()[-1] == "END" and int(ctl.sent[-1][1][0][1]) == OR.END_ABORT
    assert ex.run.phase == "ended" and ex.run.reason and "host pool empty" in ex.run.reason, ex.run.reason
    assert ex.run.booking is None and sw_restored(ex)                      # room back, nothing occupied past the refusal
    assert any("fallback=" in ln and "host pool empty" in ln for ln in ex.lines), ex.lines     # named on the line, never silent
    assert all(len(r.msgs) == 1 and "host pool empty" in r.msgs[0] for r in rqs), [r.msgs for r in rqs]
    assert all(r.skip_radix_cache_insert is True and r.origin_input_ids == [1, 2, 3] for r in rqs)          # insert switched OFF at the source, request not rewritten
    assert calls["n"] == 2                                                 # ran into the abort once -- no second attempt on this batch


def test_seam_without_episode_is_one_read(monkeypatch):
    X.reset_for_tests(None)
    monkeypatch.setattr(X, "_haus_ep", lambda: None)
    assert X.host_forward(MR, batch([8])) is None
    assert X._EX["ex"] is None


def test_pure_helpers():
    segs, pin = X.link_segments([("3080a", 0, 4), ("5090", 4, 8), ("v100a", 8, 12)])
    assert pin == 1 and segs[0] == ("5090", 0, 0) and segs[-1] == ("5090", 12, 12) and len(segs) == 5
    segs, pin = X.link_segments([("5090", 0, 8)])
    assert pin == 0 and segs == [("5090", 0, 8)]
    L = X.byte_layout(1 << 20)
    assert L.required_bytes <= 1 << 20 and L.hc_row_bytes > (1 << 19) - 4096
    Lf = X.byte_layout(1 << 20, framed=True)
    assert Lf.required_bytes <= 1 << 20
    pools = FakePools()
    spec = X.payload_spec([3], [0, 1], pools.kv_of, pools.state_of, 5, 1, gdn_wb=True)
    pay = {k: torch.randn(shp).to(dt) for k, shp, dt in spec}
    buf = X.pack_payload(pay, spec)
    assert buf.numel() == X.spec_bytes(spec)
    back = X.unpack_payload(buf, spec)
    assert all(torch.equal(back[k], pay[k]) for k in pay)
    with pytest.raises(ValueError):
        X.pack_payload({k: v for k, v in list(pay.items())[1:]}, spec)
    assert X.logit_index([X.PassReq("a", 3, 0), X.PassReq("b", 5, 0)]) == [2, 7]
    assert X.pass_refusal(batch([4], extend=False)) == "not an extend"
    assert X.pass_refusal(batch([4], logprob=True)) == "logprob rows wanted"
    assert X.pass_refusal(batch([4])) is None
    assert X.credit_index("hand", 2) == 2 and X.credit_index("kv", 2) == X.KV_BAND + 2
    loc = torch.arange(16, 24)
    assert X.ck_locs(loc, range(4, 12), 4).tolist() == [4, 5]


def test_send_recv_bytes_roundtrip():
    got = []

    class S:
        L = X.byte_layout(4096)

        def put(self, seq, arg, hc, ids=None):
            got.append((seq, hc.reshape(-1).clone()))

    class R:
        L = S.L

        def take(self, seq, rows, out_hc, out_arg=None, out_ids=None):
            src = dict(got)[seq]
            out_hc.view(-1)[: src.numel()].copy_(src[: out_hc.numel()])

    buf = torch.randint(0, 255, (10000,), dtype=torch.uint8)
    n = X.send_bytes(S(), 5, buf)
    assert n == X.byte_puts(10000, S.L) and [s for s, _ in got] == list(range(5, 5 + n))
    out = torch.zeros(10000, dtype=torch.uint8)
    X.recv_bytes(R(), 5, 10000, out)
    assert torch.equal(out, buf)


# ---- follow-up (09.11.): recv_bytes short pieces, manifests, host rounds, GO cap, aux link, CPU tier, owner views, PLE ------------------


def test_recv_bytes_short_payload_lands_through_scratch():
    class R:
        L = X.byte_layout(4096)
        takes = []

        def take(self, seq, rows, out_hc, out_arg=None, out_ids=None):
            assert out_hc.numel() == rows * self.L.hc_row_bytes      # FlagHandoffReceiver lands a whole row: never a shorter view
            self.takes.append(seq)
            out_hc.view(-1).copy_(torch.arange(out_hc.numel(), dtype=torch.int64).remainder(251).to(torch.uint8))

    out = torch.zeros(100, dtype=torch.uint8)
    assert X.recv_bytes(R(), 3, 100, out) == 1 and R.takes == [3]
    assert out.tolist() == list(range(100))


def test_manifest_written_before_arm_and_missing_writer_refuses():
    from flliper.srt.formhp_pf2b_stagesvc import unpack_manifest
    from flliper.srt.formhp_pf2b_xfer import DensePut

    sw = FakeSwap()
    sw.plan = types.SimpleNamespace(dense=[DensePut(1, "model.layers.4.linear_attn/w", 4, "w13", 4096, 512),
                                           DensePut(2, "model.layers.9.self_attn/q", 9, "w13", 0, 256)])
    ex, ep, ctl, holder, finals, haus = make([("5090", 0, 4), ("3080a", 4, 8)], swap=sw)
    ex.on_forward(MR, batch([8]))
    bw = ex.run.env.boot()
    assert sorted(bw.written) == [1]
    epi, ents = unpack_manifest(bw.written[1])
    assert epi == ex.run.episode and [e[0] for e in ents] == ["model.layers.4.linear_attn/w"]
    assert ctl.ops()[0] == "ARM"
    ex2, ep2, ctl2, *_ = make([("5090", 0, 4), ("3080a", 4, 8)], swap=FakeSwap(), boot=FakeBoot(writer=False))
    assert ex2.on_forward(MR, batch([8])) is None and "no dense-manifest writer" in ex2.run.reason and not ctl2.sent


def test_host_rounds_one_per_block_and_restored():
    from flliper.srt import formhp_worker_forward as WF

    rt = types.SimpleNamespace(_cursor=WF._Cursor(8), layer_ordinal=lambda l: int(l))
    ex, ep, ctl, holder, finals, haus = make([("5090", 0, 3), ("3080a", 3, 8)], swap=FakeSwap(), host_rt=rt)
    ex.on_forward(MR, batch([12, 6]))
    nb = len(ex.run.current_pb.blocks)
    assert nb >= 2 and rt._cursor.round == nb
    assert rt._cursor._range is None and rt._cursor.next_layer == 0      # back to 0..L-1 for today's rounds


def test_go_beyond_channel_capacity_is_no_stage_pass():
    ctl = FakeControl()
    ctl.layout = types.SimpleNamespace(max_cells=2)
    ex, ep, ctl, holder, finals, haus = make([("5090", 0, 4), ("3080a", 4, 8)], swap=FakeSwap(), control=ctl)
    assert ex.on_forward(MR, batch([12, 6])) is None
    assert "GO" not in ctl.ops() and "exceeds the channel" in ex.run.reason and ex.run.phase == "ended"


def test_go_record_carries_the_manifest():
    ex, ep, ctl, holder, finals, haus = make([("5090", 0, 4), ("3080a", 4, 8)], swap=FakeSwap())
    ex.on_forward(MR, batch([12, 6]))
    op, cells = [x for x in ctl.sent if x[0] == OR.OP_GO][0]
    _op, _ep, pay = OR.decode(cells, OR.job_word(OR.OP_GO, ex.run.episode))
    assert pay["n_blocks"] == len(ex.run.current_pb.blocks)
    assert "blocks" in pay and len(pay["blocks"]) == pay["n_blocks"]


def test_aux_rows_of_a_remote_segment_come_over_the_aux_link():
    mr = types.SimpleNamespace(model=types.SimpleNamespace(model=types.SimpleNamespace(
        hc_count=HC, hidden_size=H, embed_tokens=lambda ids: ids.float().unsqueeze(1).repeat(1, H), _dflash_completed_layer_ids=(5,)),
        capture_aux_hidden_states=True), dtype=torch.float32)
    ex, ep, ctl, holder, finals, haus = make([("5090", 0, 3), ("3080a", 3, 8)], swap=FakeSwap())
    got = {}
    env = ex.env_factory()
    env.final_fn = lambda mr_, fb, rows, reqs, aux, pr: got.update(aux=aux, blocks=list(pr.pb.blocks)) or rows
    out = ex.on_forward(mr, batch([12, 6]))
    assert out is not None and ex.run.order.aux
    aux = got["aux"]
    assert sorted(aux) == [5] and sorted(aux[5]) == [b.seq for b in got["blocks"]]
    t = aux[5][got["blocks"][0].seq]
    assert t.dtype == torch.bfloat16 and t.shape == (got["blocks"][0].rows, H)
    takes = [l for l in ex.run.wire.log if l[0] == "take" and l[1] == X.AUX_KIND]
    assert len(takes) == len(got["blocks"])
    assert X.credit_index(X.AUX_KIND, 1) == X.AUX_BAND + 1


def test_host_tier_partial_adds_the_cold_share(monkeypatch):
    from flliper.srt import formhp_worker_forward as WF
    from flliper.srt.formhp_placement import TIER_CPU, TIER_HOST

    T, K, Hd = 3, 2, 4

    def ti(cls, tier, w):
        if tier == TIER_HOST:
            return torch.zeros(T, K, dtype=torch.int32), w
        return torch.tensor([[0, -1], [-1, -1], [1, -1]], dtype=torch.int32), w

    monkeypatch.setattr(WF, "tier_inputs", ti)
    tm = types.SimpleNamespace(classify=lambda l, ids: "cls", lent_active=False)
    rt = types.SimpleNamespace(tier_map=tm, host_experts=lambda l, h, s, w: torch.ones(T, Hd), cold_stream=lambda l, h, s, w: 2 * torch.ones(T, Hd),
                               round_no=0)
    h, ids, w = torch.zeros(T, Hd), torch.zeros(T, K, dtype=torch.int64), torch.ones(T, K)
    assert torch.equal(X.host_tier_partial(rt)(7, h, ids, w), 3 * torch.ones(T, Hd))
    sub = []
    cpu = types.SimpleNamespace(submit=lambda r, l, h, s, w: sub.append(l) or "tk", collect=lambda tk: 5 * torch.ones(T, Hd))
    rt2 = types.SimpleNamespace(tier_map=tm, host_experts=rt.host_experts, cold_stream=None, cpu_tier=cpu, round_no=0)
    assert torch.equal(X.host_tier_partial(rt2)(7, h, ids, w), 6 * torch.ones(T, Hd)) and sub == [7]


def test_owner_part_views_whole_inbox():
    from flliper.srt.formhp_pf2b_regions import Route

    ms = types.SimpleNamespace(senders=(0, 1, 2), seats_of=lambda me: (1, 2), foreign_senders=lambda me: (1, 2),
                               required_sender_window_bytes=lambda s: 1000 + s, required_owner_window_bytes=lambda o: 10)

    class RP:
        routes = {("part", 0, 1, -1): Route("part", 0, 1, "formhp-pf2b-part", 640, 96)}

        def route(self, kind, src, dst, seg=-1):
            return self.routes[(kind, src, dst, seg)]

    bw = types.SimpleNamespace(view=lambda rt, side: (rt.region, rt.offset, rt.nbytes, side))
    v = X.owner_part_views(bw, RP(), ms)
    assert v == {1: ("formhp-pf2b-part", 0, 1001, "src")}


def test_ple_layers_set_once():
    from flliper.srt import formhp_pf2b_stages as ST

    X.reset_for_tests()
    old = ST.PLE_LAYERS
    try:
        mr = types.SimpleNamespace(model=types.SimpleNamespace(config=types.SimpleNamespace(text_config=types.SimpleNamespace(ple_layer_ids=[1, 5, 9]))))
        assert X.ple_layers_once(mr) == [0, 4, 8] and ST.PLE_LAYERS == frozenset({0, 4, 8})
        assert X.ple_layers_once(mr) is None
        X.reset_for_tests()
        assert X.ple_layers_once(types.SimpleNamespace(model=types.SimpleNamespace(config=types.SimpleNamespace()))) is None
    finally:
        ST.set_ple_layers(old)


# ---- K1-K3 (09.11., binding for host / 3080 / V100) --------------------------------------------------------------------------------------


def test_credit_bands_never_collide():
    seen = {}
    for kind in ("hand", "kv", X.AUX_KIND, "state"):
        for li in range(X.BAND_SIZE):
            c = X.credit_index(kind, li)
            assert c not in seen, (kind, li, seen.get(c))
            seen[c] = (kind, li)
    assert max(seen) < 64
    # the mutant of the old CREDIT_BAND = 8: kv of segment li and state of the same segment on ONE block
    for li in range(X.BAND_SIZE):
        assert X.credit_index("kv", li) != X.credit_index("state", li)
    assert (X.HAND_BAND, X.KV_BAND, X.AUX_BAND, X.STATE_BAND) == (0, 16, 32, 48)
    with pytest.raises(ValueError):
        X.credit_index("kv", 16)
    with pytest.raises(ValueError):
        X.credit_index("ple", 0)


def test_requests_beyond_state_capacity_refuse_before_arm(monkeypatch):
    seen = {}
    monkeypatch.setattr(RG, "plan_regions", lambda ms, segs, ho, **kw: seen.update(kw) or types.SimpleNamespace(routes=_all_routes(segs),
                                                                                                             regions={}))
    ex, ep, ctl, holder, finals, haus = make([("5090", 0, 4), ("3080a", 4, 8)], swap=FakeSwap(), boot=FakeBoot(state_reqs=2))
    assert ex.on_forward(MR, batch([4, 4, 4])) is None
    assert "episode requests > state capacity (3 > 2" in ex.run.reason and not ctl.sent
    ex2, ep2, ctl2, *_ = make([("5090", 0, 4), ("3080a", 4, 8)], swap=FakeSwap(), boot=FakeBoot(state_reqs=2))
    ep2.rest_rows = 100
    ex2.on_forward(MR, batch([8, 4], prefix=[16, 0]))
    assert seen["requests"] == 2 and ex2.run.order.max_reqs == 2 and ex2.run.passes.max_reqs == 2
    assert ex2.run.order.rest_tokens == 100 and ex2.run.order.max_ctx == 116
    arm = [c for o, c in ctl2.sent if o == OR.OP_ARM][0]
    _op, _e, order = OR.decode(arm, OR.job_word(OR.OP_ARM, ex2.run.episode))
    assert order.max_reqs == 2 and order.max_ctx == 116


def test_padded_route_index_in_every_lookup():
    """Chain 3080a -> 5090 -> 3080b: padded [5090 pad, 3080a, 5090, 3080b, 5090 pad]; the host takes from 3080a at li 2, sends to 3080b at
    li 3, gets the output at li 4; KV / STATE of 3080a at li 1, of 3080b at li 3."""
    ex, ep, ctl, holder, finals, haus = make([("3080a", 0, 2), ("5090", 2, 6), ("3080b", 6, 8)], swap=FakeSwap())
    out = ex.on_forward(MR, batch([8]))
    assert out is not None
    log = ex.run.wire.log
    hand = {(op, li, peer) for op, k, li, peer, *_ in log if k == "hand"}
    assert ("put", 1, 1) in hand and ("take", 2, 1) in hand and ("put", 3, 2) in hand and ("take", 4, 2) in hand
    kv = {(li, peer) for op, k, li, peer, *_ in log if k == "kv"}
    st = {(li, peer) for op, k, li, peer, *_ in log if k == "state"}
    assert kv == {(3, 2)} and (1, 1) in st and (3, 2) in st
    assert [float(r[0]) for r in out] == _expected([8], [("3080a", 0, 2), ("5090", 2, 6), ("3080b", 6, 8)])


def test_too_many_link_segments_refuse():
    stages = []
    for i in range(16):
        stages.append(("3080a" if i % 2 == 0 else "5090", 3 * i, 3 * i + 3))
    ex, ep, ctl, holder, finals, haus = make(stages, swap=FakeSwap())
    assert ex.on_forward(MR, batch([8])) is None
    assert "has no credit block" in ex.run.reason and not ctl.sent


def test_host_zeroes_its_windows_before_arm_and_waits_for_the_zeros(monkeypatch):
    """review H2: the host's own pf2b windows are zeroed ONCE per episode on a side stream (sync=False -> an event the
    host polls), the ARM goes out only after the zeros landed; a boot without zero_own refuses by name (no ARM)."""
    monkeypatch.setattr(RG, "plan_regions", lambda ms, segs, ho, **kw: types.SimpleNamespace(routes=_all_routes(segs), regions={}))
    bw = FakeBoot(zero_ready=False)
    ex, ep, ctl, holder, finals, haus = make([("5090", 0, 4), ("3080a", 4, 8)], swap=FakeSwap(), boot=bw)
    assert ex.on_forward(MR, batch([8])) is None
    assert bw.zero_calls == [False] and not [o for o, _c in ctl.sent if o == OR.OP_ARM]      # zeros in flight: no ARM yet
    ex.on_forward(MR, batch([8]))
    assert bw.zero_calls == [False] and not [o for o, _c in ctl.sent if o == OR.OP_ARM]      # zeroed once, still polled
    bw._zero_ready[0] = True
    ex.on_forward(MR, batch([8]))
    assert bw.zero_calls == [False] and [o for o, _c in ctl.sent if o == OR.OP_ARM]          # landed -> ARM
    ex2, ep2, ctl2, *_ = make([("5090", 0, 4), ("3080a", 4, 8)], swap=FakeSwap(), boot=FakeBoot(zero=False))
    assert ex2.on_forward(MR, batch([8])) is None
    assert "zero_own" in ex2.run.reason and not ctl2.sent


# ---- C3 (09.11.): the V100 weights -- booked through the household, streamed after the ARM ack, GO only after they landed --------------


#: the V100 seats' replies of a stage-capable peer that MEASURED its graph pool (S5a: graph_need_mib is the booking's pf2b_graph Posten; no seed)
V100R = [{"pf2b_stage": 1, "rank": 3, "pf2b_stage_info": {"stage_bytes": {"graph_need_mib": 222.0}}},
         {"pf2b_stage": 1, "rank": 4, "pf2b_stage_info": {"stage_bytes": {"graph_need_mib": 222.0}}}]


def _v100_swap(mib=3):
    sw = FakeSwap()
    sw.v100_jobs = [types.SimpleNamespace(card="v100a", payload_bytes=mib << 20)]
    return sw


def _until_ready(ex, fb, n=6):
    out = None
    for _ in range(n):
        out = ex.on_forward(MR, fb)
        fut = ex.run.v100w.get("fut")
        if fut is not None:
            try:
                fut.result(timeout=10)
            except Exception:  # noqa: BLE001 -- the executor reads it at its next event
                pass
        if out is not None or ex.run.phase == "ended":
            break
    return out


def test_v100_weights_after_arm_ack_then_go():
    calls = []

    def starter(swap, bw, episode, li_of, *, stream=None):
        calls.append((list(ctl.ops()), dict(li_of), episode))
        return 7

    ctl = FakeControl()
    stages = [("5090", 0, 4), ("v100a", 4, 8)]
    ex, ep, ctl, holder, finals, haus = make(stages, swap=_v100_swap(), control=ctl, v100_seats=2,
                                             replies=V100R, v100_starter=starter)
    from flliper.srt import formhp_pf2b_stages as _S

    # the planner's need of a V100 already carries its dense weights (vram: QSA_W_MIB / GDN_W_MIB per layer: 4..8 = 3 GDN + the QSA layer 7)
    ep.plan = plan_of(stages, need={"5090": 100.0, "v100a": 100.0 + _S.QSA_W_MIB + 3 * _S.GDN_W_MIB})
    first = ex.on_forward(MR, batch([8]))
    assert first is None and ex.run.phase in ("v100w", "go", "ready")
    assert "GO" not in ctl.ops()
    out = _until_ready(ex, batch([8]))
    assert out is not None
    assert len(calls) == 1 and calls[0][0] == ["ARM"] and calls[0][1] == {"v100a": 1} and calls[0][2] == ex.run.episode
    ops = ctl.ops()
    assert ops.index("ARM") < ops.index("GO")
    # the household: the V100's need = the planner's need with ITS weight share replaced by the table's (4 layers -> 4 MiB fake; formhp-pf2b-qsarunner-1109:
    # replaced, not added on top), the 5090's extra the 32 MiB staging
    assert haus[3].asks and abs(haus[3].asks[0].need_mib - (104.0 + 222.0)) < 1e-6      # S5a: + the pf2b_graph Posten (seed while the peer reports none)
    assert abs(ex.run.booking.host_extra_mib - 132.0) < 1e-6
    ep.ended = True
    ex.on_forward(MR, batch([8]))
    assert "v100_weights_mib=3" in ex.lines[-1] and "v100_stream_ms=" in ex.lines[-1]


def test_v100_weights_no_room_refuses_by_name():
    haus = {c: FakeHaus(ok=(c != 3)) for c in range(5)}
    ex, ep, ctl, holder, finals, _h = make([("5090", 0, 4), ("v100a", 4, 8)], swap=_v100_swap(), haus=haus, v100_seats=2,
                                           replies=V100R, v100_starter=lambda *a, **k: 1)
    assert ex.on_forward(MR, batch([8])) is None
    assert ex.run.phase == "ended" and "booking refused" in ex.run.reason and not ctl.sent


def test_v100_weight_job_failure_ends_with_end():
    def starter(*a, **k):
        raise RuntimeError("no bulk lane view of v100a")

    ex, ep, ctl, holder, finals, haus = make([("5090", 0, 4), ("v100a", 4, 8)], swap=_v100_swap(), v100_seats=2,
                                             replies=V100R, v100_starter=starter)
    assert _until_ready(ex, batch([8])) is None
    assert ex.run.phase == "ended" and "v100 weights not streamed: RuntimeError: no bulk lane view" in ex.run.reason
    assert ctl.ops() == ["ARM", "END"] and int(ctl.sent[-1][1][0][1]) == OR.END_CANCEL
    assert "GO" not in ctl.ops()


def test_v100_weight_need_pure():
    plan = plan_of([("5090", 0, 4), ("v100a", 4, 7), ("v100b", 7, 8)])
    need, host = X.v100_weight_need(plan, lambda kinds: (10 * kinds.count("qsa") + kinds.count("gdn")) << 20)
    assert need == {3: 3.0, 4: 10.0} and host == 32.0      # v100a [4,7) = 3 GDN layers, v100b [7,8) = the QSA layer 7
    assert X.v100_weight_need(plan_of([("5090", 0, 4), ("3080a", 4, 8)])) == ({}, 0.0)


# ---- PF2b regions PER EPISODE (09.11., formhp_pf2b_epreg / formhp_pf2b_lease): LEND -> ack -> map -> ARM; END frees; a busy END holds all --


from flliper.srt import formhp_pf2b_epreg as EPR  # noqa: E402

_BDF = {0: "0000:01:00.0", 1: "0000:41:00.0", 2: "0000:42:00.0"}
_TAG = 1 << 36


class _Drv:
    def __init__(self, me, arenas, nxt, log):
        self.me, self.arenas, self.nxt, self.log = me, arenas, nxt, log

    def alloc(self, device, nbytes):
        base = self.nxt[self.me]
        self.nxt[self.me] = base + (-(-int(nbytes) // (2 << 20)) * (2 << 20))
        self.log.append(("alloc", self.me, base))
        return {"base": base, "tensor": self.arenas[self.me][base: base + int(nbytes)]}

    def hold(self, a, own_bdf, writer_bdf, need):
        return a["base"] + [k for k, v in _BDF.items() if v == writer_bdf][0] * _TAG

    def free(self, a):
        self.log.append(("free", self.me, a["base"]))

    def map(self, bdf, off, n):
        self.log.append(("map", self.me, bdf))
        return types.SimpleNamespace(tensor=self.arenas[bdf][int(off) % _TAG: int(off) % _TAG + int(n)], bdf=bdf)

    def unmap(self, m):
        self.log.append(("unmap", self.me, m.bdf))

    def write_fenced(self, m, off, data, device):
        m.tensor[int(off): int(off) + len(data)] = torch.frombuffer(bytearray(data), dtype=torch.uint8)

    def read(self, t, off, n):
        return bytes(t[int(off): int(off) + int(n)].numpy().tobytes())

    alias = None


class _PeerCtl(FakeControl):
    """The control channel + the two 3080s: a LEND opens their regions (formhp_pf2b_epreg.peer_open, the stage service's step), an END frees
    them; ``busy`` = the channel refuses a record now (a record still out)."""

    def __init__(self, cfgs, nack_ops=()):
        super().__init__(nack_ops)
        self.cfgs, self.peers, self.busy = cfgs, {}, False

    def preflight(self, n):
        return "record still out" if self.busy else None

    def send(self, cells, fp, *, kind, job):
        n = super().send(cells, fp, kind=kind, job=job)
        op, ep = OR.split_job(job)
        if op == OR.OP_LEND and OR.OP_LEND not in self.nack_ops:
            _o, _e, lend = OR.decode(cells, job)
            self.peers = {r: EPR.peer_open(self.cfgs[r], lend, me=r) for r in (1, 2)}
        if op == OR.OP_END:
            for r, (own, maps) in self.peers.items():
                EPR.close_episode(self.cfgs[r].driver(), own, maps)
            self.peers = {}
        return n


def _episode_world(monkeypatch, nack_ops=()):
    arenas = {b: torch.zeros(16 << 20, dtype=torch.uint8) for b in _BDF.values()}
    nxt = {b: 0 for b in _BDF.values()}
    log = []
    cfgs = {}
    for r in range(3):
        d = _Drv(_BDF[r], arenas, nxt, log)
        cfgs[r] = EPR.EpisodeConfig(rank=r, tp_world=3, host_rank=0, ms=None, capacity=BT.Capacity(manifest_bytes=64 * 1024),
                                    bdfs=dict(_BDF), driver_factory=lambda d=d: d)
    regs = {"state": RG.RegionSpec(RG.REGION["state"], (8192, 8192, 0), ()), "hand": RG.RegionSpec(RG.REGION["hand"], (4096, 4096, 0), ()),
            "req": RG.RegionSpec(RG.REGION["req"], (0, 4096, 4096), ())}
    monkeypatch.setattr(RG, "plan_regions", lambda ms, segs, ho, **kw: types.SimpleNamespace(routes=_all_routes(segs), regions=regs))
    return cfgs, _PeerCtl(cfgs, nack_ops), log


def _room_ask(covered=True):
    """The chunk room's household ask while an episode's extra stands (B3, A12.8): it reads the extra and the grant is noted
    (formhp_chunk_fit._pf2b_note_grant) -- covered or not."""
    need = B.host_extra_bytes() / float(1 << 20)
    B.note_extra_grant(need, types.SimpleNamespace(ok=bool(covered), wait="", covered_mib=need if covered else 0.0))


def _drive(ex, fb, n=12):
    out = None
    for _ in range(n):
        _room_ask()          # the chunk room's household ask before each forward (it reads the host extra and its grant covers it: B3)
        out = ex.on_forward(MR, fb)
        run = ex.run
        if run is None:
            break
        if run.region_fut is not None:
            run.region_fut.result(timeout=10)
        if out is not None or run.phase == "ended":
            break
    return out


def _flush():
    X._side_pool().submit(lambda: None).result(timeout=10)


def test_episode_regions_lend_map_arm_and_end(monkeypatch, caplog):
    cfgs, ctl, log = _episode_world(monkeypatch)
    ex, ep, ctl, holder, finals, haus = make([("5090", 0, 4), ("3080a", 4, 8)], swap=FakeSwap(), control=ctl, boot=cfgs[0])
    caplog.set_level("INFO")
    out = _drive(ex, batch([8]))
    assert out is not None and ctl.ops()[:3] == ["LEND", "ARM", "GO"]
    run = ex.run
    # the lease: 3080a's region inside its stage booking (one ask), 3080b's in its own household ask, the host's as the episode's extra
    assert [a.consumer for a in haus[2].asks] == ["pf2b-regions"] and len(haus[1].asks) == 1
    assert B._HOST_EXTRA["mib"] > 0.0
    # the manifest of the 3080a stage landed in 3080a's region (read back through the host's mapping)
    assert run.windows.manifest(1) is not None
    arm = [c for o, c in ctl.sent if o == OR.OP_ARM][0]
    _op, _e, order = OR.decode(arm, OR.job_word(OR.OP_ARM, run.episode))
    assert {(r.owner, r.writer) for r in order.regions} == {(0, 1), (0, 2), (1, 0), (1, 2), (2, 0), (2, 1)}
    assert {c.rank: c.bdf for c in order.cards} == _BDF and order.parts
    ep.ended = True
    ex.on_forward(MR, batch([5]))
    _flush()
    # the host's region lease is back; the 100 MiB left are the booking's own extra (the gate's episode end returns that, not the executor)
    assert ctl.ops()[-1] == "END" and B._HOST_EXTRA["mib"] == pytest.approx(100.0) and haus[2].ends
    assert {x[1] for x in log if x[0] == "free"} == set(_BDF.values())
    assert sum(1 for x in log if x[0] == "map") == sum(1 for x in log if x[0] == "unmap")
    lines = [r.getMessage() for r in caplog.records if "FORMHP-PF2B-LEASE episode=" in r.getMessage()]
    assert lines and "0:lend=" in lines[-1] and "hold=" in lines[-1] and "release=" in lines[-1] and "2:lend=" in lines[-1]


def test_episode_regions_busy_end_releases_nothing_until_it_went_out(monkeypatch):
    cfgs, ctl, log = _episode_world(monkeypatch)
    ex, ep, ctl, holder, finals, haus = make([("5090", 0, 4), ("3080a", 4, 8)], swap=FakeSwap(), control=ctl, boot=cfgs[0])
    assert _drive(ex, batch([8])) is not None
    extra = B._HOST_EXTRA["mib"]
    ctl.busy = True
    ep.ended = True
    ex.on_forward(MR, batch([5]))
    _flush()
    assert ex.closing and ex.closing[0].close_pending and "END" not in ctl.ops()
    assert not [x for x in log if x[0] == "free"] and B._HOST_EXTRA["mib"] == extra and not haus[2].ends   # nothing back before the END
    ctl.busy = False
    assert ex.tick() == 0
    _flush()
    assert ctl.ops()[-1] == "END" and {x[1] for x in log if x[0] == "free"} == set(_BDF.values()) and haus[2].ends


def test_episode_regions_lend_nack_cancels_and_frees(monkeypatch):
    cfgs, ctl, log = _episode_world(monkeypatch, nack_ops={OR.OP_LEND})
    ex, ep, ctl, holder, finals, haus = make([("5090", 0, 4), ("3080a", 4, 8)], swap=FakeSwap(), control=ctl, boot=cfgs[0])
    assert _drive(ex, batch([8])) is None
    _flush()
    assert ex.run.phase == "ended" and "LEND refused by a peer" in ex.run.reason
    assert ctl.ops() == ["LEND", "END"] and int(ctl.sent[-1][1][0][1]) == OR.END_CANCEL
    assert [x[1] for x in log if x[0] == "free"] == [_BDF[0]] and B._HOST_EXTRA["mib"] == 0.0


def test_episode_regions_v100_without_lend_support_refuses_before_any_record(monkeypatch):
    cfgs, ctl, log = _episode_world(monkeypatch)
    ex, ep, ctl, holder, finals, haus = make([("5090", 0, 4), ("v100a", 4, 8)], swap=FakeSwap(), control=ctl, boot=cfgs[0], v100_seats=2,
                                             replies=[{"pf2b_stage": 1, "rank": 3, "bdf": "0000:81:00.0", "pf2b_stage_info": {"stage_bytes": {"graph_need_mib": 222.0}}}, {"pf2b_stage": 1, "rank": 4}])
    assert _drive(ex, batch([8])) is None
    assert "pf2b_lease != 1" in ex.run.reason and not ctl.sent and not log


def test_episode_regions_end_while_the_host_region_opens(monkeypatch):
    """The episode ends while the host's open job ran (nobody took its result): the region is freed, no LEND / END went out."""
    cfgs, ctl, log = _episode_world(monkeypatch)
    ex, ep, ctl, holder, finals, haus = make([("5090", 0, 4), ("3080a", 4, 8)], swap=FakeSwap(), control=ctl, boot=cfgs[0])
    assert ex.on_forward(MR, batch([8])) is None and ex.run.phase == "lendopen"
    assert ex.run.region_fut is None and ex.run.host_open_due is not None   # B3: no 5090 region before the room's ask read the extra
    _room_ask()
    assert ex.on_forward(MR, batch([8])) is None and ex.run.phase == "lendopen"
    ex.run.region_fut.result(timeout=10)
    ep.ended = True
    ex.on_forward(MR, batch([8]))
    _flush()
    assert not ctl.sent and [x[1] for x in log if x[0] == "free"] == [_BDF[0]] and not ex.closing


# ---- review-pf2b-epreg-1109: END fence (B1), no new attempt while one closes (B2), the 5090 region after the room's ask (B3) ----------------


class _FenceCtl(_PeerCtl):
    """``_PeerCtl`` with the ack words of the real channel: every record but END is acked at once; END only when ``ack_end`` (or by hand)."""

    def __init__(self, cfgs, nack_ops=()):
        super().__init__(cfgs, nack_ops)
        self.acks, self.ack_end = {}, False
        self.layout = types.SimpleNamespace(n_peers=2, ack_flag=lambda s: int(s))
        self.ex = types.SimpleNamespace(_try_read_u32=lambda off, budget: self.acks.get(int(off)), _pf_on=lambda: True, window=None,
                                        geometry=types.SimpleNamespace(peers=(1, 2)))

    @property
    def want(self):
        return len(self.sent)

    def send(self, cells, fp, *, kind, job):
        n = super().send(cells, fp, kind=kind, job=job)
        if OR.split_job(job)[0] != OR.OP_END or self.ack_end:
            self.acks = {0: n, 1: n}
        return n


def _host_freed(log):
    return [x for x in log if x[0] == "free" and x[1] == _BDF[0]]


def test_end_fence_frees_the_host_region_only_after_every_writer_acked(monkeypatch):
    """B1: the END went out -> the host's region stays allocated (and held) until every writer acked the END; then it is freed."""
    import time as _t

    monkeypatch.setenv(X.END_FENCE_ENV, "5")
    cfgs, _c, log = _episode_world(monkeypatch)
    ctl = _FenceCtl(cfgs)
    ex, ep, ctl, holder, finals, haus = make([("5090", 0, 4), ("3080a", 4, 8)], swap=FakeSwap(), control=ctl, boot=cfgs[0])
    assert _drive(ex, batch([8])) is not None
    ep.ended = True
    ex.on_forward(MR, batch([5]))
    assert ctl.ops()[-1] == "END"
    _t.sleep(0.2)
    assert not _host_freed(log)                      # END out, not acked: a peer may still write into the region
    ctl.acks = {0: ctl.want, 1: ctl.want}
    _flush()
    assert len(_host_freed(log)) == 1


def test_end_fence_deadline_frees_named(monkeypatch, caplog):
    """B1: a peer that never acks (dead / stuck: the channel's own deadline) -- the region is freed after the bound, named."""
    monkeypatch.setenv(X.END_FENCE_ENV, "0.2")
    cfgs, _c, log = _episode_world(monkeypatch)
    ctl = _FenceCtl(cfgs)
    ex, ep, ctl, holder, finals, haus = make([("5090", 0, 4), ("3080a", 4, 8)], swap=FakeSwap(), control=ctl, boot=cfgs[0])
    assert _drive(ex, batch([8])) is not None
    caplog.set_level("INFO")
    ep.ended = True
    ex.on_forward(MR, batch([5]))
    _flush()
    assert len(_host_freed(log)) == 1
    assert any("did not ack the END" in r.getMessage() for r in caplog.records)


def test_ack_fence_seats_of_the_writers_only():
    """B1: only the seats of the region's writers are fenced (a V100 seat without a segment is not waited for)."""
    acks = {0: 7, 1: 3, 2: 3, 3: 3}
    ctl = types.SimpleNamespace(want=7, layout=types.SimpleNamespace(n_peers=4, ack_flag=lambda s: s),
                                ex=types.SimpleNamespace(_try_read_u32=lambda off, b: acks[off], _pf_on=lambda: True, window=None,
                                                         geometry=types.SimpleNamespace(peers=(1, 2, 3, 4))))
    assert X.ack_fence(ctl, [1])(0.05) == (True, "")
    ok, why = X.ack_fence(ctl, [1, 2])(0.05)
    assert not ok and "seats [1]" in why
    assert X.ack_fence(types.SimpleNamespace(), None) is None      # no ack words: no fence (named once)


def test_no_new_attempt_while_an_older_one_closes(monkeypatch):
    """B2: an attempt whose END is stuck (busy channel) keeps its booking / extra; a new episode does not book over it until it closed."""
    cfgs, ctl, log = _episode_world(monkeypatch)
    ex, ep, ctl, holder, finals, haus = make([("5090", 0, 4), ("3080a", 4, 8)], swap=FakeSwap(), control=ctl, boot=cfgs[0])
    assert _drive(ex, batch([8])) is not None
    ctl.busy = True
    ep.ended = True
    ex.on_forward(MR, batch([5]))
    assert ex.closing
    asks_before = len(haus[1].asks)
    ep2 = FakeEp(plan_of([("5090", 0, 4), ("3080a", 4, 8)]))
    holder["ep"] = ep2
    assert ex.on_forward(MR, batch([8])) is None and ex.run is None and len(haus[1].asks) == asks_before
    ctl.busy = False
    ex.on_forward(MR, batch([8]))                    # the old attempt closes (END out), then the new one starts
    assert not ex.closing and ex.run is not None and ex.run.ep is ep2


def test_host_region_opens_only_after_the_rooms_ask_read_the_extra(monkeypatch):
    """B3: the 5090's region is an extra of the running episode -- no VMM alloc on the host before the chunk room's ask carried it."""
    cfgs, ctl, log = _episode_world(monkeypatch)
    ex, ep, ctl, holder, finals, haus = make([("5090", 0, 4), ("3080a", 4, 8)], swap=FakeSwap(), control=ctl, boot=cfgs[0])
    for _ in range(3):
        ex.on_forward(MR, batch([8]))
    _flush()
    assert ex.run.phase == "lendopen" and B._HOST_EXTRA["mib"] > 0.0
    assert not [x for x in log if x[0] == "alloc" and x[1] == _BDF[0]] and not ctl.sent
    _room_ask()
    ex.on_forward(MR, batch([8]))
    _flush()
    assert [x for x in log if x[0] == "alloc" and x[1] == _BDF[0]]


def test_an_aborted_pass_inserts_nothing_into_the_radix_tree():
    """The coherence side of S3 (decision, evidence at the scheduler): the request the executor aborts is released through the scheduler's own
    release_kv_cache, which hands ``cache_finished_req`` is_insert=False when ``skip_radix_cache_insert`` is set -- so the half-run GDN / track state of
    the aborted pass never becomes a matchable node. A request WITHOUT the flag inserts (the control)."""
    import types as _t

    from flliper.srt.mem_cache import common as CM

    seen = []

    class Tree:
        def cache_finished_req(self, req, is_insert=True):
            seen.append((req.rid, bool(is_insert)))
            req.req_pool_idx = None                                          # the tree frees the row and clears the slot (the caller returns then)

    def req(rid, skip):
        return _t.SimpleNamespace(rid=rid, req_pool_idx=5, kv_spill_state=None, skip_radix_cache_insert=skip, kv_committed_len=0)

    CM.release_kv_cache(req("aborted", True), Tree())
    CM.release_kv_cache(req("plain", False), Tree())
    assert seen == [("aborted", False), ("plain", True)], seen
