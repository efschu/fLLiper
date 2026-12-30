# SPDX-License-Identifier: Apache-2.0
"""qwen-v100-1223 (FORMHP-SEATROWS) through the REAL classes the boot runs -- only the card is host memory (formhp_card_on_host_1223), the kernels are the real bodies in the simulation:

  * 5090: ``CudaGraphBackend`` over ``NPeerLib`` with four partners, armed by its own ``bind_window`` (count, door rows, put+door, grid put, tail, then the row rule), whole rounds through
    ``put_door_submit`` / ``window_tail`` against real ``CudaPeerKernels`` on endpoints from ``xchg_endpoint`` / ``peer_endpoint``;
  * partner: ``attach_peer_graph`` on a real ``FormhpPeerRuntime``;
  * the C++ round loop, the decode's everyday path: the real engine (``formhp_round_loop.Engine``, ``formhp_round_run.RunDriver``) replays rounds of the real backend while the real
    ``FormhpGraphRuntime`` -- built by its constructor, which binds and arms the window -- consumes them with ``run_lagged``: rule on, the rule failing under way, the switch turned under way,
    rounds in which the slow card gets no row at all, a boot that began with 0;
  * the partner cards' own C++ loops (``PeerLoopCpp``: the armed wait and the round as two graphs, the classify folded into the wait, bf16 partials): two real partner runtimes, a 3080 and a V100,
    served by their real loops, the 5090 as the real two-partner backend on the same windows; which rows were answered is read from the bytes;
  * the round's hook of the Python path, ``after_replay``;
  * what must not happen: a self-test that fails, raises or is refused by the driver takes the rule off and nothing else -- the window stays armed, the sum stays the sum.

Every partner gets its rows alone, the 3080s since 29.12. as the V100s before them: what was sent and what was answered is counted for each of them."""
from __future__ import annotations

import logging
import os
import re
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402
import torch  # noqa: E402

import formhp_card_on_host_1223 as coh  # noqa: E402
import test_formhp_qwen_seat_rows_1223 as T  # noqa: E402
from flliper.srt import formhp_peer_graph as pg  # noqa: E402
from flliper.srt import formhp_topology as topo  # noqa: E402
from flliper.srt.formhp_placement import peer_tier  # noqa: E402
from flliper.srt.layers.formhp_tolerance import tol_pair  # noqa: E402
from flliper.srt.layers.moe import formhp_door as D  # noqa: E402
from flliper.srt.layers.moe import formhp_graph_ops as ops  # noqa: E402
from flliper.srt.layers.moe import formhp_seat_rows as SR  # noqa: E402
from flliper.srt.layers.moe.formhp_exchange import FormhpExchangeGeometry  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402
from test_formhp_peergraph_1026 import fabric_window_pointers, world  # noqa: E402,F401


def _rows_there(h, rows):
    """Which rows of a request's h hold something. The 16 bytes that say "no rows were sent" (FORMHP-ARRIVED, formhp_arrived.NO_ROWS) are none."""
    from flliper.srt.layers.moe.formhp_arrived import NO_ROWS

    h = h.clone()
    if bool((h[:16].view(torch.int32) == ops._i32(NO_ROWS)).all()):
        h[:16] = 0
    return h.view(rows, -1).ne(0).any(dim=1).tolist()

register_cpu_ci(est_time=120, suite="base-a-test-cpu")

HID, TOPK, ROWS, LAYERS, E, PEERS = 64, 4, 48, 4, 40, (1, 2, 7, 9)
RULE = ("formhp_putgridn_launch", "formhp_tailn_launch")


@pytest.fixture(scope="module")
def sim(tmp_path_factory):
    return T._build(str(tmp_path_factory.mktemp("seatrows_real")))


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.setenv(topo.PEER_CARDS_ENV, T.CARDS)
    monkeypatch.delenv(SR.ENV, raising=False)


class Rig:
    """The 5090 and its four partners as the boot builds them."""

    def __init__(self, lib, seed=3, rows=24, shape=(HID, TOPK, LAYERS, E), tier=None, state=None):
        HID, TOPK, LAYERS, E = self.shape = shape                                          # noqa: N806
        geo = dict(host_rank=0, peers=PEERS, hidden_size=HID, top_k=TOPK, dtype_bytes=2, max_decode_rows=ROWS, prefill_sub_chunk_rows=64, buffer_depth=2, layers_per_round=LAYERS)
        probe = FormhpExchangeGeometry(**geo, window_bytes=1)
        g = self.g = FormhpExchangeGeometry(**geo, window_bytes=max(probe.required_host_window_bytes, probe.required_peer_window_bytes) + 4096)
        self.win = {r: torch.zeros(int(g.window_bytes) + 256, dtype=torch.uint8) for r in (0, *PEERS)}
        self.win = {r: t[(256 - t.data_ptr() % 256) % 256:] for r, t in self.win.items()}
        wire = coh.Wire(self.win)
        ex = {r: types.SimpleNamespace(geometry=g, is_host=r == 0, exchange_mode="put", window=self.win[r], transport=wire, _counter_base=0x12345, rank=r) for r in (0, *PEERS)}
        lay = D.MailboxLayout(max_rows=ROWS, hidden=HID, topk=TOPK, nslot=int(D.C["FORMHP_DOOR_NSLOT"]))
        self.lay, self.door = lay, torch.zeros((lay.total_bytes + 511) // 256 * 256, dtype=torch.uint8)
        self.door = self.door[(256 - self.door.data_ptr() % 256) % 256:]
        self.state = torch.zeros(64, dtype=torch.int64) if state is None else state
        spec = {"door": self.door.data_ptr(), "mirrors": [], "geom": {"max_rows": ROWS, "hidden": HID, "topk": TOPK, "nslot": int(D.C["FORMHP_DOOR_NSLOT"])}, "deadline_ns": 10**9,
                "layers_per_round": LAYERS, "self": int(D.C["FORMHP_PARTICIPANT_HOST"]), "n_mirrors": 0, "probe_mask": int(D.C["FORMHP_DOOR_PROBE_MASK"]), "load_mode": 0,
                "claim_mode": int(D.C["FORMHP_CLAIM_LOADSTORE"])}
        self.lib, self.rows = lib, rows
        self.be = ops.CudaGraphBackend(ex[0], spec, self.state.data_ptr(), deadline_ns=10**9, lib=lib, stream_fn=lambda: 0)
        gen = torch.Generator().manual_seed(seed)
        codes = torch.randint(0, peer_tier(3) + 1, (LAYERS, E), generator=gen, dtype=torch.uint8)
        slow = peer_tier(3)
        codes[(codes == slow) & (torch.rand(LAYERS, E, generator=gen) < 0.6)] = 0
        codes[:, 0], codes[:, 1] = slow, 0                                                 # every layer has an expert there and one here
        self.tier = coh.mark(codes if tier is None else tier.copy_(codes))
        self.cold = coh.mark(torch.zeros(LAYERS, dtype=torch.int64))
        self.h, self.ids = torch.randn(LAYERS, rows, HID, generator=gen).to(torch.bfloat16), torch.randint(0, E, (LAYERS, rows, TOPK), generator=gen, dtype=torch.int32)
        self.w, self.gain = torch.rand(LAYERS, rows, TOPK, generator=gen), 0.5 + torch.rand(E, generator=gen)
        self.pstate = [torch.zeros(64, dtype=torch.int64) for _ in PEERS]
        self.partners = [pg.CudaPeerKernels(pg.peer_endpoint(ex[r], self.pstate[s].data_ptr(), deadline_ns=10**9, src_bf16=True), lib=lib, stream_fn=lambda: 0) for s, r in enumerate(PEERS)]

    def bind(self):
        return self.be.bind_window(tier_of=self.tier, cold=self.cold)

    def arm_partner(self, s, **kw):
        k = self.partners[s]
        return SR.arm_partner(k, k.ep, seat=s, n_peers=4, rank=PEERS[s], max_rows=ROWS, device=coh.CARD, **kw)

    def partial(self, layer, s, h, ids, w):
        HID = self.shape[0]                                                                # noqa: N806
        mine = (self.tier[layer][ids.clamp(min=0).long()] == peer_tier(s)) & (ids >= 0)
        out = torch.zeros(self.rows, HID)
        for r in torch.nonzero(mine.any(dim=1))[:, 0].tolist():                            # only rows with a lookup are touched, as on the cards
            out[r] = (torch.where(mine[r], w[r] * self.gain[ids[r].long()], 0.0)).sum() * h[r].float()
        return out.to(torch.bfloat16)

    def round(self, no):
        """One decode round through the backend's own calls; -> (sum, rows whose h the slow card's window got, rows it answered). ``sent`` / ``answered`` = the same two of every seat."""
        HID, TOPK, LAYERS, _ = self.shape                                                  # noqa: N806
        self.state[pg.ST_ROUND] = no
        sums, self.sent, self.answered = [], [0] * len(PEERS), [0] * len(PEERS)
        none, zero = torch.full((self.rows, TOPK), -1, dtype=torch.int32), torch.zeros(self.rows, TOPK)
        for l in range(LAYERS):
            asked, came = [], []                                                           # every seat's piece of its own window for h, and of the 5090's for its answer
            for r, k in zip(PEERS, self.partners):
                req, ans = int(k.ep.req_slot_off) + 16, int(k.ep.host_part_slot_off) + 16
                asked.append(self.win[r][req: req + self.rows * HID * 2])
                came.append(self.win[0][ans: ans + self.rows * HID * int(k.ep.part_bytes)])
            before = [t.clone() for t in asked]
            for t in (*asked, *came):
                t.zero_()
            self.be.put_door_submit(l, self.h[l].contiguous(), self.ids[l].contiguous(), self.w[l].contiguous(), none, zero)
            for s, t in enumerate(asked):
                self.sent[s] += sum(_rows_there(t, self.rows))
                if not bool(t.any()):                                                      # (a card nobody wrote to keeps its window as it was)
                    t.copy_(before[s])
            for s, k in enumerate(self.partners):
                self.pstate[s][pg.ST_ROUND] = no
                h, ids, w = torch.zeros(self.rows, HID, dtype=torch.bfloat16), torch.zeros(self.rows, TOPK, dtype=torch.int32), torch.zeros(self.rows, TOPK)
                k.wait(l, h, ids, w)
                k.put(l, self.partial(l, s, h, ids, w))
                assert int(self.pstate[s][pg.ST_ABORT]) == 0
                self.answered[s] += int(came[s].view(self.rows, -1).ne(0).any(dim=1).sum())
            self._cpu_answers(no, l)
            total, out = torch.zeros(self.rows, HID), torch.zeros(self.rows, HID, dtype=torch.bfloat16)
            assert self.be.window_tail(l, total, none, out)
            assert int(self.state[pg.ST_ABORT]) == 0
            sums.append(total)
        return torch.stack(sums), self.sent[3], self.answered[3]

    def _cpu_answers(self, no, layer):
        HID, LAYERS = self.shape[0], self.shape[2]                                         # noqa: N806
        seq = D.door_seq(no, layer, LAYERS)
        rb = self.lay.resp_slot_off(seq)
        self.door[rb: rb + self.rows * HID * 4] = 0
        tr = self.door[rb + self.lay.resp_trailer_off: rb + self.lay.resp_trailer_off + 16].view(torch.int64)
        tr[0], tr[1] = self.rows, seq
        self.door[D.OFF_DONE: D.OFF_DONE + 8].view(torch.int64)[0] = seq

    def want(self):
        return torch.stack([sum(self.partial(l, s, self.h[l], self.ids[l], self.w[l]).float() for s in range(4)) for l in range(self.shape[2])])

    def _theirs(self, s):
        """Rows with a lookup for seat ``s``, layer by layer."""
        return [int((self.tier[l][self.ids[l].long()] == peer_tier(s)).any(dim=1).sum()) for l in range(self.shape[2])]

    def hits(self, s=3):
        return sum(self._theirs(s))

    def whole(self, s=3):
        """What seat ``s`` gets without the rule: every row of each layer the 5090 waits for it in, and that is always the last one."""
        n = self._theirs(s)
        return self.rows * sum(k > 0 or l == len(n) - 1 for l, k in enumerate(n))


def _whole(rig):
    return rig.rows * rig.shape[2]


def _only_theirs(rig, seats=(0, 1, 2, 3)):
    """In the round behind us each of ``seats`` got the rows it has an expert for and no others, and answered those; every other seat got them all."""
    hits, every = ([f(s) for s in range(4)] for f in (rig.hits, rig.whole))
    assert all(0 < few < all_ for few, all_ in zip(hits, every)), (hits, every)           # (else the round could not tell the one from the other)
    return rig.sent == [hits[s] if s in seats else every[s] for s in range(4)] and rig.answered == hits


def _lines(caplog):
    return [r.getMessage() for r in caplog.records if r.getMessage().startswith(SR.MARK)]


# -- the 5090's side, armed by its own bind_window ------------------------------------------------------------------------------------------------------------------
def test_the_real_backend_arms_the_rule_and_a_round_sends_only_the_rows(sim, monkeypatch, caplog):
    with coh.card(monkeypatch), caplog.at_level(logging.INFO):
        rig = Rig(coh.CardLib(sim))
        assert isinstance(rig.be.lib, ops.NPeerLib) and rig.be.n_peers == 4
        assert rig.bind() is True
        assert rig.be.put_grid and rig.be.tail, (rig.be.put_grid_why, rig.be.tail_why)
        assert isinstance(rig.be.seat_rows, SR.HostRows) and rig.be.seat_rows.seats == (0, 1, 2, 3), _lines(caplog)      # the 3080s and the V100s
        assert any("SELFTEST OK" in x and "seats 0,1,2,3" in x for x in _lines(caplog))
        assert [rig.arm_partner(s) for s in range(4)] == [True] * 4, _lines(caplog)
        assert all(any(f"SELFTEST OK rank {PEERS[s]} seat {s}" in x and "neither fetched nor answered" in x for x in _lines(caplog)) for s in range(4))
        got, there, back = rig.round(1)
        assert tol_pair(rig.want(), got)[0] and _only_theirs(rig), (rig.sent, rig.answered)
        assert (there, back) == (rig.sent[3], rig.answered[3])
        sr = rig.be.seat_rows                                                              # the effect line the way the card gives it: own stream, pinned copy, event, a minute later
        monkeypatch.setattr(sr, "clock", lambda: sr.t0 + 61.0)
        assert sr.tick() is None and sr.pending is not None and sr.pending[1] is not None
        said = re.search(r"seats 0,1,2,3: (\d+) of (\d+) rows travelled", sr.tick())
        assert said and int(said.group(1)) == sum(rig.sent) < int(said.group(2)) == 4 * _whole(rig) and not sr.blind     # the sums of all seats
        for no, (word, seats) in enumerate((("0", ()), ("2,3", (2, 3)), ("auto", (0, 1, 2, 3)), ("0,1", (0, 1)), ("auto", (0, 1, 2, 3))), start=2):      # the switch file, while it runs
            monkeypatch.setenv(SR.ENV, word)
            rig.be.seat_rows.tick()
            assert rig.be.seat_rows.seats == seats
            assert tol_pair(rig.want(), rig.round(no)[0])[0] and _only_theirs(rig, seats), (word, rig.sent, rig.answered)


def test_a_boot_for_the_v100s_alone(sim, monkeypatch, caplog):
    """``FLLIPER_FORMHP_SEAT_ROWS=2,3``, the rule as it was before 29.12.: the 3080s are not armed, get every row and answer every row."""
    monkeypatch.setenv(SR.ENV, "2,3")
    with coh.card(monkeypatch), caplog.at_level(logging.INFO):
        rig = Rig(coh.CardLib(sim))
        assert rig.bind() is True and rig.be.seat_rows.seats == (2, 3), _lines(caplog)
        assert any("SELFTEST OK" in x and "seats 2,3" in x for x in _lines(caplog))
        assert [rig.arm_partner(s) for s in range(4)] == [False, False, True, True], _lines(caplog)
        assert tol_pair(rig.want(), rig.round(1)[0])[0] and _only_theirs(rig, (2, 3)), (rig.sent, rig.answered)
        sr = rig.be.seat_rows
        monkeypatch.setattr(sr, "clock", lambda: sr.t0 + 61.0)
        said = re.search(r"seats 2,3: (\d+) of (\d+) rows travelled", (sr.tick(), sr.tick())[1])
        assert said and [int(x) for x in said.groups()] == [rig.hits(2) + rig.hits(3), 2 * _whole(rig)]


def test_a_second_window_of_the_process_is_armed_like_the_first(sim, monkeypatch, caplog):
    """The rule's word is the library's: the second window's put and tail are tested without it, then it is armed again."""
    with coh.card(monkeypatch), caplog.at_level(logging.INFO):
        for no in (1, 2):
            rig = Rig(coh.CardLib(sim), seed=no)
            assert rig.bind() and rig.be.put_grid and rig.be.tail and rig.be.seat_rows is not None, (rig.be.put_grid_why, rig.be.tail_why)
            assert tol_pair(rig.want(), rig.round(no)[0])[0] and _only_theirs(rig), (rig.sent, rig.answered)


BROKEN = {
    "the self-test says no": lambda m: m.setattr(SR, "host_selftest", lambda *a, **kw: (False, "planted")),
    "the self-test raises": lambda m: m.setattr(SR, "host_selftest", _raiser),
    "the self-test raises with the rule set": lambda m: m.setattr(SR, "host_selftest", _raiser_on),
    "the constants differ": lambda m: m.setattr(SR, "NOT_SENT", 1),
    "the library call is not callable as expected": lambda m: m.setattr(SR, "bind", _raiser),
    "no stream": lambda m: m.setattr(torch.cuda, "Stream", _raiser),
    "the card description is broken": lambda m: m.setenv(topo.PEER_CARDS_ENV, "name=x"),
    "the switch names no seat of this boot": lambda m: m.setenv(SR.ENV, "9"),
    "the boot must not even test it": lambda m: m.setenv(SR.ENV, "off"),
}


def _raiser(*a, **kw):
    raise RuntimeError("planted")


def _raiser_on(put, tail, config, reset, *, seats_, **kw):
    config(seats_)
    raise RuntimeError("planted")


@pytest.mark.parametrize("what", list(BROKEN))
def test_whatever_fails_on_the_5090_the_boot_goes_on_and_every_row_travels(sim, monkeypatch, caplog, what):
    with coh.card(monkeypatch), caplog.at_level(logging.INFO):
        rig = Rig(coh.CardLib(sim))
        BROKEN[what](monkeypatch)
        assert rig.bind() is True                                                         # the window is armed as before ...
        assert rig.be.tier_skip and rig.be.put_grid and rig.be.tail and rig.be.seat_rows is None
        line = [x for x in _lines(caplog) if "FAILED" in x or "OFF" in x]
        assert len(line) == 1, _lines(caplog)                                              # ... and one line says why the rule is off
        assert tol_pair(rig.want(), rig.round(1)[0])[0] and _only_theirs(rig, ()), (rig.sent, rig.answered)


@pytest.mark.parametrize("call", ["formhp_xchg_seatrows_config", "formhp_xchg_seatrows_reset"])
def test_a_driver_that_refuses_the_rules_own_calls_leaves_the_window(sim, monkeypatch, caplog, call):
    T._config(sim)(())                                                                   # what a fresh library holds
    with coh.card(monkeypatch), caplog.at_level(logging.INFO):
        lib = coh.CardLib(sim)
        rig = Rig(lib)
        monkeypatch.setattr(SR, "bind", lambda lib_: None)
        lib.fail[call] = 999
        assert rig.bind() is True and rig.be.seat_rows is None and any("FAILED" in x and "999" in x for x in _lines(caplog))
        assert tol_pair(rig.want(), rig.round(1)[0])[0] and _only_theirs(rig, ()), (rig.sent, rig.answered)


# -- the partner's side ------------------------------------------------------------------------------------------------------------------------------------------------
def _then(put_or_wait):
    def planted(wait, put, config, reset, ep, **kw):
        config(True)
        if put_or_wait == "raises":
            raise pg.FormhpForwardError("planted")
        return False, "planted"
    return planted


@pytest.mark.parametrize("seat", [0, 3])
@pytest.mark.parametrize("how", ["raises", "says no"])
def test_a_partner_whose_self_test_fails_answers_every_row(sim, monkeypatch, caplog, how, seat):
    with coh.card(monkeypatch), caplog.at_level(logging.INFO):
        rig = Rig(coh.CardLib(sim))
        assert rig.bind() and rig.be.seat_rows is not None
        real = SR.partner_selftest
        monkeypatch.setattr(SR, "partner_selftest", _then(how))
        assert rig.arm_partner(seat) is False and any(f"SELFTEST FAILED rank {PEERS[seat]} seat {seat}" in x for x in _lines(caplog))
        assert _answers_whole(rig, 1, seat)                                                # the word was taken back, not only reported
        monkeypatch.setattr(SR, "partner_selftest", real)
        assert rig.arm_partner(seat) is True and not _answers_whole(rig, 2, seat)


def _answers_whole(rig, no, seat):
    """This card answers a request with marked rows: does it store them all, or those it was sent? (its partial is made non-zero in every row)"""
    rig.partial = lambda layer, s, h, ids, w: torch.ones(rig.rows, rig.shape[0], dtype=torch.bfloat16)
    try:
        rig.round(no)
    finally:
        del rig.partial
    assert rig.sent[seat] == rig.hits(seat) < _whole(rig) and rig.answered[seat] in (rig.hits(seat), _whole(rig)), (rig.sent, rig.answered)
    return rig.answered[seat] == _whole(rig)


SLOW2 = "name=3080a,link=20.45,prefill=1;name=v100b,kernel=sm70_nvfp4_fp16,dtype=fp16,link=3.3,prefill=1,rows=compact,pull=0,lane_d=0,swaps=1,vram=16144,bdf=0000:11:00.0"


@pytest.mark.parametrize("rank", [1, 2])
@pytest.mark.parametrize("how", ["works", "raises", "says no"])
def test_the_partners_real_attach_arms_it_and_survives_a_failed_self_test(sim, world, monkeypatch, caplog, how, rank):  # noqa: F811
    monkeypatch.setenv(topo.PEER_CARDS_ENV, SLOW2)
    for k, v in (("FLLIPER_FORMHP_PEER_CLS_FOLD", "0"), ("FLLIPER_FORMHP_PEER_PREARM", "0"), ("FLLIPER_FORMHP_PEERWAIT_MEMOP", "0")):   # other kernels of the card, not this rule's
        monkeypatch.setenv(k, v)
    peer = world().world.peers[rank]
    if how != "works":
        monkeypatch.setattr(SR, "partner_selftest", _then(how))
    with coh.card(monkeypatch), caplog.at_level(logging.INFO):
        for name in ("tier_of", "slot_of", "cpu_row"):
            coh.mark(getattr(peer.tier_map, name))
        gr, why = pg.attach_peer_graph(peer, device=coh.CARD, lib=coh.CardLib(sim), rows=(2,), capture=False, mirror=pg._PyMirror())
    assert why is None and peer.graph is gr and type(gr.kernels) is pg.CudaPeerKernels, why
    want = f"SELFTEST {'OK' if how == 'works' else 'FAILED'} rank {rank} seat {rank - 1}"
    assert [x for x in _lines(caplog) if want in x], _lines(caplog)


# -- the C++ round loop: the decode's everyday path ------------------------------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def loop_lib():
    from flliper.srt.speculative import formhp_round_loop as rl

    return rl.lib()


class Loop:
    """The real engine and run driver over a simulated stream; one "graph" = one decode round of the real backend and its partners; the consumer is the real runtime's ``run_lagged``."""

    BASE = 500
    #: seconds a run may take: a round is a second on a quiet machine and five to ten on a busy one, and what these tests ask for is the rows and the sums
    LONG = 900.0

    def __init__(self, sim, world, L):
        import test_formhp_cxxrun_s2s3_1105 as RUN
        from flliper.srt import formhp_graph_window as gw
        from flliper.srt.speculative import formhp_round_loop as rl
        from flliper.srt.speculative import formhp_round_run as rr

        self.L, self.rl, self.rr, self.RUN = L, rl, rr, RUN
        rt = world().host
        tier = rt.tier_map.tier_of
        self.state = gw.GraphState(coh.CARD)
        self.lib = coh.CardLib(sim)
        self.rig = Rig(self.lib, shape=(16, 3, *tier.shape), tier=tier, state=self.state.d_state)
        self.graph = gw.FormhpGraphRuntime(rt, self.rig.be, state=self.state, heat=False, capture_mode=lambda: False, capturing=lambda: False)    # binds and arms the window
        self.words, self.stat = torch.zeros(8, dtype=torch.int64), torch.zeros(2, dtype=torch.int64)
        self.graph._wl = RUN._FakeWL(int(self.state.d_state.data_ptr()) + 8 * pg.ST_ROUND, int(self.stat.data_ptr()), int(self.stat.data_ptr()) + 8)   # its stream work needs libcuda
        self.graph._wl_tried = True
        full, none = self.rig.ids, self.rig.ids.clone()
        for l in range(none.shape[0]):
            none[l][self.rig.tier[l][none[l].long()] == peer_tier(3)] = 1                   # expert 1 lives on the 5090: no row of such a round has a lookup on the slow card
        self.by = {False: full, True: none}
        self.want, self.hits, self.every = {}, {}, {}                                      # the last two of every seat: its own rows, and what it gets without the rule
        for k, ids in self.by.items():
            self.rig.ids = ids
            self.want[k], self.hits[k], self.every[k] = self.rig.want(), [self.rig.hits(s) for s in range(4)], [self.rig.whole(s) for s in range(4)]
            assert all(a < b for a, b in zip(self.hits[k], self.every[k])), (self.hits, self.every)
        assert self.hits[True][3] == 0 < min(self.hits[False]) and self.every[False][3] == _whole(self.rig), (self.hits, self.every)
        self.played, self.failed = [], []

    def empty(self, no):
        return no % 5 == 3

    def _graph(self):
        no = int(self.state.d_state[pg.ST_ROUND])                                          # the word the ENGINE wrote
        self.rig.ids = self.by[self.empty(no)]
        try:
            got = self.rig.round(no)[0]
            self.played.append((no, self.rig.sent, self.rig.answered, tol_pair(self.want[self.empty(no)], got)[0]))
        except BaseException as exc:  # noqa: BLE001 -- the stream thread: told by the test
            self.failed.append(exc)

    def run(self, first, n, consumed=lambda r: None):
        c, wait = self.RUN.Card(self.L, spin_s=self.LONG), self.rl.wait_u64
        self.rl.wait_u64 = lambda *a, timeout_s, **kw: wait(*a, timeout_s=max(timeout_s, self.LONG), **kw)     # (the end of a run gives its last round ten seconds)
        try:
            plan = self.graph.run_plan(int(self.words.data_ptr()), self.BASE, 8, self.L)
            body, keep = self.rr.full_round_body(plan, [self.rl.Op(self.rl.OP_GRAPH, a=c.drv.register(self._graph), name="graph.verify")], c.tail)
            before = self.graph.rounds_replayed

            def consume(o):
                ev = self.graph.run_lagged(plan)
                assert ev is None
                consumed(int(o.round))

            drv = self.rr.RunDriver(c.eng, c.ring, rows=self.RUN.ROWS, block=self.RUN.BLOCK, on_round=consume, L=self.L)
            drv.install(0, body, keep=keep + [self.words, self.stat])
            assert drv.start(0, first, grant=n)
            end = drv.finish(self.LONG)
        finally:
            self.rl.wait_u64 = wait
            c.eng.close()                                                                  # a consumer that raised leaves rounds on the stream: they end before their ring goes
            c.drv._th.join(self.LONG)
            if not c.drv._th.is_alive():                                                   # (a thread that still writes into the ring ends the process when it is gone)
                c.close()
        assert not self.failed, self.failed[0]
        assert end.why == "grant" and self.graph.rounds_replayed - before == n
        got, self.played = self.played, []
        assert [g[0] for g in got] == list(range(self.BASE + first, self.BASE + first + n)) and all(g[3] for g in got)       # every round once, every sum the sum
        return got


@pytest.fixture
def loop(sim, world, loop_lib, monkeypatch, caplog):  # noqa: F811
    from flliper.srt.speculative import formhp_round_run as rr
    from flliper.srt.speculative import formhp_round_run_sched as rs

    monkeypatch.setenv("FLLIPER_FORMHP_CXXLOOP", "1")
    monkeypatch.setenv("FLLIPER_FORMHP_CXXLOOP_RUN", "1")
    monkeypatch.delenv(topo.PEER_CARDS_ENV)                                                # the kit's world is the reference pair; the window's backend has the four of this boot
    rr.reset_for_tests()
    rs.reset_for_tests()

    def make(**env):
        w = world()
        monkeypatch.setenv(topo.PEER_CARDS_ENV, T.CARDS)
        for k, v in env.items():
            monkeypatch.setenv(k, v)
        lp = Loop(sim, lambda: w, loop_lib)
        assert lp.graph.backend is lp.rig.be and lp.rig.be.put_grid and lp.rig.be.tail
        assert [lp.rig.arm_partner(s) for s in range(4)] == [env.get(SR.ENV) != "off"] * 4, _lines(caplog)
        return lp

    with coh.card(monkeypatch), caplog.at_level(logging.INFO):
        yield make
    rr.reset_for_tests()
    rs.reset_for_tests()


def _there(lp, got):
    """Per round: "rows" = every card got its own rows alone, "whole" = all of them (of a layer without a row of its own: none, but for the last one, which waits for every card), "v100s" = seats 2 and 3 their own,
    the 3080s all."""
    out = []
    for no, sent, answered, _ in got:
        few, every = lp.hits[lp.empty(no)], lp.every[lp.empty(no)]
        assert all(a <= n <= b for a, n, b in zip(few, sent, every)) and answered == few, (no, few, sent, every, answered)
        out.append("rows" if sent == few else "whole" if sent == every else "v100s" if sent == every[:2] + few[2:] else "turned")      # turned: the word changed between two layers of this round
    return out


def _ways(ways):
    """The course without repeats; a round the word changed in belongs to neither side, and there is at most one per turn."""
    seq = [w for i, w in enumerate(ways) if i == 0 or w != ways[i - 1]]
    kept = [w for w in seq if w != "turned"]
    assert ways.count("turned") <= len(kept) - 1, ways
    return kept


def test_loop_with_the_rule_on(loop):
    lp = loop()
    assert lp.rig.be.seat_rows.seats == (0, 1, 2, 3)
    got = lp.run(10, 12)
    assert set(_there(lp, got)) == {"rows"} and sum(lp.empty(g[0]) for g in got) >= 2


def test_loop_with_rounds_in_which_the_slow_card_gets_no_row(loop):
    lp = loop()
    lp.empty = lambda no: no % 2 == 0
    got = lp.run(10, 10)
    assert [(g[1][3], g[2][3]) for g in got if g[0] % 2 == 0] == [(0, 0)] * 5 and set(_there(lp, got)) == {"rows"}


def test_loop_with_the_switch_turned_while_it_runs(loop, monkeypatch, caplog):
    lp = loop()
    words = {18: "2,3", 28: "0", 38: "auto"}                                               # what the switch file's thread does

    ways = _there(lp, lp.run(10, 40, lambda r: monkeypatch.setenv(SR.ENV, words[r]) if r in words else None))        # (the sum of every round is looked at in there)
    assert _ways(ways) == ["rows", "v100s", "whole", "rows"] and min(ways.count(w) for w in ("v100s", "whole")) >= 5, ways
    at = [caplog.text.index(f"now for seats {x} ") for x in ("2,3", "none", "0,1,2,3")]
    assert at == sorted(at)


def test_a_boot_that_began_with_0_is_turned_on_in_the_loop(loop, monkeypatch, caplog):
    lp = loop(**{SR.ENV: "0"})
    assert lp.rig.be.seat_rows.seats == () and "armed for seats 0,1,2,3, but every row travels as before" in caplog.text
    assert set(_there(lp, lp.run(10, 6))) == {"whole"}
    ways = _there(lp, lp.run(16, 24, lambda r: monkeypatch.setenv(SR.ENV, "auto") if r == 20 else None))
    assert _ways(ways) == ["whole", "rows"], ways
    got = lp.run(40, 6)                                                                     # and the cards go on with it: their side was armed at the boot
    assert set(_there(lp, got)) == {"rows"}


def test_off_is_not_armed_and_says_so(loop, caplog):
    lp = loop(**{SR.ENV: "off"})
    assert lp.rig.be.seat_rows is None and "SEAT_ROWS=off (not armed: this boot cannot turn it on)" in caplog.text
    assert set(_there(lp, lp.run(10, 6))) == {"whole"}


def test_the_rule_failing_under_way_never_ends_the_loop(loop, sim, monkeypatch, caplog):
    lp = loop()
    sr = lp.rig.be.seat_rows

    def broken(r):
        if r == 14:                                                                        # the driver refuses the switch
            lp.lib.fail["formhp_xchg_seatrows_config"] = 999
            monkeypatch.setenv(SR.ENV, "0")
        elif r == 20:                                                                      # the effect line cannot be read
            monkeypatch.setattr(sr, "_read", _raiser)
            monkeypatch.setattr(sr, "clock", lambda: sr.t0 + 61.0)
        elif r == 26:                                                                      # the cards lost their word (they share a library here): they answer every row
            assert sim.formhp_xchg_peerrows_config(0, None) == 0
        elif r == 32:                                                                      # the 5090 lost its word: every row travels
            assert sim.formhp_xchg_seatrows_config(0, None) == 0

    ways = _there(lp, lp.run(10, 40, broken))
    assert ways[:20] == ["rows"] * 20 and ways[-6:] == ["whole"] * 6 and _ways(ways) == ["rows", "whole"], ways
    assert "stays for seats 0,1,2,3" in caplog.text and "999" in caplog.text and sr.blind and "no effect line any more" in caplog.text


# -- the partner cards' own C++ loops ------------------------------------------------------------------------------------------------------------------------------------
class _Bf16Experts:
    """The tier's reference experts with the bf16 call the cards have."""

    def __init__(self, ref):
        self.ref = ref

    def __call__(self, layer, h, slots, w):
        return self.ref(layer, h, slots, w)

    def call_bf16(self, layer, h, slots, w):
        assert not bool(w.isnan().any()), "a mark reached the weights the experts are summed with"
        return self.ref(layer, h, slots, w).to(torch.bfloat16)


class Pair:
    """The reference pair: seat 0 is a 3080, seat 1 the slow card."""

    FILL = 0x5A

    def __init__(self, sim, w, fold, armed=(0, 1)):
        import formhp_wp11_kit as kit
        import test_formhp_peergraph_1026 as tpg
        from flliper.srt import formhp_graph_window as gw

        self.w, self.kit, self.host = w, kit, w.host
        ex, g = w.host.exchange, w.host.exchange.geometry
        self.L, self.H, self.K, self.rows = g.layers_per_round, g.hidden_size, g.top_k, g.max_decode_rows
        n = int(D.C["FORMHP_DOOR_NSLOT"])
        self.lay = D.MailboxLayout(max_rows=self.rows, hidden=self.H, topk=self.K, nslot=n)
        self.door = torch.zeros((self.lay.total_bytes + 511) // 256 * 256, dtype=torch.uint8)
        self.door = self.door[(256 - self.door.data_ptr() % 256) % 256:]
        spec = {"door": self.door.data_ptr(), "mirrors": [], "geom": {"max_rows": self.rows, "hidden": self.H, "topk": self.K, "nslot": n}, "deadline_ns": 10**10, "layers_per_round": self.L,
                "self": int(D.C["FORMHP_PARTICIPANT_HOST"]), "n_mirrors": 0, "probe_mask": int(D.C["FORMHP_DOOR_PROBE_MASK"]), "load_mode": 0, "claim_mode": int(D.C["FORMHP_CLAIM_LOADSTORE"])}
        self.state = gw.GraphState(coh.CARD)
        self.be = ops.CudaGraphBackend(ex, spec, self.state.ptr, deadline_ns=10**10, lib=coh.CardLib(sim, partners=2), stream_fn=lambda: 0)
        assert self.be.n_peers == 2 and not isinstance(self.be.lib, ops.NPeerLib)
        self.tier = coh.mark(w.host.tier_map.tier_of)
        assert self.be.bind_window(tier_of=self.tier, cold=coh.mark(torch.zeros(self.L, dtype=torch.int64))) and self.be.put_grid and self.be.tail, (self.be.put_grid_why, self.be.tail_why)
        sim._sim_path = sim._name                                                         # a private copy of the kernels per card: each has its own words, as in reality
        self.gr, self.lib = {}, {}
        for r, peer in w.world.peers.items():
            self.lib[r] = tpg._private_lib(sim, r)
            peer.experts = _Bf16Experts(peer.experts)
            card = coh.CardLib(self.lib[r], threads=8)
            gr = pg.FormhpPeerGraphRuntime(peer, kernels_factory=lambda ep, _l=card: pg.CudaPeerKernels(ep, lib=_l, stream_fn=lambda: 0), rows=(self.rows,), prearm=True, peer_loop=True)
            assert type(gr.loop) is pg.PeerLoopCpp and not gr.arm_in_body and gr.src_bf16 and gr.cls_c is not None, (gr.loop_why, gr.cls_why)
            gr.cls_ok = fold                                                              # its self-test compares with the Triton kernel, which needs the card
            gr.classify = (lambda layer, ids, _g=gr: tpg.ref_classify(_g, layer, ids))
            assert gr.seat == r - 1
            assert SR.arm_partner(gr.kernels, gr.ep, seat=gr.seat, n_peers=2, rank=r, max_rows=gr.max_rows, device="cpu") is (gr.seat in armed)
            ok, why = gr.prearm_selftest()
            assert ok and "C++ loop" in why, why
            gr.prearm_ok = True
            self.gr[r] = gr
        for r, peer in w.world.peers.items():
            peer.graph = self.gr[r]
        self.no = 0

    def request(self, layer, without):
        """Rows that only the two partner cards serve. Row 0 is seat 0's alone and row 1 seat 1's, each lane of the others is one's or the other's by chance; ``without`` = a seat that has none of them."""
        g = torch.Generator().manual_seed(900 + self.no * 31 + layer)
        there = [torch.nonzero(self.tier[layer] == peer_tier(s))[:, 0] for s in (0, 1)]
        assert all(len(x) for x in there)
        whose = torch.randint(0, 2, (self.rows, self.K), generator=g)
        whose[0], whose[1] = 0, 1
        if without is not None:
            whose[:] = 1 - without
        ids = torch.where(whose == 0, *(x[torch.randint(0, len(x), (self.rows, self.K), generator=g)] for x in there))
        h = torch.randn(self.rows, self.H, generator=g).to(torch.bfloat16)
        return h.contiguous(), ids.to(torch.int32).contiguous(), (0.25 + torch.rand(self.rows, self.K, generator=g)).contiguous()

    def round(self, without=None):
        """-> per layer, for seat 0 and seat 1: (the rows with an expert there, the rows sent to it, the rows it answered)."""
        no, out, win = self.no, [], self.host.exchange.window
        self.state.d_state[pg.ST_ROUND] = no
        asked, came, flags, self.gave = [], [], [], []                                     # gave: the router's weights, layer by layer
        for r in (1, 2):
            ep, own = self.gr[r].ep, self.w.world.peers[r].exchange.window
            ans, req, flag = int(ep.host_part_slot_off) + 16, int(ep.req_slot_off) + 16, int(ep.host_part_flag_off)
            asked.append(own[req: req + self.rows * self.H * 2])
            came.append(win[ans: ans + self.rows * int(ep.part_bytes) * self.H])
            flags.append(win[flag: flag + 4].view(torch.int32))
        none, zero = torch.full((self.rows, self.K), -1, dtype=torch.int32), torch.zeros(self.rows, self.K)
        for l in range(self.L):
            h, ids, wt = self.request(l, without)
            self.gave.append(wt)
            for s in (0, 1):
                asked[s].zero_(), came[s].fill_(self.FILL)
            self.be.put_door_submit(l, h, ids, wt, none, zero)
            sent = [_rows_there(t, self.rows) for t in asked]
            seq = D.door_seq(no, l, self.L)
            rb = self.lay.resp_slot_off(seq)
            self.door[rb: rb + self.rows * self.H * 4] = 0
            tr = self.door[rb + self.lay.resp_trailer_off: rb + self.lay.resp_trailer_off + 16].view(torch.int64)
            tr[0], tr[1] = self.rows, seq
            self.door[D.OFF_DONE: D.OFF_DONE + 8].view(torch.int64)[0] = seq
            total, res = torch.zeros(self.rows, self.H), torch.zeros(self.rows, self.H, dtype=torch.bfloat16)
            assert self.be.window_tail(l, total, none, res) and int(self.state.d_state[pg.ST_ABORT]) == 0, self.w.world.errors
            use = ops._i32(ops._xchg_ids(self.be.xchg_ep, no, l)[1])                       # a layer without a lookup there does not wait for the card: its answer is looked at once it is in
            assert all(_until(lambda f=f: int(f[0]) == use) for f in flags), (no, l, [int(f[0]) for f in flags], use, self.w.world.errors)
            answered = [t.view(self.rows, -1).ne(self.FILL).any(dim=1).tolist() for t in came]
            mine = [(self.tier[l][ids.long()] == peer_tier(s)) for s in (0, 1)]
            want = sum(self.kit.dense_reference(self.w.W, l, h, ids, torch.where(m, wt, 0.0), with_shared=False).to(torch.bfloat16).float() for m in mine)
            assert tol_pair(want, total)[0], (no, l, float((want - total).abs().max()))
            out.append([(mine[s].any(dim=1).tolist(), sent[s], answered[s]) for s in (0, 1)])
        self.no += 1
        return out

    def close(self):
        from test_formhp_peerloop_1027 import _stop

        _stop(self.w, self.gr)


def _until(cond, s=20.0):
    import time

    t0 = time.monotonic()
    while not cond():
        if time.monotonic() - t0 > s:
            return False
        time.sleep(0.0005)
    return True


@pytest.fixture
def pair(sim, world, monkeypatch, caplog):  # noqa: F811
    monkeypatch.setenv(topo.PEER_CARDS_ENV, SLOW2)
    made = []
    with coh.card(monkeypatch), caplog.at_level(logging.INFO):
        def make(fold=True, armed=(0, 1), **env):
            for k, v in env.items():
                monkeypatch.setenv(k, v)
            made.append(Pair(sim, world(), fold, armed))
            return made[-1]

        yield make
        for p in made:
            p.close()


def _as_ruled(p, layers, seats, whole=None):
    """Each card of ``seats`` was sent its own rows and answered those. Any other one was sent every row, where the 5090 waits for it at all, and answered every one; so did card ``whole``, whatever it was sent."""
    every, none = [True] * p.rows, [False] * p.rows
    return all(sent == (mine if s in seats else every if any(mine) or l == p.L - 1 else none) and answered == (mine if s in seats and s != whole else every)
               for l, cards in enumerate(layers) for s, (mine, sent, answered) in enumerate(cards))


@pytest.mark.parametrize("fold", [True, False])
def test_the_cards_cpp_loops_answer_only_their_rows(pair, fold):
    p = pair(fold)
    assert p.be.seat_rows.seats == (0, 1)
    course = (None, None, 1, None, 0, 1, 0, None)                                           # .. the seat that gets no row in this round
    for no, without in enumerate(course):
        got = p.round(without)
        assert _as_ruled(p, got, (0, 1)), (no, got)
        for cards in got:
            assert [any(mine) for mine, _, _ in cards] == [without != s for s in (0, 1)]
            assert without is not None or not cards[0][0][1] and not cards[1][0][0]          # each has a row that is the other's alone
    assert not p.w.world.errors
    for gr in p.gr.values():
        assert _until(lambda g=gr: g.replays == len(course)), gr.replays
        st = gr.loop.stats()
        assert st["served"] == len(course) and st["errors"] == 0 and gr.prearmed >= len(course) - 1, (st, gr.prearmed, gr.soft_declines)


@pytest.mark.parametrize("fold", [True, False])
def test_the_count_behind_an_answer_has_the_weights_as_they_came(pair, fold):
    """FORMHP-ROUND-TALLY knows a row that was needed and not sent by the mark in its first weight (test_formhp_seat_rows_3080_1229). The experts' kernel was given a 0 in its place, so the round's program has to hand
    on what the request said, bit for bit."""
    p, seen = pair(fold), {1: [], 2: []}
    for r, gr in p.gr.items():
        gr.count = types.SimpleNamespace(launch=lambda layer, tables, r=r: seen[r].append((layer, tables[0][0][1].clone())))
    got = p.round()
    for r, had in seen.items():
        assert _until(lambda: len(had) == p.L), (r, len(had))                              # (it runs behind the answer the 5090 waits for)
        for l, (layer, w) in enumerate(had):
            sent = torch.tensor(got[l][r - 1][1])
            assert layer == l and not bool(sent.all()) and bool(sent.any())
            assert (w[:, 0].contiguous().view(torch.int32) == SR.NOT_SENT).tolist() == (~sent).tolist() and torch.equal(w[sent], p.gave[l][sent])
    assert not p.w.world.errors and all(gr.count is not None for gr in p.gr.values())


def test_the_cards_cpp_loops_of_a_boot_for_the_v100_alone(pair):
    """As before 29.12.: the 3080's side is not armed, and it is sent every row. (A list of seat 1 alone is "1,": a bare 1 is "on", everybody.)"""
    p = pair(armed=(1,), **{SR.ENV: "1,"})
    assert p.be.seat_rows.seats == (1,)
    assert all(_as_ruled(p, p.round(without), (1,)) for without in (None, 1, 0, None)) and not p.w.world.errors


def test_the_cards_cpp_loops_while_the_switch_turns_and_one_loses_its_word(pair, monkeypatch):
    """Every round's sum is looked at in :meth:`Pair.round`, whoever is sent what."""
    p = pair(**{SR.ENV: "0"})
    assert p.be.seat_rows.seats == () and all(_as_ruled(p, p.round(without), ()) for without in (None, 0, 1))
    for word, seats in (("auto", (0, 1)), ("1,", (1,)), ("0", ()), ("1", (0, 1))):
        monkeypatch.setenv(SR.ENV, word)
        p.be.seat_rows.tick()
        assert p.be.seat_rows.seats == seats and all(_as_ruled(p, p.round(without), seats) for without in (None, 0, 1)), word
    for r in (1, 2):                                                                       # this card answers every row; the 5090 reads the ones it needs, and the other card goes on as before
        assert p.lib[r].formhp_xchg_peerrows_config(0, None) == 0
        assert _as_ruled(p, p.round(), (0, 1), whole=r - 1)
        assert p.lib[r].formhp_xchg_peerrows_config(3, None) == 0
        assert _as_ruled(p, p.round(), (0, 1))
    assert not p.w.world.errors and all(gr.loop.stats()["errors"] == 0 for gr in p.gr.values())


# -- the Python round's hook --------------------------------------------------------------------------------------------------------------------------------------------
class _Rows:
    n = 0

    def tick(self):
        self.n += 1


def test_the_real_runtime_ticks_it_once_a_round(world, monkeypatch):  # noqa: F811
    from test_formhp_graph_window_v1025 import attach

    monkeypatch.delenv(topo.PEER_CARDS_ENV)                                                # the reference world: two partners, no card description
    graph, be = attach(world())
    be.seat_rows = _Rows()
    for _ in range(3):
        graph.before_replay()
        graph.after_replay()
    assert be.seat_rows.n == 3
    be.seat_rows = None
    graph.before_replay()
    graph.after_replay()


def test_the_effect_line_can_fail_without_ending_a_round(sim, monkeypatch, caplog):
    now = [0.0]
    host = SR.HostRows(sim, topo.parse_peer_cards(T.CARDS, 4), (3,), "cpu", None, clock=lambda: now[0])
    monkeypatch.setattr(host, "_read", _raiser)
    now[0] = 61.0
    with caplog.at_level(logging.INFO, logger=SR.logger.name):
        assert host.tick() is None and host.tick() is None
        assert len(_lines(caplog)) == 1 and "no effect line any more" in _lines(caplog)[0]
        monkeypatch.setenv(SR.ENV, "0")                                                    # the switch still works
        host.tick()
    assert host.seats == ()
