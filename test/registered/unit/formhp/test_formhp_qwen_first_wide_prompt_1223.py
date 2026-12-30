# SPDX-License-Identifier: Apache-2.0
"""qwen-uebertrag-1223: the first long prompt of a boot runs in full width; the block of relieved experts is booked once and is no price of a pass.

Device 23.12.2026 (9a82c284cd): "card=1 price line a=0 MiB (a_max=284 MiB) + b=0.0391 MiB/row over 8 prefill rounds ... free 570 MiB" "SHORT card=1: a full prefill
sub-chunk lacks 56 MiB above the hard line (free + trimmable 708, line 400, fixed 284, row term 80) -- this card runs 1024 rows a pass": 71 234 tokens in pieces of 1 024 rows, 29.6 s. Of the
284 MiB, 253 are the relief block the card took in its first relieved window and keeps.

The REAL price code over a fake card with the figures of that log, the real plan posts, the real partner side of the relief:
  * those rounds, then the host's question for 14 336 rows: the whole width; without the note the 1 024 of the log;
  * the same card with the block of two shares: the whole width as well, more than the hard line stays free;
  * the block is noted when it is taken, once, and again after it was given back;
  * the block's largest field in the part of the exchange window nobody uses (real codec, real landing): every expert reads as before; the part is empty for ANY number of seats, a put into it is
    refused, a write past its edges is said aloud and the block moves out; the ledger has the block under its own name, the card's total stays;
  * who gets two shares: the 3080s of the Qwen form; no card with a cold ring, no model with its own peer items, nobody with the switch off."""
from __future__ import annotations

import math
import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

import test_formhp_peervram_1102 as pt  # noqa: E402
from flliper.srt import formhp_peer_vram as pv  # noqa: E402
from flliper.srt import formhp_plan as fp  # noqa: E402
from flliper.srt import formhp_vram_ledger as vl  # noqa: E402
from flliper.srt.layers.moe import formhp_exchange as fx  # noqa: E402
from flliper.srt.layers.moe import formhp_peer_cold as PC  # noqa: E402
from flliper.srt.layers.moe import formhp_pf_relief as pr  # noqa: E402
from flliper.srt.layers.moe.formhp_control import geometry_with_control  # noqa: E402
from flliper.srt.layers.moe.formhp_swap_codec import MarlinPayloadCodec  # noqa: E402
from flliper.srt.layers.quantization.nvfp4_expert_layouts import MarlinExpertBlock  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402
from test_formhp_peervram_1102 import _clean  # noqa: E402,F401 -- the module's reset, also here

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

MIB = 1 << 20
#: (rows, the pass's own transient in MiB) of the boot's first eight passes on card 1; the block came with the first pass of several sub-chunks that was relieved
ROUNDS = [(1920, 75), (192, 7), (768, 30), (5248, 111), (5184, 80), (5184, 80), (7424, 64), (7296, 64)]
BLOCK_AT = 3


def _boot(monkeypatch, free, block, note=True, ret=138):
    """The card's first eight passes: ``block`` MiB are taken for good inside pass :data:`BLOCK_AT`. -> the rows the host lets a pass of 14 336 have."""
    c = pt.card(monkeypatch, free=free + block, reserved=300 + ret, allocated=300, returns=0)
    b = types.SimpleNamespace(stats=np.zeros((3, PC.N_ST), dtype=np.float64))
    pv.attach_peer(b, 1, "cpu")
    pv.set_room_geometry(2048, 0.0, hidden=2560)
    for i, (rows, own) in enumerate(ROUNDS):
        pv.prefill_begin()
        keep = block if i == BLOCK_AT else 0
        if keep:
            c.allocated += keep * MIB
            c.reserved += keep * MIB
            c.free -= keep * MIB
            if note:
                pv.note_standing(keep)
        c.peak = c.allocated + own * MIB
        pv.prefill_end(rows)
    pv.attach_host(b)
    r = b.stats[1]
    r[PC.ST_PV_FREE], r[PC.ST_PV_RET] = free, ret
    rows, _note, _who = pv.cap_rows(14336, 64, plan_mib=1024, hard_mib=400)
    return rows, float(r[PC.ST_PV_AMAX])


def test_the_first_long_prompt_has_the_whole_width_with_the_figures_of_the_log(monkeypatch):
    rows, amax = _boot(monkeypatch, free=570, block=253)
    assert rows == 14336 and amax < 40.0


def test_counter_check_a_block_priced_as_a_pass_cuts_a_pass_that_fits(monkeypatch):
    rows, amax = _boot(monkeypatch, free=230, block=253, note=False)                 # (the log had 570: such a card carries every width now, whatever its price says of the block)
    assert rows == 1408 and 270.0 < amax < 300.0
    assert _boot(monkeypatch, free=230, block=253)[0] == 14336, "priced as what it is, it cuts nothing at the same free memory"


def test_the_block_of_two_shares_leaves_the_whole_width_too(monkeypatch):
    """144 slots of 2.765 MB, 112.5 MiB of them in the idle part of the exchange window: 14 MiB more of the card than the 96 of before."""
    eb = 2_764_800
    more = math.ceil((144 * eb - 144 * 819_200) / MIB) - math.ceil(96 * eb / MIB)
    assert 10 <= more <= 20
    rows, _amax = _boot(monkeypatch, free=570 - more, block=253 + more)
    assert rows == 14336 and 570 - more > 400


class _Block:
    def __init__(self, mib):
        self.w = torch.zeros(int(mib) * MIB, dtype=torch.uint8)
        self.n = 3


class _Lander:
    def __init__(self):
        self.block, self.plan = None, None

    def ensure(self, codec):
        if self.block is None:
            self.block = _Block(3)

    def land(self, recs, codec, first=0):
        return 2 * len(recs)


def test_the_block_is_noted_when_it_is_taken_and_again_after_it_was_given_back(monkeypatch):
    noted = []
    monkeypatch.setattr(pv, "note_standing", noted.append)
    table = pr.ReliefTable.create(None, 4, 8, stride=2, rec_bytes=2, ring_bytes=64, peer_slots_=8, main_bytes=64)
    ring = torch.zeros(64, dtype=torch.uint8)
    p = pr.PfReliefPeer(1, "cpu", lambda _l: None, "", layers_per_round=4, n_experts=12, tier_fn=lambda *a: None, lander=_Lander(), slots=8, attach=lambda _p: (table, ring, ring))
    p.paths = {"tab": "t", "ring": "r"}
    assert p.tick()
    for layer in (0, 1, 2):
        table.write_row(layer, p._seq(1, layer), 1, [(5, 1, 2), (6, 1, 3)])
        table.arm_row(layer, p._seq(1, layer))
    assert p.begin(1, 0) is not None and p.begin(1, 1) is not None and noted == [3.0]
    p.end_window(1, 2)
    assert p.release_block("a stage") == 3.0
    assert p.begin(1, 2) is not None and noted == [3.0, 3.0]


# ---------------------------------------------------------------------------------------------------------------------
# two shares in one block, a part of it in the idle part of the exchange window
# ---------------------------------------------------------------------------------------------------------------------
H, I2 = 256, 128                                                                          # hidden, intermediate of the small expert


def _codec():
    f8 = torch.float8_e4m3fn
    return MarlinPayloadCodec.from_block(MarlinExpertBlock(
        w13=torch.zeros(1, H // 16, 4 * I2, dtype=torch.int32), w2=torch.zeros(1, I2 // 16, 2 * H, dtype=torch.int32), s13=torch.zeros(1, H // 16, 2 * I2, dtype=f8),
        s2=torch.zeros(1, I2 // 16, H, dtype=f8), gs13=torch.zeros(1, 1, dtype=torch.float32), gs2=torch.zeros(1, 1, dtype=torch.float32)))


def _records(codec, n, seed):
    g = torch.Generator().manual_seed(seed)
    out = []
    for _ in range(n):
        r = torch.randint(0, 120, (int(codec.nbytes),), dtype=torch.uint8, generator=g)
        if "gs13" in codec.fields:
            r[int(codec.exact_off): int(codec.exact_off) + 8] = torch.tensor([1.5, 2.5], dtype=torch.float32).view(torch.uint8)
        out.append(r)
    return out


@pytest.fixture
def nvfp4():
    from flliper.srt import formhp_expert_format as E

    old = getattr(E, "_CURRENT", None)
    E.set_current(None)
    yield
    E.set_current(old)


def test_the_largest_field_lies_in_the_idle_memory_and_every_expert_reads_as_before(nvfp4):
    codec, n = _codec(), 8
    size = {f: n * int(codec.offsets[f][1]) for f in codec.fields}
    window = torch.zeros(max(size.values()) + 5 * 4096, dtype=torch.uint8)                # room for the largest field, two guard pages and the alignment
    a, b = pr.MarlinLander(torch.device("cpu"), n), pr.MarlinLander(torch.device("cpu"), n, window)
    recs = _records(codec, 5, 1)
    for la in (a, b):
        la.ensure(codec)
        la.land(recs[:3], codec)
        la.land(recs[3:], codec, 3)
    big = max(size, key=size.get)
    assert big in b.in_spare and a.in_spare == () and sum(size[f] for f in b.in_spare) <= window.numel()
    lo, hi = window.data_ptr(), window.data_ptr() + window.numel()
    for f in codec.fields:
        x, y = getattr(a.block, f), getattr(b.block, f)
        assert torch.equal(x[:5].reshape(-1).view(torch.uint8), y[:5].reshape(-1).view(torch.uint8)), f
        inside = lo + 4096 <= y.data_ptr() and y.data_ptr() + y.numel() * y.element_size() <= hi - 4096
        assert inside == (f in b.in_spare)
    assert b.guard() == 0 and b.guard() == 0
    window[window.numel() - 1] = 3                                                         # somebody in front of the control tail reaches too far
    assert b.guard() in (0, 1) and b.guard() == 1


def test_a_window_that_is_too_small_leaves_the_block_where_it_was(nvfp4):
    la = pr.MarlinLander(torch.device("cpu"), 8, torch.zeros(8192, dtype=torch.uint8))
    assert la.ensure(_codec()) is not None and la.in_spare == () and la.guard() == 0


def _geometry(peers):
    return fx.FormhpExchangeGeometry(host_rank=0, hidden_size=2560, top_k=10, layers_per_round=48, prefill_sub_chunk_rows=2048, max_decode_rows=64, peers=tuple(peers), buffer_depth=4, prefill_partial_bytes=2, partial_slot_bytes=2, window_bytes=1)


def test_what_a_partner_uses_of_its_window_is_the_same_for_any_number_of_seats_and_nobody_writes_behind_it():
    two, four = _geometry((1, 2)), _geometry((1, 2, 3, 4))
    assert two.required_peer_window_bytes == four.required_peer_window_bytes < 41 * MIB and four.required_host_window_bytes // MIB == 160      # the boot's line: moe_window_mib=160.0
    a, b = fx.FormhpExchangeV2.idle_span_of(four)
    assert (b - a) // MIB == 119 and b == four.required_host_window_bytes and a >= four.peer_req_slot(3) + four.req_chunk_bytes
    a2, b2 = fx.FormhpExchangeV2.idle_span_of(two)
    assert (b2 - a2) // MIB == 39                                                          # three cards, the 95B: 39 of 80 MiB (nobody asks for them there)
    from flliper.srt.layers.moe.formhp_control import ControlLayout, geometry_with_control

    assert ControlLayout.of(four).base >= b and geometry_with_control(four).window_bytes >= ControlLayout.of(four).end


def test_a_put_into_the_idle_part_is_refused_by_name_and_the_edges_are_free():
    g = geometry_with_control(_geometry((1, 2, 3, 4)))
    puts = []

    class _T:
        ordered_puts = True

        def local_window(self, n):
            return torch.zeros(1 << 20, dtype=torch.uint8) if n > (1 << 30) else torch.zeros(int(n), dtype=torch.uint8)

        def put(self, dst, ptr, nbytes, offset=0):
            puts.append((dst, int(offset), int(nbytes)))

        def set_flag(self, dst, offset, value):
            pass

        def read_flag(self, offset):
            return 0

    host = fx.FormhpExchangeV2(_T(), g, 0, dtype=torch.bfloat16)
    a, b = host._idle_span
    w = torch.zeros(64, dtype=torch.uint8)
    for off in (a - 64, b):
        host._put_payload(1, w, off)
    for off in (a - 63, a, (a + b) // 2, b - 1):
        with pytest.raises(fx.FormhpShapeMismatch, match="keeps relieved experts"):
            host._put_payload(1, w, off)
    assert [p[1] for p in puts] == [a - 64, b]
    peer = fx.FormhpExchangeV2(_T(), g, 1, dtype=torch.bfloat16)
    assert peer.idle_own_window() is None and int(peer.idle_own_window(any_device=True).numel()) == b - a and host.idle_own_window(any_device=True) is None
    peer.pull = True                                                                       # a partial waits there for the host
    assert peer.idle_own_window(any_device=True) is None


class _Led:
    def __init__(self, cold=506.0):
        self.entries = {} if cold is None else {pr.COLD_RING_ITEM: types.SimpleNamespace(name=pr.COLD_RING_ITEM, mib=cold, phase="serve", source="plan")}

    def book(self, name, mib, phase="serve", source=""):
        self.entries[name] = types.SimpleNamespace(name=name, mib=float(mib), phase=phase, source=source)

    def release(self, name):
        self.entries.pop(name, None)


def _peer(monkeypatch, led, window=None, slots=8):
    monkeypatch.setattr(vl, "current", lambda: led)
    codec = _codec()
    recs = torch.stack(_records(codec, 12, 2))
    stride = int(recs.shape[1])
    ring = recs.reshape(-1)
    table = pr.ReliefTable.create(None, 4, 8, stride=stride, rec_bytes=stride, ring_bytes=int(ring.numel()), peer_slots_=slots // 2, main_bytes=int(ring.numel()))
    p = pr.PfReliefPeer(1, "cpu", lambda _l: codec, "", layers_per_round=4, n_experts=12, tier_fn=lambda blk, h, s, w: torch.zeros(h.shape), slots=slots, spare=window, attach=lambda _p: (table, ring, ring))
    p.paths = {"tab": "t", "ring": "r"}
    assert p.tick()

    def row(layer, experts):
        table.write_row(layer, p._seq(1, layer), 1, [(e, 1, e) for e in experts])
        table.arm_row(layer, p._seq(1, layer))

    return p, row


def test_the_block_is_booked_out_of_the_cold_ring_post_and_goes_back_into_it(nvfp4, monkeypatch, caplog):
    led = _Led()
    window = torch.zeros(400_000, dtype=torch.uint8)
    p, row = _peer(monkeypatch, led, window)
    row(0, [1, 2])
    with caplog.at_level("INFO", logger=pr.logger.name):
        assert p.begin(1, 0) is not None
    own = p._block_mib()
    assert p.lander.in_spare and 0.0 < own < 8 * sum(int(nb) for _o, nb in _codec().offsets.values()) / MIB
    assert abs(led.entries[fp.PEER_RELIEF_ITEM].mib - own) < 1e-9 and abs(led.entries[pr.COLD_RING_ITEM].mib + own - 506.0) < 1e-9      # the card's total is what it was
    assert "BLOCK 8 slots" in caplog.text and "a guard page at either end" in caplog.text
    p.end_window(1, 0)
    assert p.release_block("a stage") > 0.0
    assert fp.PEER_RELIEF_ITEM not in led.entries and led.entries[pr.COLD_RING_ITEM].mib == 506.0
    none = _Led(cold=None)                                                                 # the 95B: its own relief post, no cold ring -- nothing is moved
    q, row = _peer(monkeypatch, none)
    row(0, [1])
    assert q.begin(1, 0) is not None and none.entries == {}


def test_a_write_from_outside_is_said_and_the_block_leaves_the_window(nvfp4, monkeypatch, caplog):
    monkeypatch.setattr(pr, "LOG_EVERY_S", 0.0)
    window = torch.zeros(400_000, dtype=torch.uint8)
    p, row = _peer(monkeypatch, _Led(), window)
    for layer in range(4):
        row(layer, [1, 2])
    p.begin(1, 0)
    p.end_window(1, 0)
    assert p.lander.in_spare
    window[5] = 1
    with caplog.at_level("ERROR", logger=pr.logger.name):
        for layer in (1, 2):
            p.begin(1, layer)
            p.end_window(1, layer)
    assert "GUARD: 1 bytes" in caplog.text and p.stats["guard"] == 1 and p.lander.spare is None
    st = p.begin(1, 3)
    assert st is not None and p.lander.in_spare == () and p.lander.block is not None       # ... and it goes on in the card's own memory


# ---------------------------------------------------------------------------------------------------------------------
# who gets two shares
# ---------------------------------------------------------------------------------------------------------------------
def test_the_qwen_form_has_two_shares_of_72_and_the_95b_what_it_had(monkeypatch):
    for k in (pr.ENV_TWO, pr.ENV_PEER_SLOTS):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(fp, "_MODEL_PROFILE", dict(fp._MODEL_PROFILE, peer_runtime_items=None))
    assert (pr.share_slots(), pr.block_slots(False), pr.block_slots(True)) == (72, 144, 96)                 # a card that built the cold ring has no room for two
    monkeypatch.setenv(pr.ENV_PEER_SLOTS, "60")
    assert (pr.share_slots(), pr.block_slots(False)) == (60, 120)
    monkeypatch.delenv(pr.ENV_PEER_SLOTS)
    monkeypatch.setenv(pr.ENV_TWO, "0")
    assert (pr.share_slots(), pr.block_slots(False)) == (96, 96)
    monkeypatch.delenv(pr.ENV_TWO)
    monkeypatch.setattr(fp, "_MODEL_PROFILE", dict(fp._MODEL_PROFILE, peer_runtime_items={"x": 1}))
    assert (pr.share_slots(), pr.block_slots(False)) == (96, 96)
