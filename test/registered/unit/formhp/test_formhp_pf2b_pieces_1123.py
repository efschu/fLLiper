"""formhp-pf2b-pieces-1123 (54) -- plan step 3 (agreed plan 0a items 8 / 9): the
5090's segment of a layer-bound pass runs LAYER BY LAYER over the pass's blocks.

Z1B80 (8fadb404dc): "streamed layers=690 experts=287766 (12512 per block) gib=741.0 ... ms=300669" of a 310.9 s episode -- every 2048-row block
landed the experts of all 30 layers again. In layer order a layer's experts are landed once for the pass (the block carries them: test_formhp_pf2b_lbhost_1121
::test_54_*).

(1) the order: the layers up to the last PLE layer as ONE group block by block (the PLE layer's n-gram history is the request's), then every layer over every
    block; ``first`` only in the first group;
(2) the same arithmetic: with a state PER LAYER (K/V, GDN state: what layer l reads of block k - 1 it wrote itself) the streams equal the block-by-block order;
(3) the order of before: not layer-bound, the 5090 not first / not followed by a stage card, an input pad, one block, the switch off.
"""
from __future__ import annotations

import os
import sys
from types import SimpleNamespace

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402

from flliper.srt import formhp_pf2b_exec as EX  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class Toy:
    """A stage with a state PER LAYER that every block reads and advances (as the K/V rows / the GDN state of a layer) and a stream that depends on the order."""

    def __init__(self):
        self.calls, self.state = [], {}

    def __call__(self, mr, fb, blk, l0, l1, x, first, pr):
        self.calls.append((blk.seq, l0, l1, bool(first), x is None))
        y = float(100 * (blk.seq + 1)) if x is None else float(x)
        for l in range(l0, l1):
            s = self.state.get(l, 0.0)
            y = y * 3.0 + s + (l + 1)
            self.state[l] = s + y % 7.0 + blk.seq + 1          # the next block of THIS layer continues from here
        return y


def _runner(n_blocks, toy, *, lb=True, pad_in=False, remote=(False, True, True), segs=(("5090", 0, 6), ("3080a", 6, 8), ("3080b", 8, 10))):
    blocks = [SimpleNamespace(seq=i) for i in range(n_blocks)]
    run = SimpleNamespace(lb_sender=object() if lb else None, clock={})
    ns = SimpleNamespace(pb=SimpleNamespace(blocks=blocks), run=run, pad_in=pad_in, n=len(segs), _remote=lambda si: remote[si], segs=list(segs),
                         stage_fn=toy, mr=None, fb=None)
    ns._layerwise_applies = lambda blks: EX._PassRunner._layerwise_applies(ns, blks)      # (76) the condition is a method of its own
    return ns


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_PF2B_LAYERWISE", raising=False)
    monkeypatch.setenv("FLLIPER_FORMHP_PF2B_PLE_LAYERS", "1")


def test_1_the_order_is_layer_by_layer_after_the_ple_group(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_PF2B_LAYERWISE_PLE_GROUP", "1")     # (58): the group is the switch's form now; the default is test_4b
    toy = Toy()
    pr = _runner(3, toy)
    xs = EX._PassRunner._host_layerwise(pr)
    assert sorted(xs) == [0, 1, 2]
    want = [(b, 0, 2, True, True) for b in range(3)]                 # layers 0-1 (the PLE layer is 1): one group, block by block, embedding the input
    want += [(b, l, l + 1, False, False) for l in range(2, 6) for b in range(3)]   # then every layer over every block
    assert toy.calls == want
    assert pr.run.clock["lw_passes"] == 1 and pr.run.clock["lw_blocks"] == 3 and pr.run.clock["lw_calls"] == 3 * 5


def test_2_the_streams_equal_the_block_by_block_order():
    a, b = Toy(), Toy()
    xs = EX._PassRunner._host_layerwise(_runner(4, a))
    ref = {i: b(None, None, SimpleNamespace(seq=i), 0, 6, None, True, None) for i in range(4)}     # the order of before: block 0 through all layers, then block 1 ...
    assert xs == ref and a.state == b.state


def test_3_the_order_of_before_stays_where_layer_order_does_not_apply(monkeypatch):
    for kw in (dict(lb=False), dict(pad_in=True), dict(remote=(True, False, True)), dict(remote=(False, False, True))):
        toy = Toy()
        assert EX._PassRunner._host_layerwise(_runner(3, toy, **kw)) is None and toy.calls == []
    toy = Toy()
    assert EX._PassRunner._host_layerwise(_runner(1, toy)) is None and toy.calls == []        # one block: nothing to share
    monkeypatch.setenv("FLLIPER_FORMHP_PF2B_LAYERWISE", "0")
    assert EX._PassRunner._host_layerwise(_runner(3, toy)) is None and toy.calls == []
    assert not EX.layerwise_on()


def test_4b_by_default_every_layer_is_its_own_step_the_ple_layer_too():
    """(58) Z1B86: with the group the layers 0-1 landed their experts again for every block ("layer_resets=158", ~20 000 of 69 051 experts). The PLE batch is
    built in the forward whose range holds the PLE layer, from that forward's own batch (qwen4_exp._prepare_ple_batch) -- no group is needed."""
    toy = Toy()
    EX._PassRunner._host_layerwise(_runner(3, toy))
    assert toy.calls == [(b, l, l + 1, l == 0, l == 0) for l in range(6) for b in range(3)]
    ref = Toy()
    want = {i: ref(None, None, SimpleNamespace(seq=i), 0, 6, None, True, None) for i in range(3)}
    again = Toy()
    assert EX._PassRunner._host_layerwise(_runner(3, again)) == want


def test_4_without_a_ple_layer_in_the_segment_every_layer_is_its_own_step(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_PF2B_PLE_LAYERS", "40")
    toy = Toy()
    EX._PassRunner._host_layerwise(_runner(2, toy))
    assert toy.calls[:4] == [(0, 0, 1, True, True), (1, 0, 1, True, True), (0, 1, 2, False, False), (1, 1, 2, False, False)]


# ---- (55) the pass's width in an episode ---------------------------------------------------------------------------------------------------------

from flliper.srt import formhp_pf2b_hostroom as HR  # noqa: E402

MIB = 1 << 20


@pytest.fixture()
def _episode(monkeypatch):
    monkeypatch.delenv(HR.WIDE_ENV, raising=False)
    monkeypatch.delenv(HR.WHOLE_ENV, raising=False)
    HR.reset_for_tests()
    yield
    HR.reset_for_tests()


def _measure():
    with HR.block_scope():
        assert HR.note_block(2048, 0, 714 * MIB, 600 * MIB, 1)


def test_5_a_pass_of_a_measured_episode_takes_up_to_the_cap_in_whole_blocks_while_alone(_episode):
    """Z1B80: "FORMHP-CHUNK-FIT rows=4288..4992 cap=16384 need=2205..2427 MiB" -- today's price of the chunk on the whole model decided 2-3 blocks
    a pass; the 5090's need in the episode is its block's, and it lands a layer's experts once per PASS."""
    assert HR.episode_pass_rows(4992, 40000, 16384, True) == 4992          # no READY layer-bound episode: the decided width
    HR.episode_ready(1, 2048, layerbound=True)
    assert HR.episode_pass_rows(4992, 40000, 16384, True) == 4096          # READY, unmeasured (the first blocks of a boot): decided, in whole blocks
    _measure()
    assert HR.episode_pass_rows(4992, 40000, 16384, True) == 16384         # 8 blocks
    assert HR.episode_pass_rows(4992, 20000, 16384, True) == 16384
    # (126) the request's rest is today's path's pass (its track cut lies in it): only as far as today's DECIDED width reaches -- Z1C40:
    # a rest of 14 016 rows taken where 1024 were decided ran today's path out of memory. Below the rest: a stage pass of whole blocks.
    assert not HR.tail_today()
    assert HR.episode_pass_rows(4992, 15000, 16384, True) == 4992           # today's width, and (126b) the episode ends before this pass
    assert HR.tail_today()
    HR._EP["tail"] = 0
    assert HR.episode_pass_rows(15040, 15000, 16384, True) == 15040        # today's decision covers the rest: the last pass takes it
    assert not HR.tail_today()
    assert HR.episode_pass_rows(4992, 15000, 16384, True, rest_ok=True) == 15000      # the forced test's track skip: its last pass IS a stage pass
    assert HR.episode_pass_rows(4992, 17000, 16384, True) == 16384         # 616 rows stay for the next pass
    assert HR.episode_pass_rows(4992, 40000, 9000, True) == 8192           # a smaller cap: whole blocks of it
    assert HR.episode_pass_rows(4992, 40000, 4096, True) == 4096           # never below what was decided ... in whole blocks
    assert HR._EP["wide"] == 5 and HR._EP["wide_rows"] == 16384
    # not alone (a decode member or a second request would send the forward to today's path with a batch priced only as decided): the decided width
    assert HR.episode_pass_rows(4992, 40000, 16384, False) == 4096
    assert HR.episode_pass_rows(4992, None, 16384, True) == 4992           # the rest unknown


def test_6_the_switch_and_the_end_keep_the_decided_width(_episode, monkeypatch):
    HR.episode_ready(1, 2048, layerbound=True)
    _measure()
    monkeypatch.setenv(HR.WIDE_ENV, "0")
    assert HR.episode_pass_rows(4992, 40000, 16384, True) == 4096
    monkeypatch.delenv(HR.WIDE_ENV)
    HR.episode_end(1)
    assert HR.episode_pass_rows(4992, 40000, 16384, True) == 4992


def test_7_alone_means_the_forward_carries_only_the_episodes_request(_episode):
    """(68) Z1B94 23.11.: another session's request stood in the decode seats for the whole episode -> 23 passes of ~2048 rows, 204 tok/s, 224 s. Nothing decodes
    during an episode and the wide pass's chunk budget is exactly its own request's rows: only a MIXED batch can put a second member into the forward."""
    idle, busy = SimpleNamespace(is_empty=lambda: True), SimpleNamespace(is_empty=lambda: False)
    # this server (enable_mixed_chunk=False): a decoding or a waiting neighbour does not make the pass narrow
    assert EX._sched_alone(SimpleNamespace(is_mixed_chunk=False, running_batch=busy, waiting_queue=[object()]))
    # (180) Z1C83 "WIDE-REFUSED rows=65384 cap=16384 requests=2 aborted": TWO prefill requests standing = not alone (the budget was cut for one)
    assert not EX._sched_alone(SimpleNamespace(running_batch=busy, waiting_queue=[object(), object()]))
    assert not EX._sched_alone(SimpleNamespace(is_mixed_chunk=False, running_batch=None, waiting_queue=[object()], chunked_req=object()))
    assert EX._sched_alone(SimpleNamespace(running_batch=busy, waiting_queue=[object()]))                    # no attribute = no mixing
    assert EX._sched_alone(SimpleNamespace(is_mixed_chunk=False, running_batch=None, waiting_queue=[]))
    # a scheduler that mixes: a decode member would ride in the forward -> not alone while something decodes
    assert not EX._sched_alone(SimpleNamespace(is_mixed_chunk=True, running_batch=busy, waiting_queue=[]))
    assert not EX._sched_alone(SimpleNamespace(is_mixed_chunk=True, running_batch=SimpleNamespace(reqs=[1]), waiting_queue=[]))
    assert EX._sched_alone(SimpleNamespace(is_mixed_chunk=True, running_batch=idle, waiting_queue=[object()]))   # a waiting request: the chunk budget is spent
    assert EX._sched_alone(SimpleNamespace(is_mixed_chunk=True, running_batch=None, waiting_queue=[]))

    class _Boom:
        @property
        def is_mixed_chunk(self):
            raise RuntimeError("unreadable")

    assert not EX._sched_alone(_Boom())                                                                       # unknown = not alone


def test_8_the_stream_block_is_released_at_the_episodes_end_and_named(caplog):
    """(67) Z1B94: OOM of rank 0 five seconds after an episode -- the 5090's stream block (1.35 GiB) was booked only while the episode stood and
    released by nobody. FormWave.close() gives it back; _host_room_end calls it in every end path."""
    import torch

    from flliper.srt import formhp_pf2b_lbswap as LS2

    fw = LS2.FormWave(store=None, codec_fn=lambda l: None, device=torch.device("cpu"), wave=4, cache=8)
    assert fw.close() == 0                                                              # nothing allocated yet
    fw.blk = SimpleNamespace(w13=torch.zeros(8, 16, dtype=torch.int32), s13=torch.zeros(8, 4, dtype=torch.bfloat16), gs13=None)
    fw.plan, fw._slot, fw._layer = object(), {3: 0}, 5
    assert fw.close() == 8 * 16 * 4 + 8 * 4 * 2
    assert fw.blk is None and fw.plan is None and fw._slot == {} and fw._layer is None and fw.close() == 0
    fw.blk = SimpleNamespace(w13=torch.zeros(4, 16, dtype=torch.int32))
    run = SimpleNamespace(episode=9, lb_sender=SimpleNamespace(form_wave=fw))
    with caplog.at_level("INFO"):
        EX._host_room_end(run)
    assert fw.blk is None and "5090 stream block released at the episode's end: 0 MiB" in caplog.text
    src = __import__("inspect").getsource(EX._host_room_end)
    assert src.index("fw.close()") < src.index("_hr.episode_end(")                       # before the episode's books close (and with them before the dense reload)
