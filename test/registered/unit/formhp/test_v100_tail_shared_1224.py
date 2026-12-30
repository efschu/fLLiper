# SPDX-License-Identifier: Apache-2.0
"""v100-1224 (FORMHP-TAIL-SHARED): the window's tail adds the shared expert's update in the pass that adds the partners' partials.

The kernels are the real bodies in the host simulation (formhp_xchg_sim.cpp), the classes the ones the boot runs, the card is host memory (formhp_card_on_host_1223):

  * the kernel against the sum in two steps, for two to four partners, both widths of a partial, any order and number of blocks; planted faults show;
  * ``CudaGraphBackend.bind_window`` arms it, a library without it / the switch / a failed self-test leave the tail as it was;
  * whole rounds through the real ``FormhpGraphRuntime`` and its window: the shared expert joins at the tail and not behind the experts, and the sum is the sum;
  * every way a tier can compute its experts takes a thunk that has nothing to add."""
from __future__ import annotations

import contextlib
import logging
import os
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402
import torch  # noqa: E402

import formhp_card_on_host_1223 as coh  # noqa: E402
import test_formhp_barput_1029 as B  # noqa: E402
import test_formhp_qwen_seat_rows_1223 as T  # noqa: E402
import test_formhp_qwen_seat_rows_real_1223 as R  # noqa: E402
from flliper.srt import formhp_peer_graph as pg  # noqa: E402
from flliper.srt import formhp_topology as topo  # noqa: E402
from flliper.srt.layers.formhp_tolerance import tol_pair  # noqa: E402
from flliper.srt.layers.moe import formhp_graph_ops as ops  # noqa: E402
from flliper.srt.layers.moe import formhp_seat_rows as SR  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402
from test_formhp_peergraph_1026 import world  # noqa: E402,F401

register_cpu_ci(est_time=90, suite="base-a-test-cpu")

ENV = "FLLIPER_FORMHP_TAIL_SHARED"


@pytest.fixture(scope="module")
def sim(tmp_path_factory):
    return T._build(str(tmp_path_factory.mktemp("tail_shared")))


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.setenv(topo.PEER_CARDS_ENV, T.CARDS)
    monkeypatch.delenv(SR.ENV, raising=False)
    monkeypatch.delenv(ENV, raising=False)


# -- the kernel ------------------------------------------------------------------------------------------------------------------------------------------------------------
def _ways(sim, partners, blocks, order, unroll, threads, how=0):
    """(the unfused pair, the tail with the update) of one partner count. ``how``: ops.TAIL_HOW_QUICK (test_v100_tail_quick_1224)."""
    lib = coh.CardLib(sim, partners=partners, threads=threads)
    two = partners == 2
    wait, tailx = (sim.formhp_sim_wait_add_skip, sim.formhp_sim_tailx) if two else (sim.formhp_simn_wait_add_skip, sim.formhp_simn_tailx)

    def serial(x, d, total, out, slots, rows, layer, seat, cold, dctl, gctl):
        assert not wait(x, total.data_ptr(), rows, layer, 3, seat.data_ptr(), threads) or two
        lib.formhp_door_launch_wait_add_rows(d, layer, rows, total.data_ptr(), out.data_ptr(), slots.data_ptr(), B.TOPK, rows, threads, 3, cold.data_ptr(), dctl.data_ptr(), 0)

    def tail(x, d, total, out, more, slots, rows, layer, seat, cold, dctl, gctl):
        tailx(x, d, total.data_ptr(), out.data_ptr(), None if more is None else more.data_ptr(), how, slots.data_ptr(), B.TOPK, rows, layer, unroll, seat.data_ptr(), cold.data_ptr(), dctl.data_ptr(),
              gctl.data_ptr(), blocks, threads, order)
    return serial, tail


def _endpoints(partners, part_bytes):
    x2, d = B._eps(part_bytes)
    if partners == 2:
        return x2, d
    x = ops.XchgEndpointNC()
    for name in ("deadline_ns", "layers_per_round", "max_uses_per_window", "peer_req_flag_off", "peer_consumed_flag_off", "peer_req_slot_off", "counter_base", "hidden", "topk", "readback",
                 "probe_mask", "part_bytes"):
        setattr(x, name, getattr(x2, name))
    x.n_peers = partners
    slot = (16 + B.ROWS * B.HID * 4 + 63) // 64 * 64
    for s in range(partners):
        x.host_part_flag_off[s], x.host_part_slot_off[s] = 16 * s, 64 * ((16 * partners + 63) // 64) + s * slot
    return x, d


@pytest.mark.parametrize("partners", [2, 3, 4])
@pytest.mark.parametrize("part_bytes", [2, 4])
@pytest.mark.parametrize("blocks,order,unroll,threads", [(1, 0, 2, 64), (3, 1, 2, 64), (7, 2, 1, 64), (5, 0, 3, 128)])
def test_the_sum_is_the_one_of_two_steps(sim, partners, part_bytes, blocks, order, unroll, threads):
    x, d = _endpoints(partners, part_bytes)
    serial, tail = _ways(sim, partners, blocks, order, unroll, threads)
    a, b = ops.tail_shared_pair(serial, tail)
    ok, why = ops.tail_selftest(a, b, xep=x, dep=d, max_rows=B.ROWS, device="cpu", launches=2, seed=partners * 10 + part_bytes)
    assert ok, why


def _forgets(tail):
    return lambda x, d, total, out, more, *rest: tail(x, d, total, out, None, *rest)


def _twice(tail):
    def run(x, d, total, out, more, *rest):
        total += more
        tail(x, d, total, out, more, *rest)
    return run


def _a_row_on(tail):
    return lambda x, d, total, out, more, *rest: tail(x, d, total, out, torch.roll(more, 1, 0).contiguous() if len(more) > 1 else -more, *rest)


def _not_the_last_row(tail):
    def run(x, d, total, out, more, *rest):
        short = more.clone()
        short[-1] = 0
        tail(x, d, total, out, short, *rest)
    return run


@pytest.mark.parametrize("fault", [_forgets, _twice, _a_row_on, _not_the_last_row])
@pytest.mark.parametrize("partners", [2, 4])
def test_planted_faults_show(sim, partners, fault):
    x, d = _endpoints(partners, 2)
    serial, tail = _ways(sim, partners, 3, 0, 2, 64)
    a, b = ops.tail_shared_pair(serial, fault(tail))
    ok, why = ops.tail_selftest(a, b, xep=x, dep=d, max_rows=B.ROWS, device="cpu", launches=1)
    assert not ok and "differs" in why, why


# -- the binding -----------------------------------------------------------------------------------------------------------------------------------------------------------
def _said(caplog):
    return [r for r in caplog.records if r.getMessage().startswith(ops.TAIL_SHARED_TAG)]


def _round(rig, no, more):
    """One decode round through the backend's own calls, the shared expert's update in the tail's hands or added ahead of it."""
    rig.state[pg.ST_ROUND] = no
    be, tail = rig.be, rig.be.window_tail
    seen = []

    def with_more(layer, total, slots, out):
        seen.append(layer)
        if more[0] == "tail":
            return tail(layer, total, slots, out, more[1][layer])
        total += more[1][layer]
        return tail(layer, total, slots, out)
    be.window_tail = with_more
    try:
        got = rig.round(no)[0]
    finally:
        del be.window_tail
    assert seen == list(range(rig.shape[2]))
    return got


def test_the_boot_arms_it_and_a_round_adds_the_update(sim, monkeypatch, caplog):
    with coh.card(monkeypatch), caplog.at_level(logging.INFO):
        lib = coh.CardLib(sim)
        rig = R.Rig(lib)
        assert rig.bind() is True and rig.be.tail
        assert rig.be.tail_shared, rig.be.tail_shared_why
        assert ["ON, self-test PASSED" in r.getMessage() for r in _said(caplog)] == [True]
        more = torch.randn(R.LAYERS, rig.rows, R.HID, generator=torch.Generator().manual_seed(5)).to(torch.bfloat16)
        lib.log.clear()
        got = _round(rig, 1, ("tail", more))
        assert lib.log.count("formhp_tailnx_launch") == R.LAYERS and "formhp_tailn_launch" not in lib.log
        assert tol_pair(rig.want() + more.float(), got)[0]
        rig.be.tail_quick = False                                                                      # (its launcher is the other one's: test_v100_tail_quick_1224)
        assert tol_pair(_round(rig, 2, ("ahead", more)), got)[0] and lib.log.count("formhp_tailn_launch") == R.LAYERS
        total, out, none = torch.zeros(rig.rows, R.HID), torch.zeros(rig.rows, R.HID, dtype=torch.bfloat16), torch.full((rig.rows, R.TOPK), -1, dtype=torch.int32)
        for bad in (more[0][:-1], more[0].float(), more[0].t().contiguous().t()):                    # another size, another precision, not in one piece
            with pytest.raises(Exception):
                rig.be.window_tail(0, total, none, out, bad)


@pytest.mark.parametrize("how", ["switch", "library", "differs", "raises", "refused"])
def test_whatever_keeps_it_off_leaves_the_tail(sim, monkeypatch, caplog, how):
    with coh.card(monkeypatch), caplog.at_level(logging.INFO):
        lib = coh.CardLib(sim, fail={"formhp_tailnx_launch": 1} if how == "refused" else None)
        if how == "switch":
            monkeypatch.setenv(ENV, "0")
        if how == "library":
            monkeypatch.setattr(ops, "NPEER_LAUNCHERS_MAYBE", {"formhp_tailx_launch": "formhp_no_such_launch"})
        if how in ("differs", "raises"):
            real = ops.tail_selftest
            n = []

            def second(*a, **kw):
                n.append(1)
                if len(n) == 1:
                    return real(*a, **kw)
                if how == "raises":
                    raise RuntimeError("no memory for the scratch")
                return False, "rows 8 host: total differs in 3 elements"
            monkeypatch.setattr(ops, "tail_selftest", second)
        rig = R.Rig(lib)
        assert rig.bind() is True and rig.be.tail and not rig.be.tail_shared
        said = _said(caplog)
        assert len(said) == 1 and " OFF (" in said[0].getMessage() and said[0].levelno == (logging.INFO if how == "switch" else logging.ERROR), [r.getMessage() for r in said]
        assert tol_pair(rig.want(), rig.round(1)[0])[0]
        with pytest.raises(ValueError, match="no tail for a shared expert"):
            rig.be.window_tail(0, torch.zeros(rig.rows, R.HID), torch.full((rig.rows, R.TOPK), -1, dtype=torch.int32), torch.zeros(rig.rows, R.HID, dtype=torch.bfloat16),
                               torch.zeros(rig.rows, R.HID, dtype=torch.bfloat16))


def test_the_pair_of_partners_has_it_too(sim, monkeypatch, caplog):
    """The reference pair (two partners) goes over the kernels of its own endpoint."""
    monkeypatch.delenv(topo.PEER_CARDS_ENV)
    x, d = B._eps(2)
    be = B._backend(lib=coh.CardLib(sim, partners=2), xchg_ep=x, door_ep=d, stream_fn=lambda: 0, xchg_unroll=3, copy_threads=64, copy_unroll=3, launches=0)
    with coh.card(monkeypatch), caplog.at_level(logging.INFO):
        assert be.bind_tail(coh.CARD) and be.tail_shared, (be.tail_why, be.tail_shared_why)
        assert "formhp_tailx_launch" in be.lib.log and len(_said(caplog)) == 1


# -- the window ------------------------------------------------------------------------------------------------------------------------------------------------------------
class Host:
    """The 5090's experts as ``MarlinTierExperts`` hands them to the window; while they compute, the partners take their turn (the tail then finds every answer)."""

    def __init__(self, rig, log):
        self.rig, self.log, self.no = rig, log, 0

    def partial(self, layer, h, slots, weights):
        return h.float() * (weights * (slots >= 0) * (1.0 + 0.1 * slots.clamp(min=0))).sum(dim=1, keepdim=True)

    def turn(self, layer):
        r = self.rig
        for s, k in enumerate(r.partners):
            r.pstate[s][pg.ST_ROUND] = self.no
            h, ids, w = torch.zeros(r.rows, r.shape[0], dtype=torch.bfloat16), torch.zeros(r.rows, r.shape[1], dtype=torch.int32), torch.zeros(r.rows, r.shape[1])
            k.wait(layer, h, ids, w)
            k.put(layer, r.partial(layer, s, h, ids, w))
            assert int(r.pstate[s][pg.ST_ABORT]) == 0
        r._cpu_answers(self.no, layer)

    def __call__(self, layer, h, slots, weights):
        self.turn(layer)
        self.log.append("experts")
        return self.partial(layer, h, slots, weights)

    def call_add(self, layer, h, slots, weights, add):
        part = self(layer, h, slots, weights)
        a = add()
        self.log.append("nothing" if a is None else "add")
        return (part if a is None else part + a.to(torch.float32)).contiguous()


class Side:
    """A stream beside the round's own; ``log`` tells when one waits for the other."""

    def __init__(self, log, name):
        self.log, self.name = log, name

    def wait_stream(self, other):
        self.log.append(f"{self.name} waits for {other.name}")


@pytest.fixture
def graph(sim, world, monkeypatch):  # noqa: F811
    monkeypatch.delenv(topo.PEER_CARDS_ENV)                                                           # the kit's world is the reference pair; the window's backend has the four of this boot
    rt = world().host
    monkeypatch.setenv(topo.PEER_CARDS_ENV, T.CARDS)
    from flliper.srt import formhp_graph_window as gw

    with coh.card(monkeypatch):
        def make(beside=True, cold=False):
            log = []
            state = gw.GraphState(coh.CARD)
            lib = coh.CardLib(sim)
            tier = rt.tier_map.tier_of
            rig = R.Rig(lib, shape=(16, 3, *tier.shape), tier=tier, state=state.d_state)
            g = gw.FormhpGraphRuntime(rt, rig.be, state=state, heat=False, capture_mode=lambda: False, capturing=lambda: False)
            host = Host(rig, log)
            monkeypatch.setattr(rt, "host_experts", host)
            monkeypatch.setattr(rig.be, "round_advance", lambda: log.append("round ends"))
            tail = rig.be.window_tail
            monkeypatch.setattr(rig.be, "window_tail", lambda layer, total, slots, out, *more: (log.append("tail adds" if more else "tail"), tail(layer, total, slots, out, *more))[1])
            if beside:
                side, cur = Side(log, "side"), Side(log, "round")
                monkeypatch.setattr(g.window, "_shared_stream", lambda h, first=False: side)
                monkeypatch.setattr(torch.cuda, "current_stream", lambda *a: cur)
                monkeypatch.setattr(torch.cuda, "stream", lambda s: contextlib.nullcontext())
                monkeypatch.setattr(torch.Tensor, "record_stream", lambda t, s: log.append("kept for the round"), raising=False)
            return types.SimpleNamespace(rt=rt, rig=rig, g=g, host=host, log=log, lib=lib)
        yield make


def _run(w, no, shared):
    """One round of windows; -> what each layer hands to the model."""
    rig, outs = w.rig, []
    w.host.no = no
    rig.state[pg.ST_ROUND] = no
    for l in range(rig.shape[2]):
        def fn(l=l):
            w.log.append("shared")
            return None if shared is None else shared[l]
        outs.append(w.g.window.run(l, rig.h[l], rig.ids[l].long(), rig.w[l].to(torch.bfloat16), None, fn))
        assert int(rig.state[pg.ST_ABORT]) == 0
    return torch.stack(outs)


BEHIND = ["side waits for round", "shared", "experts", "round waits for side", "kept for the round", "add", "tail"]
AT_TAIL = ["side waits for round", "shared", "experts", "nothing", "round waits for side", "kept for the round", "tail adds"]


def test_a_round_of_windows_joins_the_shared_expert_at_the_tail(graph, monkeypatch):
    monkeypatch.setenv(ENV, "0")
    old = graph()
    layers = old.rig.shape[2]
    shared = torch.randn(layers, old.rig.rows, 16, generator=torch.Generator().manual_seed(9)).to(torch.bfloat16)
    assert not old.rig.be.tail_shared
    want = _run(old, 1, shared)
    assert old.log == BEHIND * layers + ["round ends"]
    monkeypatch.setenv(ENV, "1")
    new = graph()
    assert new.rig.be.tail_shared
    got = _run(new, 1, shared)
    assert new.log == AT_TAIL * layers + ["round ends"]
    assert tol_pair(want, got)[0]
    alone = torch.stack([(new.rig.want()[l] + shared[l].float()) for l in range(layers)])              # and the shares really are all in it
    host = got.float() - alone
    assert float(host.abs().max()) > 0.1 and not tol_pair(got.float(), alone)[0]
    assert new.lib.log.count("formhp_tailnx_launch") >= layers


@pytest.mark.parametrize("case", ["no shared expert", "none answered", "another precision", "not in one piece"])
def test_what_the_tail_does_not_take_goes_the_old_way(graph, case):
    w = graph(beside=False)
    layers = w.rig.shape[2]
    shared = torch.randn(layers, w.rig.rows, 16, generator=torch.Generator().manual_seed(9)).to(torch.bfloat16)
    if case == "no shared expert":
        w.host.no, w.rig.state[pg.ST_ROUND] = 1, 1
        out = torch.stack([w.g.window.run(l, w.rig.h[l], w.rig.ids[l].long(), w.rig.w[l].to(torch.bfloat16)) for l in range(layers)])
        plain = out
    else:
        plain = _run(w, 1, None)
    assert "tail adds" not in w.log and w.log.count("nothing") == w.log.count("tail") == layers
    if case in ("another precision", "not in one piece"):
        w.log.clear()
        given = shared.float() if case == "another precision" else torch.stack([s.t().contiguous() for s in shared]).transpose(1, 2)
        assert case == "another precision" or not given[0].is_contiguous()
        got = _run(w, 2, given)
        assert "tail adds" not in w.log and w.log.count("add") == layers
        fused = _run(w, 3, shared)
        assert w.log.count("tail adds") == layers and tol_pair(got, fused)[0] and not tol_pair(got, plain)[0]


# -- a thunk with nothing to add ---------------------------------------------------------------------------------------------------------------------------------------------
def test_the_other_chains_take_nothing():
    """(FORMHP-WINDOW-ONE: test_v100_window_one_1223; the prompt's kernel and an arena with a second block: test_formhp_cold_beside_1223)"""
    from flliper.srt.layers.moe import formhp_exprec as xp
    from flliper.srt.layers.moe import formhp_marlin_grouped as mg

    asked, x = [], torch.randn(4, 8)
    nothing = lambda: asked.append(1)                                                                # noqa: E731 -- answers None, and was asked
    assert torch.equal(mg._widen_add(x, nothing), x) and len(asked) == 1
    assert torch.equal(xp._finish(x, x, out_fp32=True, add=nothing, routed_scaling_factor=None, inplace=False), x) and len(asked) == 2
    assert torch.equal(mg._widen_add(x, lambda: x), x + x)


def test_the_switch_is_on():
    assert ops.tail_shared_enabled()
