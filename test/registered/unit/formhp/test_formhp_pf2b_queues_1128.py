# SPDX-License-Identifier: Apache-2.0
"""formhp-pf2b-queues-1128 (319): a stream that WAITS for another card does not share the compute stream's hardware queue.

Z1D84 (0a7a5f580c), chain g25u (the 5090 24 layers | v100b 4 | 3080a 8 | v100a 4 | 3080b 8), 28.11., every episode: 'HANDOVER
STREAMS: compute handle=0x236d34f0 hand-over handle=0x1d6996e30 same=false own=True', 'id reads=8 (ahead 8) thread ms sum=10' -- and still
'compute stream between two pieces: n=7 ms sum=8027 max=1380' beside 'through_ms sum=12234 max=1777': the compute stream stood between two
pieces about as long as the hand-over before it, with nothing queued in it; the pass 424-454 ms a block ('5090 403 ... v100b ... wartet
272'). The process has CUDA_DEVICE_MAX_CONNECTIONS=8 hardware queues for all its streams and every receiver chain of an episode's wire made
a fresh driver stream -- eight chains in this cut. CPU only: which streams are handed out, measured by a stand-in for the probe."""
from __future__ import annotations

import logging
from types import SimpleNamespace

import pytest
import torch

from flliper.srt import formhp_devorder as DO
from flliper.srt import formhp_pf2b_exec as EX

DEV = torch.device("cuda:0")


class _S:
    def __init__(self, h, idle=True):
        self.cuda_stream, self.idle, self.synced = h, idle, 0

    def synchronize(self):
        self.synced += 1

    def query(self):
        return self.idle


@pytest.fixture()
def world(monkeypatch):
    """Driver streams are handed out with rising handles; the hardware queue of a handle is ``handle % 8`` (round robin), as the probe's
    stand-in knows; ``flaky`` handles are not measurable."""
    q = {"compute": {}, "proven": {}, "shared": {}, "waits": {}, "keep": [], "said": {}, "stats": {}}
    monkeypatch.setattr(DO, "_Q", q)
    monkeypatch.delenv(DO.QUEUE_PROBE_ENV, raising=False)
    monkeypatch.delenv(DO.PF2B_OWN_STREAMS_ENV, raising=False)
    w = SimpleNamespace(made=[], probes=[], flaky=set(), q=q)

    def own(device, **k):
        s = _S(100 + len(w.made))
        w.made.append(s)
        return s

    def shared(a, b, device, **k):
        w.probes.append((a.cuda_stream, b.cuda_stream))
        if a.cuda_stream in w.flaky:
            return None
        return a.cuda_stream % 8 == b.cuda_stream % 8

    monkeypatch.setattr(DO, "own_stream", own)
    monkeypatch.setattr(DO, "queue_shared", shared)
    return w


def test_319_the_wait_streams_are_the_ones_measured_beside_the_compute_stream(world, caplog):
    cur = _S(0x236D34F0 & 0xFFFF)                                       # its queue: handle % 8 = 0
    said = []
    assert DO.pf2b_prove_wait_streams(DEV, cur, want=10, log=said.append) == 10
    assert cur.synced == 1                                              # the compute stream is drained before anything is measured
    handles = [s.cuda_stream for s in world.made]
    assert handles == list(range(100, 111))                             # eleven tried for ten: 104 shares queue 0
    assert [s.cuda_stream for s in world.q["shared"][0]] == [104] and 104 not in [s.cuda_stream for s in world.q["proven"][0]]
    assert len(said) == 1 and "11 driver stream(s) tried" in said[0] and "10 stand beside it" in said[0]
    assert "1 SHARE its hardware queue (handles ['0x68']" in said[0]
    assert DO.queue_stats(DEV)["tried"] == 11 and DO.queue_stats(DEV)["proven"] == 10 and DO.queue_stats(DEV)["shared"] == 1
    # a name's stream: one for the process, never the one that shares, two names never the same
    a, b, a2 = DO.pf2b_wait_stream(DEV, "pf2b-handover"), DO.pf2b_wait_stream(DEV, "chain:pf2b-host<-4:kv2"), DO.pf2b_wait_stream(DEV, "pf2b-handover")
    assert a is a2 and a is not b and {a.cuda_stream, b.cuda_stream} == {100, 101}
    # the same compute stream again: nothing is made, nothing is measured
    n_made, n_probes = len(world.made), len(world.probes)
    assert DO.pf2b_prove_wait_streams(DEV, cur, want=10) == 8 and len(world.made) == n_made and len(world.probes) == n_probes


def test_319_tried_counts_what_was_measured(world):
    cur = _S(8)
    assert DO.pf2b_prove_wait_streams(DEV, cur, want=10, log=lambda m: None) == 10
    st = DO.queue_stats(DEV)
    assert st["tried"] == len(world.made) == len(world.probes) == 11 and st["shared"] == 1 and st["unknown"] == 0


def test_319_when_the_pool_is_used_up_an_unmeasured_stream_serves_and_that_is_said_once(world, caplog):
    cur = _S(8)
    DO.pf2b_prove_wait_streams(DEV, cur, want=2, log=lambda m: None)
    got = [DO.pf2b_wait_stream(DEV, f"chain:{i}") for i in range(4)]
    assert [s.cuda_stream for s in got[:2]] == [100, 101]
    with caplog.at_level(logging.INFO):
        again = [DO.pf2b_wait_stream(DEV, f"chain:{i}") for i in range(4)] + [DO.pf2b_wait_stream(DEV, "chain:9")]
    assert all(x is y for x, y in zip(got, again)) and len({id(s) for s in again}) == 5       # every name its own, kept
    assert got[2] not in world.q["proven"][0]
    assert len([r for r in caplog.records if "no proven stream left" in r.getMessage()]) <= 1


def test_319_a_new_compute_stream_measures_what_exists_again_and_drops_a_name_whose_stream_shares_now(world):
    cur = _S(8)                                                         # queue 0
    DO.pf2b_prove_wait_streams(DEV, cur, want=4, log=lambda m: None)    # proven 100..103
    a, b = DO.pf2b_wait_stream(DEV, "pf2b-handover"), DO.pf2b_wait_stream(DEV, "chain:x")
    assert (a.cuda_stream, b.cuda_stream) == (100, 101)
    cur2 = _S(13)                                                       # queue 5: stream 101 shares it now
    world.probes.clear()
    DO.pf2b_prove_wait_streams(DEV, cur2, want=4, log=lambda m: None)
    assert [p[0] for p in world.probes][:4] == [102, 103, 100, 101]     # what exists is measured first (the pool, then the named ones)
    assert DO.pf2b_wait_stream(DEV, "pf2b-handover") is a               # still beside: kept
    b2 = DO.pf2b_wait_stream(DEV, "chain:x")
    assert b2 is not b and b2.cuda_stream % 8 != 5 and 101 in [s.cuda_stream for s in world.q["shared"][0]]


def test_319_no_measurement_no_claim(world, monkeypatch):
    cur = _S(8)
    world.flaky = set(range(100, 200))                                  # the stream ops are not there: every probe says "not measurable"
    assert DO.pf2b_prove_wait_streams(DEV, cur, want=6, log=lambda m: None) == 0
    assert len(world.made) == 4 and DO.queue_stats(DEV)["unknown"] == 4  # it gives up after four
    s = DO.pf2b_wait_stream(DEV, "pf2b-handover")                       # a named driver stream, as (317) made it
    assert s is DO.pf2b_wait_stream(DEV, "pf2b-handover")
    # the switch off / a CPU device / the legacy stream: nothing is proven
    monkeypatch.setenv(DO.QUEUE_PROBE_ENV, "0")
    assert DO.pf2b_prove_wait_streams(DEV, _S(21), want=6) == 0
    monkeypatch.delenv(DO.QUEUE_PROBE_ENV)
    assert DO.pf2b_prove_wait_streams(torch.device("cpu"), _S(21)) == 0 and DO.pf2b_prove_wait_streams(DEV, _S(0)) == 0


def test_319_a_receiver_chain_takes_the_links_one_stream_when_it_is_idle(world, monkeypatch, caplog):
    cur = _S(8)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: cur)
    monkeypatch.setitem(EX._EX, "chain_busy_said", False)
    # a chain is built INSIDE a hand-over (the current stream is the hand-over's): it never proves; unproven = a fresh stream as before
    assert EX._chain_stream(DEV, "pf2b-host<-4:kv2") is None and not world.probes and not DO.queue_proven(DEV)
    EX._prove_queues(DEV)                                               # the pass's start: the current stream IS the compute stream
    assert DO.queue_proven(DEV) and world.probes and all(p[1] == 8 for p in world.probes)
    s1 = EX._chain_stream(DEV, "pf2b-host<-4:kv2")
    assert s1 is not None and s1.cuda_stream % 8 != 0 and DO.queue_stats(DEV)["proven"] >= 1
    assert EX._chain_stream(DEV, "pf2b-host<-4:kv2") is s1 and EX._chain_stream(DEV, "pf2b-host<-1:kv3") is not s1
    # the link's stream still carries a wait of an episode before: nothing new is queued behind it
    s1.idle = False
    with caplog.at_level(logging.INFO):
        assert EX._chain_stream(DEV, "pf2b-host<-4:kv2") is None and EX._chain_stream(DEV, "pf2b-host<-4:kv2") is None
    assert len([r for r in caplog.records if "still carries work of an episode before" in r.getMessage()]) == 1
    assert EX._chain_stream(torch.device("cpu"), "x") is None and EX._chain_stream(None, "x") is None
    monkeypatch.setenv(DO.QUEUE_PROBE_ENV, "0")
    assert EX._chain_stream(DEV, "pf2b-host<-1:kv3") is None            # the switch: a fresh driver stream a chain, as before


def test_319_the_wire_builds_its_chains_on_that_stream(world, monkeypatch):
    cur, built = _S(8), []
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: cur)

    class Chain:
        def __init__(self, **kw):
            built.append(kw)

        def begin(self):
            built.append("begin")

    monkeypatch.setattr(DO, "DevOrderChain", Chain)
    EX._prove_queues(DEV)
    wire = SimpleNamespace(chain_factory=None, dev=DEV, timeout_s=3.0)
    ch = EX.Wire._chain(wire, "pf2b-host<-4:kv2", None)
    assert isinstance(ch, Chain) and built[1] == "begin"
    assert built[0]["stream"] is DO.pf2b_wait_stream(DEV, "chain:pf2b-host<-4:kv2") and built[0]["name"] == "pf2b-host<-4:kv2"
    assert built[0]["stream"].cuda_stream % 8 != 0


def test_319_the_probe_parks_the_candidate_behind_a_wait_and_reads_the_other_streams_event():
    import inspect

    src = inspect.getsource(DO.queue_shared)
    # the candidate: a wait that gives up by itself (the spin kernel, never the driver's memop -- nothing could release that), an op behind it
    assert 'mode="kernel"' in src and "timeout_s=float(park_s)" in src
    assert src.index("stream_wait_u32") < src.index("sa.add_(1)") < src.index("ev_a.record(a)") < src.index("sb.add_(1)") < src.index("ev_b.record(b)")
    assert DO.PROBE_LOOK_S * 2 < DO.PROBE_PARK_S                        # the look ends well inside the park


def test_319_a_compute_stream_that_keeps_changing_is_followed_three_times(world):
    for i, h in enumerate((8, 13, 18)):
        DO.pf2b_prove_wait_streams(DEV, _S(h), want=3, log=lambda m: None)
        assert world.q["compute"][0] == h and world.q["provings"][0] == i + 1
    n = len(world.probes)
    DO.pf2b_prove_wait_streams(DEV, _S(23), want=3, log=lambda m: None)
    assert len(world.probes) == n and world.q["compute"][0] == 18       # the pool of the stream before stays


def test_319_a_park_that_does_not_end_stops_the_proving_and_its_stream_is_never_used(world, monkeypatch):
    def shared(a, b, device, **k):
        world.probes.append((a.cuda_stream, b.cuda_stream))
        if a.cuda_stream == 102:
            raise RuntimeError("the park did not end")
        return False

    monkeypatch.setattr(DO, "queue_shared", shared)
    assert DO.pf2b_prove_wait_streams(DEV, _S(8), want=6, log=lambda m: None) == 2
    assert [p[0] for p in world.probes] == [100, 101, 102]              # nothing more is parked
    assert [s.cuda_stream for s in world.q["shared"][0]] == [102] and [s.cuda_stream for s in world.q["proven"][0]] == [100, 101]


def test_319_the_proving_runs_at_the_pass_start_never_in_a_hand_over():
    import inspect

    ex = inspect.getsource(EX._PassRunner._execute)
    assert ex.index("_prove_queues(") < ex.index("self._pieces()")
    assert "_prove_queues(" not in inspect.getsource(EX._chain_stream) and "_prove_queues(" not in inspect.getsource(EX._PassRunner._handover)
    src = inspect.getsource(DO.queue_shared)
    assert src.index("ev_b.record(b)") < src.index("did not end within")   # the park's end is waited for; one park at a time


class _Ev:
    def __init__(self, t, done=True):
        self.t, self.done = t, done

    def query(self):
        return self.done

    def elapsed_time(self, other):
        return other.t - self.t


def test_322_the_trace_sets_a_piece_start_beside_the_puts_and_collects_of_the_hand_over_before_it():
    """Z1D85: '16 stand beside it, 0 SHARE its hardware queue' and still 'compute stream between two pieces ... max=1377' --
    which step of the hand-over the stand ends with, no line said."""
    rows = [[_Ev(1000 + 10 * i), _Ev(1000 + 10 * i + 5), _Ev(1000 + 200 * (i + 1))] for i in range(4)]       # reach put, put through, collect through
    rows += [[_Ev(9000), _Ev(9001)]]                                    # a block whose collect mark is not there yet: left out
    run = SimpleNamespace(_ho_clock=rows, clock={}, wire=None,
                          _ho_gaps=[(_Ev(1000), _Ev(1620), (0, 4)), (_Ev(1000), _Ev(1001), None), (_Ev(1000), _Ev(1810, done=False), (0, 4))])
    txt = EX.piece_start_trace(run, n=3)
    assert txt == (" | the last piece start(s) against their hand-over, ms after the piece: start 620 | puts through at 5 15 25 35 | "
                   "collects through at 200 400 600 800")               # the start stands at the third collect
    assert EX.piece_start_trace(SimpleNamespace()) == "" and EX.piece_start_trace(SimpleNamespace(_ho_gaps=[(_Ev(0), _Ev(1))])) == ""
    assert txt in EX.piece_start_text(run)


def test_322_the_hosts_links_wait_in_the_mode_the_switch_names(monkeypatch):
    monkeypatch.delenv(EX.HOST_WAIT_MODE_ENV, raising=False)
    assert EX.host_wait_mode() == "auto"
    for raw, want in (("kernel", "kernel"), ("MEMOP", "memop"), ("spin", "auto"), ("", "auto")):
        monkeypatch.setenv(EX.HOST_WAIT_MODE_ENV, raw)
        assert EX.host_wait_mode() == want
    built = []

    class Chain:
        def __init__(self, **kw):
            built.append(kw)

        def begin(self):
            pass

    monkeypatch.setattr(DO, "DevOrderChain", Chain)
    monkeypatch.setenv(EX.HOST_WAIT_MODE_ENV, "kernel")
    EX.Wire._chain(SimpleNamespace(chain_factory=None, dev=torch.device("cpu"), timeout_s=3.0), "pf2b-host<-4:kv2", None)
    assert built[0]["mode"] == "kernel"
    # the modes an episode's waits ran in are said with the marks line: the chains' and the senders'
    wire = SimpleNamespace(cache={("kv", 2, "r"): SimpleNamespace(chain=SimpleNamespace(modes={"memop": 40, "kernel": 19})),
                                  ("aux", 2, "r"): SimpleNamespace(chain=SimpleNamespace(modes={"kernel": 59})),
                                  ("hand", 1, "s"): SimpleNamespace(wait_modes={"kernel": 58})})
    assert EX.host_wait_modes_text(SimpleNamespace(wire=wire)) == " | host waits (kernel): kernel=78 memop=40 put-kernel=58"
    assert EX.host_wait_modes_text(SimpleNamespace(wire=None)) == ""


def test_322_a_senders_credit_wait_runs_in_its_wait_mode():
    import inspect

    from flliper.srt import formhp_pf2b_link as LK

    put = inspect.getsource(LK.FlagHandoffSender.put)
    assert 'mode=str(getattr(self, "wait_mode", "auto") or "auto")' in put
    assert "s.wait_mode = host_wait_mode()" in inspect.getsource(EX.Wire.sender)


def test_326_the_start_names_the_threads_clock_and_an_idle_streams_event_beside_it(monkeypatch):
    """Z1D86: the start coincided with the piece's last put in 18 of 18 pieces, while py-spy saw the thread in the hand-over for
    0.4 of 23.9 s -- whether the thread, the compute stream or the card as a whole is late, the line now says."""
    rows = [[_Ev(1000 + 10 * i), _Ev(1000 + 10 * i + 5), _Ev(1000 + 200 * (i + 1))] for i in range(2)]
    run = SimpleNamespace(_ho_clock=rows, clock={}, wire=None,
                          _ho_gaps=[(_Ev(1000), _Ev(2049), (0, 2), 52.4, _Ev(1053), None),            # the compute stream alone is late
                                    (_Ev(1000), _Ev(2049), (0, 2), 52.4, _Ev(2049), 1049.2),          # the card held everything back
                                    (_Ev(1000), _Ev(2049), (0, 2), 52.4, _Ev(1053, done=False), None),
                                    (_Ev(1000), _Ev(1620), (0, 2))])                                 # a row of (322): unchanged
    txt = EX.piece_start_trace(run, n=4)
    assert "start 1049 (the thread issued it at 52; an event on a stream of its own, recorded at the same call, passed at 53) | puts" in txt
    assert "passed at 1049; the compute stream was empty at 1049 on the host's clock) | puts" in txt
    assert "recorded at the same call, passed at -) | puts" in txt
    assert txt.endswith("start 620 | puts through at 5 15 | collects through at 200 400")
    monkeypatch.delenv(EX.PIECE_START_SYNC_ENV, raising=False)
    assert EX.piece_start_sync_on() is False                              # an instrument that waits: off unless asked
    monkeypatch.setenv(EX.PIECE_START_SYNC_ENV, "1")
    assert EX.piece_start_sync_on() is True


def test_326_the_start_mark_keeps_the_threads_clock_without_a_card(monkeypatch):
    run = SimpleNamespace(_ho_last_c=None)
    EX._piece_start_mark(run)                                             # no hand-over before: nothing
    assert not hasattr(run, "_ho_gaps")


def test_325_a_puts_payload_copy_is_a_kernel_on_the_card_and_the_same_bytes_everywhere(monkeypatch):
    """Z1D86: every put carries a copy of the block's 40 MiB inside the card ('hb[: n] = h' = cudaMemcpyAsync device -> device), the one op
    of the hand-over CUDA names among those between which two streams' commands do not run concurrently."""
    from flliper.srt import formhp_pf2b_link as LK

    monkeypatch.delenv(LK.PUT_KERNEL_COPY_ENV, raising=False)
    assert LK.put_kernel_copy_on() is False                                # (328) measured without an effect: off unless asked
    monkeypatch.setenv(LK.PUT_KERNEL_COPY_ENV, "1")
    assert LK.put_kernel_copy_on() is True
    src = torch.arange(1, 9, dtype=torch.uint8)
    for kernel in (True, False):
        dst = torch.zeros(12, dtype=torch.uint8)
        n0 = dict(LK.PUT_COPY_STATS)
        LK._put_copy(dst[2:10], src, kernel)
        assert dst.tolist() == [0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 0, 0]
        assert LK.PUT_COPY_STATS["memcpy"] == n0["memcpy"] + 1             # a CPU build: the copy of before, counted
    import inspect

    body = inspect.getsource(LK._framed_payload)
    assert body.count("_put_copy(") == 4 and "] = " not in body.split('"""', 2)[2]      # no slice assignment left in the payload's build


def test_327_the_number_of_hardware_queues_is_the_operators_to_name(monkeypatch):
    """Eight receiver chains and the hand-over stream wait at the same time on the 5090 in the cut g25u -- as many as the process has
    hardware queues (CUDA_DEVICE_MAX_CONNECTIONS=8, set by the engine without a way to name another number)."""
    import ast
    import pathlib

    src = (pathlib.Path(EX.__file__).parent / "entrypoints" / "engine.py").read_text(encoding="utf-8")
    assert 'os.environ["CUDA_DEVICE_MAX_CONNECTIONS"] = cuda_max_connections()' in src and '= "8"' not in src
    tree = ast.parse(src)
    ns = {"os": __import__("os")}
    for node in tree.body:                                              # the function and its two constants alone: the module imports the world
        if isinstance(node, ast.Assign) and any(getattr(t, "id", "") in ("MAX_CONNECTIONS_ENV", "MAX_CONNECTIONS_DEFAULT") for t in node.targets):
            exec(compile(ast.Module([node], []), "engine", "exec"), ns)
        if isinstance(node, ast.FunctionDef) and node.name == "cuda_max_connections":
            exec(compile(ast.Module([node], []), "engine", "exec"), ns)
    fn, env = ns["cuda_max_connections"], ns["MAX_CONNECTIONS_ENV"]
    assert env == "FLLIPER_CUDA_DEVICE_MAX_CONNECTIONS"
    monkeypatch.delenv(env, raising=False)
    assert fn() == "32"                                                 # (328) CUDA's maximum: measured in the lab and on the device
    for raw, want in (("8", "8"), ("16", "16"), ("64", "32"), ("0", "1"), ("viele", "32"), ("", "32")):
        monkeypatch.setenv(env, raw)
        assert fn() == want


def test_328_an_episodes_line_counts_the_streams_that_can_wait_at_once_against_the_queues(monkeypatch):
    """Z1D84-Z1D87 with 8 queues: seven receiver chains + the hand-over stream waited at once in the cut g25u, the 5090's compute stream
    stood 1.05-1.7 s a piece; nothing in the log named the number."""
    ch = [SimpleNamespace(cuda=True, modes={}) for _ in range(7)]
    cache = {("kv", i, "r"): SimpleNamespace(chain=ch[i]) for i in range(7)}
    cache[("hand", 1, "s")] = SimpleNamespace(wait_modes={})              # a sender: no chain
    cache[("kv", 0, "r2")] = SimpleNamespace(chain=ch[0])                  # the same chain twice: counted once
    run = SimpleNamespace(wire=SimpleNamespace(cache=cache), clock={}, _ho_gaps=[(_Ev(0), _Ev(5), None)])
    monkeypatch.setenv("CUDA_DEVICE_MAX_CONNECTIONS", "32")
    assert EX.wait_streams_text(run) == " | streams that can wait for an event at once: 7 chain(s) + 3 = 10 of 32 hardware queue(s)"
    monkeypatch.setenv("CUDA_DEVICE_MAX_CONNECTIONS", "8")
    txt = EX.wait_streams_text(run)
    assert "7 chain(s) + 3 = 10 of 8 hardware queue(s) -- QUEUES SHORT" in txt and "FLLIPER_CUDA_DEVICE_MAX_CONNECTIONS" in txt
    assert txt in EX.piece_start_text(run)                                # the episode's line carries it
    monkeypatch.delenv("CUDA_DEVICE_MAX_CONNECTIONS", raising=False)
    assert "of 8 hardware queue(s)" in EX.wait_streams_text(run)           # CUDA's own default
    assert EX.wait_streams_text(SimpleNamespace()) == ""
