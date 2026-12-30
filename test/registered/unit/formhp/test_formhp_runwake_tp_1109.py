# SPDX-License-Identifier: Apache-2.0
"""formhp-runwake-1109, review B1 (HOCH): the TP coupling of the event wake.

The single-rank tests (test_formhp_runwake_1109.py) cannot see it: ``recv_requests`` is a TP COLLECTIVE in every iteration (here ``multiprocessing.Barrier`` per
iteration), and a rank whose own engine waits at a pause stands in NCCL for the others (here a shared word: round R of a rank completes on the card only when every
rank issued R). Rank 0 asks for pauses; the ranks' iteration counts drift apart (a jitter after the barrier, spurious publish wakes on random ranks = what merging wakes
differently does). A rank that is one iteration ahead blocks in the barrier, its engine waits at the pause, its Python thread cannot ring, the other ranks have no
event left -> before the fix the whole group stood until the 250 ms safety timeout, every time.

Three processes, the real ``RunWake`` + the real C++ engine (stub rounds) + the real ``Scheduler.event_loop_overlap`` + the real doorbells (abstract unix datagrams).
Acceptance: no wake through the safety timeout on any rank, every pause served within about a round. Mutants (RED = the same detector fails):
 * the engine does not ring (door struct off: no sendto from ``formhp_rl_host_pause`` / the RUN's end),
 * Python does not ring at a pause (``RING_AT_PAUSE`` off),
 * both off = the code as it was before the fix."""

from __future__ import annotations

import multiprocessing as mp
import os
import random
import threading
import time
import types

import pytest

torch = pytest.importorskip("torch")
zmq = pytest.importorskip("zmq")

from flliper.srt import formhp_runwake as rw_mod  # noqa: E402
# imported in the PARENT, before the fork: the first import of the scheduler module calls cuInit, which segfaults in a forked child
from flliper.srt.managers.scheduler import Scheduler  # noqa: E402
from flliper.srt.speculative import formhp_cxx_tail as ct  # noqa: E402
from flliper.srt.speculative import formhp_round_loop as rl  # noqa: E402
from flliper.srt.speculative import formhp_round_run as rr  # noqa: E402
from flliper.srt.speculative import formhp_round_run_sched as rs  # noqa: E402

try:
    from flliper.test.ci.ci_register import register_cpu_ci

    register_cpu_ci(est_time=120, suite="base-a-test-cpu")
except Exception:  # noqa: BLE001 -- bare checkout
    pass

V = 997
ROWS, BLOCK = 2, 8
NR = 3            # TP ranks (Form B runs tp_size=3)
GRANT = 90        # rounds of the one RUN (every rank ends it at the same round: the grant)
GPU_S = 0.02
SKEW_S = 0.008    # rank 0's card finishes every round this much AFTER the others': its last publish before a pause comes when the other ranks have parked for good


def round_fn(last, length, rows=ROWS, block=BLOCK):
    toks, commit, bonus, nl, nlen = [], [], [], [], []
    for r in range(rows):
        h = (last[r] * 1103515245 + length[r] * 12345 + r * 7 + 11) % (1 << 31)
        c = 1 + h % block
        t = [(h // 3 + 31 * j) % V for j in range(block)]
        toks.extend(t)
        commit.append(c)
        bonus.append(t[c - 1])
        nl.append(t[c - 1])
        nlen.append(length[r] + c)
    return toks, commit, bonus, nl, nlen


class _FMode:
    name = "DECODE"

    def is_decode(self):
        return True

    def is_extend(self):
        return False

    def is_idle(self):
        return False


class _Req:
    def __init__(self, rid):
        self.rid, self.max_tokens, self.out = rid, 10 ** 9, []

    def finished(self):
        return False


class _Batch:
    def __init__(self, reqs):
        self.reqs = reqs
        self.forward_mode = _FMode()
        self.has_grammar = False
        self.return_logprob = False
        self.is_extend_in_batch = False

    def copy(self):
        return self

    def batch_size(self):
        return len(self.reqs)

    def __bool__(self):
        return True


def _rank_main(rank, barrier, issued, port, mode, n_pauses, q):
    """One TP rank: its own engine + card, the real scheduler loop, a barrier per iteration, NCCL coupling through ``issued``."""
    try:
        # the fork shares the parent's eventfd / door struct / singleton: this rank gets its own
        rw_mod.reset_for_tests()
        rw_mod._ENGINE_FD[0] = None
        rw_mod._DOOR[0] = None
        rr.reset_for_tests()
        rs.reset_for_tests()
        if mode in ("no_python_ring", "both_off"):
            rw_mod.RING_AT_PAUSE = False
        rnd = random.Random(1000 + rank)
        L = rl.lib()

        class Card:
            def __init__(self):
                self.ring = ct.ResultRing(block=BLOCK, ring=8, backend="mmap")
                self.drv = rl.HostSimDriver()
                self.eng = rl.Engine(self.drv, ring=8, L=L, spin_timeout_ns=int(10e9))
                self.last = torch.tensor([5, 9], dtype=torch.int64)
                self.length = torch.tensor([100, 200], dtype=torch.int64)
                self.out = torch.zeros(ROWS * BLOCK, dtype=torch.int64)
                self.commit = torch.zeros(ROWS, dtype=torch.int32)
                self.bonus = torch.zeros(ROWS, dtype=torch.int32)
                self.nsl = torch.zeros(ROWS, dtype=torch.int64)
                self.stamps = []
                ex = self.drv.register(self._round)
                self.tail = [rl.Op(rl.OP_GRAPH, a=ex, name="round")] + self.ring.ops(self.out, self.commit, self.bonus, self.nsl, ROWS)
                self.body = list(self.tail)
                cmd = rl.Program(keep=[self])
                for op in self.tail:
                    cmd.add(op)
                self.eng.set_program(1, cmd)

            def _round(self):
                t0 = time.perf_counter()
                issued[rank] += 1
                mine = issued[rank]
                dl = time.monotonic() + 8.0
                while min(issued[:]) < mine and time.monotonic() < dl:   # the allreduce inside the round: every rank must have reached it
                    time.sleep(0.0002)
                time.sleep(GPU_S + (SKEW_S if rank == 0 else 0.0))
                toks, commit, bonus, nl, nlen = round_fn(self.last.tolist(), self.length.tolist())
                self.out.copy_(torch.tensor(toks, dtype=torch.int64))
                self.commit.copy_(torch.tensor(commit, dtype=torch.int32))
                self.bonus.copy_(torch.tensor(bonus, dtype=torch.int32))
                self.last.copy_(torch.tensor(nl, dtype=torch.int64))
                self.length.copy_(torch.tensor(nlen, dtype=torch.int64))
                self.nsl.copy_(self.length)
                self.stamps.append((t0, time.perf_counter()))

        card = Card()

        class Worker:
            def __init__(self):
                self.round = 3
                self.driver = rr.RunDriver(card.eng, card.ring, rows=ROWS, block=BLOCK, on_round=lambda o: None, L=L)
                self.driver.install(0, card.body)
                self.runs = []
                self.boundaries = {}

            def cxxrun_offer(self, batch):
                return self.driver, 0, self.round, GRANT

            def cxxrun_result(self, batch, out):
                return types.SimpleNamespace(round=out.round, tokens=out.tokens.tolist(), commit=out.commit.tolist(), run=True)

            def cxxrun_end(self, batch, end):
                self.round = end.next_round
                self.runs.append(end)

            def cxxrun_boundary(self, batch, p):
                self.boundaries[int(p)] = time.monotonic()

        w = Worker()
        if mode in ("no_engine_ring", "both_off"):
            w.driver.pause.door = 0                    # the pause op rings nobody ...
            L.formhp_rl_set_door(card.eng.h, None)     # ... and neither does the RUN's end

        class Sched:
            def __init__(self):
                self.model_worker = w
                self.gracefully_exit = False
                self._engine_paused = False
                self._formhp_solo = False
                self.enable_unified_memory = False
                self.idle_sleeper = None
                self._pending_spill_batch = None
                self.last_batch = None
                self.running_batch = None
                self.is_generation = True
                self.waiting_queue = []
                self.reqs = [_Req(0), _Req(1)]
                self.batch = _Batch(self.reqs)
                self.iters = 0
                self.tp_group = types.SimpleNamespace(ranks=list(range(NR)), rank=rank)
                self.server_args = types.SimpleNamespace(port=port, nccl_port=port + 1)
                self.request_receiver = types.SimpleNamespace(recv_requests=self._recv, recv_from_tokenizer=None, recv_from_rpc=None)

            def _recv(self):
                self.iters += 1
                # the TP broadcast of the intake: a collective, every iteration. The jitter (and a spurious publish wake on a random rank: what merging wakes
                # differently does) keeps the ranks' iteration counts drifting apart.
                time.sleep(rnd.uniform(0.0, 0.003))
                if rnd.random() < 0.25 and w.driver.running is not None:
                    try:
                        os.eventfd_write(rw_mod.engine_fd(), rw_mod.WAKE_PUB)
                    except OSError:
                        pass
                try:
                    barrier.wait(timeout=4.0)
                except Exception:  # noqa: BLE001 -- a rank that left the loop broke the barrier: the run is over
                    self.gracefully_exit = True
                return []

            def process_input_requests(self, recv):
                pass

            def _pdflip_d_ext_commit(self):
                pass

            def _dual_group_lane_tick(self):
                pass

            def _pdflip_d_ext_poll(self):
                pass

            def _pdflip_d_ext_resolve(self, batch):
                pass

            def _apply_war_barrier(self):
                pass

            def _idle_quiet_skip(self, recv):      # the loop asks this since formhp-z4d-1114; without it the loop's thread died and no pause was served
                return Scheduler._idle_quiet_skip(self, recv)

            def _idle_quiet_why(self):
                return Scheduler._idle_quiet_why(self)

            def _pdflip_post_wake_pass_log(self, batch):
                pass

            def is_disable_overlap_for_batch(self, batch, last_batch=None):
                return False

            def get_next_batch_to_run(self, running_batch=None, last_batch=None):
                b = None if w.runs else self.batch      # one RUN, then the loop ends
                return types.SimpleNamespace(running_batch=b, batch_to_run=b)

            def run_batch(self, batch):
                raise AssertionError("a Python round: the RUN must carry this batch")

            def process_batch_result(self, batch, result):
                for i, req in enumerate(batch.reqs):
                    req.out.extend(result.tokens[i * BLOCK: i * BLOCK + result.commit[i]])

            def launch_batch_sample_if_needed(self, batch_result, batch):
                pass

            def on_idle(self):
                self.gracefully_exit = True

            def _dispatch_concurrent_spill(self, b):
                pass

        s = Sched()
        th = threading.Thread(target=Scheduler.event_loop_overlap, args=(s,), daemon=True)
        th.start()
        if rank == 0:
            def asker():
                asked = 0
                while asked < n_pauses and th.is_alive():
                    time.sleep(0.15)
                    d = w.driver
                    if d.running is None or d.pause.at or d.pause.req:
                        continue
                    if int(d.engine.next_round()) < 8:
                        continue
                    if d.request_pause() is not None:
                        asked += 1

            threading.Thread(target=asker, daemon=True).start()
        th.join(60.0)
        alive = th.is_alive()
        s.gracefully_exit = True
        lat = []
        for p, t_served in sorted(w.boundaries.items()):
            k = p - 1 - 3
            if 0 <= k < len(card.stamps):
                lat.append((t_served - (card.stamps[k][1] + time.monotonic() - time.perf_counter())) * 1e3)
        rw = rw_mod.get()
        q.put((rank, dict(rw.c), lat, len(w.boundaries), s.iters, alive, rw.line()))
        card.eng.close()
        card.ring.close()
    except BaseException as exc:  # noqa: BLE001 -- reported to the parent
        import traceback

        q.put((rank, None, [], 0, 0, True, f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"))


def _run_group(mode, n_pauses=4):
    ctx = mp.get_context("fork")
    barrier = ctx.Barrier(NR)
    issued = ctx.Array("q", NR, lock=False)
    q = ctx.Queue()
    port = 20000 + (os.getpid() + int(time.monotonic() * 1000)) % 20000
    ps = [ctx.Process(target=_rank_main, args=(r, barrier, issued, port, mode, n_pauses, q), daemon=True) for r in range(NR)]
    for p in ps:
        p.start()
    out = {}
    deadline = time.monotonic() + 120.0
    while len(out) < NR and time.monotonic() < deadline:
        try:
            r = q.get(timeout=2.0)
            out[r[0]] = r
        except Exception:  # noqa: BLE001
            if not any(p.is_alive() for p in ps):
                break
    for p in ps:
        p.join(10.0)
        if p.is_alive():
            p.terminate()
    assert len(out) == NR, f"only {len(out)} ranks reported"
    for r, v in out.items():
        assert v[1] is not None, f"rank {r} failed: {v[6]}"
    return out


def _summary(out):
    timeouts = sum(v[1]["timeout"] for v in out.values())
    lat = sorted(out[0][2])
    return timeouts, lat


def test_a_pause_asked_on_one_rank_is_served_in_about_a_round_and_no_rank_wakes_through_the_timeout():
    last = None
    for attempt in range(2):
        out = _run_group("fixed")
        timeouts, lat = _summary(out)
        last = (timeouts, lat, {r: v[6] for r, v in out.items()})
        print("RUNWAKE-TP fixed", attempt, "timeouts", timeouts, "pause_ms", [round(x, 1) for x in lat], {r: (v[3], v[4]) for r, v in out.items()})
        if timeouts == 0 and len(lat) >= 3 and max(lat) < 100.0:
            break
    timeouts, lat, lines = last
    assert timeouts == 0, f"wakes through the 250 ms safety timeout: {timeouts}\n" + "\n".join(f"rank {r}: {l}" for r, l in lines.items())
    assert len(lat) >= 3, f"only {len(lat)} pauses served at rank 0"
    assert lat[len(lat) // 2] < 40.0 and max(lat) < 100.0, f"pause served {lat} ms after the last round before it published (about a round = {GPU_S * 1e3:.0f} ms)"
    assert all(v[3] >= 0 and not v[5] for v in out.values())


def test_the_code_as_it_was_before_the_fix_stalls_the_group_until_the_safety_timeout():
    """MUTANT ``both_off`` = the code before the fix (the engine rings nobody, Python does not ring at a pause): a rank whose card publishes last stands in the broadcast
    while its engine waits at the pause, the other ranks have parked for good -> RED = a wake through the 250 ms timeout / a pause served ~250 ms late (review B1)."""
    red = False
    seen = None
    for attempt in range(3):
        out = _run_group("both_off")
        timeouts, lat = _summary(out)
        seen = (timeouts, [round(x, 1) for x in lat])
        print("RUNWAKE-TP both_off", attempt, "timeouts", timeouts, "pause_ms", seen[1])
        if timeouts > 0 or (lat and max(lat) >= 100.0):
            red = True
            break
    assert red, f"the pre-fix behaviour must read RED in the 3-rank test (got {seen})"


@pytest.mark.parametrize("mode", ["no_engine_ring", "no_python_ring"])
def test_each_ring_alone_carries_the_three_rank_run(mode):
    """The two rings are redundant HERE: with either one alone the group does not stall (the engine's sendto reaches a rank that is blocked in the broadcast; Python's
    ring at every wake while its engine waits at a pause reaches a rank that is parked). Each ring has its own RED detector in test_formhp_runwake_1109.py (the C++ rebuilt
    without the sendto at the ``at`` store / at the watch step / at the RUN's end; ``RING_AT_PAUSE`` off in the unit test); this run pins that neither mutant is WORSE."""
    out = _run_group(mode, n_pauses=3)
    timeouts, lat = _summary(out)
    print("RUNWAKE-TP", mode, "timeouts", timeouts, "pause_ms", [round(x, 1) for x in lat])
    assert timeouts == 0 and (not lat or max(lat) < 100.0)
