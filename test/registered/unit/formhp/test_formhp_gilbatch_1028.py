"""formhp-gilbatch-1028: the CPU -> 3080 staging converts a seat's experts in ONE call across its mailbox slot runs.

formb155 (c771eb0a5c) after agent load, bs6: the scheduler thread blocked 20.7 ms per 78.7-ms round
(FORMHP-DSTEP sleep_ms) while the swap-stage thread ran 32.5 ms CPU per round; FORMHP-SWAP-STEPS down_cpu_convert 3220 calls
for 3220 experts (2.76 MB each) beside a conversion batch of 6-21 (FORMHP-SWAP-LINKS batch=). The units were cut at every
break of the mailbox slot run (``consecutive_runs``) and a seat's CPU experts sit between its 5090 experts in the mailbox,
so every unit was one expert through the whole Python / Triton conversion chain. The conversion depends on neither the slot
nor the layer: one call per seat chunk, then one mailbox put per slot run from slices of the converted fields.
"""

import os
import sys
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "python"))

from flliper.srt.layers.moe import formhp_swap_cascade as sc  # noqa: E402

NB = 16  # codec bytes per expert (the fakes only count them)


class _Mover:
    mode = "cpu"
    bytes_h2d = 0
    bytes_d2h = 0
    batch = 0

    def __init__(self):
        self.calls = []

    def cpu_to_marlin_stacked(self, experts):
        tags = [float(e) for e in experts]
        self.calls.append(tags)
        t = torch.tensor(tags, dtype=torch.float32)
        fields = {f: t.reshape(-1, 1).repeat(1, 2).contiguous() for f in sc.MARLIN_FIELDS}
        exact = torch.stack([t, -t], 1).contiguous()
        return fields, exact


class _Mailbox:
    codec = SimpleNamespace(nbytes=NB)
    bar = None

    def __init__(self):
        self.puts = []

    def put_fields_run(self, seat, direction, k0, job, layers, experts, fields, exact):
        assert direction == sc.DOWN
        for f in sc.MARLIN_FIELDS:  # every field is the slice of exactly these experts, in slot order
            assert fields[f].shape[0] == len(experts) and fields[f].is_contiguous()
            assert fields[f][:, 0].tolist() == fields["w13"][:, 0].tolist()
        assert exact[:, 0].tolist() == fields["w13"][:, 0].tolist() and exact.is_contiguous()
        self.puts.append((seat, k0, list(layers), list(experts), fields["w13"][:, 0].tolist()))
        return len(experts) * NB


class _Row(int):
    """A CPU row tag with the geometry every real CPU row carries: formhp-generic-1031 (731b4484e) groups a stacked conversion by
    ``row.gu.shape`` / ``row.down.shape`` (one uniform shape here = one group, the path as before)."""

    gu = SimpleNamespace(shape=(1,))
    down = SimpleNamespace(shape=(1,))


def _driver(batch):
    drv = object.__new__(sc.CascadeSwapDriver)
    # the CPU row of (layer, addr) is the tag 1000 * layer + addr: the converted field carries it into the mailbox
    drv.store = SimpleNamespace(cpu={l: {a: _Row(1000 * l + a) for a in range(64)} for l in range(8)},
                                host=SimpleNamespace(blocks={}), mover=_Mover())  # driver.mover is store.mover
    drv.mailbox = _Mailbox()
    drv.executor = SimpleNamespace(tuner=None)
    drv.settings = SimpleNamespace(lfu=False, seed_convert_batch=batch, cpu_bulk=False)
    drv.job = None
    drv._lanes_on = lambda job: False
    drv._run_lanes = lambda lanes, job, link=None: [u() for k in lanes for u in lanes[k]]  # formhp-linkpace-1028: link=
    return drv


def _job():
    # seat 0's mailbox: slots 0..9; the CPU experts take every other slot (the 5090 experts the rest) -- formb155's shape
    down = []
    for k in range(10):
        if k % 2 == 0:
            down.append((0, k, k % 8, 100 + k, sc.TIER_HOST, 5 + k))
        else:
            down.append((0, k, k % 8, 200 + k, sc.TIER_CPU, 3 * k))
    # seat 1: one consecutive CPU run of three
    for k in range(20, 23):
        down.append((1, k, 2, 300 + k, sc.TIER_CPU, k - 10))
    return sc._Job(id=7, programs=[], planned={}, link=0, deferred=0, down=down)


def _run(monkeypatch, multirun, batch=8):
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_CPU_MULTIRUN", "1" if multirun else "0")
    drv = _driver(batch)
    job = _job()
    # the host-slot half needs the real store; this test is about the CPU half
    job.down = [it for it in job.down if it[4] == sc.TIER_CPU]
    drv._stage_down(job)
    return drv, job


def _expected_puts():
    want = {}
    for k in (1, 3, 5, 7, 9):
        want[(0, k)] = (k % 8, 200 + k, 1000 * (k % 8) + 3 * k)
    for k in (20, 21, 22):
        want[(1, k)] = (2, 300 + k, 1000 * 2 + (k - 10))
    return want


def _landed(drv):
    got = {}
    for seat, k0, layers, experts, tags in drv.mailbox.puts:
        for i, (l, e, t) in enumerate(zip(layers, experts, tags)):
            got[(seat, k0 + i)] = (l, e, int(t))
    return got


def test_repro_formb155_one_conversion_per_seat_chunk_across_slot_runs(monkeypatch):
    drv, job = _run(monkeypatch, multirun=True)
    # seat 0: 5 CPU experts in 5 slot runs -> ONE conversion; seat 1: one run of 3 -> one conversion
    assert sorted(len(c) for c in drv.mover.calls) == [3, 5], drv.mover.calls
    assert job.steps["down_cpu_convert"][0] == 2
    # the same bytes land in the same slots: one put per slot run, each the slice of its own experts
    assert _landed(drv) == _expected_puts()
    assert len(drv.mailbox.puts) == 6
    assert job.path["cpu_mail_units"] == 2 and job.path["cpu_mail_runs"] == 6


def test_before_the_fix_every_slot_run_was_its_own_conversion(monkeypatch):
    drv, _job_ = _run(monkeypatch, multirun=False)
    assert sorted(len(c) for c in drv.mover.calls) == [1, 1, 1, 1, 1, 3]  # the formb155 shape: one expert per call
    assert _landed(drv) == _expected_puts()  # A/B: same placement either way


def test_the_batch_still_bounds_one_conversion(monkeypatch):
    drv, _job_ = _run(monkeypatch, multirun=True, batch=2)
    assert max(len(c) for c in drv.mover.calls) <= 2
    assert sum(len(c) for c in drv.mover.calls) == 8
    assert _landed(drv) == _expected_puts()


def test_the_steps_carry_the_thread_cpu(monkeypatch):
    _drv, job = _run(monkeypatch, multirun=True)
    s = job.steps_cpu_str()
    for name in ("down_cpu_convert", "down_cpu_mailbox_seat0", "down_cpu_mailbox_seat1", "peer_cpu"):
        assert f"{name}:" in s, s
    assert "@" not in s  # its own field: the wall tokens (steps_str) keep their form for the existing parsers
    assert job.steps_str().count("GBps@") == len(job.steps)


def test_a_wall_only_step_reports_no_cpu():
    job = sc._Job(id=1, programs=[], planned={}, link=0, deferred=0)
    job.step("pace_wait", 0, 0.01)
    assert job.steps_cpu_str() == "-"
    assert "pace_wait=1x/0.0MB/10.0ms" in job.steps_str()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
