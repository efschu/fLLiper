# SPDX-License-Identifier: Apache-2.0
"""What a scan orders between the RAM and the 5090 is one job of the swap engine a way (``formhp_ram_refill.OneJob``): the same bytes in the same places as torch's own copies, one hand-over, and nobody is told that his copy is
through before all of them are. The whole exchange, with every order of the lines and with copies that break: ``test_formhp_swap_rounds_1228`` (``RAM_ONE_JOB`` on, off)."""

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import ctypes
import threading
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch

from flliper.srt import formhp_expert_format as EF
from flliper.srt.layers.moe import formhp_bufswap_exec as BX
from flliper.srt.layers.moe import formhp_ram_refill as RF
from flliper.srt.layers.moe import formhp_swap_engine as SE
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

#: a row's fields: (dtype, shape), and where they lie in the RAM's two parts
SIX = {"w13": (torch.uint8, (6, 8)), "gs": (torch.float32, (2,)), "ss": (torch.float32, (3, 4)), "w2": (torch.uint8, (5, 8)), "gs2": (torch.float32, (1,)), "ss2": (torch.float16, (8,))}
TWO = {"w13": (torch.uint8, (6, 20)), "w2": (torch.uint8, (4, 30))}
ROWS = 5


def _bytes(kind, shape):
    return int(np.prod(shape)) * torch.empty(0, dtype=kind).element_size()


@pytest.fixture(params=[SIX, TWO], ids=["six fields", "two"])
def card(request, monkeypatch):
    fields, lay, at = request.param, {}, {"gu": 0, "down": 0}
    for f, (kind, shape) in fields.items():
        part = "down" if f.endswith("2") else "gu"
        lay[f] = (part, at[part], _bytes(kind, shape))
        at[part] += _bytes(kind, shape)
    monkeypatch.setattr(EF, "current", lambda ops=NS(cpu_row_fields=lambda layer: lay): NS(ops=ops))
    monkeypatch.setattr(RF, "_LAY", {}), monkeypatch.setattr(RF, "OPEN", set())
    g = torch.Generator().manual_seed(1)
    noise = lambda n: torch.randint(0, 256, (n,), dtype=torch.uint8, generator=g)  # noqa: E731
    block = NS(**{f: noise(ROWS * _bytes(kind, shape)).view(kind).view(ROWS, *shape) for f, (kind, shape) in fields.items()})
    return NS(fields=fields, block=block, row=lambda: NS(gu=noise(at["gu"]), down=noise(at["down"])), lay=lay)


def _run(copies):
    for to, of, n in copies:
        ctypes.memmove(to, of, n)


def _all(block):
    return {f: t.clone().view(torch.uint8) for f, t in vars(block).items()}


def test_the_copies_are_torchs(card):
    """Into the card's row and out of it, field by field, and not a byte beside them. MUTANT (the place in the part left out): the third field lies where the first one does."""
    row, twin = card.row(), NS(**{f: t.clone() for f, t in vars(card.block).items()})
    copies = RF.row_copies(card.block, 3, 0, row)
    _run(copies), RF.ram_to_row(twin, 3, 0, row.gu, row.down)
    assert len(copies) == len(card.fields) and all(torch.equal(a, b) for a, b in zip(_all(card.block).values(), _all(twin).values()))
    a, b = card.row(), card.row()
    _run([(ram, there, n) for there, ram, n in RF.row_copies(card.block, 1, 0, a)]), RF.row_to_ram(card.block, 1, 0, b.gu, b.down, None)
    assert torch.equal(a.gu, b.gu) and torch.equal(a.down, b.down)


def test_what_does_not_fit_is_said_and_what_lies_apart_is_torchs(card):
    row = card.row()
    with pytest.raises(IndexError):
        RF.row_copies(card.block, ROWS, 0, row)
    whole = card.block.w13
    card.block.w13 = whole.new_zeros(ROWS, *whole.shape[1:-1], 2 * whole.shape[-1])[..., ::2]
    n = BX.STATS.get("ram_rows_apart", 0)
    assert RF.row_copies(card.block, 0, 0, row) is None and BX.STATS["ram_rows_apart"] == n + 1
    card.block.w13 = whole[:, 1:].contiguous()
    with pytest.raises(ValueError, match="w13"):
        RF.row_copies(card.block, 0, 0, row)


class Engine:
    """The swap engine and the streams, by hand: ``says`` = what it answers about a job (None = under way)."""

    def __init__(self, mp, takes=True):
        self.log, self.jobs, self.says = [], {}, None
        self.rounds = NS(name="the rounds")
        self.stream = NS(device=torch.device("cuda:0"), cuda_stream=77, wait_stream=lambda s: self.log.append(("behind", s.name)))
        mp.setattr(torch.cuda, "current_stream", lambda _d=None: self.rounds)

        def submit(dev, host, ops, what, stream=None):
            assert dev.type == "cuda" and stream == 77 and not host.is_cuda
            self.log.append(("job", what, int(ops.shape[0])))
            if not takes:
                return None
            assert (ops["height"] == 1).all() and (ops["kind"] == SE.COPY).all()
            self.jobs[len(self.jobs) + 1] = list(zip(ops["dst"].tolist(), ops["src"].tolist(), ops["width"].tolist()))
            return len(self.jobs)

        for name, f in (("submit_async", submit), ("async_done", lambda h: self.says), ("async_wait", lambda h: self.log.append(("wait", h)) or self.says is not False), ("async_release", lambda h: self.log.append(("release", h)))):
            mp.setattr(SE, name, f)


def _in(card, e, job, slot, alone=lambda: None):
    row = card.row()
    return RF._into_job(job, "ram_in", e.stream, True, RF.row_copies(card.block, slot, 0, row), alone, row.gu), row


def test_a_scans_copies_are_one_job_behind_the_rounds(card, monkeypatch):
    """MUTANTS: one hand-over an expert; the wait for the rounds left out, or made when the first copy is ordered (a round that is launched in between may read the row)."""
    e, before = Engine(monkeypatch), dict(BX.STATS)
    try:
        a, r0 = _in(card, e, None, 0)
        b, r1 = _in(card, e, a, 3)
        assert a is b and not e.log and not a.query() and not a.done() and not e.log, "ordered, and not out yet"
        RF.send_all()
        n = len(card.fields)
        assert e.log == [("behind", "the rounds"), ("job", "ram_in", 2 * n)] and BX.STATS["ram_in_jobs"] == before.get("ram_in_jobs", 0) + 1
        RF.send_all()
        c, _r = _in(card, e, a, 1)
        assert c is not a and len(e.log) == 2, "who comes later has another one"
        assert not a.query() and RF.OPEN == {a, c}
        _run(e.jobs[1])
        e.says = True
        assert a.query() and a.done() and not a.failed and a.exception() is None and RF.OPEN == {c} and e.log[-1] == ("release", 1)
        for slot, r in ((0, r0), (3, r1)):
            here = {"gu": r.gu, "down": r.down}
            for f, (part, at, nb) in card.lay.items():
                assert torch.equal(getattr(card.block, f)[slot].reshape(-1).view(torch.uint8), here[part][at:at + nb])
    finally:
        BX.STATS.clear(), BX.STATS.update(before)


def test_one_that_breaks_breaks_them_all_and_is_known_when_the_others_are_through(card, monkeypatch):
    """MUTANT (failed at the first word of it): its rows are anybody's while a copy still writes there."""
    e = Engine(monkeypatch)
    job, _r = _in(card, e, None, 2)
    job.send()
    e.says = False
    assert not job.query() and job.failed and job.done() and e.log[-2:] == [("wait", 1), ("release", 1)] and isinstance(job.exception(), RuntimeError) and not RF.OPEN


@pytest.mark.parametrize("thread", ["1", "0"])
def test_a_job_the_engine_does_not_take_is_made_one_by_one(card, monkeypatch, thread):
    monkeypatch.setenv(RF.COPY_THREAD_ENV, thread)
    e, before, went = Engine(monkeypatch, takes=False), dict(BX.STATS), []
    try:
        job = None
        for slot in (0, 4):
            job, _r = _in(card, e, job, slot, alone=lambda s=slot: went.append(s))
        job.synchronize()
        assert job.query() and went == [0, 4] and BX.STATS["ram_one_job_not_taken"] == before.get("ram_one_job_not_taken", 0) + 1 and not RF.OPEN
    finally:
        BX.STATS.clear(), BX.STATS.update(before)


@pytest.mark.parametrize("thread", ["1", "0"])
def test_a_broken_copy_of_one_by_one_is_the_jobs(card, monkeypatch, thread):
    monkeypatch.setenv(RF.COPY_THREAD_ENV, thread)
    e = Engine(monkeypatch, takes=False)

    def broken():
        raise RuntimeError("the bus is gone")

    job, _r = _in(card, e, None, 0)
    job, _r = _in(card, e, job, 1, alone=broken)
    job.send()
    while not job.done():
        pass
    assert not job.query() and job.failed and "the bus is gone" in str(job.exception())


def test_who_takes_rows_back_waits_for_what_is_ordered(card, monkeypatch):
    """``copies_out``: what is still being filled goes out first, and is through before the rows go. MUTANT (only the thread's line): an expert lands in a row that is somebody else's."""
    monkeypatch.setitem(RF._COPIER, "pool", None)
    e = Engine(monkeypatch)
    job, _r = _in(card, e, None, 0)
    assert RF.copies_out(0.02) is True and e.log == [("behind", "the rounds"), ("job", "ram_in", len(card.fields)), ("wait", 1), ("release", 1)] and job.query() and not RF.OPEN


def test_who_takes_rows_back_waits_for_the_threads_line_where_the_engine_took_nothing(card, monkeypatch):
    monkeypatch.setenv(RF.COPY_THREAD_ENV, "1"), monkeypatch.setitem(RF._COPIER, "pool", None)
    e, gate, went = Engine(monkeypatch, takes=False), threading.Event(), []
    job, _r = _in(card, e, None, 0, alone=lambda: gate.wait(10) and went.append(1))
    assert RF.copies_out(0.05) is False and not went
    gate.set()
    assert RF.copies_out(5.0) is True and went == [1] and job.query()


def test_a_job_nobody_sends_goes_out_by_itself(card, monkeypatch):
    e = Engine(monkeypatch)
    job, _r = _in(card, e, None, 0)
    assert not job.query() and not job.sent
    monkeypatch.setattr(RF.OneJob, "LATE_S", 0.0)
    assert not job.query() and job.sent
    late, _r = _in(card, e, job, 1)
    late.synchronize()
    assert late.sent and e.log[-2:] == [("wait", 2), ("release", 2)] and late.query(), "who waits for it does not wait for a scan"


def test_copies_that_cannot_be_put_behind_the_rounds_are_not_made(card, monkeypatch):
    """MUTANT (made one by one all the same): a round that still reads the row computes with somebody else's bytes."""
    e, went = Engine(monkeypatch), []
    e.stream.wait_stream = lambda _s: (_ for _ in ()).throw(RuntimeError("the context is gone"))
    job, _r = _in(card, e, None, 0, alone=lambda: went.append(1))
    job.send()
    assert job.failed and job.done() and not job.query() and not went and not e.jobs and not RF.OPEN and "the context is gone" in str(job.exception())


@pytest.mark.parametrize("thread", ["1", "0"])
def test_an_engine_that_raises_costs_nobody_his_row(card, monkeypatch, thread):
    monkeypatch.setenv(RF.COPY_THREAD_ENV, thread)
    e, went = Engine(monkeypatch), []
    monkeypatch.setattr(SE, "submit_async", lambda *a, **k: (_ for _ in ()).throw(TypeError("no such stream")))
    job, _r = _in(card, e, None, 0, alone=lambda: went.append(1))
    job.synchronize()
    assert job.query() and went == [1] and not RF.OPEN


def test_the_switch(monkeypatch):
    monkeypatch.delenv(RF.ONE_JOB_ENV, raising=False)
    assert RF.one_job_on()
    monkeypatch.setenv(RF.ONE_JOB_ENV, "0")
    assert not RF.one_job_on()
