# SPDX-License-Identifier: Apache-2.0
"""k46e point 5 (py-spy of ace55ab8ff: ``_commit -> _commit_body -> _commit_flip -> stale_moves, apply_cells,
bound_violations, _commit_flip_after -> _commit_finish (logger.info, _dir_line over heat[row == t].sum() per card = L x E per commit)``):

- FORMHP-SWAP-SEC: the committed jobs of a second in ONE line (sums, maxima); the buffer swap's exchange flips write no per-job line (mode
  ``auto``; ``1`` every job, ``0`` none), the cascade's own jobs keep their five; the DIR line's booking (directions, card boundaries, chains)
  stays per commit, its pass over the heat goes once a second.
- (a) every job takes the mover's D2H start counters at its launch -- the flip's early path too (``d2h_pinned_mb`` was the boot's total in every
  line); the second line sums the jobs' OWN deltas.
- (b) ``bar1_down`` / ``bar1_up`` = the old mailbox path (``len(job.bdown)`` / ``job.land_bar``) + the exchange's P2P moves (``job.p2p_down`` /
  ``job.p2p_up``, set by the executor); both parts named.
- ``stale_moves``: every move at once (numpy over [n, E] gathers); only a job with a stale move takes the per-move loop (its texts) -- the same
  verdicts and texts as the loop on random tables.

MUTANTS caught: the P2P part left out of bar1, the flip's start counters not taken, an exchange flip with per-job lines in ``auto``, the stale
check without the LENT code / without the mover mask / counting the mover itself. CPU only."""
from __future__ import annotations

import ast
import inspect
import logging
import os
import re
import textwrap
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from flliper.srt.layers.moe import formhp_swap_cascade as sc  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

D = sc.CascadeSwapDriver
HOST, PEER, CPU = sc.TIER_HOST, sc.TIER_PEER1, sc.TIER_CPU


def _driver():
    d = object.__new__(D)
    d.executor = types.SimpleNamespace(gated={"spare": 2}, tuner=None, heat=None, tier_lookups={HOST: 10, PEER: 5}, movebacks=1,
                                       applied_moves=10)
    d.skips = {"no_spare": 3}
    d.mailbox = types.SimpleNamespace(xfer={"direct": 4, "staged": 0, "chunks": 2})
    d.store = types.SimpleNamespace(mover=types.SimpleNamespace(d2h_pinned=7_100_000, d2h_pageable=0, d2h_calls=40))   # D.mover = store.mover
    d.ticks = 100
    d.flip_totals = {"jobs": 5, "ring_jobs": 5, "moves": 20, "zero_copy": 1, "flip_ms_max": 0.5}
    d.totals = {"pairs": 0, "link_bytes": 0}
    d.jobs_done = 0
    return d


def _job(i, moves, mv0=None, **kw):
    j = sc._Job(i, [], {}, 0, 0, t_plan=0.0, tick_plan=98)
    j.moves = moves
    j.flip = True
    j.bufswap = True
    j.ring = True
    if mv0 is not None:
        j.path["mv0"] = mv0
    for k, v in kw.items():
        setattr(j, k, v)
    return j


def _field(line, name):
    m = re.search(rf"(?:^| ){re.escape(name)}=([-0-9.]+)", line)
    assert m, (name, line)
    return float(m.group(1))


def test_the_second_line_sums_the_jobs_own_deltas_and_both_bar1_paths(monkeypatch):
    monkeypatch.setattr(sc, "SEC_S", 1e9)                         # no flush inside the notes
    d = _driver()
    routes = dict.fromkeys(("host_peer", "host_cpu", "peer_cpu", "peer_peer"), 0)
    jobs = []
    for i in range(3):
        mvr = d.mover
        j = _job(10 + i, [(0, 2 + i, PEER, 0, HOST, 9), (0, 9, HOST, 9, PEER, 0)],
                 mv0=(mvr.d2h_pinned, mvr.d2h_pageable, mvr.d2h_calls), p2p_down=2, p2p_up=1, land_bar=i, xfer_bytes=1000 * (i + 1))
        j.bdown = [(0,) * 6] * i
        j.flip_ms = 0.1 * (i + 1)
        mvr.d2h_pinned += 1_000_000 * (i + 1)                     # the job's own D2H bytes: 1, 2, 3 MB
        mvr.d2h_calls += 2
        assert sc._sec_note(d, j, routes, 0.01 * (i + 1), 500) is None
        jobs.append(j)
    stray = _job(20, [(1, 4, CPU, 3, HOST, 1)])                    # a job launched without start counters (named, not the boot's total)
    sc._sec_note(d, stray, routes, 0.001, 0)
    d.executor.movebacks, d.executor.applied_moves = 2, 18
    d.mailbox.xfer["direct"] = 9
    line = sc._sec_flush(d, d._swap_sec["t0"] + 2.0)
    assert line.startswith("FORMHP-SWAP-SEC span_s=2.00 jobs=4 flips=4 bufswap=4 ")
    assert _field(line, "moves") == 7 and _field(line, "d2h_pinned_mb") == pytest.approx(6.0) and _field(line, "d2h_calls") == 6
    assert _field(line, "mv0_missing") == 1
    assert _field(line, "bar1_down") == (0 + 1 + 2) + 3 * 2 and _field(line, "bar1_up") == (0 + 1 + 2) + 3 * 1
    assert " bar1_mailbox=3/3 bar1_p2p=6/3 " in line
    assert " flip_ms=0.6/0.3 " in line and _field(line, "mailbox_direct") == 5 and " movebacks=1/8 " in line
    want = {}
    for j in [*jobs, stray]:
        for k, v in sc.move_directions(j.moves).items():
            want[k] = want.get(k, 0) + v
    seg = line.split(" dirs ", 1)[1].split(" chains=", 1)[0]
    assert dict(kv.split("=") for kv in seg.split()) == {k: str(v) for k, v in want.items() if v}, seg
    assert d._swap_sec["jobs"] == 0                                 # the next second opened
    assert sc._sec_flush(d, d._swap_sec["t0"] + 5.0) is None        # an empty second writes nothing


def test_the_second_is_written_by_the_commit_that_closes_it(monkeypatch, caplog):
    monkeypatch.setattr(sc, "SEC_S", 0.0)
    caplog.set_level(logging.INFO, logger=sc.logger.name)
    d = _driver()
    routes = dict.fromkeys(("host_peer", "host_cpu", "peer_cpu", "peer_peer"), 0)
    line = sc._sec_note(d, _job(1, [(0, 1, PEER, 0, HOST, 2)], mv0=(0, 0, 0)), routes, 0.01, 0)
    assert line and [r.getMessage() for r in caplog.records if r.getMessage().startswith("FORMHP-SWAP-SEC")] == [line]


def test_the_job_lines_mode_keeps_the_cascades_five_lines_and_drops_the_exchange_flips(monkeypatch):
    flip, own = types.SimpleNamespace(bufswap=True), types.SimpleNamespace()
    monkeypatch.delenv("FLLIPER_FORMHP_SWAP_JOB_LINES", raising=False)
    assert sc.job_lines_mode() == "auto" and not sc._job_lines(flip) and sc._job_lines(own)
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_JOB_LINES", "1")
    assert sc._job_lines(flip) and sc._job_lines(own)
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_JOB_LINES", "0")
    assert not sc._job_lines(flip) and not sc._job_lines(own)
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_JOB_LINES", "bogus")
    assert sc.job_lines_mode() == "auto"


def _calls(fn):
    """Every call in ``fn``'s source: (name, text, under ``if lines:``)."""
    tree = ast.parse(textwrap.dedent(inspect.getsource(fn)))
    found = []

    def visit(node, under):
        if isinstance(node, ast.If) and isinstance(node.test, ast.Name) and node.test.id == "lines":
            for b in node.body:
                visit(b, True)
            for b in node.orelse:
                visit(b, under)
            return
        if isinstance(node, ast.Call):
            f = node.func
            found.append((f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", ""), ast.unparse(node), under))
        for ch in ast.iter_child_nodes(node):
            visit(ch, under)

    visit(tree, False)
    return found


PER_JOB = ("FORMHP-SWAP-STEPS", "FORMHP-SWAP-LINKS", "FORMHP-SWAP job=", "_dir_line", "_path_line")


def test_commit_finish_writes_the_per_job_lines_only_under_the_mode_and_counts_every_job_into_the_second():
    calls = _calls(D._commit_finish)
    per_job = [(t[:50], under) for name, t, under in calls if name == "info" and any(k in t for k in PER_JOB)]
    assert len(per_job) == 5 and all(under for _t, under in per_job), per_job   # SWAP-DIR, -STEPS, -PATH, -LINKS, SWAP job=
    assert [under for name, _t, under in calls if name == "_sec_note"] == [False]   # every job into the second line


def test_the_dir_booking_stays_per_commit_and_the_heat_pass_is_not_in_it():
    src = inspect.getsource(D._dir_book)
    assert "dir_totals" in src and "add_moves" in src and "chains_total" in src and "heat" not in src
    src_line = inspect.getsource(D._dir_line)
    assert "_dir_book(self, job)" in src_line and "_usage_shares(self)" in src_line


def test_a_bufswap_flip_takes_the_movers_start_counters_at_its_launch(monkeypatch):
    import threading

    import flliper.srt.formhp_v100_room as vr

    d = object.__new__(D)
    d.disabled, d.executor, d.ticks, d.next_job, d.skips, d.job, d.state = None, types.SimpleNamespace(), 0, 7, {}, None, D.IDLE
    d.mailbox, d.settings, d._done, d.holder = None, types.SimpleNamespace(background=True), threading.Event(), None
    d.store = types.SimpleNamespace(mover=types.SimpleNamespace(d2h_pinned=7_100_000, d2h_pageable=12, d2h_calls=703))
    d._check_flip = lambda mv: None
    monkeypatch.setattr(vr, "cells_of", lambda mv: [(m[0], m[1], m[4], m[5], -1) for m in mv])
    monkeypatch.setattr(sc._rev, "begin_job", lambda drv, job: None)
    assert d.bufswap_flip([(0, 2, PEER, 0, HOST, 9), (0, 5, HOST, 9, PEER, 4)]) is True
    assert d.job.path["mv0"] == (7_100_000, 12, 703)


# -- the stale check: every move at once, the same verdicts and texts as the loop ---------------------------------------------------------
LENT = 9


def _world(rng, L=3, E=7):
    tiers = np.array([HOST, PEER, sc.TIER_PEER2, CPU, LENT])
    t = types.SimpleNamespace(tier_of=rng.choice(tiers, size=(L, E)).astype(np.int8),
                              slot_of=rng.integers(0, 4, size=(L, E)).astype(np.int16),
                              cpu_row=rng.integers(0, 4, size=(L, E)).astype(np.int32))
    return t


def _moves(rng, t, n):
    L, E = t.tier_of.shape
    out = []
    for _ in range(n):
        l, e = int(rng.integers(0, L)), int(rng.integers(0, E))
        cur_t = int(t.tier_of[l, e])
        cur_a = int(t.cpu_row[l, e]) if cur_t == CPU else int(t.slot_of[l, e])
        if rng.random() < 0.15:                                    # a planned source the expert left
            cur_a += 1
        dt = int(rng.choice([HOST, PEER, sc.TIER_PEER2, CPU]))
        out.append((l, e, cur_t, cur_a, dt, int(rng.integers(0, 5))))
    return out


def _loop_only(monkeypatch_ctx, fn, *a, **k):
    with monkeypatch_ctx.context() as m:
        m.setattr(sc, "_stale_moves_none", lambda *a_, **k_: None)
        return fn(*a, **k)


def _stale_drift(monkeypatch, none_fn=None) -> int:
    """Random tables and jobs: the texts of ``stale_moves`` against the loop's, and the vectorised verdict against "the loop names nothing"
    (a too strict verdict would only cost the loop; a too lenient one would hide a stale move: both count)."""
    rng = np.random.default_rng(11)
    fn = none_fn or sc._stale_moves_none
    monkeypatch.setattr(sc, "STALE_VEC_MIN_MOVES", 1)               # every job through the vectorised check (production: from 12 moves)
    bad = fast = 0
    for i in range(1500):
        t = _world(rng)
        mv = _moves(rng, t, int(rng.integers(1, 6)))
        flip, lent, inplace = bool(i % 2), (LENT if i % 3 else None), bool(i % 5)
        monkeypatch.setenv("FLLIPER_FORMHP_SWAP_INPLACE", "1" if inplace else "0")
        ref = _loop_only(monkeypatch, sc.stale_moves, t, mv, flip=flip, lent=lent)
        with monkeypatch.context() as m:
            m.setattr(sc, "_stale_moves_none", fn)
            got = sc.stale_moves(t, mv, flip=flip, lent=lent)
        v = fn(t, mv, flip=flip, lent=lent, inplace=inplace)
        bad += int(got != ref) + int(v is not None and v != (not ref))
        fast += int(not ref)
    assert 100 < fast < 1400, fast                                  # both outcomes are drawn often
    return bad


def test_the_vectorised_stale_check_gives_the_loops_verdicts_and_texts(monkeypatch):
    assert _stale_drift(monkeypatch) == 0


def test_below_the_threshold_the_loop_runs_and_above_it_the_vectorised_check(monkeypatch):
    calls = []
    real = sc._stale_moves_none
    monkeypatch.setattr(sc, "_stale_moves_none", lambda *a, **k: calls.append(len(a[1])) or real(*a, **k))
    t = _world(np.random.default_rng(2), L=2, E=40)
    for n in (sc.STALE_VEC_MIN_MOVES - 1, sc.STALE_VEC_MIN_MOVES):
        sc.stale_moves(t, _moves(np.random.default_rng(n), t, n), flip=True, lent=None)
    assert calls == [sc.STALE_VEC_MIN_MOVES]


def test_the_vectorised_stale_check_leaves_lists_and_foreign_moves_to_the_loop():
    t = types.SimpleNamespace(tier_of=[[HOST, PEER]], slot_of=[[0, 0]], cpu_row=[[0, 0]])
    assert sc._stale_moves_none(t, [(0, 0, HOST, 0, PEER, 1)], flip=True, lent=None, inplace=True) is None
    t2 = types.SimpleNamespace(tier_of=np.zeros((1, 2), np.int8), slot_of=np.zeros((1, 2), np.int16), cpu_row=np.zeros((1, 2), np.int32))
    assert sc._stale_moves_none(t2, [(0, 5, HOST, 0, PEER, 1)], flip=True, lent=None, inplace=True) is None
    assert sc._stale_moves_none(t2, [], flip=True, lent=None, inplace=True) is True


def _mutant_none(old, new):
    src = textwrap.dedent(inspect.getsource(sc._stale_moves_none))
    assert src.count(old) == 1, old
    ns = dict(sc.__dict__)
    exec(src.replace(old, new), ns)
    return ns["_stale_moves_none"]


@pytest.mark.parametrize("old,new", [
    ("        hold |= ((dt == TIER_HOST) | (dt == TIER_CPU))[:, None] & (rows == int(lent))\n", "        pass\n"),
    ("    return all((int(a), int(b)) in movers for a, b in zip(li[hit].tolist(), xx[hit].tolist()))", "    return False"),
    ("    hit = (at == da[ii]) & (xx != e[ii])", "    hit = (at == da[ii])"),
    ("    if flip and not inplace:", "    if False:"),
], ids=["no_lent", "no_mover_exemption", "counts_the_mover", "inplace_ignored"])
def test_mutants_of_the_vectorised_stale_check_are_caught(monkeypatch, old, new):
    assert _stale_drift(monkeypatch, _mutant_none(old, new)) > 0


# -- mutants of the second line and the launch -----------------------------------------------------------------------------------------
def _exec_mutant(fn, old, new):
    src = textwrap.dedent(inspect.getsource(fn))
    assert src.count(old) == 1, old
    ns = dict(sc.__dict__)
    exec(src.replace(old, new), ns)
    return ns[fn.__name__]


def test_mutant_the_p2p_part_left_out_of_bar1_is_caught(monkeypatch):
    m = _exec_mutant(sc._sec_note, '    sec["bdown_p2p"] += int(getattr(job, "p2p_down", 0) or 0)\n', "")
    monkeypatch.setattr(sc, "_sec_note", m)
    with pytest.raises(AssertionError):
        test_the_second_line_sums_the_jobs_own_deltas_and_both_bar1_paths(monkeypatch)


def test_mutant_the_flip_without_start_counters_is_caught(monkeypatch):
    m = _exec_mutant(D._launch, "        CascadeSwapDriver._note_mv0(self, job)            # k46e", "        pass  # k46e")
    monkeypatch.setattr(D, "_launch", m)
    with pytest.raises((AssertionError, KeyError)):
        test_a_bufswap_flip_takes_the_movers_start_counters_at_its_launch(monkeypatch)


def test_mutant_an_exchange_flip_with_per_job_lines_in_auto_is_caught(monkeypatch):
    monkeypatch.setattr(sc, "_job_lines", _exec_mutant(sc._job_lines, 'not getattr(job, "bufswap", False)', "True"))
    with pytest.raises(AssertionError):
        test_the_job_lines_mode_keeps_the_cascades_five_lines_and_drops_the_exchange_flips(monkeypatch)
