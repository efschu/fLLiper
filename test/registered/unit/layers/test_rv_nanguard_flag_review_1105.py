"""Reviewer repros for formhp-nanguard-flag-1105. CPU only, fakes from the builder's test.

g1 (MUSS, attribution / rids): a report re-arms the slot on the device and clears the slot in every PENDING pinned row. When the host
   is ahead (round N+1 already wrote the same slot before round N's arm was read), round N+1's own non-finite write -- with ITS
   requests -- is erased: its rids never reach the NaN response (purge / suspects).
g2 (MUSS, detection): ring full -> the arm is SKIPPED; the next round overwrites the slot (every write is an overwrite, not sticky)
   before any arm copied it -> a NaN of one round is never reported.
g3 (MUSS, capture): round_read (cascade tick, also from tick_deferred) issues a device copy + event record outside
   CAPTURE_GATE.foreign.
"""
import contextlib

import pytest
import torch

from flliper.srt.layers import nan_guard as G

import test_nan_guard_flag_1105 as B   # the builder's fakes (_setup, _T, _FB, _Ev)


NAN = float("nan")


def _capture_hits(monkeypatch):
    got = []
    monkeypatch.setattr(G, "_record_hit", lambda tag, layer, *a, rids=None, starts=None, **k: got.append((tag, layer, tuple(rids or ()))))
    return got


def test_rv_g1_a_second_rounds_hit_on_the_same_slot_keeps_its_own_rids(monkeypatch):
    B._setup(monkeypatch, arm_every=2)
    got = _capture_hits(monkeypatch)
    fb1, fb2 = B._FB(1), B._FB(2)
    G.check("mlp_out", B._T([NAN]), 7, fb1)          # round 1 (rid r1): slot 7 non-finite
    G.check("mlp_in", B._T([1.0]), 8, fb1)           # cadence arm A1 (round 1 meta)
    G.check("mlp_out", B._T([NAN]), 7, fb2)          # round 2 (rid r2), host ahead: A1 not read yet; boundary arm (since 0: skipped)
    G.check("mlp_in", B._T([1.0]), 8, fb2)           # cadence arm A2 (round 2 meta) holds round 2's own NaN at slot 7
    B._finish_reads()
    assert ("mlp_out", 7, ("r1",)) in got
    assert ("mlp_out", 7, ("r2",)) in got, f"round 2's hit (rid r2) was erased by round 1's report: {got}"


def test_rv_g2_a_skipped_arm_never_loses_a_nan(monkeypatch):
    monkeypatch.setattr(G, "FLAG_PIN_RING", 2)
    B._setup(monkeypatch, arm_every=100)
    got = _capture_hits(monkeypatch)
    fb1, fb2 = B._FB(1), B._FB(2)
    G.check("mlp_in", B._T([1.0]), 0, fb1)           # registers the buffer / ring
    stuck = [B._Ev(False), B._Ev(False)]
    for ev in stuck:                                 # the GPU is behind: the ring is full
        G._FP["q"].append((ev, G._FP["pin"][0].clone().fill_(True), "?", 0, None, None))
    G.check("mlp_out", B._T([NAN]), 5, fb1)          # round 1: one transient NaN
    G.check("mlp_out", B._T([1.0]), 5, fb2)          # round 2: boundary arm skipped (ring full), slot overwritten finite
    for ev in stuck:
        ev.done = True
    B._finish_reads()
    G.round_read()
    B._finish_reads()
    assert any(h[:2] == ("mlp_out", 5) for h in got), "a NaN of round 1 was never reported (arm skipped, slot overwritten)"


def test_rv_g3_round_read_device_work_is_under_the_capture_gate(monkeypatch):
    B._setup(monkeypatch, arm_every=100)
    from flliper.srt import formhp_capture_gate as cg

    entered = []

    @contextlib.contextmanager
    def _foreign(what="?"):
        entered.append(what)
        yield

    monkeypatch.setattr(cg.CAPTURE_GATE, "foreign", _foreign)
    G.check("mlp_in", B._T([1.0]), 0, B._FB(1))      # since = 1: round_read arms (copy + event)
    n0 = len(entered)
    G.round_read()
    assert len(entered) > n0, "round_read's copy/event ran outside CAPTURE_GATE.foreign"
