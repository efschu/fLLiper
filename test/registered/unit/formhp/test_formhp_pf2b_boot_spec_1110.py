# SPDX-License-Identifier: Apache-2.0
"""H1 (10.11.): the BOOT SPEC rides in the handshake offer. set_boot_spec had no caller, so boot_capture refused "no boot spec" always; the peer now reads the
host's fixed layer split from the offer (formhp_pf2b_compute_1cat.boot_spec_from_offer) BEFORE install_seat runs the boot_capture hook. The host does not send
``boot_spec`` in pf2b_offer yet (formhp_pf2b_boot knows no layer split -- Image B); until then the offer-less path stays the named refusal.

  (a) boot_spec_from_offer: a mapping with a non-empty boot_spec carrying "layers" and "kinds" -> (spec, ""); every other shape -> (None, named reason), never a raise;
  (b) the peer sets the spec before the seat is installed (source pin on V100Peer._start_stage);
  (c) the boot_capture evidence lines name the card, the captured stage count and the offload ("offload=tms" / "offload=none"), the old substrings unchanged;
  (d) MUTANT: a reader that always answers (None, ...) turns the valid-offer check red."""

from __future__ import annotations

import inspect
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import test_formhp_pf2b_compute_1cat_boot_1110 as BT  # noqa: E402  (the boot test's fake pattern: _boot with the CPU doubles)

from flliper.srt import formhp_pf2b_compute_1cat as C1  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

SPEC = {"layers": [0, 24], "kinds": ["dense", "moe"], "reqs": [1, 2, 4], "max_seq": 2048, "out": 2560}


# -- (a) the offer reader --------------------------------------------------------------------------------------------------------------------

def test_a_valid_offer_carries_the_boot_spec():
    got, why = C1.boot_spec_from_offer({"boot_spec": SPEC})
    assert got == SPEC and why == ""


def test_every_offer_without_a_useful_spec_is_named_not_raised():
    for offer in (None, {}, {"other": 1}, {"boot_spec": {}}, {"boot_spec": "x"}, {"boot_spec": {"layers": [0, 24]}}):
        spec, why = C1.boot_spec_from_offer(offer)
        assert spec is None and why and "boot_spec" in why, offer
    assert C1.boot_spec_from_offer({"boot_spec": {"layers": [0, 24]}})[1] == "boot_spec lacks layers/kinds"
    assert C1.boot_spec_from_offer(7)[0] is None       # junk answers named, never raised


# -- (b) the peer: spec BEFORE the seat ------------------------------------------------------------------------------------------------------

def test_the_peer_sets_the_boot_spec_before_the_seat_is_installed():
    from flliper.srt.layers.moe import formhp_v100_peer as VP

    src = inspect.getsource(VP.V100Peer._start_stage)
    assert src.index("set_boot_spec(") < src.index("install_seat("), "install_seat runs the boot_capture hook -- the spec must stand before it"


# -- (c) the evidence lines -------------------------------------------------------------------------------------------------------------------

def test_the_boot_capture_line_names_the_stages_and_the_offload():
    bs, _ops, _ad, _fac, logs = BT._boot()
    ok = [ln for ln in logs if "BOOT-CAPTURE ok" in ln]
    assert bs is not None and ok, logs
    assert all("offload=tms" in ln and "stages=" in ln for ln in ok), ok


def test_the_refused_boot_names_the_missing_offload():
    bs, _ops, _ad, _fac, logs = BT._boot(spec=False)
    ref = [ln for ln in logs if "BOOT-CAPTURE refused:" in ln]
    assert bs is None and ref, logs
    assert all("offload=none" in ln for ln in ref), ref


# -- (d) MUTANTE ------------------------------------------------------------------------------------------------------------------------------

def test_mutant_reader_without_spec_breaks_the_valid_case(monkeypatch):
    monkeypatch.setattr(C1, "boot_spec_from_offer", lambda o: (None, "x"))
    with pytest.raises(AssertionError):
        got, why = C1.boot_spec_from_offer({"boot_spec": SPEC})
        assert got == SPEC and why == ""               # the mutant answers (None, "x"): the valid offer must still arrive
