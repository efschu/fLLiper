# SPDX-License-Identifier: Apache-2.0
"""A call into the driver that takes too long says so, with what went on beside it (pdflip/driver_calls.py)."""
from __future__ import annotations

import logging
import os
import threading
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest

from flliper.srt.pdflip import driver_calls as DC


def test_a_slow_call_names_what_was_under_way_beside_it(monkeypatch, caplog):
    monkeypatch.setattr(DC, "SLOW_MS", 80.0)
    monkeypatch.setattr(DC, "_OVER", [])
    inside, out = threading.Event(), threading.Event()

    def unmap():
        with DC.call("unmap weights_5"):
            inside.set()
            out.wait(20)
    t = threading.Thread(target=unmap)
    with DC.call("a short one before"):
        pass
    with caplog.at_level(logging.INFO):
        t.start()
        inside.wait(20)
        with DC.call("open the staging of lane c0"):
            with DC.call("ask the card for its free bytes"):
                time.sleep(0.02)
            time.sleep(0.09)
        said = [r.getMessage() for r in caplog.records if DC.MARK in r.getMessage()]
        out.set()
        t.join(20)
    assert len(said) == 1 and said[0].startswith("PDFLIP-DRIVER-SLOW open the staging of lane c0: 1") and "t0=" in said[0]
    assert "unmap weights_5" in said[0] and "ask the card for its free bytes" in said[0] and "a short one before" not in said[0]
    assert not DC._OPEN


def test_a_call_that_raises_is_over_too(caplog):
    with pytest.raises(ZeroDivisionError), DC.call("one that fails"):
        1 / 0
    assert not DC._OPEN and not caplog.records
