# SPDX-License-Identifier: Apache-2.0
"""formhp-pfrefuse-1110 S2a: ONE classification source for BOTH sides. The host's ``FormhpExchangeGeometry.is_prefill_window`` and the peers'
``formhp_rows.window_class`` must call the window the same way -- the wire rule (several chunks, or more rows than ``max_decode_rows``) first,
then the peers' ladder view over the BOOT-AGREED ``decode_buckets``. Pinned: the two agree for every count 1..300 in 1..3 chunks; the ladder
rides into the geometry (a tuple of ints) and the declaration carries the key; WITHOUT the ladder the old wire rule still holds, byte for byte.
MUTANT "window_class always decode" must turn the rows=84 hit off -- the verdict hangs on the peers' function.
S3b: a refused ``FLLIPER_FORMHP_PEER_GRAPH_ROWS`` pin must not kill the BOOT sizing that shares :func:`formhp_construct.exchange_kw_for`
(it falls back to the wire rule with one named warning), while the construction path still refuses the same pin by name."""

from __future__ import annotations

import inspect
import logging
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

from flliper.srt import formhp_construct as fc  # noqa: E402
from flliper.srt import formhp_rows as R  # noqa: E402
from flliper.srt import formhp_worker_forward as fw  # noqa: E402
from flliper.srt.formhp_peer_graph import FormhpPeerGraphRefused  # noqa: E402
from flliper.srt.layers.moe import formhp_exchange as X  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

MAX_DECODE_ROWS = 128
BUCKETS = tuple(range(1, 65)) + (80, 96, 128)         # the decode ladder of a 16-seat x block-8 launch (formhp_rows.decode_ladder)


def _geo(**over):
    kw = dict(host_rank=0, peers=(1, 2), max_decode_rows=MAX_DECODE_ROWS, window_bytes=1 << 24, decode_buckets=BUCKETS)
    kw.update(over)
    return X.FormhpExchangeGeometry(**kw)


def test_host_and_peers_class_every_window_from_the_one_function():
    g = _geo()
    for rows in range(1, 301):
        for n in (1, 2, 3):
            assert g.is_prefill_window(rows, n) == (R.window_class(rows, n, MAX_DECODE_ROWS, BUCKETS) == "prefill"), (rows, n)


@pytest.mark.parametrize("rows, n_chunks, want", [
    (84, 1, True),        # one chunk, 84 rows on no rung, above the floor 64: a prefill piece on BOTH sides
    (96, 1, False),       # 96 IS a rung: a decode window
    (8, 1, False),
    (129, 1, True),       # above max_decode_rows: the wire rule
    (50, 2, True),        # several chunks: the wire rule, whatever the ladder says
])
def test_the_counts_the_1011_review_named(rows, n_chunks, want):
    assert _geo().is_prefill_window(rows, n_chunks) is want


def test_the_ladder_rides_as_a_tuple_of_ints_and_without_it_the_wire_rule_stands():
    assert _geo(decode_buckets=[8, "16", 96]).decode_buckets == (8, 16, 96)
    assert _geo().decode_buckets == BUCKETS
    bare = _geo(decode_buckets=())                     # no ladder agreed: the rule of before 10.11., unchanged
    for rows in range(1, 301):
        for n in (1, 2, 3):
            assert bare.is_prefill_window(rows, n) == (n > 1 or rows > MAX_DECODE_ROWS), (rows, n)
    assert bare.is_prefill_window(84, 1) is False      # the very count the ladder turns into a prefill window


def test_the_boot_declaration_carries_the_ladder_and_the_kw_of_a_launch_builds_it():
    src = inspect.getsource(fw.formhp_declaration)
    assert '"decode_buckets"' in src                       # boot-agreed: every rank classifies with the same rungs
    assert '"max_uses_per_window"' in src
    sa = type("SA", (), {"max_running_requests": 16, "speculative_algorithm": "mtp", "speculative_num_draft_tokens": 8})()
    kw = fc.exchange_kw_for(sa)
    assert kw["decode_buckets"] == fc.peer_graph_rows_for(sa, int(kw["max_decode_rows"]))
    assert kw["decode_buckets"] and kw["decode_buckets"][0] == 1


def test_the_verdict_hangs_on_the_peers_class_mutant_window_class_always_decode(monkeypatch):
    g = _geo()
    assert g.is_prefill_window(84, 1) is True
    monkeypatch.setattr(X, "window_class", lambda *a, **k: "decode")  # bind where the geometry looks it up: X imported it module-level (formhp_exchange line 70)
    assert g.is_prefill_window(84, 1) is False          # the peers' view says decode -> the host follows it: one source, no second rule
    monkeypatch.undo()
    assert g.is_prefill_window(84, 1) is True


def _stub_sa():
    return type("SA", (), {"max_running_requests": 16, "speculative_algorithm": "mtp", "speculative_num_draft_tokens": 8})()


def test_a_refused_row_pin_falls_back_in_the_boot_sizing_but_not_in_the_construction(caplog, monkeypatch):
    sa = _stub_sa()
    rows = int(fc.exchange_kw_for(sa)["max_decode_rows"])
    monkeypatch.setenv("FLLIPER_FORMHP_PEER_GRAPH_ROWS", "9999")          # outside 1..rows of THIS stub (checked right here)
    with pytest.raises(FormhpPeerGraphRefused):
        fc.peer_graph_rows_for(sa, rows)                                  # the pin really is a refusal for this launch
    with caplog.at_level(logging.WARNING, logger="flliper.srt.formhp_construct"):
        kw = fc.exchange_kw_for(sa)                                       # the boot sizing must not die on it
    assert kw["decode_buckets"] == ()                                     # no ladder: the wire rule of before
    assert "max_cells" in kw                                              # every other key of the sizing is there
    assert "FORMHP-WINDOW-LADDER" in caplog.text                           # but the fallback is named ONCE in the log
    with pytest.raises(FormhpPeerGraphRefused):
        fc.peer_graph_rows_for(sa, rows)                                   # the construction path still refuses the pin by name
    monkeypatch.delenv("FLLIPER_FORMHP_PEER_GRAPH_ROWS")
    assert fc.exchange_kw_for(sa)["decode_buckets"] != ()                  # without the pin: the ladder rides again
