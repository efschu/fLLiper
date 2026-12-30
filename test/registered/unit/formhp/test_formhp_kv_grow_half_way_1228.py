# SPDX-License-Identifier: Apache-2.0
"""A grow that breaks off behind its first move (``HostKvElastic._grow``): places of the 5090 hold other experts than the table says. Whoever asked for the grow takes an exception for a
refusal and goes on, so the server ends where it happened (``_end_half_moved``), before anything is computed with those places. A grow that breaks off before that is a failure as any
other. CPU only."""
from __future__ import annotations

import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402
import torch  # noqa: E402

import test_formhp_kv_elastic_1026 as kt  # noqa: E402
import test_formhp_kv_grow_buffer_1228 as gb  # noqa: E402
from flliper.srt import formhp_kv_elastic as ke  # noqa: E402
from flliper.srt.layers.moe import formhp_nan_response as nr  # noqa: E402
from flliper.srt.layers.moe.formhp_control import FormhpPublishBusy  # noqa: E402
from flliper.srt.pdflip import d_seat_vram as V  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=20, suite="base-a-test-cpu")


class Ended(BaseException):
    """The process is gone: the real end does not come back."""


@pytest.fixture(autouse=True)
def ends(monkeypatch):
    ke.set_boot_tokens(None)
    ke.install(None)
    said = []

    def halt(why):
        said.append(why)
        raise Ended(why)

    monkeypatch.setattr(nr, "_halt", halt)
    yield said
    ke.set_boot_tokens(None)
    ke.install(None)


def break_at(monkeypatch, w, where):
    """The card gives up at ``where``; "layer 1" (the second) = after the first of its fields."""
    boom = ke.ElasticRefused("not now") if where == "refusal" else RuntimeError("CUDA error: unspecified launch failure")
    if where in ("layer 1", "refusal"):
        real, n = torch.Tensor.index_copy_, [0]

        def copy(t, *a):
            n[0] += 1
            if n[0] > 2 * len(gb.FIELDS) + 1:               # (20 moves = two pieces a layer)
                raise boom
            return real(t, *a)

        monkeypatch.setattr(torch.Tensor, "index_copy_", copy)
    elif where == "table":
        monkeypatch.setattr(w.ex, "_apply_cells", lambda *a, **k: (_ for _ in ()).throw(boom))
    elif where == "record":
        monkeypatch.setattr(w.ex, "publish", lambda cells: (_ for _ in ()).throw(FormhpPublishBusy("the last record is not acked")))


def by_grow(monkeypatch, w):
    w.ex.grow(gb.HIGH)


def by_tick(monkeypatch, w):
    ke.install(w.ex)
    monkeypatch.setattr(V, "_engage_kv_cap", lambda alloc, tokens, page: tokens)
    monkeypatch.setattr(V, "max_live_page", lambda alloc: 0)
    monkeypatch.setattr(ke, "resolved_stage_tokens", lambda env=None: (gb.BOOT, gb.HIGH))
    ke.scheduler_tick(kt._sched(waiting_tokens=(gb.HIGH - 500,)))


def by_room(monkeypatch, w):
    w.ex.set_transient(20 * 100 * gb.LAYERS)


def by_seats(monkeypatch, w):
    w.ex.set_seat_hold(20 * 100 * gb.LAYERS)


@pytest.mark.parametrize("ask", (by_grow, by_tick, by_room, by_seats))
@pytest.mark.parametrize("where", ("layer 1", "refusal", "table", "record"))
def test_behind_the_first_move_it_is_the_servers_end_whoever_asked(monkeypatch, ends, ask, where):
    w = gb.world()
    break_at(monkeypatch, w, where)
    with pytest.raises(Ended):
        ask(monkeypatch, w)
    assert len(ends) == 1 and "other experts than the table says" in ends[0] and f"at layer {1 if where in ('layer 1', 'refusal') else gb.LAYERS - 1} " in ends[0]


def test_a_halt_that_comes_back_still_does_not_pass_for_a_refusal(monkeypatch):
    monkeypatch.setattr(nr, "_halt", lambda why: None)
    w = gb.world()
    break_at(monkeypatch, w, "layer 1")
    with pytest.raises(V.KvCopyCorruption):
        by_tick(monkeypatch, w)


def test_before_the_first_move_and_behind_the_record_it_is_a_failure_as_any_other(monkeypatch, ends):
    w = gb.world()
    with monkeypatch.context() as m:
        m.setattr(w.ex, "_moves_ready", lambda moves: (_ for _ in ()).throw(RuntimeError("no")))
        with pytest.raises(RuntimeError, match="^no$"):
            w.ex.grow(gb.HIGH)
    with monkeypatch.context() as m:
        m.setattr(w.ex.kv, "map", lambda tokens: 12)           # behind the record: the driver has no pages for the K/V
        with pytest.raises(ke.ElasticRefused, match="refused"):
            w.ex.grow(gb.HIGH)
    assert ends == [] and gb.wrong(w) == []
    w = gb.world()
    w.heat[:, : gb.SLOTS] = torch.arange(gb.SLOTS, 0, -1).numpy()    # the tail leaves, nobody moves: no place is written
    break_at(monkeypatch, w, "record")
    with pytest.raises(FormhpPublishBusy):
        w.ex.grow(gb.HIGH)
    assert ends == [] and gb.wrong(w) == []


def test_what_only_goes_with_a_grow_does_not_end_the_server(monkeypatch, ends):
    """The records read ahead for the experts a prompt's room sends away, and the counters: behind the table's record."""
    w = gb.world()
    monkeypatch.setattr(ke, "_form_prefetch", lambda ex, keys: (_ for _ in ()).throw(OSError("the disk")))
    with pytest.raises(OSError):
        by_room(monkeypatch, w)
    assert ends == [] and gb.wrong(w) == [] and len(w.pub) == 1
