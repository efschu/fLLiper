# SPDX-License-Identifier: Apache-2.0
"""formhp-kvsync-1028: the steer guard counts the room below its own cap without a device -> host read. CPU only.

Review of 311500633 (formhp-kvsteer-1028): ``KvDown.guard`` (formhp_kv_down.py) takes its fast path on the free lists'
LENGTH; short of ``air`` it goes to ``_room_below`` -> ``free_below_pages``, which copies both free lists to the host
(``ids.detach().to("cpu")``) -- a device -> host sync on the scheduler thread, every round, in exactly the tight state after
agent load where the guard runs every round. Under the steer's own cap (``KvRowCap`` engaged at the wanted stage, its free
listener armed) no free id lies above the cap: the lists' length IS the room below, and the read returns the same number.

Pinned:
  * repro: the guard's slow path under its own cap reads no device list (before: one host copy per free list per round);
  * same verdict either way: the room running out still turns the steer off, named;
  * without an armed cap filter (an allocator without free listener, a cap above the wanted stage) the ids are read as before.
"""

from __future__ import annotations

import importlib.util
import logging
import os
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

from flliper.srt import formhp_kv_down as kd_mod  # noqa: E402
from flliper.srt import formhp_kv_elastic as ke  # noqa: E402
from flliper.srt.pdflip import d_seat_vram as V  # noqa: E402


def _sibling(name):
    spec = importlib.util.spec_from_file_location(f"_kvs_{name}", Path(__file__).with_name(f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


KS = _sibling("test_formhp_kvsteer_1028")
KD = KS.KD


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    ke.set_boot_tokens(None)
    ke.install(None)
    monkeypatch.setenv("FLLIPER_FORMHP_KV_DOWN_EVERY_S", "0")
    # 4541d6c3f (29.10. KV-Start 4096): the demand air shrinks an idle machine to the first stage; this file pins the static air of 26.10.
    monkeypatch.setenv("FLLIPER_FORMHP_KV_AIR_DEMAND", "0")
    yield
    ke.set_boot_tokens(None)
    ke.install(None)


def _armed_cap(monkeypatch, caps, subscribed=True):
    """The production cap's state on the fake allocator: ``KvRowCap`` engaged at the cap's pages, free listener armed."""
    def engage(alloc, tokens, page):
        caps.append(tokens)
        alloc._pdflip_kv_stage_cap = SimpleNamespace(engaged=True, _subscribed=subscribed, cap=int(tokens) // max(1, int(page)))
        return tokens

    monkeypatch.setattr(V, "_engage_kv_cap", engage)


def _count_reads(monkeypatch):
    n = [0]
    real = kd_mod.free_below_pages

    def counted(alloc, limit_page):
        n[0] += 1
        return real(alloc, limit_page)

    monkeypatch.setattr(kd_mod, "free_below_pages", counted)
    return n


def _steered_then_starved(monkeypatch, caplog, subscribed=True):
    w, t, caps, alloc, tree, s, a, b = KS._blocked(monkeypatch, a_locked=True)
    _armed_cap(monkeypatch, caps, subscribed=subscribed)
    alloc.taken = set(range(2001, KS.TOP + 1)) - alloc.live  # under the cap the free list holds only ids below 2000
    KD._finish_and_idle(s, t, w)
    assert caps[-1] == 2000
    reads = _count_reads(monkeypatch)
    kd = s._formhp_mem_sched._formhp_kv_down
    reads.append(dict(kd.counters))  # the first steer read the ids (cap still at the mapped stage): that one stays a read
    alloc.taken = set(range(1, KS.TOP + 1))  # the decode rounds took the room below; A is locked: nothing to demote there
    with caplog.at_level(logging.INFO):
        ke.scheduler_tick(s)
    return caps, reads, s


def test_repro_review_the_guard_reads_no_device_list_under_its_own_cap(monkeypatch, caplog):
    caps, reads, s = _steered_then_starved(monkeypatch, caplog)
    assert reads[0] == 0, "the guard copied the free lists to the host under its own cap (a device sync per round)"
    kd = s._formhp_mem_sched._formhp_kv_down
    before = reads[1]
    assert kd.counters["room_len"] > before["room_len"] and kd.counters["room_read"] == before["room_read"]


def test_same_verdict_the_room_running_out_still_turns_the_steer_off(monkeypatch, caplog):
    caps, _reads, s = _steered_then_starved(monkeypatch, caplog)
    assert caps[-1] == 4000
    assert any("steer off 4000->2000" in r.getMessage() for r in caplog.records)
    assert s._formhp_mem_sched._formhp_kv_down.steer is None


def test_without_a_free_listener_the_ids_are_read_as_before(monkeypatch, caplog):
    caps, reads, s = _steered_then_starved(monkeypatch, caplog, subscribed=False)
    assert reads[0] >= 1  # a freed id above the cap may sit in the list: only the read knows the room below
    assert caps[-1] == 4000


def test_a_cap_above_the_wanted_stage_is_no_proof():
    alloc = SimpleNamespace(_pdflip_kv_stage_cap=SimpleNamespace(engaged=True, _subscribed=True, cap=4000))
    assert not kd_mod._capped_at(alloc, 2000)
    alloc._pdflip_kv_stage_cap.cap = 2000
    assert kd_mod._capped_at(alloc, 2000)
    alloc._pdflip_kv_stage_cap.engaged = False
    assert not kd_mod._capped_at(alloc, 2000)
    assert not kd_mod._capped_at(SimpleNamespace(), 2000)
