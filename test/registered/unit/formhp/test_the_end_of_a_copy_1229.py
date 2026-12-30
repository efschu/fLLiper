# SPDX-License-Identifier: Apache-2.0
"""The end of a job of the room's RAM copy (formhp_room_copy): it is said when nobody writes a row any more, and not when the checkpoint's files are put away. CPU only.

Whoever changes the arena stops the copy and waits for its end, two seconds at the most. An expert takes 10 to 50 ms. Behind the last one the job looked through the checkpoint's 296 000 names once for every layer it had touched and put
that layer's files out of the page cache, three to four seconds for 48 of them, and only then said that it had ended: the scheduler thread stood for the two seconds behind every long prompt, and the change was refused all the same."""
from __future__ import annotations

import json
import os
import sys
import threading
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pytest

import test_formhp_roomcopy_1030 as RC
from flliper.srt import formhp_construct as FC
from flliper.srt import formhp_kv_elastic as KE
from flliper.srt import formhp_room_copy as rcm
from flliper.srt.layers.moe import formhp_cpu_nvfp4 as NV
from flliper.test.ci.ci_register import register_cpu_ci
from test_formhp_roomcopy_1030 import _env  # noqa: F401 (the autouse fixture)

register_cpu_ci(est_time=15, suite="base-a-test-cpu")


class Slow(RC.FakeSource):
    """Its files are put away when the test says so."""

    def __init__(self, fails=False, **kw):
        super().__init__(**kw)
        self.away, self.at_it, self.fails = threading.Event(), threading.Event(), fails

    def flush(self):
        self.flushes += 1
        self.at_it.set()
        assert self.away.wait(20.0)
        if self.fails:
            raise OSError("no such file any more")
        return "put away"


@pytest.fixture
def slow():
    made = []

    def make(**kw):
        made.append(Slow(**kw))
        return made[-1]

    yield make
    for s in made:
        s.away.set()
        if s.block is not None:
            s.block.set()


def _next_job(w):
    """The band has an expert without a copy again: its copy is gone."""
    l = next(l for l in range(w.L) if RC._copies(w.ex, l))
    e, r = next(iter(RC._copies(w.ex, l).items()))
    del w.ex.holder[l][r]
    w.n_commits[0] += 1
    w.t["now"] += rcm.SCAN_S + rcm.SCAN_MIN_S + 0.1
    return l, e


def test_whoever_waits_for_the_end_does_not_wait_for_the_files(slow, caplog):
    w = RC._world(background=True, source=slow())
    assert w.rc.pump() == "started" and w.src.at_it.wait(5.0)
    items = list(w.rc.job["items"])
    assert w.ex.ahead_stop("shrink") is None, "the arena may be changed"
    assert not w.src.away.is_set() and w.rc.job is None and w.rc.reserved == {}
    for l, e, r in items:
        assert w.ex.holder[l][r] == e and w.store.cpu[l][r].v == float(e), "every copy is complete, and belongs to its expert"
    assert sorted(w.store.adopted) == sorted((l, r) for l, _e, r in items)


def test_the_next_copy_begins_and_ends_beside_it(slow):
    w = RC._world(background=True, source=slow())
    assert w.rc.pump() == "started" and w.src.at_it.wait(5.0) and w.rc.stop() is None
    l, e = _next_job(w)
    assert w.rc.pump() == "started" and w.rc.job["finished"].wait(5.0)
    assert [(a, b) for a, b, _r in w.rc.job["items"]] == [(l, e)] and w.rc.stop() is None and e in RC._copies(w.ex, l)
    assert not w.src.away.is_set()


def test_what_goes_wrong_behind_the_end_is_named_and_stops_nothing(slow, caplog):
    w = RC._world(background=True, source=slow(fails=True))
    assert w.rc.pump() == "started" and w.src.at_it.wait(5.0) and w.rc.stop() is None
    w.src.away.set()
    for _ in range(2):
        l, e = _next_job(w)
        assert w.rc.pump() == "started"
        w.rc.job["thread"].join(5.0)
        assert w.rc.stop() is None and e in RC._copies(w.ex, l) and w.rc.alive() and not w.rc.broken
    said = [r.getMessage() for r in caplog.records if "END experts=" in r.getMessage()]
    assert len(said) == 3 and all("FAILED: OSError: no such file any more" in m for m in said)


def test_an_expert_under_way_is_no_copy_and_its_row_is_nobodys_until_the_end(slow):
    """The stop comes while an expert is being read. Until he is through nobody may have his row; then he counts, whoever had not begun does not, and their rows are free."""
    w = RC._world(background=True, source=slow(block=threading.Event()))
    assert w.rc.pump() == "started" and w.src.entered.wait(5.0)
    job = w.rc.job
    (l0, e0, r0), rest = job["items"][0], job["items"][1:]
    assert w.rc.stop_nowait() and not job["finished"].is_set(), "not before he is through"
    assert w.rc.coming() == set() and r0 in w.rc.claimed()[l0] and all(r in w.rc.claimed()[l] for l, _e, r in rest) and not w.store.adopted
    said = []
    waits = threading.Thread(target=lambda: said.append(w.rc.stop()), daemon=True)
    waits.start()
    waits.join(0.3)
    assert waits.is_alive() and not said and w.rc.job is job, "whoever changes the arena waits for him"
    w.src.block.set()
    waits.join(5.0)
    assert said == [None] and not w.src.away.is_set()
    assert w.store.adopted == [(l0, r0)] and w.ex.holder[l0][r0] == e0 and w.store.cpu[l0][r0].v == float(e0)
    assert w.rc.claimed() == {} and all(w.ex.holder[l].get(r) is None for l, _e, r in rest)


def test_both_times_stand_in_the_log(slow, caplog):
    w = RC._world(background=True, source=slow(block=threading.Event()))
    caplog.set_level("INFO")
    assert w.rc.pump() == "started" and w.src.entered.wait(5.0)
    thread = w.rc.job["thread"]
    w.rc.stop_nowait()
    w.src.block.set(), w.src.away.set()
    thread.join(5.0)
    (line,) = [r.getMessage() for r in caplog.records if "END experts=" in r.getMessage()]
    f = dict(x.split("=", 1) for x in line.split("(")[0].split() if "=" in x)
    assert float(f["stop_to_end_ms"]) >= 0 and float(f["put_away_ms"]) >= 0 and f"experts=1 of {len(w.rc.job['items'])}" in line and "(put away)" in line


# ---- what is put away
class Files:
    def __init__(self, meanwhile=lambda: None):
        self.done, self.written, self.meanwhile = [], [], meanwhile

    def layer_done(self, l):
        self.done.append(l)
        self.meanwhile()

    def write_index(self, l, ix):
        self.written.append(l)
        self.meanwhile()


@pytest.mark.parametrize("room", [True, False])
def test_the_checkpoints_files_leave_the_page_cache_under_pressure_only(monkeypatch, room):
    files, src = Files(), None
    src = rcm.RowSource(files, files, write_through=False)
    keep = [room]
    monkeypatch.setattr(rcm, "cache_keep", lambda now=None: keep[0])
    src._ckpt_layers |= {3, 1}
    said = src.flush()
    assert files.done == ([] if room else [1, 3]) and ("2 layer(s) stay in the page cache" if room else "2 layer(s) left the page cache") in said
    src._ckpt_layers.add(2)
    keep[0] = False
    src.flush()
    assert files.done == ([1, 2, 3] if room else [1, 3, 2]), "what stayed goes when it gets tight, each once"
    src.flush()
    assert len(files.done) == 3


def test_what_the_next_job_notes_meanwhile_is_not_lost(monkeypatch):
    monkeypatch.setattr(rcm, "cache_keep", lambda now=None: False)
    files = Files()
    src = rcm.RowSource(files, files, write_through=False)
    src._idx = {l: np.zeros((2, 5)) for l in range(9)}

    def meanwhile():
        if len(files.done) + len(files.written) <= 2:
            with src._lock:                                              # (the other thread's copies)
                src._ckpt_layers.add(7)
                src._dirty.add(8)

    files.meanwhile = meanwhile
    src._ckpt_layers, src._dirty = {1}, {2}
    src.flush()
    assert files.done == [1] and files.written == [2] and src._ckpt_layers == {7} and src._dirty == {8}
    src.flush()
    assert files.done == [1, 7] and files.written == [2, 8] and not src._ckpt_layers and not src._dirty


# ---- which files those are
def _checkpoint(tmp_path, layers=48, shard_of=lambda l, e: f"part-{(l * 4 + e) // 3}.safetensors"):
    names = {f"model.language_model.layers.{l}.mlp.experts.{e}.{p}_proj.weight": shard_of(l, e) for l in range(layers) for e in range(4) for p in ("gate", "up", "down")}
    names |= {f"model.language_model.layers.{l}.self_attn.q_proj.weight": "rest.safetensors" for l in range(layers)}
    names |= {f"draft.layers.{l}.mlp.experts.0.up_proj.weight": "draft.safetensors" for l in range(layers)}
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": names}))
    for s in set(names.values()):
        (tmp_path / s).write_bytes(b"x")
    return names


def test_a_layers_files_are_looked_up_once_for_all_layers(tmp_path, monkeypatch):
    names, passes, given = _checkpoint(tmp_path), [], []

    class Names(dict):
        def items(self):
            passes.append(1)
            return super().items()

    real = NV.checkpoint_weight_map
    monkeypatch.setattr(NV, "checkpoint_weight_map", lambda d: Names(real(d)))
    monkeypatch.setattr(os, "posix_fadvise", lambda fd, off, n, what: given.append((os.path.basename(os.readlink(f"/proc/self/fd/{fd}")), what)))
    src = FC.CheckpointExpertSource(str(tmp_path), fmt=types.SimpleNamespace(ops=types.SimpleNamespace()))
    for _ in range(2):
        for l in range(48):
            given.clear()
            src.layer_done(l)
            want = {s for n, s in names.items() if f".layers.{l}.mlp.experts." in n and n.startswith("model.language_model.")}
            assert {s for s, _w in given} == want and len(given) == len(want) and all(w == os.POSIX_FADV_DONTNEED for _s, w in given)
    assert passes == [1]
    given.clear()
    src.layer_done(99)
    assert given == [], "a layer without experts"


def test_another_index_is_looked_through_anew(tmp_path):
    _checkpoint(tmp_path, layers=2)
    a = NV.checkpoint_expert_shards(str(tmp_path), 1)
    _checkpoint(tmp_path, layers=3, shard_of=lambda l, e: f"other-{l}.safetensors")
    os.utime(tmp_path / "model.safetensors.index.json", ns=(1, 1))
    assert a and NV.checkpoint_expert_shards(str(tmp_path), 1) == ("other-1.safetensors",) and NV.checkpoint_expert_shards(str(tmp_path), 2) == ("other-2.safetensors",)
    assert KE.AHEAD_JOIN_S == 2.0
