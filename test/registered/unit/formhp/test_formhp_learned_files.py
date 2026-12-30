# SPDX-License-Identifier: Apache-2.0
"""What a server learns goes into two files of the state folder: what a prompt's window takes either way (layers/moe/formhp_stream_learn.Shelf, the policy behind it) and which experts the drafter asks for
(models/deepseek_v41_draft_experts). It starts and runs with any folder and any file: none at all, an empty folder, one that cannot be written, a file that is no file of ours, one that cannot be read. It begins without
what it cannot read, makes folder and file with the first write, says once what it cannot keep, and nothing raises."""
import contextlib
import json
import os
import random
import shutil
import stat
import tempfile
import threading
import time

import pytest
import torch

from flliper.srt.layers.moe import formhp_cold_stream as CS
from flliper.srt.layers.moe import formhp_stream_learn as SL
from flliper.srt.models import deepseek_v41_draft_experts as DE
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

MODEL = {"num_nextn_predict_layers": 3, "dspark_n_routed_experts": 128, "dspark_num_experts_per_tok": 3}
LINKS, RING = (20.45, 13.32), "peer:36,v100:16"
DEEP = "[" * 200_000                                                           # (the reader gives up with a RecursionError, or says it is no JSON)


class Policy:
    """The way of a prompt's windows: a start, a few measured passes, the file."""

    name = "formhp-stream-price.json"

    def __init__(self, model, monkeypatch):
        self.pol = CS.StreamAllPolicy(6144, emit=lambda line: None)
        monkeypatch.setattr(SL, "shelf_of", lambda boot: SL.Shelf("model/cards/cpu", LINKS, RING))
        self.said, self.shelf = SL.attach(self.pol, None, windows=True, waves=lambda r: False), self.pol.shelf

    def learn(self):
        for rows in (1000, 2000, 4000):
            for _ in range(3):
                self.pol.note_windows([(rows, kind, ms) for kind, ms in (("routed", 0.05 * rows), ("stream_all", 60.0)) for _ in range(4)], 0)

    def knows(self):
        return self.pol.windows.rows()

    odd = ({"windows": [[0, "routed", float("inf"), 5.0, 1], [0, "routed", 1e300, 5.0, 1], [float("inf"), "routed", 500, 5.0, 1], [0, "routed", 500, 5.0, float("inf")], [0], None, 7]}, {"windows": 5, "share": [1]})


class Drafter:
    """The drafter's experts: the same."""

    name = "ds41-draft-experts.json"

    def __init__(self, model, monkeypatch):
        monkeypatch.setattr(DE, "_CHOSEN", {}), monkeypatch.delenv(DE.ENV, raising=False)
        keep, self.said = DE.chosen(MODEL, str(model))
        self.shelf = DE.shelf(str(model))
        self.picks, self.count = DE.Picks(keep, 128, 3, [None] * 3, "cpu", self.shelf), torch.zeros((3, 128))

    def learn(self):
        for text in range(8):
            for _ in range(4):
                self.count[:, [text, text + 1, 60]] += 1280
                self.picks.learn(self.count.flatten().double().tolist(), text)

    def knows(self):
        return [[round(v, 1) for v in r] for r in self.picks.picks] if any(map(any, self.picks.picks)) else []

    odd = ({"picks": [[float("inf")] * 128] * 3}, {"picks": [[1e308] * 128] * 3}, {"picks": [[10 ** 400] * 128] * 3}, {"picks": [["a"] * 128] * 3}, {"picks": 5}, {"picks": [[1.0] * 64] * 3})


@pytest.fixture
def ours(tmp_path):
    """A folder that anybody can look into (pytest's own cannot be entered by others)."""
    d = tempfile.mkdtemp(prefix="learned-")
    os.chmod(d, 0o755)
    yield type(tmp_path)(d)
    shutil.rmtree(d, ignore_errors=True)


@pytest.fixture(params=[Policy, Drafter], ids=["windows", "drafter"])
def start(request, ours, monkeypatch):
    """``start(folder)`` = a server's start with that state folder. What it hands in is written when the test says so (:func:`learned`), not by a timer."""
    model = ours / "model"
    model.mkdir(), (model / "config.json").write_text(json.dumps({"text_config": MODEL})), (model / "model.safetensors.index.json").write_text("{}")

    def make(folder, by_hand=True):
        monkeypatch.setenv("FLLIPER_PDFLIP_EVIDENCE_DIR", str(folder))
        s = request.param(model, monkeypatch)
        assert s.shelf.path == str(folder / s.name)
        if by_hand:
            s.shelf.put = lambda what: setattr(s.shelf, "_next", what)
        return s

    make.kind = request.param
    return make


@contextlib.contextmanager
def nobody():
    """As a user who owns nothing here: for root no folder is closed."""
    if os.geteuid() != 0:
        yield
        return
    os.seteuid(65534)
    try:
        yield
    finally:
        os.seteuid(0)


@contextlib.contextmanager
def closed(folder):
    """Nobody can write into ``folder``: the system itself says no, nothing is patched."""
    mode = stat.S_IMODE(folder.stat().st_mode)
    os.chmod(folder, 0o555)
    try:
        with nobody():
            with pytest.raises(OSError):
                (folder / "x").write_text("")
            yield
    finally:
        os.chmod(folder, mode)


def lines(caplog, *words):
    return [r.getMessage() for r in caplog.records if r.levelname == "WARNING" and all(w in r.getMessage() for w in words)]


def learned(s):
    """This start learns something and writes it. -> did it reach the disk?"""
    s.learn()
    return s.shelf.write()


def test_no_folder_or_an_empty_one(start, tmp_path, caplog):
    for folder in (tmp_path / "none" / "of" / "these", tmp_path / "empty"):
        if folder.name == "empty":
            folder.mkdir()
        s = start(folder)
        assert not s.knows() and ("nothing learned yet" in s.said or "0 picks a block" in s.said) and folder.exists() == (folder.name == "empty")
        assert learned(s) and [p.name for p in folder.iterdir()] == [s.name] and stat.S_IMODE((folder / s.name).stat().st_mode) == 0o644
        assert s.knows() and start(folder).knows() == s.knows()                                    # (the next start begins there)
    assert not lines(caplog)                                                                       # nothing about it is odd


def test_a_folder_that_cannot_be_written(start, ours, caplog):
    folder = ours / "state"
    folder.mkdir()
    s = start(folder)
    with closed(folder):
        assert [learned(s) for _ in range(3)] == [False] * 3 and s.knows()                         # it learns for itself
    assert len(lines(caplog, s.name, "cannot be written", "the server goes on")) == 1 and not list(folder.iterdir())
    assert learned(s) and start(folder).knows() == s.knows()                                       # it can be written again: all of it goes there
    with closed(folder):
        again = start(folder)
        assert again.knows() == s.knows() and learned(again) is False                              # what lies there is read all the same
    assert len(lines(caplog, "cannot be written")) == 2 and [p.name for p in folder.iterdir()] == [s.name]


def test_a_folder_that_cannot_be_made(start, ours, caplog):
    """Its parent is closed, or a file stands in the way."""
    (ours / "file").write_text("x")
    for folder in (ours / "closed" / "state", ours / "file" / "state"):
        if folder.parent.name == "closed":
            folder.parent.mkdir()
        with closed(folder.parent) if folder.parent.is_dir() else contextlib.nullcontext():
            s = start(folder)
            assert not s.knows() and [learned(s), learned(s)] == [False, False] and s.knows()
        assert len(lines(caplog, str(folder), "cannot be written")) == 1
        caplog.clear()
    assert (ours / "file").read_text() == "x"


@pytest.mark.parametrize("broken", [b"", b"{", b'{"a": [1, 2', b"\xff\xfe\x00\x81 no text", b"[1, 2]", b"5", b"null", DEEP.encode()], ids=["empty", "half", "cut", "binary", "list", "number", "null", "deep"])
def test_a_file_that_is_none_of_ours(start, tmp_path, caplog, broken):
    (tmp_path / start.kind.name).write_bytes(broken)
    s = start(tmp_path)
    assert not s.knows() and lines(caplog, s.name, "written anew")
    assert learned(s) and start(tmp_path).knows() == s.knows() and s.knows() and [p.name for p in tmp_path.iterdir() if p.is_file()] == [s.name]


def test_an_entry_that_is_none_of_ours(start, tmp_path):
    """Another form of any part of it: nothing learned, nothing raised, and what this start learns is kept. Whoever else is in the file stays there."""
    first, others = start(tmp_path), {"another model": [{"links": [], "ring": "", "kept": 1}]}
    links, ring, path = first.shelf.links, first.shelf.ring, tmp_path / first.name
    bad = [{"links": ["a", None], "ring": ring}, {"links": 5, "ring": ring}, {"links": [1, 2, 3], "ring": ring, "t": "yesterday"}, {"links": [9], "ring": "", "t": float("nan")}, 7, None, "x"]
    for entry in (5, None, "x", {"a": 1}, [5], [{}], bad, *([{"links": links, "ring": ring, "t": 1, **odd}] for odd in first.odd)):
        path.write_text(json.dumps({first.shelf.key: entry, **others}))
        s = start(tmp_path)
        assert not s.knows(), entry
        assert learned(s) and s.knows() and start(tmp_path).knows() == s.knows(), entry
        assert json.loads(path.read_text())["another model"] == others["another model"]
    now = json.loads(path.read_text())
    path.write_text(json.dumps({**now, first.shelf.key: bad + now[first.shelf.key]}))              # (what nobody can read does not hide the entry behind it)
    assert start(tmp_path).knows() == s.knows()


def damaged(x, rng, odd=(None, "x", "", -1, 0, True, 1e300, 1e-300, float("inf"), -float("inf"), float("nan"), 10 ** 400, [], {}, [[]], {"a": 1})):
    """``x`` with one value somewhere in it replaced, taken out or put in twice."""
    if isinstance(x, (list, dict)) and x and rng.random() < 0.85:
        x = x.copy()
        k = rng.choice(list(x)) if isinstance(x, dict) else rng.randrange(len(x))
        if rng.random() < 0.1:
            del x[k]
        elif isinstance(x, list) and rng.random() < 0.1:
            x.insert(k, x[k])
        else:
            x[k] = damaged(x[k], rng)
        return x
    return rng.choice(odd)


def test_whatever_is_damaged_in_the_file(start, tmp_path):
    """A file as this server writes it, with one to three values anywhere in it damaged: every start begins, learns, and leaves a file the next one goes on from."""
    whole, path = start(tmp_path), tmp_path / start.kind.name
    assert learned(whole)
    text = json.loads(path.read_text())
    read = 0
    for seed in range(120):
        rng, now = random.Random(seed), text
        for _ in range(1 + seed % 3):
            now = damaged(now, rng)
        path.write_text(json.dumps(now))
        s = start(tmp_path)
        read += bool(s.knows())
        assert s.said and learned(s) and s.knows() and start(tmp_path).knows() == s.knows(), now
    assert 5 < read < 115                                                                          # (some damage leaves the rest of it readable, some does not)


def test_a_file_that_cannot_be_read_is_left_alone(start, ours, caplog):
    """Others' entries are in it: it is neither read nor written over, and both are said. The same with a folder of that name."""
    folder = ours / "state"
    folder.mkdir()
    path, text = folder / start.kind.name, json.dumps({"another model": [{"kept": 1}]})
    path.write_text(text)
    os.chmod(path, 0o000), os.chmod(folder, 0o777)
    with nobody():
        s = start(folder)
        assert not s.knows() and [learned(s), learned(s)] == [False, False]
    assert len(lines(caplog, "cannot be written")) == 1 and lines(caplog, "is not read") and list(folder.iterdir()) == [path]
    os.chmod(path, 0o644)
    assert path.read_text() == text
    path.unlink(), path.mkdir(), caplog.clear()
    s = start(folder)
    assert not s.knows() and [learned(s), learned(s)] == [False, False] and len(lines(caplog, "cannot be written")) == 1 and list(folder.iterdir()) == [path] and not list(path.iterdir())


def test_nobody_waits_for_the_file(start, tmp_path, monkeypatch):
    """What is learned is handed in and written by a thread a moment later."""
    monkeypatch.setattr(SL, "SAVE_S", 0.3)
    s = start(tmp_path / "state", by_hand=False)
    handed_in = s.shelf.put
    monkeypatch.setattr(s.shelf, "put", lambda what: (handed_in(what), taken.append(threading.current_thread()))), monkeypatch.setattr(s.shelf, "_load", lambda say=False, load=s.shelf._load: (writers.append(threading.current_thread()), load(say))[1])
    taken, writers = [], []
    s.learn()
    until = time.perf_counter() + 20.0
    while time.perf_counter() < until and not ((tmp_path / "state" / s.name).exists() and start(tmp_path / "state").knows() == s.knows()):
        time.sleep(0.05)
    assert start(tmp_path / "state").knows() == s.knows() and s.knows() and taken and writers and not set(taken) & set(writers)
