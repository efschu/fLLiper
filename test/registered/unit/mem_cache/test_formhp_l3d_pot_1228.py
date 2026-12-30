# SPDX-License-Identifier: Apache-2.0
"""FORMHP-L3D, one pot for the conversations of several models: what has not been used for the longest time goes first, whichever model it is of, and what is left of any of them can be gone on from.

Several models take turns, each with a folder of its own in one; the tree, the jobs of the write thread and the read are the real ones (the stand-ins of test_formhp_l3d_1221), the clock is the test's. CPU only."""
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(__file__)

import gc
import importlib.util
import json
import os
import random
import shutil
import threading
from array import array
from pathlib import Path

import pytest
import torch

from flliper.srt import formhp_l3d as L3
from flliper.srt import formhp_l3d_pot as POT
from flliper.srt import formhp_pool_rebuild as RB
from flliper.srt.mem_cache.storage.file import l3d_native as nat
from test_formhp_l3d_1221 import P, _no_tier_left_behind, _Server  # noqa: F401 -- (the fixture)
from test_formhp_l3d_sections_1228 import DAY, HOUR, Clock, Ended, Fuse, anchors_on_disk, comes_back, nothing_is_broken, on_disk, talk, tokens_of

MODELS = ("ada", "bob", "eve")


class Rig:
    """One folder, a store in it for each model, one model at a time. ``texts``: what each has said."""

    def __init__(self, monkeypatch, clock, parent):
        self.mp, self.clock, self.parent, self.s, self.model, self.texts = monkeypatch, clock, parent, None, None, {m: [] for m in MODELS}
        identity = L3.L3D._identity
        monkeypatch.setattr(L3.L3D, "_identity", lambda l3, sched: {**identity(l3, sched), "model_path": f"/models/{self.model}", "weights_fp": self.model})

    def root(self, model):
        return self.parent / model

    def stop(self):
        if self.s is not None and self.s.l3.store.held is not None:
            self.s.l3.store.held.close()
        self.s = None

    def start(self, model):
        self.stop()
        RB.reset_for_tests()
        self.model = model
        self.s = _Server(self.mp, self.root(model))
        self.s.root = self.root(model)
        return self.s

    def say(self, seed, n=200, after=60, model=None):
        """The model that runs (or this one, started for it) has a conversation, so many seconds later. -> its text"""
        if model is not None and model != self.model:
            self.start(model)
        self.clock.now += after
        text = talk(self.s, f"{self.model}{seed}", tokens_of(seed, n))
        self.texts[self.model].append(text)
        return text

    def files(self):
        """{(model, name): (time, bytes)} of all stores"""
        out = {}
        for m in MODELS:
            if self.root(m).is_dir():
                for group in on_disk(self.root(m)):
                    out.update({(m, e.name): (e.stat().st_mtime_ns, e.stat().st_size) for e in group.values()})
        return out

    def bytes(self):
        return sum(b for _w, b in self.files().values())

    def limit(self, n):
        self.mp.setenv(POT.ENV_GB, repr(n / 1e9))

    def whole(self):
        for m in MODELS:
            if self.root(m).is_dir():
                nothing_is_broken(self.root(m), self.texts[m])

    def back(self, model, text):
        """How deep the model's next start finds a conversation."""
        self.stop()
        self.model = model
        got = comes_back(self.mp, self.root(model), text)
        L3._L3D.store.held.close()
        self.model = None
        return got


@pytest.fixture
def rig(monkeypatch, tmp_path):
    clock = Clock(monkeypatch)
    monkeypatch.setattr(POT, "time", clock)
    (tmp_path / "l3").mkdir()
    r = Rig(monkeypatch, clock, tmp_path / "l3")
    yield r
    r.stop()
    RB.reset_for_tests()
    gc.collect()


def one_less(rig):
    """As little as possible has to go. -> {(model, name)} of what went"""
    was = rig.files()
    rig.limit(rig.bytes() - 1)
    rig.s.l3.pot = None
    rig.s.l3._evict()
    return set(was) - set(rig.files())


# ------------------------------------------------------------------------------------------------------------------------------------------- the order
def test_the_oldest_goes_first_whichever_model_it_is_of(rig):
    a1 = rig.say(1, model="ada")
    b1 = rig.say(2, model="bob")
    a2 = rig.say(3, model="ada")
    e1 = rig.say(4, model="eve")                                          # (this one runs)
    left = [tuple(len(anchors_on_disk(rig.root(m), t)) for m, t in (("ada", a1), ("bob", b1), ("ada", a2), ("eve", e1)))]
    while sum(left[-1]):
        was = rig.files()
        gone = one_less(rig)
        assert gone and max(was[x][0] for x in gone) < min((w for w, _b in rig.files().values()), default=1 << 62), "nobody keeps an older file than one that went"
        rig.whole()
        left.append(tuple(len(anchors_on_disk(rig.root(m), t)) for m, t in (("ada", a1), ("bob", b1), ("ada", a2), ("eve", e1))))
    first = [next(i for i, n in enumerate(left) if n[k] == 0) for k in range(4)]
    assert first == sorted(first) and len(set(first)) == 4, "one conversation behind the other, by their age"


def test_what_is_left_of_a_resting_model_s_conversation_can_be_gone_on_from(rig):
    a1 = rig.say(1, model="ada")
    rig.say(2, model="bob")
    depths = anchors_on_disk(rig.root("ada"), a1)
    one_less(rig)
    left = anchors_on_disk(rig.root("ada"), a1)
    assert 0 < len(left) < len(depths) and left == depths[: len(left)]
    assert rig.back("ada", a1) == left[-1]


def test_files_no_build_reads_any_more_go_before_everything_else(rig):
    a1 = rig.say(1, model="ada")
    page, old = next(iter(on_disk(rig.root("ada"))[0].values())), []
    for i in range(1, 61):                                                # (of a build before: nobody reads them, and they are younger than all the others)
        path = rig.root("ada") / "kv" / "00" / f"{i:016x}{L3.OLD_PAGE_EXT}"
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(page.read_bytes())
        os.utime(path, ns=(rig.clock.now * 10**9 + 5 * DAY * 10**9 + i,) * 2)
        old.append(path)
    b1 = rig.say(2, after=6 * DAY, model="bob")
    was, n = rig.files(), 60
    for _ in range(3):
        rig.limit(rig.bytes() + n * page.stat().st_size - 1)
        rig.s.l3.pot = None
        rig.s.l3._evict()
        there = [p.exists() for p in old]
        assert rig.files() == was and sum(there) < n and there == sorted(there), "the oldest of them first, and nothing else"
        n = sum(there)
    assert rig.back("bob", b1) and rig.back("ada", a1)


def test_states_go_out_of_the_middle_of_all_models_conversations_before_a_section_falls(rig):
    texts = [rig.say(1, 330, model="ada"), rig.say(2, 330, model="bob")]
    for m, t in zip(("ada", "bob"), texts):                               # (more states than the first and the last three)
        rig.start(m)
        for d in (100, 140, 180, 220, 260, 300):
            rig.s.l3._persist(L3.PersistJob("r", array("q", t), None, [torch.arange(len(t))], d, [(d, torch.tensor([1]))], [], []))
        rig.s.l3._persist(L3.PersistJob("r", array("q", t), None, [torch.arange(len(t))], len(t), [(len(t), torch.tensor([1]))], [], []))
    rig.start("eve")
    rig.clock.now += DAY
    before = [anchors_on_disk(rig.root(m), t) for m, t in zip(("ada", "bob"), texts)]
    pages = {x for x in rig.files() if x[1].endswith(L3.PAGE_EXT)}
    n = 0
    while True:
        gone = one_less(rig)
        if any(x[1].endswith(L3.PAGE_EXT) for x in gone):
            break
        assert gone and pages <= set(rig.files())
        rig.whole()
        n += 1
    after = [anchors_on_disk(rig.root(m), t) for m, t in zip(("ada", "bob"), texts)]
    assert n >= 2 and all(b[0] == a[0] and len(a) <= len(b) - 2 for b, a in zip(before, after))


# ------------------------------------------------------------------------------------------------------------------------------------- who may touch what
def test_without_the_switch_each_store_has_its_own_limit(rig):
    rig.say(1, model="ada")
    rig.say(2, model="bob")
    was = {x for x in rig.files() if x[0] == "ada"}
    rig.s.l3.store.budget = 1
    rig.s.l3._evict()
    assert rig.s.l3.pot is None and set(rig.files()) == was


def test_the_store_of_a_server_that_runs_is_not_touched(rig):
    rig.say(1, model="ada")
    ada, rig.s = rig.s, None                                              # (it goes on running)
    b1 = rig.say(2, model="bob")
    was = {x for x in rig.files() if x[0] == "ada"}
    for _ in range(3):
        assert {m for m, _n in one_less(rig)} == {"bob"}
    assert was <= set(rig.files()) and rig.s.l3.pot.beside[str(rig.root("ada"))][1] == "its server runs"
    ada.l3.store.held.close()
    assert {m for m, _n in one_less(rig)} == {"ada"} and b1


def test_a_server_that_starts_waits_for_whoever_makes_room_in_its_store(rig):
    rig.say(1, model="ada")
    rig.stop()
    f, got = POT.alone(str(rig.root("ada"))), []
    t = threading.Thread(target=lambda: got.append(L3.hold(str(rig.root("ada")))), daemon=True)
    t.start()
    t.join(0.2)
    assert f is not None and t.is_alive() and POT.alone(str(rig.root("ada"))) is None
    f.close()
    t.join(10)
    assert got[0][0] is not None and POT.alone(str(rig.root("ada"))) is None
    got[0][0].close()


@pytest.mark.parametrize("what", [POT.ASIDE, POT.KIND, POT.UNSEEN, "revoked"])
def test_other_stores_count_and_stay_as_they_are(rig, caplog, what):
    rig.say(1, model="ada")
    rig.stop()
    other = rig.parent / {POT.ASIDE: "ada.replaced-1766000000", "revoked": "ada.revoked", POT.KIND: "conversations", POT.UNSEEN: "ada"}[what]
    what = POT.ASIDE if what == "revoked" else what
    if what != POT.UNSEEN:
        os.rename(rig.root("ada"), other)
    else:                                                                 # (written by a server of an older build, which may be running)
        os.unlink(other / L3.HELD)
    if what == POT.KIND:                                                  # (the file backend's: other files, and its identity says nothing of pages and states)
        have, n = json.loads((other / "L3_IDENTITY.json").read_text()), nat.bytes_below(str(other))[0]
        del have["l3d"]
        (other / "L3_IDENTITY.json").write_text(json.dumps(have))
        shutil.rmtree(other / "kv"), shutil.rmtree(other / "st")
        (other / "0a").mkdir()
        (other / "0a" / ("0a" * 32 + ".bin")).write_bytes(b"x" * n)
    there = {(e.name, e.stat().st_mtime_ns) for e in other.rglob("*") if e.is_file()}
    size = nat.bytes_below(str(other))[0]
    assert size == sum(e.stat().st_size for e in other.rglob("*") if e.is_file()) > 0
    b1 = rig.say(2, model="bob")
    b2 = rig.say(3, model="bob")
    bob = lambda: sum(x for (m, _n), (_w, x) in rig.files().items() if m == "bob")  # noqa: E731
    mine = bob()
    rig.limit(size + mine - 1)
    rig.s.l3._evict()
    assert there == {(e.name, e.stat().st_mtime_ns) for e in other.rglob("*") if e.is_file()} and rig.s.l3.pot.beside == {str(other): (size, what)}
    assert 0 < bob() < mine and len(anchors_on_disk(rig.root("bob"), b2)) >= len(anchors_on_disk(rig.root("bob"), b1))
    assert not [r for r in caplog.records if "have to go for that" in r.getMessage()]
    rig.limit(size)                                                       # (it alone fills the pot: nothing is left for the others, and the log says so. RED before: they had a tenth of it all the same, and the pot was larger than it may be)
    rig.s.l3.pot = None
    rig.s.l3._evict()
    assert rig.s.l3.store.budget == 0 == bob() and [r for r in caplog.records if "have to go for that" in r.getMessage()]
    rig.say(4)
    assert bob() == 0 and there == {(e.name, e.stat().st_mtime_ns) for e in other.rglob("*") if e.is_file()}


def test_a_folder_with_nothing_of_a_store_in_it_is_none(rig, monkeypatch, caplog):
    """The pot may be a folder with other things in it: nobody's conversations go for the sake of a model's weights. They are named, with their size."""
    b1 = rig.say(1, model="bob")
    (rig.parent / "weights").mkdir()
    (rig.parent / "weights" / "model.safetensors").write_bytes(b"")
    os.truncate(rig.parent / "weights" / "model.safetensors", 4 * 10**9)
    looked, below = [], nat.bytes_below
    monkeypatch.setattr(nat, "bytes_below", lambda path, stop=None: looked.append(path) or below(path, stop))
    depths = anchors_on_disk(rig.root("bob"), b1)
    # Behind every answer the store keeps some room free, so that the next one can be written at once: a limit that is just what lies there would make something go, and for that reason, not for the weights
    rig.limit(2 * rig.bytes())
    rig.s.l3._evict()
    for _ in range(2):
        rig.s.l3.pot.look()
    assert anchors_on_disk(rig.root("bob"), b1) == depths and rig.s.l3.pot.beside == {} and looked == [str(rig.parent / "weights")], "it is counted once"
    assert len([r for r in caplog.records if "not counted and not touched: weights 4.0 GB" in r.getMessage()]) == 1


@pytest.mark.parametrize("left", ["pages and states", "pages alone", "states of no kind anybody knows"])
def test_a_store_whose_identity_is_lost_still_counts(rig, left):
    """Its files say what it is, so it takes part like any other: no server can go on with it, and somebody has to make the room. Where they do not say it, it counts and stays."""
    a1 = rig.say(1, model="ada")
    rig.stop()
    ada = rig.root("ada")
    (ada / "L3_IDENTITY.json").write_text('{"model_pa')
    if left != "pages and states":
        for f in (ada / "st").iterdir():
            f.unlink() if left == "pages alone" else f.write_bytes(b"x" * f.stat().st_size)
    size = nat.bytes_below(str(ada))[0]
    b1 = rig.say(2, model="bob")
    was = rig.files()
    rig.limit(size + sum(b for (m, _n), (_w, b) in was.items() if m == "bob") - 1)
    rig.s.l3._evict()
    gone = {m for m, _n in set(was) - set(rig.files())}
    if left == "pages and states":
        assert gone == {"ada"} and 0 < len(anchors_on_disk(ada, a1)) and rig.s.l3.pot.beside[str(ada)][1] == ""
        rig.whole()
    else:
        assert gone == {"bob"} and rig.s.l3.pot.beside == {str(ada): (size, POT.KIND)} and b1


def test_a_store_of_an_older_build_takes_part_once_a_server_has_opened_it(rig):
    rig.say(1, model="ada")
    rig.stop()
    os.unlink(rig.root("ada") / L3.HELD)
    rig.say(2, model="bob")
    assert {m for m, _n in one_less(rig)} == {"bob"}
    rig.start("ada")
    rig.start("bob")
    assert {m for m, _n in one_less(rig)} == {"ada"}


def test_stores_of_builds_before_let_in_by_the_command_give_the_oldest_from_the_first_start_on(rig, monkeypatch, tmp_path, caplog):
    """Three stores no server has said to hold, one of them without its identity, together over the limit, and only one model starts. By itself it would have to make all the room among its own conversations. With
    scripts/serve/join_pot.py called once before, what goes is the oldest of all three."""
    a1, b1, e1, a2, b2, e2 = (rig.say(i, model=m) for i, m in enumerate(("ada", "bob", "eve") * 2))
    rig.stop()
    for m in MODELS:
        os.unlink(rig.root(m) / L3.HELD)
    (rig.root("bob") / "L3_IDENTITY.json").write_bytes(b"\0" * 40)
    was = rig.files()
    rig.limit(rig.bytes() // 2)
    rig.start("eve")
    pot = POT.Pot(rig.s.l3.store)
    pot.look()
    assert {why for _b, why in pot.beside.values()} == {POT.UNSEEN} and rig.s.l3.store.budget < sum(b for (m, _n), (_w, b) in was.items() if m == "eve")
    assert [r for r in caplog.records if "scripts/serve/join_pot.py" in r.getMessage()]
    rig.stop()
    os.unlink(rig.root("eve") / L3.HELD)

    join = _command(monkeypatch, tmp_path)
    assert join([str(rig.parent)]) == 0 and not list(rig.parent.rglob(L3.HELD))
    assert join(["--join", str(rig.parent)]) == 0 and len(list(rig.parent.rglob(L3.HELD))) == 3 and rig.files() == was
    rig.start("eve")
    rig.s.l3._evict()
    left = rig.files()
    assert rig.bytes() <= sum(b for _w, b in was.values()) // 2 and max(was[x][0] for x in set(was) - set(left)) < min(w for w, _b in left.values())
    assert not any(anchors_on_disk(rig.root(m), t) for m, t in (("ada", a1), ("bob", b1), ("eve", e1))) and all(anchors_on_disk(rig.root(m), t) for m, t in (("bob", b2), ("eve", e2))) and a2
    rig.whole()


def _command(monkeypatch, tmp_path):
    spec = importlib.util.spec_from_file_location("join_pot", Path(__file__).resolve().parents[4] / "scripts/serve/join_pot.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    (tmp_path / "proc/2").mkdir(parents=True)                             # (a host nothing runs on)
    (tmp_path / "proc/2/comm").write_text("kthreadd\n")
    (tmp_path / "proc/2/cmdline").write_text("")
    monkeypatch.setattr(m, "PROC", str(tmp_path / "proc"))
    monkeypatch.setattr(m, "MOMENT_S", -(1 << 62))
    return m.main


def test_while_another_server_makes_room_nobody_else_does(rig):
    rig.say(1, model="ada")
    rig.say(2, model="bob")
    f = POT.alone(str(rig.root("ada")))
    assert f is not None and not one_less(rig) and rig.s.l3.pot.beside[str(rig.root("ada"))][1] == POT.CLEARED
    f.close()
    was = rig.files()
    rig.s.l3._evict()                                                     # (the next turn looks again)
    assert {m for m, _n in set(was) - set(rig.files())} == {"ada"}


def test_what_is_used_while_somebody_makes_room_stays(rig, monkeypatch):
    a1 = rig.say(1, model="ada")
    rig.say(2, model="bob")
    visit = POT.Pot._visit

    def then(pot, path):
        st = visit(pot, path)
        rig.clock.now += 1
        for group in on_disk(rig.root("ada")):                            # (a server of an older build, which holds nothing, has just read it)
            for e in group.values():
                os.utime(e.path, ns=(rig.clock.now * 10**9,) * 2)
        return st

    monkeypatch.setattr(POT.Pot, "_visit", then)
    was = anchors_on_disk(rig.root("ada"), a1)
    assert not {x for x in one_less(rig) if x[0] == "ada"} and anchors_on_disk(rig.root("ada"), a1) == was


def test_a_server_that_ends_makes_no_room_and_the_next_start_does(rig):
    rig.say(1, model="ada")
    rig.say(2, model="bob")
    was = rig.files()
    rig.limit(rig.bytes() - 1)
    rig.s.l3._l3wb_stop.set()
    rig.s.l3._evict()
    assert rig.files() == was
    rig.start("bob")
    rig.s.l3._evict()
    assert {m for m, _n in set(was) - set(rig.files())} == {"ada"}


@pytest.mark.parametrize("where", ["look", "visit", "steps", "sections", "unlink"])
def test_the_end_of_a_server_comes_before_the_room(rig, monkeypatch, where):
    """It comes while the folders are counted, while another store is looked through, between the steps, or between two files that go: nothing begins any more, what is left everywhere is whole, and the next start makes the room.

    What the own store has to give has left its index by then (``sections``: states out of the middle; ``unlink``: whole sections, too), and goes from the disk all the same. The last writes come behind this, and how much of them fits is reckoned by the
    index: files it does not know would come on top, and the pot be larger than it may be (test_formhp_l3d_limit_1230: the end comes while room is made for the last writes). MUTANT: they stay."""
    rig.say(1, 330, model="ada")
    rig.say(2, 330, model="bob")
    rig.clock.now += DAY
    stop, was, unused = rig.s.l3._l3wb_stop, rig.files(), nat.unlink_unused

    def one_goes(paths, since, at):
        b, status = unused(paths[:1], since)
        stop.set()
        more, rest = unused(paths[1:], since, at)
        assert more == 0 and set(rest) == {3} and all(os.path.exists(p) for p in paths[1:])
        return b, status + rest

    with monkeypatch.context() as mp:
        if where == "unlink":
            mp.setattr(nat, "unlink_unused", one_goes)
        else:
            of, name = {"look": (nat, "bytes_below"), "visit": (L3.Store, "take_stock"), "steps": (L3.Store, "_thin"), "sections": (L3.Store, "ages")}[where]
            real = getattr(of, name)
            mp.setattr(of, name, lambda *a, **k: (stop.set(), real(*a, **k))[1])
        rig.limit(rig.bytes() // 3)
        rig.s.l3._evict()
    gone = set(was) - set(rig.files())
    own = {x for x in gone if x[0] == "bob"}
    assert stop.is_set() and len(gone - own) == (1 if where == "unlink" else 0) and bool(own) == (where in ("sections", "unlink"))
    assert rig.s.l3.store.bytes_used() == sum(b for (m, _n), (_w, b) in rig.files().items() if m == "bob") > 0, "it counts what is there, and that is not nothing: ada is older, so all of hers was to go and a part of this"
    rig.whole()
    rig.start("bob")
    rig.s.l3._evict()
    assert 0 < rig.bytes() <= sum(b for _w, b in was.values()) // 3
    rig.whole()


def test_a_walk_leaves_off_when_it_is_told_to(rig, tmp_path):
    rig.say(1, model="ada")
    kv, stop = str(rig.root("ada") / "kv"), POT.Stop()
    n, _ = nat.KeyIndex(1024).census(kv, L3.PAGE_EXT, False, stop)
    assert n > 0 and nat.bytes_below(kv, stop) == nat.bytes_below(kv) and not stop.is_set()
    stop.set()
    assert stop.is_set() and nat.KeyIndex(1024).census(kv, L3.PAGE_EXT, False, stop)[0] == -2 and nat.bytes_below(kv, stop) == (0, 0)
    stop.clear()
    assert not stop.is_set() and nat.KeyIndex(1024).census(kv, L3.PAGE_EXT, False, stop)[0] == n


def test_what_has_left_the_index_goes_from_the_disk_even_if_the_rest_fails(rig, monkeypatch):
    b1 = rig.say(1, model="bob")
    page = next(iter(on_disk(rig.root("bob"))[0].values()))
    old = [rig.root("bob") / "kv" / "00" / f"{i:016x}{L3.OLD_PAGE_EXT}" for i in range(1, 5)]
    old[0].parent.mkdir(exist_ok=True)
    for path in old:
        path.write_bytes(page.read_bytes())
    rig.start("bob")
    st, all_of_it = rig.s.l3.store, rig.bytes() + sum(p.stat().st_size for p in old)
    assert st.bytes_used() == all_of_it
    monkeypatch.setattr(POT, "shares", lambda *a: 1 / 0)
    rig.limit(rig.bytes() - 1)                                            # (the old ones are not enough)
    rig.s.l3._evict()
    assert not any(p.exists() for p in old) and st.bytes_used() == rig.bytes() < all_of_it and len(anchors_on_disk(rig.root("bob"), b1)) > 0
    rig.whole()


def test_half_written_files_of_another_model_stay_where_they_are(rig):
    rig.say(1, model="ada")
    rig.stop()
    halves = [next((rig.root("ada") / "kv").rglob("*" + L3.PAGE_EXT)).with_suffix(".p3.part"), rig.root("ada") / "st" / ("0" * 64 + "_3_" + "1" * 16 + ".s3.part")]
    for h in halves:
        h.write_bytes(b"x" * 4096)
    rig.say(2, model="bob")
    one_less(rig)
    assert all(h.exists() for h in halves)
    rig.start("ada")
    assert not any(h.exists() for h in halves)


def test_a_folder_that_cannot_be_looked_at_costs_nobody_his_limit(rig, monkeypatch):
    """The own store makes the room for all of them then. RED before: it kept to the limit by itself, and what the others have came on top."""
    rig.say(1, model="ada")
    b1 = rig.say(2, model="bob")
    monkeypatch.setattr(POT.Pot, "_clear", lambda *a: 1 / 0)
    was, n = rig.files(), rig.bytes()
    for _ in range(2):                                                    # (nor does it make it twice)
        rig.limit(n - 1)
        rig.s.l3._evict()
        gone = set(was) - set(rig.files())
        assert rig.bytes() < n and {m for m, _n in gone} == {"bob"} and 0 < len(anchors_on_disk(rig.root("bob"), b1)) and len(gone) < len(was) // 3
    rig.whole()


def test_one_folder_nobody_can_look_into_counts_and_all_others_give(rig, monkeypatch):
    """RED before: for its sake nobody was looked at, and the own store made the room."""
    for i, m in enumerate(("ada", "eve", "bob")):
        rig.say(i, model=m)
    kind, was = POT.Pot._kind, rig.files()
    monkeypatch.setattr(POT.Pot, "_kind", lambda pot, path: 1 / 0 if path.endswith("ada") else kind(pot, path))
    rig.limit(rig.bytes() - 1)
    rig.s.l3._evict()
    b, why = rig.s.l3.pot.beside[str(rig.root("ada"))]
    assert {m for m, _n in set(was) - set(rig.files())} == {"eve"} and "cannot be looked at" in why and b >= sum(b for (m, _n), (_w, b) in was.items() if m == "ada")


def test_until_somebody_has_seen_what_the_others_have_nothing_is_written(rig, monkeypatch):
    """RED before: it wrote as if it was alone."""
    rig.say(1, model="ada")
    b1 = rig.say(2, model="bob")
    look, was = POT.Pot.look, rig.files()
    monkeypatch.setattr(POT.Pot, "look", lambda _pot: 1 / 0)
    rig.limit(10 * rig.bytes())
    rig.say(3)
    assert rig.files() == was and anchors_on_disk(rig.root("bob"), b1)
    monkeypatch.setattr(POT.Pot, "look", look)
    assert anchors_on_disk(rig.root("bob"), rig.say(4)) and set(was) < set(rig.files())


# --------------------------------------------------------------------------------------------------------------------------------------------- everything
@pytest.mark.parametrize("seed", range(8))
def test_models_take_turns_in_a_small_pot(rig, monkeypatch, seed):
    """Whoever runs goes on with one of his conversations or begins one; servers end in the middle of a write or while they make room in another model's store. Behind every step all stores are whole and fit the pot together,
    and what went was older than what stayed."""
    dice, fuse, count = random.Random(seed), Fuse(monkeypatch), {"elsewhere": 0, "ended": 0}
    unused = nat.unlink_unused
    monkeypatch.setattr(nat, "unlink_unused", lambda paths, since, stop=None: _one_by_one(fuse, unused, paths, since))
    rig.start("ada")
    rig.say(0, 60)
    size = rig.bytes()
    rig.limit(size * 9)
    for step in range(45):
        rig.clock.now += dice.choice((1, 30, HOUR // 2, 2 * HOUR, 8 * HOUR))
        if dice.random() < 0.35:
            rig.start(dice.choice(MODELS))
        texts, st = rig.texts[rig.model], rig.s.l3.store
        t = dice.choice(texts) if texts and dice.random() < 0.7 else tokens_of(100 + step, dice.randrange(20, 120))
        if dice.random() < 0.4:
            t = t[: dice.randrange(1, len(t) + 1)] + tokens_of(500 + step, dice.randrange(5, 150))
        texts.append(t)
        depths = sorted({len(t), *(dice.randrange(1, len(t) + 1) for _ in range(dice.randrange(0, 4)))})
        was = rig.files()
        fuse.left = dice.randrange(0, 60) if dice.random() < 0.3 else None
        try:
            rig.s.l3._persist(L3.PersistJob("r", array("q", t), None, [torch.arange(len(t))], len(t), [(d, torch.tensor([1])) for d in depths], [], []))
        except Ended:
            fuse.left = None
            count["ended"] += 1
            rig.whole()
            rig.start(rig.model)
            continue
        fuse.left = None
        rig.whole()
        now = rig.files()
        gone = {x for x in set(was) - set(now)}
        count["elsewhere"] += any(m != rig.model for m, _n in gone)
        assert sum(b for _w, b in now.values()) <= size * 9
        assert st.bytes_used() == sum(b for (m, _n), (_w, b) in now.items() if m == rig.model)
        ends = {(m, w) for (m, n), (w, _b) in was.items() if n.endswith(L3.STATE_EXT)}
        pages = [was[x][0] // 10**9 for x in gone if x[1].endswith(L3.PAGE_EXT) and (x[0], was[x][0]) in ends]                       # (one that no state has goes earlier)
        assert not pages or max(pages) <= min(w // 10**9 for (m, n), (w, _b) in now.items() if n.endswith(L3.STATE_EXT)) + L3.TOUCH_STALE_S, "(a file's time is renewed once an hour)"
    assert count["elsewhere"] >= 3 and count["ended"] >= 2, count


def _one_by_one(fuse, unused, paths, since):
    """(The server may end between any two files.)"""
    b, status = 0, []
    for p in paths:
        if fuse.left is not None:
            if fuse.left <= 0:
                raise Ended()
            fuse.left -= 1
        n, st = unused([p], since)
        b, status = b + n, status + st
    return b, status
