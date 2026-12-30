# SPDX-License-Identifier: Apache-2.0
"""scripts/serve/join_pot.py: the conversations that are already on the disk take part in the pot of all models.

Held here: it says what it would do and changes nothing; with --join it puts one small file into every store and touches no other; --back undoes it to the last file; it does neither while somebody uses the folders, or where it cannot see that. The folders are made up,
and so is the /proc it looks into (one test looks into the real one). What the server makes of it is in mem_cache/test_formhp_l3d_pot_1228.py."""

from __future__ import annotations

import fcntl
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
import types
from pathlib import Path

import pytest

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="stage-a-test-cpu")

SCRIPT = Path(__file__).resolve().parents[4] / "scripts/serve/join_pot.py"
HELD = "L3_HELD"


@pytest.fixture
def J(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("join_pot", SCRIPT)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    monkeypatch.setattr(m, "PROC", str(tmp_path / "proc"))
    monkeypatch.setattr(m, "MOMENT_S", 0)
    process(tmp_path, 2, args=(), comm="kthreadd")
    return m


def process(tmp_path, pid, args=("python3", "-m", "x"), env=(), comm="python3", mounts=(), root=None, space=None, group="0::/user.slice"):
    at = tmp_path / "proc" / str(pid)
    (at / "ns").mkdir(parents=True)
    (at / "cmdline").write_bytes(b"".join(os.fsencode(str(a)) + b"\0" for a in args))
    (at / "environ").write_bytes(b"".join(os.fsencode(str(e)) + b"\0" for e in env))
    (at / "comm").write_text(comm + "\n")
    (at / "cgroup").write_text(group + "\n")
    (at / "mountinfo").write_text("".join(f"{i} 1 0:44 /x {m} rw,relatime shared:1 - xfs /dev/x rw\n" for i, m in enumerate(("/", *mounts))))
    (at / "root").symlink_to(root or "/")
    (at / "ns/mnt").symlink_to(space or f"mnt:[{pid}]")
    return at


def store(at, model="ada", held=False, identity=True, used=3 * 86400, kind="l3d"):
    """A store as a build before has left it."""
    files = {"kv/0a/0a" + "1" * 14 + ".p2": b"L3DPAGE1" + b"k" * 4088, "st/" + "b" * 64 + "_3_" + "c" * 16 + ".s2": b"L3DSTAT1" + b"s" * 900} if kind == "l3d" else \
        {"0a/0a" + "1" * 62 + ".m.bin": b"k" * 5000, "0a/0a" + "2" * 62 + ".mamba.m.bin": b"s" * 700, "L3_SUFFIXES.json": b"[]"}
    for name, what in files.items():
        (at / name).parent.mkdir(parents=True, exist_ok=True)
        (at / name).write_bytes(what)
        os.utime(at / name, (time.time() - used - 1, time.time() - used))
    if identity:
        (at / "L3_IDENTITY.json").write_text(json.dumps({"model_path": f"/models/{model}", "weights_fp": model}))
    if held:
        (at / HELD).touch()
    return at


def files(*tops):
    """All there is to know of every file: a reading leaves a trace in the first of the times."""
    return {str(p): (st.st_ino, st.st_size, st.st_atime_ns, st.st_mtime_ns) for top in tops for p in sorted(Path(top).rglob("*")) if not p.is_dir() for st in (p.lstat(),)}


def test_it_says_what_it_would_do_and_does_it_when_it_is_told_to(J, tmp_path, capsys):
    pot = tmp_path / "pot"
    ada, bob, eve = store(pot / "l3-ada-0123", "ada"), store(pot / "conversations", "bob", kind="files"), store(pot / "l3-eve", "eve", held=True)
    lost = store(pot / "l3-lost", identity=False)
    (store(pot / "l3-torn", identity=False) / "L3_IDENTITY.json").write_text('{"model_pa')
    aside = store(pot / "l3-ada-0123.replaced-1766000000", "ada")
    half = store(pot / "l3-half", identity=False)
    next((half / "st").iterdir()).unlink()                                # (pages without a state)
    odd = store(pot / "l3-odd", identity=False)
    next((odd / "st").iterdir()).write_bytes(b"something else")
    (pot / "weights").mkdir()
    (pot / "weights/model.safetensors").write_bytes(b"w" * 100_000)
    was = files(pot)
    assert J.main([str(pot)]) == 0
    said = capsys.readouterr().out
    assert files(pot) == was and "Nothing has been changed" in said
    line = {n: next(row for row in said.splitlines() if row.startswith(f"  {n} ")) for n in ("l3-ada-0123", "conversations", "l3-eve", "l3-lost", "l3-torn", aside.name, "l3-half", "l3-odd", "weights")}
    assert all(line[n].endswith(": joins") for n in ("l3-ada-0123", "conversations", "l3-lost", "l3-torn")) and "bob, last used 3 days ago" in line["conversations"] and "its model is not known" in line["l3-lost"]
    assert line["l3-eve"].endswith("takes part already") and all("stays as it is" in line[n] for n in (aside.name, "l3-half", "l3-odd", "weights")) and "does not count" in line["weights"]
    counted = sum(st[1] for p, st in was.items() if "/weights/" not in p)
    assert f"9 folders, {counted / 1e9:.1f} GB" in said and "the next server to start makes room" not in said

    assert J.main(["--join", str(pot)]) == 0
    new = {k: v for k, v in files(pot).items() if k not in was}
    assert {k: v for k, v in files(pot).items() if k in was} == was, "no file has gone, has been written or read"
    assert set(new) == {str(pot / n / HELD) for n in ("l3-ada-0123", "conversations", "l3-lost", "l3-torn")} and all(size < 100 for _i, size, _a, _m in new.values())
    capsys.readouterr()
    assert J.main(["--join", str(pot)]) == 0 and "Nothing to do" in capsys.readouterr().out and set(files(pot)) == set(was) | set(new)
    assert ada and bob and eve and lost


def test_it_says_when_the_next_start_has_to_make_room(J, tmp_path, capsys, monkeypatch):
    store(tmp_path / "pot/a")
    monkeypatch.setenv("POT_GB", "0.000001")
    assert J.main([str(tmp_path / "pot")]) == 0 and "the next server to start makes room, and what was not used for the longest time goes first" in capsys.readouterr().out


def test_stores_that_lie_elsewhere_move_into_the_pot(J, tmp_path, capsys):
    """DATA_DIR/l3 of each model, and one named itself: renamed, so nothing is copied, and what is no store stays where it is."""
    pot, old, own = tmp_path / "flliper-conversations", tmp_path / "flliper-nano/l3", store(tmp_path / "elsewhere/nc422b", "eve")
    store(old / "l3-ada", "ada")
    (old / "notes").mkdir()
    was = files(old, own)
    args = [str(pot), str(old), str(own)]
    assert J.main(args) == 0 and files(old, own) == was and not pot.exists()
    assert capsys.readouterr().out.count(f"moves to {pot}, and joins") == 2
    assert J.main(["--join", *args]) == 0
    now = files(pot)
    assert {Path(k).name: v for k, v in now.items() if not k.endswith(HELD)} == {Path(k).name: v for k, v in was.items()} and len([k for k in now if k.endswith(HELD)]) == 2
    assert sorted(p.name for p in pot.iterdir()) == ["l3-ada", "nc422b"] and [p.name for p in old.iterdir()] == ["notes"] and not own.exists()


def test_all_models_move_into_a_new_folder_and_back(J, tmp_path, capsys):
    """Nobody's start command knows the new one, so none of a build before comes upon it. One store is named itself, for other things lie beside it; of the others the folder they lie in. A server that has the folder of one of
    them mounted keeps all of them where they are."""
    pot, nano, flash, qwen = tmp_path / "l3-topf", tmp_path / "l3", tmp_path / "l3-422b", tmp_path / "l3-qwen-lauf"
    store(nano / "nc-direct", "nano"), store(nano / "nc-direct.replaced-1766000000", "nano"), store(nano / "l3-old", "old"), (nano / "27b").mkdir()
    store(flash / "nc422b-direct-r3", "flash"), store(qwen / "nf/l3-nextflash-0123456789", "qwen", kind="files")
    was, args = files(nano, flash, qwen), [str(pot), str(nano / "nc-direct"), str(flash), str(qwen / "nf")]
    assert J.main(args) == 0 and capsys.readouterr().out.count(f"moves to {pot}, and joins") == 3 and not pot.exists()
    (tmp_path / "box").mkdir()
    (tmp_path / "box/l3").symlink_to(nano)
    at = process(tmp_path, 80, mounts=("/l3",), root=tmp_path / "box")
    assert J.main(["--join", *args]) == 1 and "process 80" in capsys.readouterr().out and files(nano, flash, qwen) == was and not pot.exists()
    shutil.rmtree(at)
    assert J.main(["--join", *args]) == 0 and sorted(p.name for p in pot.iterdir()) == ["l3-nextflash-0123456789", "nc-direct", "nc422b-direct-r3"]
    assert sorted(p.name for p in nano.iterdir()) == ["27b", "l3-old", "nc-direct.replaced-1766000000"] and J.main([str(pot)]) == 0
    assert J.main(["--back", str(pot)]) == 0 and files(nano, flash, qwen) == was and not list(pot.iterdir())


def test_stores_one_folder_further_down_come_up(J, tmp_path, capsys):
    """Each kind of server had a folder of its own in the common one: nobody sees a store there who looks for his neighbours."""
    pot = tmp_path / "pot"
    store(pot / "nf/l3-bob", "bob")
    store(pot / "nf/l3-bob.replaced-1766000000", "bob")
    store(pot / "nc-direct", "ada")
    was = files(pot)
    assert J.main([str(pot)]) == 0
    line = next(row for row in capsys.readouterr().out.splitlines() if row.startswith("  nf "))
    assert f"no store, but 1 lies in it, and nobody counts them there: call this with {pot}/nf behind POT_DIR as well" in line
    assert J.main([str(pot), str(pot / "nf")]) == 0 and files(pot) == was and f"moves to {pot}, and joins" in capsys.readouterr().out
    assert J.main(["--join", str(pot), str(pot / "nf")]) == 0
    assert sorted(p.name for p in pot.iterdir()) == ["l3-bob", "nc-direct", "nf"] and [p.name for p in (pot / "nf").iterdir()] == ["l3-bob.replaced-1766000000"]
    assert (pot / "l3-bob" / HELD).exists() and not (pot / "nf/l3-bob.replaced-1766000000" / HELD).exists()


@pytest.mark.parametrize("names", [(), ("nc422b", "/anywhere/l3-bob")])
def test_the_way_back(J, tmp_path, capsys, names):
    """The start command of a build before looks for its store where it was. Whatever --join has done is undone, for all of them or for those named; what a server has made or written since stays."""
    pot, own, nf = tmp_path / "pot", tmp_path / "l3-422b", tmp_path / "pot/nf"
    store(pot / "nc-direct", "ada"), store(pot / "l3-eve", "eve", held=True), store(own / "nc422b", "bob", held=True), store(nf / "l3-bob", "bob"), store(tmp_path / "x/away", "eve")
    was = files(pot, own, tmp_path / "x")
    assert J.main(["--join", str(pot), str(own), str(nf), str(tmp_path / "x/away")]) == 0 and J.main([str(pot)]) == 0
    assert f"(--back takes it to {own}/nc422b)" in capsys.readouterr().out
    now = files(pot)
    assert len(now) == len(was) + 3 and J.main(["--join", str(pot)]) == 0 and files(pot) == now
    with open(pot / "nc422b" / HELD, "ab"):                                # (its server has run)
        pass
    assert J.main(["--back", str(pot), *names]) == 0
    if names:
        assert sorted(p.name for p in pot.iterdir()) == ["away", "l3-eve", "nc-direct", "nf"] and (own / "nc422b").is_dir() and (nf / "l3-bob").is_dir() and not (nf / "l3-bob" / HELD).exists()
        assert J.main(["--back", str(pot)]) == 0
    then = files(pot, own, tmp_path / "x")
    assert set(then) == set(was) and {k: v[:2] for k, v in then.items()} == {k: v[:2] for k, v in was.items()}, "the same files, as large as they were"
    assert {k: v for k, v in then.items() if not k.endswith(HELD)} == {k: v for k, v in was.items() if not k.endswith(HELD)}, "with the times they had"
    assert J.main(["--back", str(pot)]) == 0 and "Nothing to do" in capsys.readouterr().out


def grown(at, mib, n=1):
    """Its server has written on in the pot."""
    for i in range(n):
        p = at / "kv/0b" / f"0b{i:014x}.p2"
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "wb") as f:
            f.write(os.urandom(4096)), os.posix_fallocate(f.fileno(), 0, int(mib * 2 ** 20))
        os.utime(p, (time.time() - 90000,) * 2)


def test_a_store_that_has_grown_in_the_pot_does_not_go_back_to_a_limit_that_is_too_small(J, tmp_path, capsys):
    """A server of a build before removes at its start what is beyond its own limit. MUTANTS: it goes back without a word / the limit is asked for and not compared / the limit of one store is taken for another's."""
    pot, own = tmp_path / "pot", tmp_path / "l3"
    store(own / "nano"), store(own / "flash")
    assert J.main(["--join", str(pot), str(own)]) == 0
    grown(pot / "nano", 3)
    was = files(pot, own)
    capsys.readouterr()
    for args, why in (([], "it came with 0.0 GiB"), (["nano"], "--limit nano=2"), (["--limit", "nano=0.001"], "--limit says 0.001 GiB"), (["--limit", "flash=5"], "--limit nano="),
                      (["--limit", "nano=5", "--limit", "eve=5"], "--limit eve: no store of this name goes back")):
        assert J.main(["--back", str(pot), *args]) == 1 and why in (said := capsys.readouterr().out) and said.startswith("Nothing has been changed"), args
        assert files(pot, own) == was
    assert "the oldest conversations first" in J.too_large(J.Folder(str(pot / "nano")), {}) and "FLLIPER_FORMHP_L3D_GIB" in J.too_large(J.Folder(str(pot / "nano")), {})
    assert J.main(["--back", str(pot), "flash"]) == 0 and (own / "flash").is_dir()              # (it has not grown)
    assert J.main(["--back", str(pot), "--limit", "nano=1"]) == 0 and sorted(p.name for p in own.iterdir()) == ["flash", "nano"]


def test_a_store_nobody_has_noted_the_size_of_goes_back_with_a_limit_only(J, tmp_path, capsys):
    """The command of a build before noted where it came from and no more."""
    pot, own = tmp_path / "pot", tmp_path / "l3"
    own.mkdir()
    store(pot / "a")
    (pot / "a" / HELD).write_text(json.dumps({"made": True, "from": str(own / "a")}) + "\n")
    assert J.main(["--back", str(pot)]) == 1 and "nobody has noted with how much it came" in capsys.readouterr().out and (pot / "a").is_dir()
    assert J.main(["--back", str(pot), "--limit", "a=150"]) == 0 and (own / "a").is_dir()


@pytest.mark.parametrize("args", [["--back", "POT", "--limit", "150"], ["--back", "POT", "--limit", "a=much"], ["--join", "POT", "--limit", "a=150"]])
def test_a_limit_that_says_nothing_is_refused(J, tmp_path, args):
    store(tmp_path / "pot/a")
    with pytest.raises(SystemExit):
        J.main([str(tmp_path / "pot") if x == "POT" else x for x in args])


def test_a_store_a_server_has_moved_aside_since_goes_back_by_its_new_name(J, tmp_path, capsys):
    pot, own = tmp_path / "pot", tmp_path / "l3-422b"
    store(own / "a")
    assert J.main(["--join", str(pot), str(own)]) == 0
    (pot / "a").rename(pot / "a.replaced-1766000000")
    store(pot / "a", held=True)
    assert J.main(["--back", str(pot), "a"]) == 1 and "is called a.replaced-1766000000 now, and goes back by that name" in capsys.readouterr().out
    assert J.main(["--back", str(pot), "a.replaced-1766000000"]) == 0 and [p.name for p in own.iterdir()] == ["a"] and [p.name for p in pot.iterdir()] == ["a"]


def test_whatever_ends_it_what_has_moved_knows_its_way_back(J, tmp_path, monkeypatch):
    pot, own = tmp_path / "pot", tmp_path / "l3-422b"
    store(own / "a"), store(own / "b")
    rename = os.rename
    monkeypatch.setattr(J.os, "rename", lambda a, b: rename(a, b) if a.endswith("/a") else (_ for _ in ()).throw(KeyboardInterrupt()))
    with pytest.raises(KeyboardInterrupt):
        J.main(["--join", str(pot), str(own)])
    monkeypatch.setattr(J.os, "rename", rename)
    assert [p.name for p in pot.iterdir()] == ["a"] and J.main(["--back", str(pot)]) == 0 and sorted(p.name for p in own.iterdir()) == ["a", "b"]
    assert J.main(["--join", str(pot), str(own)]) == 0 == J.main(["--back", str(pot)]) and sorted(p.name for p in own.iterdir()) == ["a", "b"] and not list(pot.iterdir())


def test_a_store_that_cannot_move_is_as_it_was(J, tmp_path, capsys, monkeypatch):
    pot, own = tmp_path / "pot", tmp_path / "l3-422b"
    store(own / "a"), store(own / "b", held=True)
    was = files(own)
    monkeypatch.setattr(J.os, "rename", lambda a, b: (_ for _ in ()).throw(OSError(18, "Invalid cross-device link")))
    assert J.main(["--join", str(pot), str(own)]) == 1 and capsys.readouterr().out.count("stays where it is: Invalid cross-device link") == 2
    assert {k: v[:2] for k, v in files(own).items()} == {k: v[:2] for k, v in was.items()} and not list(pot.iterdir())


def test_when_the_way_back_is_not_open_nothing_is_changed(J, tmp_path, capsys, monkeypatch):
    pot, own = tmp_path / "pot", tmp_path / "l3-422b"
    store(own / "a"), store(own / "b"), store(pot / "c", held=True)
    assert J.main(["--join", str(pot), str(own)]) == 0
    capsys.readouterr()
    for args, why in ((["c"], "--join has done nothing to it"), (["d"], "no store of this name")):
        assert J.main(["--back", str(pot), *args]) == 1 and why in capsys.readouterr().out
    (own / "a").mkdir()                                                   # (a start with the old command has begun a new one there)
    was = files(pot, own)
    assert J.main(["--back", str(pot)]) == 1 and f"{pot}/a cannot go back: {own}/a is there" in capsys.readouterr().out and files(pot, own) == was
    (own / "a").rmdir()
    process(tmp_path, 80, env=(f"FLLIPER_FORMHP_L3D_DIR={pot}/b",))
    assert J.main(["--back", str(pot), "b"]) == 1 and "process 80" in capsys.readouterr().out and files(pot, own) == was
    monkeypatch.setattr(J, "MOMENT_S", 1 << 40)
    assert J.main(["--back", str(pot), "a"]) == 1 and "a conversation was written" in capsys.readouterr().out and files(pot, own) == was
    own.rmdir()
    assert J.main(["--back", str(pot), "a"]) == 1 and "the folder" in capsys.readouterr().out and files(pot) == was


def test_the_last_minute_ends_when_it_begins_to_look(J, tmp_path, capsys, monkeypatch):
    """It may take minutes to look through millions of files, and somebody who has written just before is still there."""
    store(tmp_path / "pot/a")
    monkeypatch.setattr(J, "MOMENT_S", 60)
    now, weigh = [time.time() + 50], J.weigh
    monkeypatch.setattr(J, "time", types.SimpleNamespace(time=lambda: now[0]))
    monkeypatch.setattr(J, "weigh", lambda folder: (weigh(folder), now.__setitem__(0, now[0] + 300))[0])
    assert J.main(["--join", str(tmp_path / "pot")]) == 1 and "a conversation was written" in capsys.readouterr().out and not (tmp_path / "pot/a" / HELD).exists()
    now[0] += 60
    assert J.main(["--join", str(tmp_path / "pot")]) == 0


def test_the_new_folder_belongs_to_who_had_the_old_one(J, tmp_path):
    if os.geteuid():
        pytest.skip("only root can give a folder away")
    store(tmp_path / "data/l3/a")
    os.chown(tmp_path / "data/l3", 1234, 2345), os.chown(tmp_path / "data/l3/a", 7, 8)
    assert J.main(["--join", str(tmp_path / "pot"), str(tmp_path / "data/l3")]) == 0
    owner = lambda p: (os.stat(p).st_uid, os.stat(p).st_gid)  # noqa: E731
    assert (owner(tmp_path / "pot"), owner(tmp_path / "pot/a"), owner(tmp_path / "pot/a" / HELD)) == ((1234, 2345), (7, 8), (7, 8))


def test_nothing_is_overwritten(J, tmp_path, capsys):
    pot = tmp_path / "pot"
    store(pot / "conversations", "ada")
    store(tmp_path / "a/conversations", "bob")
    was = files(tmp_path / "a", pot)
    assert J.main(["--join", str(pot), str(tmp_path / "a")]) == 1 and files(tmp_path / "a", pot) == was and "has a folder of this name" in capsys.readouterr().out
    store(tmp_path / "b/x")
    store(tmp_path / "c/x")
    assert J.main(["--join", str(pot), str(tmp_path / "b"), str(tmp_path / "c")]) == 1 and capsys.readouterr().out.count("has a folder of this name") == 2 and not (pot / "x").exists()
    assert J.main(["--join", str(pot), str(pot / "conversations")]) == 2 and J.main([str(tmp_path / "nowhere")]) == 2


@pytest.mark.parametrize("who", ["its server says so", "told in the environment", "told in its arguments", "told in an argument of many", "a container has the pot", "a container has the pot, at the place it has here", "a container has the store",
                                 "nobody lets us look", "in a container", "a moment ago"])
def test_while_somebody_uses_them_nothing_is_changed(J, tmp_path, capsys, monkeypatch, who):
    pot = tmp_path / "pot"
    ada = store(pot / "l3-ada", held=True)
    store(pot / "l3-bob", "bob")
    process(tmp_path, 70, args=("bash",), env=(f"POT_DIR={pot}", f"PWD={pot}"), comm="bash")                 # (whoever has typed it)
    process(tmp_path, 71, args=("nginx",), env=("FLLIPER_X=/nowhere", "FLLIPER_Y=280"), mounts=("/etc/hosts",))
    assert J.main([str(pot)]) == 0, capsys.readouterr().out
    held, box = None, tmp_path / "box"
    (box / "var/lib").mkdir(parents=True)
    (box / "var/lib/l3").symlink_to(pot)
    (box / "one store").symlink_to(ada)
    if who == "its server says so":
        held = open(ada / HELD, "rb")
        fcntl.flock(held, fcntl.LOCK_SH)
    elif who == "told in the environment":
        process(tmp_path, 80, env=(f"FLLIPER_FORMHP_L3D_DIR={ada}",))
    elif who == "told in its arguments":
        process(tmp_path, 80, args=("docker", "run", "-v", f"{pot}:/var/lib/l3"))
    elif who == "a container has the pot":
        process(tmp_path, 80, mounts=("/var/lib/l3",), root=box, group="0::/system.slice/docker-0123456789abcdef.scope")
    elif who == "told in an argument of many":
        process(tmp_path, 80, args=("x", "--config", json.dumps({"dir": str(pot), "size": 3})))
    elif who == "a container has the pot, at the place it has here":       # (a disk of its own)
        process(tmp_path, "self", mounts=(pot,), space="mnt:[1]")
        process(tmp_path, 80, mounts=(pot,), group="0::/docker/0123456789abcdef")
    elif who == "a container has the store":
        process(tmp_path, 80, mounts=("/one\\040store",), root=box)
    elif who == "nobody lets us look":
        read = J._read
        monkeypatch.setattr(J, "_read", lambda path: (_ for _ in ()).throw(PermissionError()) if path.endswith("/71/environ") else read(path))
    elif who == "in a container":
        (tmp_path / "proc/2/comm").write_text("python3\n")
    elif who == "a moment ago":
        monkeypatch.setattr(J, "MOMENT_S", 60)
    was = files(pot)
    capsys.readouterr()
    assert J.main(["--join", str(pot)]) == 1 and files(pot) == was
    said = capsys.readouterr().out
    assert {"its server says so": f"{ada}: its server runs", "told in the environment": f"process 80 (python3) has to do with {ada}", "told in its arguments": f"process 80 (python3) has to do with {pot}",
            "told in an argument of many": f"process 80 (python3) has to do with {pot}", "a container has the pot, at the place it has here": f"process 80 (python3, container 0123456789ab) has to do with {pot}",
            "a container has the pot": "process 80 (python3, container 0123456789ab) has to do with /var/lib/l3", "a container has the store": "process 80 (python3) has to do with /one store",
            "nobody lets us look": "1 processes do not let themselves be looked at: call it as root", "in a container": "this is not the host itself", "a moment ago": "a conversation was written"}[who] in said
    if held:
        held.close()
        assert J.main(["--join", str(pot)]) == 0


def test_a_service_of_the_host_has_the_same_mounts(J, tmp_path):
    """The pot is a disk of its own: every process of the host has it mounted, some in a namespace of their own."""
    pot = tmp_path / "pot"
    store(pot / "a")
    for pid, space in (("self", "mnt:[1]"), (70, "mnt:[1]"), (71, "mnt:[2]")):
        process(tmp_path, pid, args=("x",), mounts=(pot,), space=space)
    assert J.main([str(pot)]) == 0


def test_a_process_that_really_runs_is_found(J, tmp_path):
    pot, st = store(tmp_path / "pot"), os.stat(tmp_path / "pot")
    with subprocess.Popen([sys.executable, "-c", "import time; print(flush=True); time.sleep(60)"], env={"FLLIPER_ANYTHING": str(pot)}, stdout=subprocess.PIPE) as child:
        try:
            child.stdout.readline()
            found, _closed = J.users({(st.st_dev, st.st_ino)}, "/proc")
        finally:
            child.kill()
    assert [f for f in found if f.startswith(f"process {child.pid} (") and f.endswith(f"has to do with {pot}")]
    assert not [f for f in J.users({(st.st_dev, st.st_ino)}, "/proc")[0] if f.startswith(f"process {os.getpid()} ")]


def test_it_knows_what_the_server_knows(J):
    from flliper.srt import formhp_l3d as L3
    from flliper.srt.pdflip import launcher as L
    from flliper.srt.pdflip import solo_l3 as S

    assert (J.PAGE.pattern, J.STATE.pattern, J.HELD, J.IDENTITY, J.ASIDE) == (L3._PAGE_NAME, L3._STATE_NAME, L3.HELD, L.L3_IDENTITY_FILE, (S.REPLACED_SUFFIX, L.L3_REVOKED_SUFFIX))
    assert set(L3.STATES_BEGIN) <= set(J.STATES_BEGIN) and J.RECORDS == L.L3_SUFFIX_REGISTRY


def test_it_needs_nothing_but_python(tmp_path):
    """The host has no flliper, and maybe nothing else."""
    r = subprocess.run([sys.executable, "-I", "-S", str(SCRIPT), "--help"], capture_output=True, text=True, cwd=tmp_path, env={})
    assert r.returncode == 0 and "--join" in r.stdout and "--back" in r.stdout and "never deletes" in r.stdout
