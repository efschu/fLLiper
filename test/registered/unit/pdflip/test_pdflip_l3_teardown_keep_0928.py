"""L3P-TEARDOWN (27B rc12z7b b1): the launcher teardown removed the
persistent L3 store (6.5 GB, 172795 files) and the next boot found
``identity=new files=0``. A persistent store survives the teardown; only the
pre-L3P per-boot store is removed."""

import ast
import inspect
import json
import os
from unittest import mock

import pytest

from flliper.srt.pdflip import launcher as L
from flliper.srt.pdflip import start_store
from flliper.srt.registry import nvml as nvml_registry


def test_an_l3_named_dir_is_persistent(tmp_path):
    d = tmp_path / "l3-qwen27b-Qwen3.8-27B-INT8-a32fcecf07"
    d.mkdir()
    assert L.l3_persistent_store(str(d))
    assert L.l3_persistent_store(str(d) + "/")


def test_an_identity_file_makes_any_dir_persistent(tmp_path):
    d = tmp_path / "somename"
    d.mkdir()
    assert not L.l3_persistent_store(str(d))
    (d / L.L3_IDENTITY_FILE).write_text("{}")
    assert L.l3_persistent_store(str(d))


def test_a_per_boot_store_is_not_persistent(tmp_path):
    d = tmp_path / "dkr27bxyz"
    d.mkdir()
    assert not L.l3_persistent_store(str(d))
    assert not L.l3_persistent_store("")


def test_teardown_removes_no_store_without_the_l3_guard():
    """Every removal of a directory in teardown() sits in the ``elif`` behind the
    L3 guard. It goes through ``start_store.remove``, which looks once more
    whether this start made the directory for itself; a bare ``shutil.rmtree``
    would not."""
    tree = ast.parse(inspect.getsource(L.teardown))

    def removals(nodes):
        return [ast.unparse(c.func) for n in nodes for c in ast.walk(n)
                if isinstance(c, ast.Call) and ast.unparse(c.func) in ("start_store.remove", "shutil.rmtree")]

    behind = []
    for node in ast.walk(tree):
        if isinstance(node, ast.If) and "l3_persistent_store" in ast.unparse(node.test):
            assert not removals(node.body), "a persistent store is removed"
            behind += removals(node.orelse)
    assert behind == ["start_store.remove"], "teardown's store removal is not behind l3_persistent_store"
    assert removals([tree]) == behind, "teardown removes a directory the L3 guard was not asked about"


def _end(tmp_path, store):
    """The end of a server whose state names ``store``: the real teardown(), with nothing to stop and no card to read."""
    state = tmp_path / "state.json"
    state.write_text(json.dumps({"tag": "", "pids": {}, "helper_pids": [], "store_dir": str(store)}))
    with mock.patch("os.kill"), mock.patch("os.killpg"), mock.patch("time.sleep"), \
         mock.patch("subprocess.run", return_value=mock.Mock(stdout="")), \
         mock.patch.object(L, "_alive", return_value=False), \
         mock.patch.object(nvml_registry, "memory_snapshot", return_value=[]):
        assert L.teardown(str(state)) == 0


@pytest.mark.parametrize("name, paper", [("somename", "L3_IDENTITY.json"), ("l3-qwen27b-Qwen3.8-27B-INT8-a32fcecf07", ""), ("conversations", "")])
def test_after_the_end_the_folder_is_still_there(tmp_path, capsys, name, paper):
    """With an identity file, by its name, and one nobody has made for this start alone."""
    d = tmp_path / name
    (d / "kv").mkdir(parents=True)
    (d / "kv" / "page").write_bytes(b"x" * 100)
    if paper:
        (d / paper).write_text("{}")
    _end(tmp_path, d)
    assert (d / "kv" / "page").read_bytes() == b"x" * 100
    assert (" KEPT " if name != "conversations" else " STAYS ") in capsys.readouterr().out


def test_after_the_end_the_start_s_own_folder_is_gone(tmp_path, capsys):
    """(So the case above does not pass because nothing is removed at all.)"""
    d = tmp_path / "ownstore"
    assert start_store.make(str(d), tag="?", model="m")
    (d / "page").write_bytes(b"x" * 100)
    _end(tmp_path, d)
    assert not d.exists() and " removed (" in capsys.readouterr().out
