# SPDX-License-Identifier: Apache-2.0
"""A start removes nothing beside its own store but what an earlier start of the same model has made for itself alone, by the paper in it, and only when its server answers (pdflip/start_store, launcher.sweep_store_residue).

The store root is a folder of the user's: ``FLLIPER_PDFLIP_STORE_ROOT``, in the guide ``/your/state/store``. Rebuilt here with the names a real one has, in an empty directory of its own. A start is the launcher's own statements
from the store's identity to its directory and its last ones, taken out of ``launcher.main``; it is broken off behind the identity, behind the directory, and never. Each case names the fault it would find:

* a directory goes for its name, or because nobody knows it -> ``whoever``, ``somebody``;
* something goes before the start is through, or although it is refused -> ``broken``;
* a leftover without a paper, with another's, of another model or in use goes -> ``only``;
* the teardown removes a directory that was there before its start -> ``teardown``;
* the leftovers of this model stay for ever -> ``answers``.
"""

import ast
import hashlib
import inspect
import json
import os
import subprocess
import sys
import textwrap
from types import SimpleNamespace as NS

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest

from flliper.srt.pdflip import launcher as L
from flliper.srt.pdflip import solo_l3, start_store
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

#: what a real root holds, whose none of it is this start's: the other models' conversations, a folder of somebody's, an empty one, and a loose file
OTHERS = {"nc-direct": ("L3_IDENTITY.json", "ab/k1_s.bin", "cd/k2_s.bin.tmp.dead"), "nc422b-direct-r3": ("ab/k3_s.bin",), "conversations": ("kv/00/a.kv", "st/00/a.st", "L3_HELD"), "conversations.replaced-1767000000": ("kv/00/b.kv",),
          "deepseek-v4.1": ("kv/01/c.kv",), "l3-other-model-0123456789": ("L3_IDENTITY.json", "ef/k4_s.bin"), "l3-other-model-0123456789.revoked": ("ef/k5_s.bin",), "holiday pictures": ("2026/beach.jpg",), "dkrnfh91dprbar1dauer09271632": ("ab/k6_s.bin",)}


def _write(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(data)


@pytest.fixture
def root(tmp_path):
    r = tmp_path / "store"
    r.mkdir()
    for name, files in OTHERS.items():
        for f in files:
            _write(str(r / name / f), (name + f).encode() * 50)
    (r / "empty").mkdir()
    (r / "notes.txt").write_text("somebody's")
    os.symlink(str(r / "conversations"), str(r / "link"))
    return str(r)


def picture(root, but=()):
    """Everything below ``root``: names, bytes, times, inodes."""
    out = {}
    for at, dirs, files in os.walk(root):
        if at == root:
            dirs[:] = [d for d in dirs if d not in but]
        for n in dirs + files:
            p = os.path.join(at, n)
            st = os.lstat(p)
            whole = os.path.isfile(p) and not os.path.islink(p)
            out[os.path.relpath(p, root)] = (st.st_ino, hashlib.sha256(open(p, "rb").read()).hexdigest() if whole else st.st_mode, st.st_mtime_ns if whole else 0)
    return out


@pytest.fixture
def model(tmp_path):
    def make(name):
        d = tmp_path / "models" / name
        d.mkdir(parents=True, exist_ok=True)
        (d / "config.json").write_text(json.dumps({"name": name}))
        (d / "model-00001.safetensors").write_bytes(name.encode() * 9)
        return str(d)

    return make


def _statements(function, first, last):
    """The statements of ``function`` from the one that begins with ``first`` to the one that begins with ``last``."""
    body = ast.parse(textwrap.dedent(inspect.getsource(function))).body[0].body
    text = [ast.unparse(n) for n in body]
    i, j = (next(k for k, t in enumerate(text) if t.startswith(w)) for w in (first, last))
    return ast.Module(body[i:j + 1], [])


STORE = _statements(L.main, "_l3_ident = ", "state.store_min_free_bytes = ")
END = _statements(L.main, "stores_give_way(", "stores_give_way(")
DOWN = _statements(L.teardown, "store_dir = st.get(", "if store_dir and os.path.isdir(store_dir) and l3_persistent_store(store_dir)")


class Refused(Exception):
    pass


@pytest.fixture
def start(root, monkeypatch):
    """``start(model, tag, until)``: the launcher's start as far as the store goes. ``until``: "identity" = refused there, "store" = refused behind the store's directory (a card is full, a group does not come up), "up" = it serves."""
    monkeypatch.setattr(L, "STORE_ROOT", root)
    monkeypatch.setattr(L, "STORE_ROOT_TOLD", True)
    monkeypatch.setattr(L, "arc_preflight_line", lambda *a: "")
    monkeypatch.setattr(L, "store_read_cost_line", lambda *a: "")
    for k in ("FLLIPER_PDFLIP_L3_EPOCH", "FLLIPER_PDFLIP_L3_INHERITED_SUFFIXES", "FLLIPER_L3_POT_GB"):
        monkeypatch.setenv(k, ""), monkeypatch.delenv(k)

    def go(model, tag, until="up", dry=False, profile="p"):
        said, state = [], NS()
        names = {**vars(L), "ns": NS(model=model, tag=tag, profile=profile, store_sidecar_factor=1.5, store_max_gb=1.0, store_disk_min_free_gib=0.0), "cut": NS(pool_tokens=1000, attn_counts=(1, 1), kv_mib_per_token_per_attn_layer=1 / 1024),
                 "log": said.append, "dry": dry, "state": state, "reap_headroom_gib": None, "max_kv_per_request": 1000}
        if until == "identity":
            def no(*a, **k):
                raise Refused("identity")

            names["l3_persist_check_identity" if L.l3_persist_enabled() else "prepare_store"] = no
            with pytest.raises(Refused):
                exec(compile(STORE, "launcher.main", "exec"), names)
            return said, None
        exec(compile(STORE, "launcher.main", "exec"), names)
        if until == "up":
            exec(compile(END, "launcher.main", "exec"), names)
        return said, names["store_dir"]

    return go


def down(tag, store_dir, capsys):
    """The teardown's part for the store."""
    exec(compile(DOWN, "launcher.teardown", "exec"), {**vars(L), "st": {"tag": tag, "store_dir": store_dir}})
    return capsys.readouterr().out


@pytest.mark.parametrize("pot", ["", "280"])
@pytest.mark.parametrize("persist", ["1", "0"])
def test_whoever_starts_and_however_far_it_comes_nobody_elses_file_changes(root, model, start, monkeypatch, capsys, persist, pot):
    """Two models by the launcher, each broken off and through, with a kept store and with one for this start alone, and taken down again; then the models that bring their server themselves."""
    monkeypatch.setenv("FLLIPER_PDFLIP_L3_PERSIST", persist)
    monkeypatch.setenv("FLLIPER_L3_POT_GB", pot)
    before = picture(root)
    own = set()
    for name in ("A", "B"):
        for until in ("identity", "store", "up"):
            said, d = start(model(name), f"boot{name}{until}", until, profile=name)
            own |= {os.path.basename(d)} if d else set()
            assert picture(root, own) == before, (name, until)
            if until == "store":
                down(f"boot{name}{until}", d, capsys)
                assert picture(root, own) == before and os.path.isdir(d) == (persist == "1")
    assert own
    for name, folder in (("nano", "nc-direct"), ("422b", "nc422b-direct-r3"), ("deepseek", "deepseek-v4.1"), ("nano", "a new one")):
        ident = L.l3_persist_identity(model(name), "", "", "auto", d_only=True, formhp=True)
        where, _state, aside, _other = solo_l3.claim(os.path.join(root, folder), ident, name)
        assert aside is None and os.path.basename(where) not in OTHERS       # (their files say another model, or nobody: a folder of its own beside them)
        own.add(os.path.basename(where))
        L.l3_persist_attach(said.append, where, False)
        assert picture(root, own) == before, name


def test_what_somebody_keeps_there_is_named_and_stays(root, model, start, monkeypatch):
    monkeypatch.setenv("FLLIPER_PDFLIP_L3_PERSIST", "1")
    said, _d = start(model("A"), "boot1")
    line = [s for s in said if "stay, they are no leftover" in s]
    assert len(line) == 1 and f"{len(OTHERS) + 3} under {root}" in line[0]
    for word in ("holiday pictures: no start has made it for itself", "nc-direct: a store that is kept: it has L3_IDENTITY.json", "conversations: a store that is kept: it has L3_HELD", "notes.txt: no directory", "link: no directory"):
        assert word in line[0], line[0]


def test_the_leftovers_of_this_model_go_when_its_server_answers_and_not_before(root, model, start, monkeypatch):
    """Three starts without a kept store that have died, one of them of another model."""
    monkeypatch.setenv("FLLIPER_PDFLIP_L3_PERSIST", "0")
    for tag, name in (("dead1", "A"), ("dead2", "A"), ("dead3", "B")):
        _said, d = start(model(name), tag, "store")
        _write(os.path.join(d, "ab", "k_s.bin"), b"p" * 9000)
    before = picture(root)
    for until in ("identity", "store"):
        said, d = start(model("A"), "now", until)
        assert picture(root, {"now"}) == before and not any("removed" in s for s in said), until      # (broken off)
    said, _d = start(model("A"), "dry", dry=True)
    assert picture(root, {"now"}) == before and any("DRY-RUN store residue: would remove" in s for s in said)
    said, d = start(model("A"), "now")
    assert os.path.isdir(d) and not os.path.exists(os.path.join(root, "dead1")) and not os.path.exists(os.path.join(root, "dead2"))
    assert picture(root, {"now", "dead1", "dead2"}) == {k: v for k, v in before.items() if not k.startswith(("dead1", "dead2"))}
    assert any("removed 2 previous store dir(s)" in s for s in said) and any(f"dead3: of another model ({model('B')})" in s for s in said)


def test_in_the_one_pot_of_all_models_no_start_removes_anything(root, model, start, monkeypatch):
    """Not even what is this model's own leftover, with its paper: there the oldest conversation goes, and the pot sees to that."""
    monkeypatch.setenv("FLLIPER_PDFLIP_L3_PERSIST", "0")
    monkeypatch.setenv("FLLIPER_PDFLIP_L3_ROOT_CAP_GB", "0.0000001")
    monkeypatch.setenv("FLLIPER_PDFLIP_L3_ROOT_CAP_MIN_AGE_S", "0")
    monkeypatch.setenv("FLLIPER_L3_POT_GB", "280")
    _said, d = start(model("A"), "dead1", "store")
    _write(os.path.join(d, "ab", "k_s.bin"), b"p" * 9000)
    ident = {"model_path": "/m/B", "profile": "p"}                                 # (another model's, proven, and far beyond a total of 100 bytes)
    other = L.l3_persist_dir_name(ident)
    _write(os.path.join(root, other, "ab", "k_s.bin"), b"p" * 9000)
    _write(os.path.join(root, other, L.L3_IDENTITY_FILE), json.dumps(ident, sort_keys=True).encode())
    before = picture(root)
    monkeypatch.setenv("FLLIPER_PDFLIP_L3_PERSIST", "1")
    said, d = start(model("A"), "now")
    assert picture(root, {os.path.basename(d)}) == before and any("is the one pot of all models (FLLIPER_L3_POT_GB), no start removes anything in it" in s for s in said)
    monkeypatch.delenv("FLLIPER_L3_POT_GB")
    start(model("A"), "then")                                                       # (without it both go: the test would see it)
    assert not os.path.exists(os.path.join(root, "dead1")) and not os.path.exists(os.path.join(root, other))


def test_only_a_paper_that_is_its_own_lets_a_directory_go(root, tmp_path):
    A = "/m/A"
    for tag, m in (("good", A), ("other", "/m/B"), ("moved", A), ("held", A), ("kept", A), ("torn", A)):
        assert start_store.make(os.path.join(root, tag), tag, m)
        _write(os.path.join(root, tag, "ab", "p.bin"), b"x" * 5000)
    os.rename(os.path.join(root, "moved"), os.path.join(root, "copy"))
    _write(os.path.join(root, "kept", "kv", "a.kv"), b"y")
    _write(os.path.join(root, "torn", start_store.FILE), b"{torn")
    assert not start_store.make(os.path.join(root, "good"), "good", A) and not start_store.make(os.path.join(root, "empty"), "empty", A)
    assert not os.listdir(os.path.join(root, "empty"))                            # (what was there before a start gets no paper from it)
    reader = subprocess.Popen([sys.executable, "-I", "-c", "import sys, time; f = open(sys.argv[1]); print(1, flush=True); time.sleep(60)", os.path.join(root, "held", "ab", "p.bin")], stdout=subprocess.PIPE)
    try:
        reader.stdout.readline()
        ours, others = start_store.leftovers(root, os.path.join(root, "l3-mine"), A)
        said = dict(o.split(": ", 1) for o in others)
        assert ours == ["good"] and said["other"] == "of another model (/m/B)" and said["copy"].startswith("its paper is another") and said["held"] == f"in use by {reader.pid}" and "kv" in said["kept"] and "cannot be read" in said["torn"]
        assert start_store.leftovers(root, os.path.join(root, "good"), A)[0] == [] and start_store.leftovers(root, "x", "")[0] == []       # (its own; and whoever does not say for which model)
    finally:
        reader.kill(), reader.wait()
    assert start_store.leftovers(root, "x", A)[0] == ["good", "held"]
    for name in (*OTHERS, "empty", "notes.txt", "link", "other", "copy", "kept", "torn"):
        assert start_store.remove(os.path.join(root, name), model=A) and os.path.lexists(os.path.join(root, name)), name
    monkey = os.path.join(root, "good")
    assert start_store.remove(monkey, tag="another").startswith("of another start") and start_store.remove(monkey, tag="good") == "" and not os.path.exists(monkey)


def test_a_teardown_leaves_what_was_there_before_its_start(root, model, start, monkeypatch, capsys):
    """A tag that is the name of a folder of somebody's: the start uses it, as before, says so, and neither its teardown nor a later start removes it."""
    monkeypatch.setenv("FLLIPER_PDFLIP_L3_PERSIST", "0")
    before = picture(root)
    said, d = start(model("A"), "holiday pictures", "store")
    assert d == os.path.join(root, "holiday pictures") and any("was there before this start and is not its own" in s for s in said)
    assert "STAYS" in down("holiday pictures", d, capsys) and picture(root) == before
    _said, d = start(model("A"), "mine", "store")
    assert "STAYS" in down("somebody", d, capsys) and os.path.isdir(d)
    assert "removed" in down("mine", d, capsys) and picture(root) == before
    monkeypatch.setenv("FLLIPER_PDFLIP_L3_PERSIST", "1")
    _said, d = start(model("A"), "kept", "store")
    assert "KEPT" in down("kept", d, capsys) and os.path.isdir(d)


def test_nothing_is_removed_in_front_of_the_identity_or_before_a_server_answers():
    """The two calls of a real start stand behind the line that says its server answers; the one in front of the store is the dry run's."""
    src = inspect.getsource(L.main)
    calls = [i for i in range(len(src)) if src.startswith(("sweep_store_residue(", "stores_give_way("), i)]
    assert len(calls) == 3 and src.startswith("sweep_store_residue(", calls[0]) and src.count("enforce_root_cap") == 0
    assert src[:calls[0]].rstrip().endswith("if dry:                                              # (a boot removes when its server answers, at the end)")
    assert src.index("PDFLIP-LAUNCH D-ONLY READY") < calls[1] < src.index("while spec_d.proc.poll() is None:")
    assert src.index('log(f"LAUNCHED: P pid') < calls[2] and src[calls[2]:].count("\n") == 2
    assert calls[0] < src.index("l3_persist_check_identity(store_plan.directory") < calls[1]
    assert "rmtree" not in inspect.getsource(L.main) + inspect.getsource(L.teardown) + inspect.getsource(L.sweep_store_residue)
