# SPDX-License-Identifier: Apache-2.0
"""FORMHP-L3D, whose folder it is: every Form B server has the same default folder for its disk tier, whatever model it serves. A server that found another identity in it moved the store aside
and started new -- right for a new geometry of the same model, wrong for the store of another one. Now another model's folder is never renamed and never written: this model takes one of its own
beside it, by its name; without room for it the tier stays off.

Both identities have the fields of one in operation; the models lie at the same path, as in two containers. CPU only."""
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(__file__)

import copy
import hashlib
import json
import logging
import os
import types

import pytest

from flliper.srt import formhp_l3d as L3
from flliper.srt.mem_cache.storage.file import l3d_native as nat
from flliper.srt.pdflip import launcher as Lc
from flliper.srt.pdflip import solo_l3 as S

from test_formhp_l3d_1221 import _no_tier_left_behind, _Server, _session  # noqa: F401 -- the fixture is autouse here too

#: an identity file as a server writes it. Its fields, and the values that do not come from the model's folder, are what stores in operation carry: a change here means that the next start does not
#: find its own store again
FIRST = {"form_kv": "", "generation": "706", "kv_cache_dtype": "auto",
        "l3d": {"attn_layers": 8, "conv": [[[16896, 3], "torch.bfloat16", 101376]], "format": "l3d-1", "page_tokens": 64, "row_idx": 132, "row_kv": 272,
                "ssm_layer_bytes": 786432, "state_layers": 32},
        "model_config_sha1": hashlib.sha1(b"first config").hexdigest(), "model_path": "/model", "override_d": "", "override_p": "", "profile": "", "vision": "",
        "weights_fp": hashlib.sha1(b"first weights").hexdigest()}
NAME, OTHER = "Some-Model-95B", "Another-Model-422B"


def _geo(**kw):
    d = dict(P=64, L=8, row_kv=272, row_idx=132, m_layers=32, ssm_slot_bytes=786432, conv=[((16896, 3), "torch.bfloat16", 101376)])
    d.update(kw)
    return L3.Geometry(**d)


def _other(seed="second", **l3d):
    """Another model at the same path: its own config file and weights, another state."""
    i = copy.deepcopy(FIRST)
    i.update(model_config_sha1=hashlib.sha1(seed.encode()).hexdigest(), weights_fp=hashlib.sha1(b"w" + seed.encode()).hexdigest())
    i["l3d"].update({"state_layers": 48, **l3d})
    return i


def _store(root, name=NAME, min_free=0, geo=None):
    if nat.lib() is None:
        pytest.skip(f"native helper unavailable ({nat.failure()})")
    return L3.Store(str(root), geo or _geo(), 1 << 30, min_free, nat, name=name)


@pytest.fixture
def first(tmp_path):
    """The first model's folder, small: its identity file, two pages and a state. -> (folder, what lies in it)"""
    root = tmp_path / "l3" / "nc-direct"
    (root / "kv" / "ab").mkdir(parents=True)
    (root / "st").mkdir()
    (root / Lc.L3_IDENTITY_FILE).write_text(json.dumps(FIRST, sort_keys=True, indent=1))
    for k in ("ab00000000000001", "ab00000000000002"):
        (root / "kv" / "ab" / f"{k}{L3.PAGE_EXT}").write_bytes(b"p" * 4096)
    (root / "st" / f"{'c' * 64}_3_{'d' * 16}{L3.STATE_EXT}").write_bytes(b"s" * 4096)
    return root, _look(root)


def _look(root):
    return sorted((os.path.relpath(os.path.join(d, f), root), os.stat(os.path.join(d, f)).st_mtime_ns, open(os.path.join(d, f), "rb").read())
                  for d, _s, fs in os.walk(root) for f in fs if f != L3.HELD)


def _beside(root):
    return sorted(x for x in os.listdir(os.path.dirname(root)) if x != os.path.basename(root))


def test_the_next_start_finds_its_store(first):
    root, before = first
    s = _store(root)
    assert s.open(copy.deepcopy(FIRST)) == "match"
    assert s.root == str(root) and s.replaced is None and s.census["pages"] == 2 and s.census["states"] == 1
    assert _look(root) == before and _beside(root) == []


def test_the_identity_of_a_servers_own_words_has_the_fields_and_values_of_a_store_in_operation(monkeypatch, tmp_path):
    """What L3D._identity makes of a start (kv_cache_dtype auto, no override) and its pools: that file, but for the three facts of the model's folder."""
    (tmp_path / "config.json").write_text('{"model_type": "mistral_large_5"}')
    (tmp_path / "model-00001.safetensors").write_bytes(b"w")
    for k in list(os.environ):
        if k.startswith("FLLIPER_"):
            monkeypatch.delenv(k)
    monkeypatch.setenv("FLLIPER_FORMHP", "1")
    sa = types.SimpleNamespace(model_path=str(tmp_path), served_model_name=NAME, kv_cache_dtype="auto", json_model_override_args="{}")
    l3 = L3.L3D()
    l3.geo = _geo()
    got = l3._identity(types.SimpleNamespace(server_args=sa))
    facts = {"model_path": os.path.realpath(tmp_path), "model_config_sha1": hashlib.sha1((tmp_path / "config.json").read_bytes()).hexdigest(),
             "weights_fp": Lc.l3_weights_fingerprint(str(tmp_path))}
    assert got == {**FIRST, **facts}
    assert S.model_name(sa) == NAME


def test_another_model_at_the_same_path_leaves_the_folder_alone(first, caplog):
    root, before = first
    caplog.set_level(logging.INFO)
    s = _store(root, OTHER)
    assert s.open(_other()) == "new"
    own = f"{root}-{OTHER}"
    assert s.root == own and s.replaced is None and s.census["pages"] == 0
    assert s.kv_dir == os.path.join(own, "kv") and s.page_path("ab" * 32).startswith(own) and s.state_path("c" * 64, 3, "d" * 16).startswith(own)
    assert _look(root) == before and _beside(root) == [os.path.basename(own)]               # nothing renamed, nothing written, nothing else beside it
    line = next(r.getMessage() for r in caplog.records if "BESIDE" in r.getMessage())
    assert str(root) in line and own in line and FIRST["model_config_sha1"][:10] in line and "not renamed, not written" in line
    s2 = _store(root, OTHER)
    assert s2.open(_other()) == "match" and s2.root == own                                  # and it finds its own again
    n = _store(root)
    assert n.open(copy.deepcopy(FIRST)) == "match" and n.root == str(root) and n.census["pages"] == 2


def test_the_other_models_new_geometry_moves_only_its_own_store_aside(first):
    root, before = first
    _store(root, OTHER).open(_other())
    s = _store(root, OTHER)
    assert s.open(_other(row_kv=544)) == "new"
    own = f"{root}-{OTHER}"
    assert s.root == own and s.replaced.startswith(own + S.REPLACED_SUFFIX) and os.path.isdir(s.replaced)
    assert _look(root) == before and len(_beside(root)) == 2


def test_the_same_model_with_a_new_geometry_moves_its_store_aside_as_before(first):
    root, before = first
    want = copy.deepcopy(FIRST)
    want["l3d"]["row_kv"] = 544
    s = _store(root)
    assert s.open(want) == "new" and s.root == str(root) and s.census["pages"] == 0
    assert s.replaced.startswith(str(root) + S.REPLACED_SUFFIX) and _look(s.replaced) == before        # moved, never deleted


@pytest.mark.parametrize("other", ["weights_fp", "model_config_sha1"])
def test_one_fact_alone_does_not_make_it_this_model(first, other):
    """The same config file with other weights (a fine-tune), or the other way round: nobody can say that the files are this model's, so they stay where they are."""
    root, before = first
    want = copy.deepcopy(FIRST)
    want[other] = "0" * 40
    s = _store(root)
    assert s.open(want) == "new" and s.root == f"{root}-{NAME}" and s.replaced is None
    assert _look(root) == before and _beside(root) == [f"nc-direct-{NAME}"]


@pytest.mark.parametrize("what", ["no identity file", "an unreadable one", "not an object"])
def test_files_nobody_can_name_are_not_renamed_either(first, what):
    root, _ = first
    p = root / Lc.L3_IDENTITY_FILE
    if what == "no identity file":
        p.unlink()
    else:
        p.write_text("{" if what == "an unreadable one" else "[1]")
    before = _look(root)
    s = _store(root)
    assert s.open(copy.deepcopy(FIRST)) == "new" and s.root == f"{root}-{NAME}" and s.replaced is None
    assert _look(root) == before and _beside(root) == [f"nc-direct-{NAME}"]


def test_a_start_that_died_over_its_first_file_left_a_free_folder(tmp_path):
    root = tmp_path / "l3" / "nc-direct"
    root.mkdir(parents=True)
    (root / (Lc.L3_IDENTITY_FILE + ".w")).write_text("{")
    s = _store(root)
    assert s.open(copy.deepcopy(FIRST)) == "new" and s.root == str(root)


def test_a_folder_that_was_free_a_moment_ago_is_not_renamed(monkeypatch, tmp_path):
    """Two servers start at once: the other model's identity file appears between this one's look and its own file."""
    root = tmp_path / "l3" / "nc-direct"
    root.parent.mkdir()
    real, first = Lc.l3_persist_check_identity, [True]

    def check(directory, ident, dry):
        if first.pop() if first else False:
            root.mkdir()
            (root / Lc.L3_IDENTITY_FILE).write_text(json.dumps(FIRST))
        return real(directory, ident, dry)

    monkeypatch.setattr(Lc, "l3_persist_check_identity", check)
    s = _store(root, OTHER)
    assert s.open(_other()) == "new" and s.root == f"{root}-{OTHER}" and s.replaced is None
    assert json.loads((root / Lc.L3_IDENTITY_FILE).read_text()) == FIRST and _beside(root) == [f"nc-direct-{OTHER}"]


def test_a_folder_that_keeps_changing_hands_ends_the_looking(monkeypatch, first):
    root, before = first
    looks = []
    monkeypatch.setattr(S, "place", lambda d, ident, name="": looks.append(1) or (str(root), None))      # every look says "free", every file says "the first model's"
    with pytest.raises(RuntimeError, match="nothing is renamed, nothing is written"):
        _store(root, OTHER).open(_other())
    assert len(looks) == S.LOOKS and _look(root) == before and _beside(root) == []


def test_two_models_of_one_name_have_two_folders(first):
    root, before = first
    a, b, c = _other("a"), _other("b"), _other("c")
    roots = []
    for i in (a, b, a, b):
        s = _store(root, OTHER)
        s.open(i)
        roots.append(s.root)
    assert roots[:2] == roots[2:] and roots[0] == f"{root}-{OTHER}" and roots[1].startswith(roots[0] + "-")
    assert _look(root) == before
    third = S.place(str(root), c, OTHER)[0]
    os.makedirs(third)
    open(os.path.join(third, "x"), "w").close()
    with pytest.raises(RuntimeError, match="nothing is renamed, nothing is written"):
        _store(root, OTHER).open(c)
    assert _look(root) == before


def _run_write_thread(monkeypatch, root, ident, name, free_bytes=None, min_free="1"):
    """L3D's own write thread over ``root``: the tier's state and why behind it."""
    if free_bytes is not None:
        monkeypatch.setattr(L3.os, "statvfs", lambda p: types.SimpleNamespace(f_bavail=free_bytes, f_frsize=1))
    l3 = L3.L3D()
    l3.nat, l3.geo, l3.file_path = nat, _geo(), str(root)
    l3.store = _store(root, name, min_free=int(min_free) << 30)
    l3._l3wb_stop.set()
    l3._write_loop(ident)
    return l3, list(l3.done_q)


def test_without_room_for_a_folder_of_its_own_the_tier_stays_off_by_name(monkeypatch, first, caplog):
    root, before = first
    need = _geo().state_file(63) + _geo().page_file
    l3, done = _run_write_thread(monkeypatch, root, _other(), OTHER, free_bytes=(1 << 30) + need - 1)
    assert done[0][0] == "failed" and "no room" in done[0][1] and "another model" in done[0][1]
    assert any("FORMHP-L3D OFF" in r.getMessage() for r in caplog.records)
    assert _look(root) == before and _beside(root) == [] and not l3.store.ready.is_set()
    l3, done = _run_write_thread(monkeypatch, root, _other(), OTHER, free_bytes=(1 << 30) + need)
    assert done[0] == ("ready",) and _look(root) == before
    l3, done = _run_write_thread(monkeypatch, root, _other(), OTHER, free_bytes=0)          # its own folder is there already: it opens, and keeps within what it has
    assert done[0] == ("ready",) and l3.file_path == f"{root}-{OTHER}" and _look(root) == before


def test_the_tier_names_the_folder_it_really_uses(monkeypatch, first, caplog):
    """The READY line and the drain at SIGTERM read ``file_path``: the folder the files go to, not the one that was asked for."""
    root, _ = first
    caplog.set_level(logging.INFO)
    l3, done = _run_write_thread(monkeypatch, root, _other(), OTHER, min_free="0")
    assert done[0] == ("ready",) and l3.file_path == f"{root}-{OTHER}"
    assert any("READY identity=new" in r.getMessage() and f"dir={root}-{OTHER} " in r.getMessage() for r in caplog.records)
    l3, _done = _run_write_thread(monkeypatch, root, copy.deepcopy(FIRST), NAME, min_free="0")
    assert l3.file_path == str(root) and any("READY identity=match" in r.getMessage() and f"dir={root} " in r.getMessage() for r in caplog.records)
    # a store without a conversation is said, with the word that names its folder: a start that forgot to name it would begin anew elsewhere, unseen
    empty = [r.getMessage() for r in caplog.records if " EMPTY " in r.getMessage()]
    assert len(empty) == 1 and f"dir={root}-{OTHER} holds no conversation yet" in empty[0] and L3.ENV_DIR in empty[0]


def test_a_conversation_goes_to_the_models_own_folder_and_comes_back_from_it(monkeypatch, tmp_path):
    """The whole way with the real tree: the asked folder is another model's, the turn is written beside it, a restart finds it there."""
    root = tmp_path / "l3" / "nc-direct"
    root.mkdir(parents=True)
    (root / Lc.L3_IDENTITY_FILE).write_text(json.dumps(FIRST))
    before = _look(root)
    s1, prompt, _out, _states = _session(monkeypatch, root)
    assert s1.l3.store.root == f"{root}-dummy" and s1.l3.store.bytes_used() > 0
    s2 = _Server(monkeypatch, root)
    assert s2.verdict == "match" and s2.l3.store.root == s1.l3.store.root and s2.l3.store.census["pages"] > 0
    assert _look(root) == before


def test_the_launchers_way_keeps_another_models_store_too(monkeypatch, tmp_path):
    """solo_l3.attach (the file backend's store) follows the same rule."""
    root = tmp_path / "store"
    root.mkdir()
    (root / Lc.L3_IDENTITY_FILE).write_text(json.dumps(FIRST))
    (root / "a.bin").write_bytes(b"x")
    before = _look(root)
    monkeypatch.setattr(S, "wanted", lambda *a, **k: True)
    monkeypatch.setattr(Lc, "l3_persist_attach", lambda log, d, dry: (0, 0, 0))
    env = {S.STORAGE_DIR_ENV: str(root)}
    sa = types.SimpleNamespace(model_path=str(tmp_path / "m"), served_model_name=OTHER, kv_cache_dtype="auto", json_model_override_args=None)
    S.attach(sa, env)
    assert env[S.STORAGE_DIR_ENV] == f"{root}-{OTHER}" and _look(root) == before and _beside(root) == [f"store-{OTHER}"]
