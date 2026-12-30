# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1225 (FORMHP-L3D): what the builds before wrote to the disk is not read any more, stays where it is, and goes first when the store needs room.

A prompt whose new part was a whole number of 64 tokens filed its state a token too early. Whoever went on from it read a token twice, and so every key and value behind it is another text's -- under the right
name, for a page is named by its tokens. Neither file says so. And a page that is there is not written again: read with the new state beside it, it would come back. So states and pages have new endings.

Real here: the tree, the store, its files, its native index and its reads and writes (test_formhp_l3d_1221's server); three starts on one folder."""
from __future__ import annotations

import json
import os

import pytest

from flliper.srt import formhp_l3d as L3
from flliper.srt.mem_cache.storage.file import l3d_native as nat
from flliper.srt.pdflip.launcher import L3_IDENTITY_FILE
from flliper.test.ci.ci_register import register_cpu_ci

from test_formhp_l3d_1221 import _check_rows, _no_tier_left_behind, _Server, _session  # noqa: F401 -- with its fixture (autouse)

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

MORE = [7001 + i for i in range(40)]


def _files(root):
    return {os.path.relpath(os.path.join(d, f), root): open(os.path.join(d, f), "rb").read() for d, _s, fs in os.walk(root) for f in fs if not f.endswith(".json") and f != L3.HELD}


def _as_the_builds_before_wrote_them(root):
    """Their endings, their bytes. -> what lies there"""
    for name in _files(root):
        stem, ext = os.path.splitext(name)
        os.rename(root / name, root / (stem + {L3.PAGE_EXT: ".p", L3.STATE_EXT: ".s"}[ext]))
    said = json.loads((root / L3_IDENTITY_FILE).read_text())
    said["l3d"]["format"] = "l3d-1"                                                                  # (theirs, to the letter: another word here and this start moves the folder aside)
    (root / L3_IDENTITY_FILE).write_text(json.dumps(said, sort_keys=True, indent=1))
    got = _files(root)
    assert {os.path.splitext(x)[1] for x in got} == {".p", ".s"}
    return got


@pytest.fixture
def old(monkeypatch, tmp_path):
    """A conversation of an old build whose rows from token 128 on were computed on a text read twice. -> (folder, its files, the prompt, the answer)"""
    (tmp_path / "l3").mkdir()
    root, right = tmp_path / "l3" / "nc-direct", _Server.forward

    def wrong(self, req, start, end, tokens):
        right(self, req, start, end, tokens)
        for slot in self.pool.req_to_token[req.req_pool_idx, max(start, 128):max(end, 128)].tolist():
            for s in self.kv.full_kv_pool.layer_streams:
                s.host_k[slot] ^= 0x55

    with monkeypatch.context() as m:
        m.setattr(_Server, "forward", wrong)
        _s, prompt, out, _states = _session(m, root)
    return root, _as_the_builds_before_wrote_them(root), prompt, out


def test_a_start_on_an_old_folder_reads_nothing_and_deletes_nothing(monkeypatch, old):
    root, files, prompt, out = old
    s = _Server(monkeypatch, root)
    st, pages = s.l3.store, [x for x in files if x.endswith(".p")]
    assert s.verdict == "match" and st.replaced is None and st.root == str(root)                     # the same folder, the same identity
    assert st.census["pages"] == st.census["states"] == 0 and st.idx.count() == 0 and not st.states
    assert (st.census["old_pages"], st.census["old_states"]) == (len(pages), len(files) - len(pages)) and len(pages) >= 8
    assert st.bytes_used() == st.census["old_bytes"] == sum(map(len, files.values()))                # they count
    s.l3._evict()
    talk = list(prompt) + list(out) + MORE
    _req, lk, rj = s.arrive_and_restore("b", talk)
    assert rj is None and (lk is None or lk.answer is None)
    assert _files(root) == files


def test_the_page_that_is_written_anew_is_the_one_that_comes_back(monkeypatch, old):
    root, files, prompt, out = old
    s2, _p, _o, states = _session(monkeypatch, root)                                                 # the same conversation, computed whole by this build: it writes every page of it although one lies there
    mine = {k: v for k, v in _files(root).items() if k not in files}
    assert {os.path.splitext(k)[0] for k in mine if k.endswith(L3.PAGE_EXT)} == {os.path.splitext(k)[0] for k in files if k.endswith(".p")}
    assert {k: v for k, v in _files(root).items() if k in files} == files                            # (the old ones lie beside them)
    assert any(files[os.path.splitext(k)[0] + ".p"][L3.PAGE_HDR:] != v[L3.PAGE_HDR:] for k, v in mine.items() if k.endswith(L3.PAGE_EXT)), "the old rows were wrong, or this shows nothing"
    s3, talk = _Server(monkeypatch, root), list(prompt) + list(out) + MORE
    _req, lk, rj = s3.arrive_and_restore("b", talk)
    assert lk.answer is not None and rj.ok, rj.why
    assert rj.d == max(states)
    _check_rows(s3, s3.req("c", talk), talk, rj.d)


def test_the_old_ones_go_first_the_oldest_of_them_first_and_no_more_than_it_takes(monkeypatch, tmp_path, old):
    root, _files_old, _prompt, _out = old
    geo = _Server(monkeypatch, root).l3.geo
    folder = tmp_path / "small"
    (folder / "kv" / "ab").mkdir(parents=True)
    (folder / "st").mkdir()
    size, age = geo.page_file, {}

    def put(rel, t, n=size):
        (folder / rel).write_bytes(b"x" * n)
        os.utime(folder / rel, (t, t))
        age[rel] = t

    # new and old mixed in age, the new ones the older ones: the ending decides first, the age second
    for i in range(6):
        put(f"kv/ab/ab{i:014x}{L3.PAGE_EXT}", 1000 + i)
        put(f"kv/ab/ab{i:014x}{L3.OLD_PAGE_EXT}", 2000 + 10 * i)
    for i in range(3):
        put(f"st/{'c' * 64}_{i}_{'d' * 16}{L3.OLD_STATE_EXT}", 2005 + 20 * i)
        put(f"st/{'c' * 64}_{i}_{'e' * 16}{L3.STATE_EXT}", 1500 + i)
    total = len(age) * size
    monkeypatch.setattr(L3.Store, "_identity", lambda self, ident: "match")
    s = L3.Store(str(folder), geo, total, 0, nat)
    s.open({})
    assert (s.census["pages"], s.census["states"], s.census["old_pages"], s.census["old_states"]) == (6, 3, 6, 3) and s.bytes_used() == total
    assert s.evict_plan() == ([], 0, 0)                                                              # full, not over it: nothing goes
    order, gone = sorted((x for x in age if x.endswith((L3.OLD_PAGE_EXT, L3.OLD_STATE_EXT))), key=age.get), []
    order += sorted((x for x in age if x not in order), key=age.get)
    while s.bytes_used() > 0:
        s.budget = max(0, s.bytes_used() - size)                                                     # one file too many
        want = size + max(int(s.budget // 50), min(1 << 30, max(1, s.budget // 10)))
        used = s.bytes_used()
        paths, n, b = s.evict_plan()
        assert n == len(paths) >= 1 and b == n * size and used - s.bytes_used() == b and (n - 1) * size < want and (b >= want or not s.bytes_used())
        gone += [os.path.relpath(p, folder) for p in paths]
    assert gone == order and all((folder / x).exists() for x in gone)                                # (the plan names them; the unlink is the caller's)
    assert s.idx.count() == 0 and not s.states and s.old_pages is None and not s.old_states


def test_a_build_of_before_does_not_take_the_new_files_for_its_own(tmp_path):
    if nat.lib() is None:
        pytest.skip(f"native helper unavailable ({nat.failure()})")
    d = tmp_path / "kv" / "ab"
    d.mkdir(parents=True)
    (d / ("ab" + "0" * 14 + L3.PAGE_EXT)).write_bytes(b"x" * 4096)
    assert nat.KeyIndex(1024).census(str(tmp_path / "kv"), ".p") == (0, 0)
