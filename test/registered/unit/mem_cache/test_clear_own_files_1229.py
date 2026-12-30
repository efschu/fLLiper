"""A clear of the file backend's store removes the store's own files, and nothing else that lies in the folder.

It walked the folder with everything below it and removed every file, whoever had put it there. The folder is one a user names: their own files may lie in it,
other models' stores, a copy somebody keeps."""

import json
import os
import types

import pytest

from flliper.srt.mem_cache import hicache_storage as hs
from flliper.srt.mem_cache.storage.file import own_files as own

S, OTHER_RANK, BEFORE = "_Qwen-Qwen4_0a1b2c3d4e_0_1", "_Qwen-Qwen4_0a1b2c3d4e_2_3", "_Qwen-Qwen4_ffeeddccbb_0_1"
RECORDS = ("L3_IDENTITY.json", "L3_HELD", "L3_CAP.json", "L3_RANK_IDENTITY.P.json", "L3_FORMAT.json", "START_STORE.json")
#: What this backend calls its files (``hicache_storage``, ``canonical_page_store``, ``store_journal``, ``l3_anchor_policy``, ``pin_ledger``).
MINE = (f"ab/abcd{S}.bin", f"ab/abcd{S}.bin.crc706", f"ab/abcd{S}.bin.crc706.w4711", f"ab/abce.mamba{S}.bin.part706", f"ab/abce.mamba{S}.bin.slots706", f"ab/abcf{S}.bin.tmp.0123456789abcdef",
        f"ab/abdd{S}.bin.nonfinite706", f"ab/abdd{S}.bin.nonfinite706.crc706", f"ab/abde{S}.bin.csumbad706", f"zz/x-y{S}.bin", f"cdef{S}.bin", f"ab/abcd{OTHER_RANK}.bin", f"ab/abcd{BEFORE}.bin",
        "L3_JOURNAL.17.D-0.0a1b2c3d.jnl", "L3_INDEX.snap", "L3_INDEX.snap.w12.ab12cd.tmp", "L3_ANCHORS.jnl", "pins706/cp1.pin.json")
#: Somebody's: beside the shards, in one of them, with a name close to a page's, and whole folders, one with a store of another model in it.
THEIRS = ("notes.txt", "model.bin", "ab/photo.jpg", "ab/abcd_somebody.bin", f"cd/abcd{S}.bin", f"ab/abcd{S}.bin.bak", f"ab/abcd{S}.binary", "pins706/readme.txt", "L3_JOURNAL.txt",
          "nc-direct/st/00", "conversations/kv/0", f"l3-other-0123456789/ab/abcd{S}.bin", f"fotos/abcd{S}.bin")


def _lay(root, names, body=b"x" * 8192):
    for n in names:
        p = os.path.join(root, n)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "wb") as f:
            f.write(body)
    return [os.path.join(root, n) for n in names]


def _all(root):
    return {os.path.relpath(os.path.join(d, f), root) for d, _dirs, files in os.walk(root) for f in files}


def _recorded(root):
    with open(os.path.join(root, "L3_SUFFIXES.P.json"), "w") as f:
        json.dump({"group": "P", "suffixes": [OTHER_RANK], "were": [BEFORE]}, f)
    return "L3_SUFFIXES.P.json"


def test_what_goes_and_what_stays(tmp_path):
    """MUTANTS: everything goes (as it was) / every ``.bin`` goes / a page in a shard its name does not belong to goes / the records go with the pages / a folder is walked."""
    root = str(tmp_path)
    _lay(root, (*MINE, *RECORDS, *THEIRS))
    rec = _recorded(root)
    gone, freed, left = own.remove(root, (S, *own.recorded_suffixes(root)), hs.page_shard)
    assert _all(root) == {*RECORDS, *THEIRS, rec} and gone == len(MINE)
    assert left.files + left.folders == len(THEIRS) and left.folders == 4 and len(left.names) == own.SAID
    assert own.say(left).endswith(f"and {len(THEIRS) - own.SAID} more")
    assert own.remove(root, (S,), hs.page_shard)[0] == 0                                  # (again: nothing of its own is there any more)


def test_a_link_and_a_folder_with_a_pages_name_stay(tmp_path):
    outside = tmp_path / "outside.bin"
    outside.write_bytes(b"x")
    root = tmp_path / "store"
    (root / "ab").mkdir(parents=True)
    os.symlink(outside, root / "ab" / f"abcd{S}.bin")
    (root / "ab" / f"abce{S}.bin").mkdir()
    os.symlink(tmp_path, root / "cd")                                                     # (a shard that leads elsewhere)
    (tmp_path / f"cdef{S}.bin").write_bytes(b"x")
    assert own.remove(str(root), (S,), hs.page_shard)[0] == 0 and outside.exists() and (tmp_path / f"cdef{S}.bin").exists()


def test_without_a_suffix_no_page_is_its_own(tmp_path):
    """MUTANT: no suffix ends every name, so all pages of everybody go."""
    _lay(str(tmp_path), MINE[:3])
    assert own.remove(str(tmp_path), ("", ""), hs.page_shard)[0] == 0


def test_a_file_another_rank_has_removed_is_no_error(tmp_path, monkeypatch):
    """Every rank of a group clears the same folder."""
    _lay(str(tmp_path), MINE)
    real = os.unlink

    def twice(p, *a, **k):
        real(p, *a, **k)
        raise FileNotFoundError(p)

    monkeypatch.setattr(own.os, "unlink", twice)
    own.remove(str(tmp_path), (S, OTHER_RANK, BEFORE), hs.page_shard)
    assert not _all(str(tmp_path))


def _backend(root, **extra):
    return hs.HiCacheFile(hs.HiCacheStorageConfig(tp_rank=0, tp_size=1, pp_rank=0, pp_size=1, attn_cp_rank=0, attn_cp_size=1, is_mla_model=False, enable_storage_metrics=False, is_page_first_layout=True,
                                                  model_name="Qwen/Qwen4", extra_config={"min_free_space": "0", **extra}), file_path=root)


def test_the_backend_itself(tmp_path, monkeypatch, caplog):
    """The real store, with pages it has written: they go, the files of others stay, count against its cap and are named; what is stored after it is found again."""
    import torch

    monkeypatch.delenv("FLLIPER_HICACHE_FILE_BACKEND_STORAGE_DIR", raising=False)
    root = str(tmp_path)
    theirs = [n for n in THEIRS if S not in n]
    _lay(root, theirs)
    b = _backend(root, max_size="1Gi")
    page = torch.full((4096,), 7, dtype=torch.uint8)
    keys = [f"{i:02x}" * 32 for i in range(6)]
    assert all(b.set(k, page) for k in keys) and all(b.exists(k) for k in keys)
    with caplog.at_level("WARNING"):
        assert b.clear() is True
    assert not any(b.exists(k) for k in keys) and set(theirs) <= _all(root) and not [n for n in _all(root) if n.endswith(b.config_suffix + ".bin")]
    assert "HICACHE-CLEAR" in caplog.text and "notes.txt" in caplog.text
    assert b._evictor.stats()["num_entries"] == 0 and b._evictor.stats()["foreign_bytes"] > 0
    assert b.set(keys[0], page) and b.get(keys[0], torch.zeros(4096, dtype=torch.uint8)) is not None


def test_the_names_a_store_is_asked_for_are_all_there():
    """``_own_suffixes``: this group's of today and of the rules before, and what the groups wrote down."""
    f = object.__new__(hs.HiCacheFile)
    f.file_path = "/nowhere"
    f._group_scan_suffixes, f._old_scan_suffixes, f._good_scan_suffixes = lambda: ("_new",), lambda: ("_old",), lambda shared: {"_good": "_new"}
    assert set(f._own_suffixes()) == {"_new", "_old", "_good"}


@pytest.mark.parametrize("name", [n.rsplit("/", 1)[-1] for n in MINE if ".bin" in n])
def test_every_name_of_a_page_is_read_as_one(name):
    assert own._PAGE.fullmatch(name)[1].endswith((S, OTHER_RANK, BEFORE))


def test_the_index_and_what_a_clear_empties_beside_the_files(tmp_path):
    """The order inside ``clear``: the evictor hears how much of others stays."""
    heard = []
    f = object.__new__(hs.HiCacheFile)
    f.file_path, f._l3idx, f._l3idx_tried, f.metadata_cache = str(tmp_path), None, True, None
    f._own_suffixes, f._evictor = lambda: (S,), types.SimpleNamespace(clear=heard.append)
    _lay(str(tmp_path), (MINE[0], "notes.txt"))
    os.sync()
    assert f.clear() is True and _all(str(tmp_path)) == {"notes.txt"} and heard == [os.stat(tmp_path / "notes.txt").st_blocks * 512]
