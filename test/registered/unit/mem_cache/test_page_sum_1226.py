# SPDX-License-Identifier: Apache-2.0
"""PAGE-SUM (qwen-1226): a K/V or index page that comes back from the disk store is the page that was written, or it is not there.

With the C helper itself and files on a real filesystem: what the writers leave in the file's attribute, what every reader does with a page whose bytes, length or name are others, that a page of an older server is read and counted, that
size and bytes of a page are those of before, and that the switch turns while the server runs. Then the store's readers above it (``HiCacheFile``): the file is put aside, the page is a miss, it can be written again."""

from __future__ import annotations

import os
import shutil
import struct
import threading
import types
import zlib

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt.mem_cache import hicache_storage as HS  # noqa: E402
from flliper.srt.mem_cache.canonical_page_store import CanonicalExtentWindow  # noqa: E402
from flliper.srt.mem_cache.hicache_storage import HiCacheFile  # noqa: E402
from flliper.srt.mem_cache.storage.file import pageio  # noqa: E402
from flliper.srt.mem_cache.storage.file.hicache_arena import ShmArena  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=15, suite="base-a-test-cpu")
pytestmark = pytest.mark.skipif(shutil.which("gcc") is None, reason="needs gcc")

ATTR, TOTAL, SFX = "user.flliper.sum", 12288, "_NF_sum"


@pytest.fixture(autouse=True)
def _on(monkeypatch):
    monkeypatch.delenv(pageio.SUM_ENV, raising=False)


@pytest.fixture
def pio():
    p = pageio.load()
    assert p is not None
    return p


@pytest.fixture
def d(tmp_path):
    """A directory whose files take attributes (the container's own /tmp may not)."""
    for root in (tmp_path, "/dev/shm", os.getcwd()):
        probe = os.path.join(str(root), f"sum-probe-{os.getpid()}")
        try:
            with open(probe, "wb"):
                pass
            os.setxattr(probe, ATTR, b"x")
            base = os.path.join(str(root), f"sum-{os.getpid()}-{tmp_path.name}")
            os.makedirs(base, exist_ok=True)
            yield base
            shutil.rmtree(base, ignore_errors=True)
            return
        except OSError:
            continue
        finally:
            if os.path.exists(probe):
                os.unlink(probe)
    pytest.fail("no filesystem here takes attributes")


def page(seed=1, total=TOTAL):
    return torch.randint(0, 255, (total,), dtype=torch.uint8, generator=torch.Generator().manual_seed(seed))


def aligned(total=TOTAL):
    """(what holds the memory, a target of ``total`` bytes at a page's start: O_DIRECT reads into it in place)"""
    raw = torch.zeros(total + 4096, dtype=torch.uint8)
    off = (-raw.data_ptr()) % 4096
    return raw, raw[off:off + total]


def write(pio, path, data, **kw):
    total = int(data.numel())
    return pio.write_pages([path], [total], [((0, total),)], [data.data_ptr()], True, **kw)[0]


READERS = ("one", "threads", "threads past the cache", "held", "held past the cache")


def read(pio, path, how, total=TOTAL, name=None):
    """-> (status, the bytes that came)"""
    _raw, out = aligned(total)
    if how == "one":
        return pio.read_pages([path], [total], [((0, total),)], [out.data_ptr()], True)[0], out
    if how.startswith("threads"):
        return pio.read_pages_mt([path], [total], [((0, total),)], [out.data_ptr()], True, 2, direct=how != "threads")[0], out
    fd = os.open(path, os.O_RDONLY | (os.O_DIRECT if how != "held" else 0))
    try:
        return pio.read_fds([fd], [0], [total], [out.data_ptr()], [name or path])[0][0], out
    finally:
        os.close(fd)


def change(path, at=5000):
    """One bit of the file is another, everything else of it stays (the attribute too)."""
    fd = os.open(path, os.O_RDWR)
    b = os.pread(fd, 1, at)
    os.pwrite(fd, bytes([b[0] ^ 4]), at)
    os.fsync(fd)
    os.close(fd)


def counts(pio, before=None):
    c = pio.sum_counts()
    return c if before is None else {k: c[k] - before[k] for k in c if c[k] != before[k]}


# ---------------------------------------------------------------------------------------------------------------- the helper
@pytest.mark.parametrize("direct", [False, True])
def test_the_writer_leaves_the_sum_in_the_file_and_nothing_else_changes(pio, d, direct):
    path, data, c0 = f"{d}/k{SFX}.bin", page(), counts(pio)
    assert write(pio, path, data, direct=direct) == 0
    magic, crc, total, name = struct.unpack("<IIQQ", os.getxattr(path, ATTR))
    assert (magic, total) == (0x314D5553, TOTAL) and open(path, "rb").read() == bytes(data.numpy()) and os.listdir(d) == [f"k{SFX}.bin"]
    # the usual CRC32C and FNV-1a, computed here
    want = 0xFFFFFFFF
    for b in bytes(data.numpy()):
        want ^= b
        for _ in range(8):
            want = (want >> 1) ^ (0x82F63B78 if want & 1 else 0)
    h = 0xCBF29CE484222325
    for b in f"k{SFX}.bin".encode():
        h = ((h ^ b) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    assert (crc, name) == (want ^ 0xFFFFFFFF, h) and counts(pio, c0) == {"set": 1}


@pytest.mark.parametrize("how", READERS)
def test_every_reader_takes_the_page_that_was_written_and_no_other(pio, d, how):
    a, b, c0 = f"{d}/a{SFX}.bin", f"{d}/b{SFX}.bin", None
    assert write(pio, a, page(1)) == 0 and write(pio, b, page(2)) == 0
    c0 = counts(pio)
    st, out = read(pio, a, how)
    assert st == 0 and torch.equal(out, page(1)) and counts(pio, c0) == {"right": 1}
    change(a)
    os.utime(a, (1_000_000, 1_000_000))
    c0 = counts(pio)
    assert read(pio, a, how)[0] == 5 and counts(pio, c0) == {"wrong": 1}
    assert os.stat(a).st_mtime == 1_000_000, "a page that is not there is nobody's recent page"
    # another page's file under this name, whole and right in itself
    os.replace(b, a)
    assert read(pio, a, how)[0] == 5


@pytest.mark.parametrize("how", READERS)
def test_a_page_without_a_sum_is_read_and_counted(pio, d, how):
    path = f"{d}/old{SFX}.bin"
    with open(path, "wb") as f:
        f.write(bytes(page(3).numpy()))
    c0 = counts(pio)
    st, out = read(pio, path, how)
    assert st == 0 and torch.equal(out, page(3)) and counts(pio, c0) == {"bare": 1}
    os.setxattr(path, ATTR, b"something else's")            # no sum of ours: like none
    assert read(pio, path, how)[0] == 0


def test_a_file_of_another_length_is_no_page_even_if_its_reader_does_not_ask(pio, d):
    path = f"{d}/k{SFX}.bin"
    assert write(pio, path, page()) == 0
    with open(path, "ab") as f:
        f.write(bytes(4096))
    _raw, out = aligned(TOTAL + 4096)
    assert pio.read_pages([path], [-1], [((0, TOTAL + 4096),)], [out.data_ptr()], False) == [5]
    os.truncate(path, TOTAL)
    assert read(pio, path, "one")[0] == 0
    magic, crc, total, name = struct.unpack("<IIQQ", os.getxattr(path, ATTR))
    os.setxattr(path, ATTR, struct.pack("<IIQQ", magic, crc, total + 1, name))
    assert read(pio, path, "one")[0] == 5, "the number of bytes is looked at by itself"


def test_the_switch_turns_while_the_server_runs(pio, d, monkeypatch):
    a, b = f"{d}/a{SFX}.bin", f"{d}/b{SFX}.bin"
    monkeypatch.setenv(pageio.SUM_ENV, "0")
    c0 = counts(pio)
    assert write(pio, a, page(1)) == 0 and os.listxattr(a) == []
    monkeypatch.setenv(pageio.SUM_ENV, "1")
    assert write(pio, b, page(2)) == 0 and ATTR in os.listxattr(b)
    change(b)
    assert [read(pio, b, how)[0] for how in READERS] == [5] * len(READERS)
    monkeypatch.setenv(pageio.SUM_ENV, "0")
    assert [read(pio, b, how)[0] for how in READERS] == [0] * len(READERS)
    assert counts(pio, c0) == {"set": 1, "wrong": len(READERS)}


def test_no_thread_of_a_load_reads_by_the_old_switch_while_another_one_tells_the_library(pio, d, monkeypatch):
    """A load's pages are read by several threads. The first of them that finds the switch turned tells the library; until it has, the others' pages would be checked, or not, as before the turn."""
    path = f"{d}/a{SFX}.bin"
    assert write(pio, path, page(1)) == 0
    change(path)
    assert read(pio, path, "one")[0] == 5
    real, telling, go, got = pio._lib.hicache_sum_set, threading.Event(), threading.Event(), []

    def slow(below):
        telling.set()
        assert go.wait(20)
        real(below)

    monkeypatch.setattr(pio._lib, "hicache_sum_set", slow)
    monkeypatch.setenv(pageio.SUM_ENV, "0")
    first, second = threading.Thread(target=pio._sums), threading.Thread(target=lambda: got.append(read(pio, path, "one")[0]))
    first.start()
    assert telling.wait(20)
    second.start()
    second.join(1.0)                                                # (it waits for the first one; one that does not is through by now)
    go.set()
    first.join(20), second.join(20)
    assert got == [0]


@pytest.mark.parametrize("turn", ["0", "1"])
def test_a_thread_that_asked_before_the_switch_was_turned_does_not_turn_it_back(pio, d, monkeypatch, turn):
    """Two threads begin a batch each and the switch is turned between them; the first one's answer, from before the turn, comes last."""
    path = f"{d}/a{SFX}.bin"
    assert write(pio, path, page(1)) == 0
    change(path)
    monkeypatch.setenv(pageio.SUM_ENV, "1" if turn == "0" else "0")
    pio._sums()
    real, asked, turned = pageio.page_sum_on, threading.Event(), threading.Event()

    def on():
        answer = real()
        if threading.current_thread() is late and not asked.is_set():
            asked.set()
            assert turned.wait(20)
        return answer

    late = threading.Thread(target=pio._sums)
    monkeypatch.setattr(pageio, "page_sum_on", on)
    late.start()
    assert asked.wait(20)
    monkeypatch.setenv(pageio.SUM_ENV, turn)
    pio._sums()
    told = pio._sum_below
    turned.set()
    late.join(20)
    assert not late.is_alive() and pio._sum_below == told == (pageio.SUM_BELOW if turn == "1" else 0)
    monkeypatch.setattr(pio, "_sums", lambda: None)                 # (the read itself asks nothing: what the library was told last)
    assert read(pio, path, "one")[0] == (5 if turn == "1" else 0)


def test_a_state_keeps_its_own_checksum_and_gets_none_here(pio, d):
    path, data = f"{d}/state{SFX}.bin", page(1, pageio.SUM_BELOW)
    assert write(pio, path, data) == 0 and os.listxattr(path) == []
    small = f"{d}/page{SFX}.bin"
    assert write(pio, small, page(1, pageio.SUM_BELOW - 4096)) == 0 and os.listxattr(small) == [ATTR]
    assert HS.L3_CSUM_MIN_BYTES == pageio.SUM_BELOW, "every width has one of the two"


def test_a_page_of_several_writers_has_no_sum_and_a_part_of_one_is_not_checked(pio, d, monkeypatch):
    path, data, half = f"{d}/k{SFX}.bin", page(), TOTAL // 2
    assert pio.write_pages([path], [TOTAL], [((0, half),)], [data.data_ptr()], True) == [1]
    c0 = counts(pio)
    assert pio.write_pages([path], [TOTAL], [((half, half),)], [data[half:].data_ptr()], True) == [0]
    assert os.listxattr(path) == [] and counts(pio, c0) == {}
    os.unlink(path)
    # in one go, in two extents that follow each other: that is the whole page
    assert pio.write_pages([path], [TOTAL], [((0, half), (half, half))], [data.data_ptr()], True) == [0] and os.listxattr(path) == [ATTR]
    change(path)
    c0, (_raw, out) = counts(pio), aligned()
    assert pio.read_pages([path], [TOTAL], [((0, half),)], [out.data_ptr()], False) == [0] and counts(pio, c0) == {"part": 1}
    # a part file somebody left behind with his sum on it (he did not get as far as the rename): whoever completes it another way does not publish that sum
    for whole, on in ((False, "1"), (True, "0")):
        os.unlink(path)
        with open(path + ".part706", "wb") as f:
            f.truncate(TOTAL)
        os.setxattr(path + ".part706", ATTR, struct.pack("<IIQQ", 0x314D5553, 1, TOTAL, 2))
        monkeypatch.setenv(pageio.SUM_ENV, on)
        pieces = [((0, TOTAL),)] if whole else [((0, half),), ((half, half),)]
        assert [pio.write_pages([path], [TOTAL], [e], [data[e[0][0]:].data_ptr()], True, direct=whole)[0] for e in pieces][-1] == 0
        monkeypatch.setenv(pageio.SUM_ENV, "1")
        assert os.listxattr(path) == [] and read(pio, path, "one")[0] == 0
    # the two halves in the wrong order are not the page front to back: said as a part, never as wrong
    assert pio.read_pages([path], [TOTAL], [((half, half), (0, half))], [out.data_ptr()], False) == [0]


def built(tmp_path, name, more="", *flags):
    """The helper, built once more with other flags and a file beside it."""
    import ctypes
    import subprocess

    c, so, src = tmp_path / f"{name}.c", tmp_path / f"{name}.so", os.path.dirname(pageio.__file__)
    c.write_text("#include <errno.h>\n#include <sys/types.h>\n" + more)
    subprocess.run(["gcc", "-O2", "-shared", "-fPIC", "-pthread", *flags, f"-I{src}", "-o", str(so), f"{src}/pageio.c", str(c)], check=True)
    return pageio.PageIO(ctypes.CDLL(str(so)))


SAYS_NO = ("int no_set(int f, const char *n, const void *v, size_t s, int g) { errno = EOPNOTSUPP; return -1; }\nssize_t no_get(int f, const char *n, void *v, size_t s) { errno = EOPNOTSUPP; return -1; }\n",
           "-Dfsetxattr=no_set", "-Dfgetxattr=no_get")


def test_a_filesystem_that_takes_no_attributes_gets_its_page_all_the_same(d, tmp_path):
    """With a kernel that says no to every attribute: the page is written, read, and counted as one without a sum."""
    p, path = built(tmp_path, "no", *SAYS_NO), f"{d}/k{SFX}.bin"
    assert write(p, path, page()) == 0 and read(p, path, "one")[0] == 0
    assert {k: v for k, v in p.sum_counts().items() if v} == {"unset": 1, "bare": 1}


def test_every_start_shows_on_the_stores_own_disk_that_the_check_strikes(d, tmp_path, monkeypatch, caplog, pio):
    c0 = counts(pio)
    assert pio.prove_sums(d) == "" and os.listdir(d) == [] and counts(pio, c0) == {}, "nothing of it stays, not in the figures either"
    be = store(f"{d}/l3")
    with caplog.at_level("INFO"):
        be._l3_page_sum_shown()
    assert "FORMHP-PAGE-SUM ON, shown at this start" in caplog.text and os.listdir(f"{d}/l3") == []
    no = built(tmp_path, "none", *SAYS_NO)
    monkeypatch.setattr(pageio, "_loaded", no)
    with caplog.at_level("INFO"):
        be._l3_page_sum_shown()
    assert "FORMHP-PAGE-SUM not here: the filesystem takes no attributes" in caplog.text and not any(r.levelname == "ERROR" for r in caplog.records)
    # what a start says if it does not strike: no attributes, attributes that are taken and never given back, a directory that is not there
    assert "takes no attributes" in built(tmp_path, "no", *SAYS_NO).prove_sums(d)
    blind = built(tmp_path, "blind", "ssize_t no_get(int f, const char *n, void *v, size_t s) { errno = ENODATA; return -1; }\n", "-Dfgetxattr=no_get")
    assert blind.prove_sums(d) == "a right page was read as 0, one with another bit as 0" and os.listdir(d) == ["l3"]
    monkeypatch.setattr(pageio, "_loaded", blind)
    with caplog.at_level("INFO"):
        be._l3_page_sum_shown()
        assert "FORMHP-PAGE-SUM BLIND: a right page was read as 0, one with another bit as 0" in caplog.text
        monkeypatch.setenv(pageio.SUM_ENV, "0")
        be._l3_page_sum_shown()
    assert "FORMHP-PAGE-SUM off (FLLIPER_HICACHE_L3_PAGE_SUM=0)" in caplog.text and pio.prove_sums(d) == "switched off"
    monkeypatch.delenv(pageio.SUM_ENV)
    assert pio.prove_sums(f"{d}/nowhere") != ""


def test_the_store_shows_it_when_it_starts():
    import inspect

    assert "self._l3_page_sum_shown()" in inspect.getsource(HiCacheFile.__init__)


def test_the_header_is_part_of_the_name_of_the_built_library(monkeypatch, tmp_path):
    """A change of the checksum alone must not run the library of before."""
    from flliper.srt.mem_cache.storage.file import l3d_native

    for mod in (pageio, l3d_native):
        before = mod._build_path()
        real = open

        def other(path, *a, **k):
            f = real(path, *a, **k)
            if str(path).endswith("crc32c.h"):
                data = f.read()
                f.close()
                import io
                return io.BytesIO(data + b"/* */") if isinstance(data, bytes) else io.StringIO(data + "/* */")
            return f

        monkeypatch.setattr("builtins.open", other)
        after = mod._build_path()
        monkeypatch.setattr("builtins.open", real)
        assert before != after, mod.__name__


# ---------------------------------------------------------------------------------------------------------------- the store
class _KVPage:
    pass


def store(root, arena=None, **of_the_evictor):
    from flliper.srt.mem_cache.storage.file.lru_file_evictor import LRUFileEvictor

    os.makedirs(root, exist_ok=True)
    be = object.__new__(HiCacheFile)
    be.__dict__.update(file_path=str(root), _known_shards=set(), _legacy_flat=False, _key_geom={"is_mla_model": False}, metadata_cache=None, dcp_owner_mode=False, canonical_kv_page=_KVPage(),
                       _canonical_kv_extents=CanonicalExtentWindow(TOTAL, ((0, TOTAL),)), canonical_qsa_page=None, canonical_mamba_blob=None, canonical_draft_page=None, kv_config_suffix=SFX,
                       _kv_config_suffix_is_group_wide=True, config_suffix=SFX + "_0_1", _config_suffix_is_group_wide=False, _canonical_probe_mismatch=lambda: None, _l3idx=None, _l3idx_tried=True,
                       _arenas={TOTAL: arena} if arena is not None else {})
    be._evictor = LRUFileEvictor(str(root), SFX, tp_rank=0, writes_shared_keys=False, path_for_stem=be._existing_path, iter_existing=be._iter_existing_files, **of_the_evictor)
    if arena is not None:
        be._arena_for = lambda total_bytes: arena
        be._arena_dir = lambda: "there"
    else:
        be._arena_dir = lambda: None
    return be


def keys(n):
    return [f"p{i:02d}" + "ab" * 30 for i in range(n)]


def put(be, pio, key, data):
    path = be._sharded_path(be._get_suffixed_key(key))
    be._ensure_shard_dir(path)
    assert write(pio, path, data) == 0
    return path


def test_the_fill_of_the_host_cache_leaves_a_wrong_page_out(pio, d, caplog):
    arena = ShmArena(f"{d}/arena.bin", TOTAL, 8)
    be, ks = store(f"{d}/l3", arena), keys(3)
    paths = [put(be, pio, k, page(i)) for i, k in enumerate(ks)]
    change(paths[1])
    stems = [be._get_suffixed_key(k) for k in ks]
    with caplog.at_level("INFO"):
        be.arena_fill_from_disk(arena, stems, TOTAL)
    slots, states = arena.find_slots_np(stems)
    assert [int(s) == 2 for s in states] == [True, False, True]
    assert bytes(arena.slot_view(int(slots[2]), TOTAL)) == bytes(page(2).numpy())
    assert not os.path.exists(paths[1]) and os.path.exists(paths[1] + HS.L3_CSUM_BAD_SUFFIX), "kept under a name no server reads"
    said = "\n".join(r.getMessage() for r in caplog.records)
    assert "FORMHP-PAGE-SUM WRONG n=" in said and "site=fill" in said and "FORMHP-PAGE-SUM on: " in said
    # computed again, written again, read again
    assert write(pio, paths[1], page(1)) == 0
    be.arena_fill_from_disk(arena, stems, TOTAL)
    assert int(arena.find_slots_np(stems)[1][1]) == 2


@pytest.mark.parametrize("way", ["batch", "one"])
def test_a_page_read_straight_to_its_target_is_a_miss_when_it_is_wrong(pio, d, way):
    be, ks = store(f"{d}/l3"), keys(2)
    paths = [put(be, pio, k, page(i)) for i, k in enumerate(ks)]
    change(paths[0])
    to = [torch.zeros(TOTAL, dtype=torch.uint8) for _ in ks]
    got = be.batch_get(ks, to) if way == "batch" else [be._get_canonical_slice(k, be._canonical_kv_extents, t) for k, t in zip(ks, to)]
    assert got[0] is None and torch.equal(got[1], page(1))
    assert not os.path.exists(paths[0]) and os.path.exists(paths[0] + HS.L3_CSUM_BAD_SUFFIX)


BIG = HS.L3_CSUM_MIN_BYTES                                       # the smallest page that is too large for a sum of this kind: a recurrent state


def state(be, key, seed, what="right"):
    """A state on the disk, its checksum in the file beside it, and what became of them since. -> (path, the bytes that were written)"""
    numbers = torch.randn(BIG // 4, generator=torch.Generator().manual_seed(seed))
    if what == "no number":
        numbers[BIG // 8] = float("nan")                         # (written that way, its checksum is right)
    raw, path = numbers.view(torch.uint8), be._sharded_path(be._get_suffixed_key(key))
    be._ensure_shard_dir(path)
    with open(path, "wb") as f:
        f.write(bytes(raw.numpy()))
    if what != "no checksum":
        assert HS.l3_csum_write(path, zlib.crc32(raw.numpy()), BIG)
    if what == "a bit":
        change(path, BIG // 2 + 1)
    return path, raw


@pytest.mark.parametrize("threads", ["1", "8"])
@pytest.mark.parametrize("way", ["batch", "one"])
@pytest.mark.parametrize("what, aside", [("right", None), ("a bit", HS.L3_CSUM_BAD_SUFFIX), ("no number", HS.L3_STATE_BAD_SUFFIX), ("no checksum", None)])
def test_a_state_read_past_the_full_host_ram_is_asked_what_the_fill_asks(pio, d, monkeypatch, caplog, way, what, aside, threads):
    """Host RAM has places for a few states. Are they taken, a state comes back from the disk straight into a row of its own, and nobody looked at its checksum."""
    monkeypatch.setenv(HS.L3_CHECK_THREADS_ENV, threads)
    monkeypatch.setattr(HS, "_STATE_LAYOUTS", {BIG: [[(at, BIG // 4, 4, "f4")] for at in range(0, BIG, BIG // 4)]})
    monkeypatch.setattr(HiCacheFile, "_l3_csum_bad_n", 0, raising=False)
    be, ks = store(f"{d}/l3"), [k + HS._MAMBA_TAIL for k in keys(2)]
    be.canonical_mamba_blob = CanonicalExtentWindow(BIG, ((0, BIG),))
    (path, raw), (_path, other) = state(be, ks[0], 1, what), state(be, ks[1], 2)
    to = [torch.zeros(BIG, dtype=torch.uint8) for _ in ks]
    with caplog.at_level("INFO"):
        got = be.batch_get(ks, to) if way == "batch" else [be.get(k, t) for k, t in zip(ks, to)]
    assert torch.equal(got[1], other), "the one beside it is there"
    if aside is None:
        assert torch.equal(got[0], raw) and os.path.exists(path)
    else:
        assert got[0] is None and not os.path.exists(path) and os.path.exists(path + aside), "kept under a name no server reads"
        assert be.get(ks[0], to[0]) is None, "and it is not found again"
    first = {"right": (1, 0, 0), "a bit": (0, 0, 1), "no number": (1, 0, 0), "no checksum": (0, 1, 0)}[what]
    said = [r.getMessage() for r in caplog.records if "recurrent states: " in r.getMessage()]
    assert said[0].endswith("; recurrent states: %d read and right, %d without a checksum, %d wrong" % first), "said at the first one"
    assert (be.__dict__.get("_l3_csum_ok", 0), be.__dict__.get("_l3_csum_legacy", 0), HiCacheFile._l3_csum_bad_n) == (first[0] + 1, *first[1:])


def test_what_nobody_could_check_is_said_at_once(pio, d, monkeypatch, caplog):
    """The line comes at every doubling of the pages; who wants to know that nothing came back unchecked cannot wait for that. A number that is not said again has not grown."""
    monkeypatch.setattr(HiCacheFile, "_l3_csum_bad_n", 0, raising=False)
    be, right, bare = store(f"{d}/l3"), f"{d}/right{SFX}.bin", f"{d}/bare{SFX}.bin"
    assert write(pio, right, page(1)) == 0 and write(pio, bare, page(2)) == 0
    os.removexattr(bare, ATTR)

    def said(*paths):
        caplog.clear()
        assert [read(pio, p, "one")[0] for p in paths] == [0] * len(paths)
        with caplog.at_level("INFO"):
            be._l3_page_sums_said(pio)
        return [int(m.split(" read and right, ")[1].split(" ")[0]) for m in (r.getMessage() for r in caplog.records) if "FORMHP-PAGE-SUM" in m]

    first = pio.sum_counts()["bare"]
    monkeypatch.setattr(HS, "L3_PAGE_SUM_SAY_S", 0.0)
    assert said(*[right] * 40) == [first] and said(right) == [] and said(bare) == [first + 1] and said(right) == [] and said(bare, bare) == [first + 3]
    monkeypatch.setattr(HS, "L3_PAGE_SUM_SAY_S", 3600.0)
    assert said(bare) == [] and said() == [], "a line a second at most"
    monkeypatch.setattr(HS, "L3_PAGE_SUM_SAY_S", 0.0)
    assert said() == [first + 4], "none is forgotten for it"
    # and a state without its checksum
    monkeypatch.setattr(be, "_l3_csum_legacy", 1, raising=False)
    assert said() == [first + 4] and caplog.records[-1].getMessage().endswith("recurrent states: 0 read and right, 1 without a checksum, 0 wrong")


def test_with_every_place_in_use_a_wrong_state_fills_no_row_and_the_one_computed_again_is_taken(pio, d, monkeypatch):
    """The whole way of a state that comes back while host RAM's one place for them is in use. A wrong one is answered like one that is not there and its row stays empty: who asked goes on from an earlier state and computes the rest
    (``anchor_async_read``, ``UnifiedRadixCache._aor_blob_read``, ``HybridCacheController._page_transfer``). What was computed is written under the same name, and that one is taken."""
    from flliper.srt.mem_cache.hicache_storage import PoolName, PoolTransfer
    from flliper.srt.mem_cache.pool_host.arena_mamba_pool import ArenaMambaPoolHost

    class Rows(ArenaMambaPoolHost):
        def get_dummy_flat_data_page(self):
            return torch.zeros(BIG, dtype=torch.uint8)

        def set_from_flat_data_page(self, index, data_page):
            self.filled.append((int(index), data_page.clone()))

    monkeypatch.setattr(HS, "_STATE_LAYOUTS", {BIG: [[(0, BIG, 4, "f4")]]})
    arena, another = ShmArena(f"{d}/states.bin", BIG, 1), page(9, BIG)
    assert arena.write(["another"], [BIG], [((0, BIG),)], [another.data_ptr()]) == [1]
    assert arena.ref_slots([int(arena.find_slots(["another"])[0][0])], +1) == 1
    be, pool, key = store(f"{d}/l3", arena), object.__new__(Rows), keys(1)[0]
    be.canonical_mamba_blob, be.registered_pools = CanonicalExtentWindow(BIG, ((0, BIG),)), {PoolName.MAMBA: pool}
    pool.__dict__.update(filled=[], arena=arena, arena_slots=1, staging_rows=4, size=4, page_size=1, _page_bytes=BIG, free_slots=torch.arange(4), lock=threading.RLock(), _read_ph_next=0)

    def ask():
        ids = pool.alloc_read(1)
        return be.batch_get_v2([PoolTransfer(name=PoolName.MAMBA, host_indices=ids, keys=[key])])[PoolName.MAMBA], int(ids[0])

    path, _raw = state(be, key + HS._MAMBA_TAIL, 1, "a bit")
    answer, row = ask()
    assert answer == [False] and 0 <= row < 4 and pool.filled == []
    assert not os.path.exists(path) and os.path.exists(path + HS.L3_CSUM_BAD_SUFFIX)
    assert ask()[0] == [False] and pool.filled == [], "it is not there any more"
    assert state(be, key + HS._MAMBA_TAIL, 3)[0] == path
    answer, row = ask()
    assert answer == [True] and [i for i, _b in pool.filled] == [row] and torch.equal(pool.filled[0][1], state(be, key + HS._MAMBA_TAIL, 3)[1])


def test_a_file_that_cannot_be_put_aside_is_not_found_again(pio, d, monkeypatch):
    """A store that is read-only by now would hand the same page out for ever."""
    be, ks = store(f"{d}/l3"), keys(2)
    paths = [put(be, pio, k, page(i)) for i, k in enumerate(ks)]
    stems = [be._get_suffixed_key(k) for k in ks]
    assert set(be._stat_stems(stems)) == set(stems)
    monkeypatch.setattr(HS.os, "replace", lambda *a: (_ for _ in ()).throw(OSError(30, "Read-only file system")))
    be._l3_page_wrong(stems[0], paths[0], "fill")
    assert set(be._stat_stems(stems)) == {stems[1]}


@pytest.mark.parametrize("gone_before", [False, True])
def test_a_state_that_is_evicted_takes_its_checksum_file_with_it(pio, d, gone_before):
    be = store(f"{d}/l3", extra_config={"max_size": "1G"})
    ev, big = be._evictor, HS.L3_CSUM_MIN_BYTES
    paths = {}
    for k, total in (("state", big), ("page", TOTAL)):
        stem = be._get_suffixed_key(keys(1)[0].replace("p00", k))
        path = be._sharded_path(stem)
        be._ensure_shard_dir(path)
        assert ev.reserve(stem, total) and write(pio, path, page(1, total)) == 0
        assert HS.l3_csum_write(path, 7, total)
        ev.commit(stem)
        paths[k] = (stem, path)
    if gone_before:
        os.unlink(paths["state"][1])
    with ev._lock:
        for stem, _path in paths.values():
            assert ev._evict_one_lru_locked(only_stem=stem)[0] == "evicted"
    assert not os.path.exists(paths["state"][1]) and not os.path.exists(paths["state"][1] + HS.L3_CSUM_SUFFIX)
    assert not os.path.exists(paths["page"][1]) and os.path.exists(paths["page"][1] + HS.L3_CSUM_SUFFIX), "a page has none, nobody looks for one"
