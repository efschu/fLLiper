"""P0E invariant I4 (decision 03.11. after 230bb): every committed KV / qsa / mamba file is in the index of the NEXT attach -- after a SIGTERM
shutdown and after a hard death -- and the depth probe finds the prefix.

THE DESIGN (store_journal.py, read and pinned here): ``L3_INDEX.snap`` is written at an attach (by whoever loads first) and folds the earlier boots'
journals; every writer appends ``R`` / ``C`` / ``E`` lines to its own journal with an UNBUFFERED ``os.write`` on an O_APPEND fd -- the kernel has the line
when ``commit`` returns, so SIGTERM and SIGKILL lose nothing; only a host reboot / power loss can (the snapshot's kernel boot id then differs: ``load_index``
returns None and the attach walks the directory once -- ``sweep_s`` 0.22 s for 1298 files = 0.17 ms per file, ~25 s for 140k files, in the attach, never
on the scheduler thread). A snapshot of 1298 entries next to 13871 KV files at 230bb is therefore the attach-time snapshot, not a loss.
"""
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(__file__)

import os
import tempfile
import time
import unittest
from unittest import mock

from flliper.srt.mem_cache.storage.file import store_journal as sj

SFX = "_Qwen3.8-Flash-Next-ABLITERATED-NVFP4-dealignai_42c1951087"


def _h(i):
    return f"{i:064x}"


def _put(d, stem, n=64, t=None):
    p = os.path.join(d, stem + ".bin")
    with open(p, "wb") as f:
        f.write(b"x" * n)
    if t is not None:
        os.utime(p, (t, t))
    return p


class _Idx:
    def __init__(self, stems):
        self.s = set(stems)

    def has(self, stems):
        return [x in self.s for x in stems]


class TestPersistence(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.d = self._td.name
        self.addCleanup(self._td.cleanup)

    def _boot1(self, n_kv=20):
        """Boot 1: attach (the snapshot of 5 old files), then the writers commit n_kv KV pages + their index pages + 2 anchors through the journal."""
        now = time.time()
        old = [(now - 9000 + i, _h(1000 + i) + SFX, 64) for i in range(5)]
        for _m, st, _s in old:
            _put(self.d, st, t=_m)
        with mock.patch.dict(os.environ, {"FLLIPER_PDFLIP_L3_EPOCH": "1000"}):
            sj.persist(self.d, iter(old), len(old), sj.attach_epoch())
            jw = sj.JournalWriter(self.d, "D-t0-p0-c0")
        written = []
        for i in range(n_kv):
            for st in (_h(i) + SFX, f"{_h(i)}.qsa_indexer{SFX}"):
                jw.write("R", time.time(), 64, st)
                _put(self.d, st)
                jw.write("C", time.time(), 64, st)
                written.append(st)
        for a in (700, 701):
            st = f"{_h(a)}.mamba{SFX}"
            jw.write("R", time.time(), 64, st)
            _put(self.d, st)
            jw.write("C", time.time(), 64, st)
            written.append(st)
        return old, written

    def test_after_a_hard_death_the_next_attach_has_every_committed_file(self):
        """No snapshot after the attach one (SIGKILL / SIGTERM alike): snapshot + the journal give every stem."""
        old, written = self._boot1()
        with mock.patch.dict(os.environ, {"FLLIPER_PDFLIP_L3_EPOCH": "2000"}):
            items, why = sj.load_index(self.d, own_path=None, skip_epoch_from=sj.attach_epoch())
        self.assertIsNotNone(items, why)
        self.assertEqual(set(items), {st for _m, st, _s in old} | set(written), why)
        self.assertEqual(len(items), 5 + len(written))

    def test_the_depth_probe_finds_the_prefix_in_the_reloaded_index(self):
        from flliper.srt.pdflip.front_store import StorePresence

        _old, written = self._boot1(n_kv=20)
        with mock.patch.dict(os.environ, {"FLLIPER_PDFLIP_L3_EPOCH": "2000"}):
            items, _why = sj.load_index(self.d, own_path=None, skip_epoch_from=sj.attach_epoch())
        sp = StorePresence(_Idx(items), SFX, 64, False, all_pages=("qsa_indexer",))
        hashes = [_h(i) for i in range(20)]
        pages, kv = sp._pages(hashes, {}, (0,))
        self.assertEqual((pages, kv), (20, 20), "KV + qsa_indexer of all 20 pages are in the reloaded index")

    def test_a_journal_line_is_in_the_kernel_when_commit_returns_not_buffered(self):
        jw = sj.JournalWriter(self.d, "D-t0-p0-c0")
        jw.write("C", time.time(), 64, _h(1) + SFX)
        with open(jw.path, "rb") as f:                      # read through another descriptor, the writer neither flushed nor closed
            data = f.read()
        self.assertIn((_h(1) + SFX).encode(), data)

    def test_a_host_reboot_walks_the_directory_once_and_finds_every_file(self):
        """The fallback: another kernel boot id -> ``load_index`` says None -> the sweep. Every file of the directory is indexed by the walk."""
        from test_l3_anchor_policy_1102 import _ev

        old, written = self._boot1()
        with mock.patch.object(sj, "kernel_boot_id", lambda: "another-boot"):
            items, why = sj.load_index(self.d, own_path=None)
        self.assertIsNone(items)
        self.assertIn("kernel boot id", why)
        ev = _ev(self.d, max_size=10 ** 9)                  # the walk (iter_existing over the directory)
        files = {n[:-4] for n in os.listdir(self.d) if n.endswith(".bin")}
        self.assertEqual(set(ev._lru), files)
        self.assertEqual(len(files), 5 + len(written))


if __name__ == "__main__":
    unittest.main()
