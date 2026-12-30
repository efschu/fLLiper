"""nemochonk-422b-1222: a CPU expert is read ONCE, into its final place -- no private copy of the tier beside the shared file."""
import mmap
from types import SimpleNamespace as NS

import torch

from flliper.srt.layers.moe import formhp_cpu_store as CS


def _row(defer=None):
    e = NS(gu=torch.zeros(4, 8, dtype=torch.uint8), down=torch.zeros(2, 8, dtype=torch.uint8))
    if defer is not None:
        e._deferred = defer
    return e


def _reader(log):
    def read(l, e, gu, down):
        log.append((l, e))
        gu[:] = bytes([l + 1]) * len(gu)
        down[:] = bytes([e]) * len(down)

    read.close = lambda: log.append("zu")
    return read


def test_the_row_is_read_into_the_place_it_is_handed(monkeypatch):
    log = []
    monkeypatch.setitem(CS._DEFERRED, "read", _reader(log))
    e, gu, dn = _row((2, 9)), torch.zeros(4, 8, dtype=torch.uint8), torch.zeros(2, 8, dtype=torch.uint8)
    assert CS.read_deferred_row(e, gu, dn) and gu.eq(3).all() and dn.eq(9).all() and not e.gu.any()
    assert not CS.read_deferred_row(_row(), gu, dn) and log == [(2, 9)]


def test_rows_without_a_shared_place_are_read_into_their_own(monkeypatch):
    log = []
    monkeypatch.setitem(CS._DEFERRED, "read", _reader(log))
    a, b, c = _row((0, 5)), _row(), _row((1, 6))
    assert CS.fill_deferred({0: [a, b], 1: [c]}, threads=2) == 2
    assert a.gu.eq(1).all() and c.down.eq(6).all() and not b.gu.any()
    assert log[-1] == "zu" and CS._DEFERRED["read"] is None and CS.fill_deferred({0: [a]}) == 0


def test_the_relocation_reads_deferred_rows_into_the_file(monkeypatch):
    from flliper.srt.layers.moe import formhp_cpu_nvfp4_avx2 as K
    from flliper.srt.layers.moe import formhp_peer_cold as PC

    log = []
    monkeypatch.setitem(CS._DEFERRED, "read", _reader(log))

    class Row:
        def __init__(self, gu, down):
            self.gu, self.down, self.sg, self.su, self.sd = gu, down, 1.0, 1.0, 1.0

        def with_buffers(self, gu, down):
            return Row(gu, down)

    rows = {}
    for l in range(2):
        mm = mmap.mmap(-1, 4096)
        flat = torch.frombuffer(mm, dtype=torch.uint8)
        lst = []
        for r in range(3):
            e = Row(flat[r * 256:r * 256 + 128].view(4, 32), flat[r * 256 + 128:r * 256 + 192].view(2, 32))
            e._arena, e._placed = mm, True
            if (l, r) != (0, 0):
                e._deferred = (l, 10 + r)
            else:
                e.gu.fill_(77)
            lst.append(e)
        rows[l] = lst
    lay = PC.ColdShare.layout_for(rows)
    share = PC.ColdShare(mmap.mmap(-1, int(lay["size"])), lay)
    rep = PC.relocate_into_share(share, rows, threads=2)
    assert rep["experts"] == 6 and rep["kept_private"] == 0
    assert rows[0][0].gu.eq(77).all() and rows[1][2].gu.eq(2).all() and rows[1][2].down.eq(12).all()
    assert sorted(log) == [(0, 11), (0, 12), (1, 10), (1, 11), (1, 12)]
    assert CS.fill_deferred(rows) == 0
