# SPDX-License-Identifier: Apache-2.0
"""Which ranks register the shared CPU rows, and the directory the file may be asked to lie in (a tmpfs of 2 MiB pages)."""
import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")
import pytest
import torch

sys.path.insert(0, os.path.dirname(__file__))
from test_formhp_peercold_1026 import _ggml_arenas, _place_into, _three_ranks

from flliper.srt.layers.moe import formhp_peer_cold as PC


@pytest.mark.parametrize("value,v100", [(None, True), ("1", True), ("0", False), ("off", False)])
def test_who_registers(monkeypatch, value, v100):
    monkeypatch.delenv(PC.PIN_V100_ENV, raising=False)
    if value is not None:
        monkeypatch.setenv(PC.PIN_V100_ENV, value)
    assert not PC.pins_share("host", True)
    assert PC.pins_share("peer1", True) and PC.pins_share("peer2", True)      # a 3080 computes from these rows in place
    assert PC.pins_share("peer3", False) is v100


def test_the_file_lies_in_the_directory_asked_for(tmp_path, monkeypatch):
    own = tmp_path / "huge"
    own.mkdir()
    monkeypatch.setenv(PC.SHARE_DIR_ENV, str(own))
    seen, asked, real = [], [], PC._map_file
    monkeypatch.setattr(PC, "_map_file", lambda path, size, ask_huge=True: (seen.append(path), asked.append(ask_huge), real(path, size, ask_huge))[2])
    arenas = _ggml_arenas(1, 2)
    got = _three_ranks(lambda rv: PC.open_cold_share(rv, arenas if rv.rank == 0 else None, pin=False))
    assert all(g[0] is not None and g[0].backing == "dir" for g in got), got
    assert len(seen) == 3 and len(set(seen)) == 1 and os.path.dirname(seen[0]) == str(own)      # the host maps it by its name, too
    assert asked == [False] * 3                                                                 # its mount gives the large pages that are free
    host, peer = got[0][0], got[2][0]
    host.publish(_place_into(host, arenas))
    assert torch.equal(peer.expert_view(0, 1).gu, arenas[0][1].gu) and not list(own.iterdir())


def test_a_directory_without_room_is_left_by_name(tmp_path, monkeypatch):
    monkeypatch.setenv(PC.SHARE_DIR_ENV, str(tmp_path / "small"))
    (tmp_path / "small").mkdir()
    monkeypatch.setenv("FLLIPER_FORMHP_SHM_DIR", str(tmp_path))
    st = os.statvfs(str(tmp_path))
    monkeypatch.setattr(PC.os, "statvfs", lambda d: type("S", (), {"f_bavail": 1, "f_frsize": st.f_frsize})())
    with pytest.raises(OSError, match="the shared rows need"):
        PC._share_dir(1 << 20)
    arenas = _ggml_arenas(1, 2)
    got = _three_ranks(lambda rv: PC.open_cold_share(rv, arenas if rv.rank == 0 else None, pin=False))
    assert all(g[0] is not None and g[0].backing in ("memfd", "file") for g in got), got          # the ordinary way serves


def test_a_board_only_share_does_not_ask_for_it(tmp_path, monkeypatch):
    monkeypatch.setenv(PC.SHARE_DIR_ENV, str(tmp_path / "nowhere"))
    got = _three_ranks(lambda rv: PC.open_cold_share(rv, None, pin=False, board_only=True))
    assert all(g[0] is not None and g[0].backing != "dir" for g in got), got


def test_a_folder_of_its_own_asks_the_kernel_for_no_huge_page(tmp_path, monkeypatch):
    """A tmpfs mounted ``huge=always`` gives what lies free in one piece; asking for more made the kernel swap the server out (27.12. 17:02). A file elsewhere is asked for as before."""
    from flliper.srt.layers.moe import formhp_peer_cold as fpc

    asked = []

    class Map(fpc.mmap.mmap):
        def madvise(self, *a):
            asked.append(a)

    monkeypatch.setattr(fpc.mmap, "mmap", Map)
    path = tmp_path / "rows"
    path.write_bytes(bytes(8192))
    for ask, want in ((False, []), (True, [(fpc.mmap.MADV_HUGEPAGE,)])):
        asked.clear()
        mm = fpc._map_file(str(path), 8192, ask_huge=ask)
        mm[5] = 7
        assert asked == want and path.read_bytes()[5] == 7
        mm.close()
