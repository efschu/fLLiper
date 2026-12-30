"""formhp-pincensus-1126 (280): which tensors hold torch's pinned host memory -- Z1D66 "pinned held=11266 posts=1390", a pin of 3 MiB
failed, a stage pass and the server ended; the sum was known, the owners were not."""
from __future__ import annotations

import inspect
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import torch  # noqa: E402

from flliper.srt import formhp_pf2b_switches as SW  # noqa: E402
from flliper.srt import formhp_pin_census as PC  # noqa: E402


def test_280_the_block_is_the_next_power_of_two():
    assert PC.bucket(0) == 0 and PC.bucket(1) == 1 and PC.bucket(4096) == 4096 and PC.bucket(4097) == 8192
    # the parking buffer of a 64-block pass (5 layers x 131072 rows x 2560 x 2 B) takes twice the block of a 40-block pass
    assert PC.bucket(5 * 131072 * 2560 * 2) == 4096 << 20 and PC.bucket(5 * 81920 * 2560 * 2) == 2048 << 20


def test_280_every_storage_once_grouped_by_shape_largest_block_first():
    park = torch.zeros(5, 64, 6, dtype=torch.bfloat16)                 # "pinned"
    view = park[1:3]                                                    # a view of it: the same storage, not counted again
    stage = [torch.zeros(1000, dtype=torch.uint8) for _ in range(3)]    # three staging buffers of one shape
    plain = torch.zeros(1 << 16, dtype=torch.uint8)                     # pageable: not counted
    pinned_ids = {id(park), id(view)} | {id(t) for t in stage}
    c = PC.census([park, view, plain, "no tensor", *stage], pinned=lambda t: id(t) in pinned_ids)
    assert c["n"] == 4 and c["bytes"] == 5 * 64 * 6 * 2 + 3000
    assert c["bucket_bytes"] == PC.bucket(3840) + 3 * 1024 == 4096 + 3072
    assert c["groups"][((5, 64, 6), "bfloat16")] == [1, 3840, 4096] and c["groups"][((1000,), "uint8")] == [3, 3000, 3072]
    ls = PC.lines(c)
    assert len(ls) == 2 and "1 x bfloat16[5, 64, 6]" in ls[0] and "3 x uint8[1000]" in ls[1]
    assert len(PC.lines(c, top=1)) == 2 and "smaller tensor(s) of 1 shape(s)" in PC.lines(c, top=1)[1]
    # an object that cannot be asked is passed over
    class Odd(torch.Tensor):
        pass

    assert PC.census([object()], pinned=lambda t: True)["n"] == 0


def test_280_the_switch_file_asks_once_per_new_value(monkeypatch):
    got = []
    monkeypatch.setattr(PC, "log_census", lambda tag="-": got.append(tag))
    monkeypatch.setitem(PC._LAST, "tag", None)
    assert PC.on_switches({}) is False and PC.on_switches({PC.SWITCH_ENV: None}) is False and PC.on_switches({PC.SWITCH_ENV: "0"}) is False
    assert PC.on_switches({PC.SWITCH_ENV: "nach-206k"}) is True and got == ["nach-206k"]
    assert PC.on_switches({PC.SWITCH_ENV: "nach-206k"}) is False, "the same value again: no second walk"
    assert PC.on_switches({PC.SWITCH_ENV: "b", "FLLIPER_FORMHP_PF2B_HOST_WIDE": "8"}) is True and got[-1] == "b"

    def boom(tag="-"):
        raise RuntimeError("gc")

    monkeypatch.setattr(PC, "log_census", boom)
    assert PC.on_switches({PC.SWITCH_ENV: "c"}) is False, "an instrument never ends the poll thread"
    assert PC.SWITCH_ENV.startswith(SW.PREFIX), "a name the switch file takes"
    src = inspect.getsource(SW.start)
    assert "_pc.on_switches(changed)" in src and src.index('changed = apply("poll")') < src.index("_pc.on_switches(changed)")


def test_280_the_census_of_this_process_runs_and_is_logged(monkeypatch):
    lines = []
    monkeypatch.setattr(PC.logger, "info", lambda fmt, *a: lines.append(fmt % a))
    keep = torch.zeros(4, 4)                                             # noqa: F841 -- a live tensor for the walk (pageable here: counted 0)
    c = PC.log_census("test")
    assert c["n"] == 0 and len(lines) == 1 and "FORMHP-PIN-CENSUS pid=" in lines[0] and "tag=test" in lines[0]


def test_280b_a_registered_mapping_counts_at_its_size_not_as_an_allocator_block():
    """Z1D71: "TP1: 54 page-locked CPU tensor storage(s) hold 36863 MiB (65536 MiB as the allocator's power-of-two blocks); the allocator
    holds 0 MiB" -- the form ring (torch.frombuffer over an mmap, cudaHostRegister), counted as if torch's allocator had cut it."""
    import mmap

    mm = mmap.mmap(-1, 3000)
    ring = torch.frombuffer(mm, dtype=torch.uint8)                     # a foreign buffer: not resizable
    own = torch.zeros(3000, dtype=torch.uint8)
    c = PC.census([ring, own], pinned=lambda t: True)
    assert c["n"] == 2 and c["bytes"] == 6000 and c["registered_n"] == 1 and c["registered_bytes"] == 3000
    assert c["bucket_bytes"] == 3000 + 4096, "the mapping at its size, the allocator's block rounded up"
    assert c["groups"][((3000,), "uint8")] == [2, 6000, 7096]
    assert PC._allocator_owned(object()) is True
    del ring, c
    mm.close()
