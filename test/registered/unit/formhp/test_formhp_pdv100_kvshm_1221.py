"""pd-v100 B2 (21.12.2026): the sparse-MQA K/V host copy in /dev/shm shared with the V100 prefill group (formhp_pdv100_kvshm, the third
allocation path of formhp_kvstream._host_copy_alloc; user vi variant S).

Pinned (CPU: the files and mappings are the real ones, the CUDA registration is the card's): with FLLIPER_PDV100_KVSHM set, every host
copy buffer rank 0 allocates is a file of its own with the list beside it; a second mapping (the V100 process) sees rank 0's writes and
rank 0 sees its writes, by slot; the buffers are named by attention layer (K then V, layer by layer); unset = the old forms; a prefix under
/dev/shm/flliper-formhp is refused; the files of a gone rank 0 are swept at the next first call."""

from __future__ import annotations

import fcntl
import json
import os

import pytest
import torch

from flliper.srt import formhp_kvstream as KS
from flliper.srt import formhp_pdv100_kvshm as KV
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


@pytest.fixture
def pfx(tmp_path, monkeypatch):
    p = str(tmp_path / "pdv100-kvhost")
    monkeypatch.setenv(KV.ENV, p)
    monkeypatch.setattr(KV, "_REGIONS", [])
    monkeypatch.setattr(KV, "_SWEPT", False)
    return p


def test_rank0_buffers_are_shared_files_by_layer(pfx):
    rows, rb, layers = 40, 272, [3, 7]
    mine = [KS._host_copy_alloc((rows, rb), 8) for _ in range(2 * len(layers))]
    assert all(t.shape == (rows, rb) and t.dtype == torch.uint8 for t, _ in mine)
    idx = KV._index_path(pfx)
    assert os.path.exists(idx) and len([f for f in os.listdir(os.path.dirname(pfx)) if f.endswith(".kv")]) == 4
    regs = KV.attach_all(idx, register=False)
    by = KV.layers_from(regs, layers)
    assert sorted(by) == layers and by[7][1].shape == (rows, 1, rb)
    mine[3][0][11] = 0x5A                                            # rank 0 writes layer 7's V, slot 11
    assert bool((by[7][1][11] == 0x5A).all())
    by[3][0][29, 0, :8] = 7                                         # the V100 process writes layer 3's K, slot 29
    assert bool((mine[0][0][29, :8] == 7).all()) and not bool(mine[1][0][29].any())


def test_unset_is_the_old_form(tmp_path, monkeypatch):
    monkeypatch.delenv(KV.ENV, raising=False)
    t, ptr = KS._host_copy_alloc((16, 272), 4)
    assert t.shape == (16, 272) and not any(f.endswith(".kv") for f in os.listdir(tmp_path))


def test_operation_prefix_is_refused(monkeypatch):
    monkeypatch.setenv(KV.ENV, "/dev/shm/flliper-formhp-nemochonk/kv")
    with pytest.raises(KV.KvShmError, match="never under"):
        KV.on()


def test_files_of_a_gone_rank0_are_swept(pfx):
    dead = 2 ** 22 + 12345
    while os.path.exists(f"/proc/{dead}"):
        dead += 1
    stale = [f"{pfx}-{dead}-0.kv", f"{pfx}-{dead}.json"]
    for p in stale:
        open(p, "w").close()
    KS._host_copy_alloc((8, 272), 4)
    assert not any(os.path.exists(p) for p in stale)
    assert os.path.exists(f"{pfx}-{os.getpid()}-0.kv")


def test_own_pid_leftovers_of_another_container_are_swept(pfx):
    # pd54: rank 0 is pid 61 in every container -- the operation's files stayed and the candidate's O_EXCL create
    # died; at the first alloc files named with this process's pid are another container's: swept when nobody holds them
    stale = [f"{pfx}-{os.getpid()}-0.kv", f"{pfx}-{os.getpid()}-1.kv", f"{pfx}-{os.getpid()}.json"]
    for p in stale:
        with open(p, "wb") as f:
            f.write(b"\x5a" * 64)
    t, _ = KS._host_copy_alloc((8, 272), 4)
    assert os.path.getsize(f"{pfx}-{os.getpid()}-0.kv") == 8 * 272 and not bool(t.any())      # a fresh buffer, not the leftover's bytes
    assert not os.path.exists(f"{pfx}-{os.getpid()}-1.kv")                                     # the second leftover gone (swept)
    with open(KV._index_path(pfx)) as f:
        assert [r["path"] for r in json.load(f)["regions"]] == [f"{pfx}-{os.getpid()}-0.kv"]


def test_a_held_leftover_is_left_and_bypassed(pfx):
    p = f"{pfx}-{os.getpid()}-0.kv"
    with open(p, "wb") as f:
        f.write(b"\x5a" * 64)
    fd = os.open(p, os.O_RDONLY)
    fcntl.flock(fd, fcntl.LOCK_SH)                                   # a live holder (a stage of an earlier generation)
    try:
        t, _ = KS._host_copy_alloc((8, 272), 4)
        with open(p, "rb") as f:
            assert f.read() == b"\x5a" * 64                         # untouched
        assert os.path.exists(f"{pfx}-{os.getpid()}-0.1.kv") and not bool(t.any())
        with open(KV._index_path(pfx)) as f:
            assert json.load(f)["regions"][0]["path"] == f"{pfx}-{os.getpid()}-0.1.kv"
    finally:
        os.close(fd)


def test_held_sees_a_shared_lock_across_open_files(tmp_path):
    p = str(tmp_path / "x.kv")
    open(p, "w").close()
    assert not KV.held(p)
    fd = os.open(p, os.O_RDONLY)
    fcntl.flock(fd, fcntl.LOCK_SH)
    try:
        assert KV.held(p)
    finally:
        os.close(fd)
    assert not KV.held(p) and KV.held(str(tmp_path / "missing.kv"))
