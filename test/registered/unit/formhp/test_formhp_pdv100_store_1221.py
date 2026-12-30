"""pd-v100 A1 (21.12.2026): the P group's host store of the routed experts in the TurboMind form (formhp_pdv100_store).

Built ONCE into a form file (formhp_formstore's
format), read and pinned at the boot into ONE shared host block, a block = one copy into a slot, the stage runs on the slot.

Pinned here (CPU; 1Cat's ops = line v100's layout-scrambling emulation, its stage honouring the group -> slot map):
* a small Mistral-format checkpoint (line v100's ml5_checkpoint) -> the file: complete, the TM layout's probe in the header, no bad record;
* the boot load of the rotating ordinals in the PLAN's order (not the file's) gives the file's records byte for byte, the index beside the
  shared block, a second process's attach sees the same bytes;
* a slot holding one block: its strided views + pointer tables compute the per-expert reference of the checkpoint's experts;
* an expert the TM form cannot hold is a zero record named in ``bad``; the slot block computes it beside the stages from the checkpoint;
* a flipped byte fails its crc (the shared block is removed), another checkpoint's file and another TM layout are refused by name.
Mutants: the block's slot offset by the ORDINAL instead of its place in the plan, the field views strided by the field's bytes -- caught.
"""

from __future__ import annotations

import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_formhp_v100_ml5_1220 as V1  # noqa: E402  -- line v100's ml5 checkpoint + its emulation of 1Cat's TurboMind ops
from test_formhp_pdv100_moe_1221 import TmOpsIds  # noqa: E402

from flliper.srt import formhp_pdv100_moe as MO  # noqa: E402
from flliper.srt import formhp_pdv100_store as ST  # noqa: E402
from flliper.srt.layers.moe import formhp_formstore as FS  # noqa: E402
from flliper.srt.models import mistral_large_5 as M  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

H, I, E, K = 128, 256, 8, 3
CLAMP = 16.0


def rel(a, b):
    return ((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-12)).item()


def _stage(ops=None):
    return MO.TmStage(ops or TmOpsIds(), H, I, "cpu")


def _live_low(o, e, w1, s1, w2, s2):
    """Expert (0, 3): unit 5 of w1 carries e8m0 code 90 (2^-37) and its column of w2 is live: line v100's spec refuses it."""
    if (o, e) == (0, 3):
        s1 = s1.clone()
        w2 = w2.clone()
        s1[5, :] = 90
        w2[:, 2] |= 0x20                                           # unit 5 = the high nibble of byte 2: a non-zero code in its column
    return w1, s1, w2, s2


@pytest.fixture
def ck(tmp_path):
    d = str(tmp_path / "ml5")
    return d, V1.ml5_checkpoint(d, H=H, I=I, E=E, K=K)


@pytest.fixture
def ck_low(tmp_path):
    d = str(tmp_path / "ml5low")
    return d, V1.ml5_checkpoint(d, H=H, I=I, E=E, K=K, tweak=_live_low)


def _raw(truth, o):
    return {"w1": torch.stack([truth[(o, e)]["up_proj"][0] for e in range(E)]), "s1": torch.stack([truth[(o, e)]["up_proj"][1] for e in range(E)]),
            "w2": torch.stack([truth[(o, e)]["down_proj"][0] for e in range(E)]), "s2": torch.stack([truth[(o, e)]["down_proj"][1] for e in range(E)])}


def _act(x):
    return M.clamped_relu2(x, CLAMP, True)


def _exact_ref(raw, latent, ids, w):
    acc = torch.zeros(latent.shape[0], latent.shape[1], dtype=torch.float32)
    for e in torch.unique(ids).tolist():
        rows, cols = (ids == e).nonzero(as_tuple=True)
        w1 = M.mxfp4_decode(raw["w1"][e], raw["s1"][e], torch.float32)
        w2 = M.mxfp4_decode(raw["w2"][e], raw["s2"][e], torch.float32)
        h = torch.nn.functional.linear(latent[rows].float(), w1).to(torch.float16)
        y = torch.nn.functional.linear(_act(h).float(), w2).to(torch.float16)
        acc.index_add_(0, rows, y.float() * w[rows, cols, None].float())
    return acc


def _route(seed=3, s_n=29):
    g = torch.Generator().manual_seed(seed)
    latent = (torch.randn(s_n, H, generator=g) * 0.5).to(torch.float16)
    ids = torch.stack([torch.randperm(E, generator=g)[:K] for _ in range(s_n)])
    w = torch.softmax(torch.randn(s_n, K, generator=g), 1)
    return latent, ids, w


def _built(ck, tmp_path, stage=None):
    d, truth = ck
    lines = []
    path = ST.build(d, stage=stage or _stage(), device="cpu", out=str(tmp_path / "store.bin"), log=lines.append)
    return d, truth, path, lines


def _file_block(path, o):
    hdr = FS.read_header(path)
    n = int(hdr["n_experts"]) * int(hdr["stride"])
    with open(path, "rb") as f:
        f.seek(int(hdr["data_off"]) + o * n)
        return torch.frombuffer(bytearray(f.read(n)), dtype=torch.uint8)


def test_build_writes_the_tm_records(ck, tmp_path):
    st = _stage()
    d, truth, path, lines = _built(ck, tmp_path, st)
    hdr = FS.read_header(path)
    assert hdr["form"] == ST.FORM and hdr["complete"] and hdr["bad"] == [] and hdr["n_layers"] == 2 and hdr["n_experts"] == E
    assert hdr["geometry"]["layout"] == ST.layout_probe(st) and ST.check_for_stage(hdr, st) is None
    assert hdr["fingerprint"] == FS.checkpoint_fingerprint(d)
    assert any("built" in ln for ln in lines)
    # a record IS tm_expert's bytes of the checkpoint's expert
    fields, _, stride = ST.record_fields(st)
    blk = _file_block(path, 1)
    t = MO.tm_expert(st, truth[(1, 5)])
    for f in fields:
        a = 5 * stride + f["offset"]
        assert torch.equal(blk[a:a + f["nbytes"]], t[f["name"]].contiguous().view(torch.uint8).reshape(-1))


def test_boot_load_in_plan_order_and_attach(ck, tmp_path):
    d, truth, path, _ = _built(ck, tmp_path)
    shm = str(tmp_path / "pdv100-store.blk")
    pb, idx = ST.load_rotating(path, [1, 0], shm, ckpt=d, readers=3)
    try:
        assert idx.ordinals == [1, 0] and os.path.exists(shm + ".json")
        for o in (0, 1):
            assert torch.equal(ST.block_view(pb, idx, o), _file_block(path, o))
        idx2 = ST.StoreIndex.load(shm + ".json")
        pb2 = ST.attach(idx2)
        assert torch.equal(pb2.t, pb.t) and idx2.offset(0) == idx.block_bytes
        pb2.release()
    finally:
        pb.release()
    assert not os.path.exists(shm)


def test_boot_load_into_a_private_block(ck, tmp_path):
    d, truth, path, _ = _built(ck, tmp_path)
    pb, idx = ST.load_rotating(path, [1], None, ckpt=d)
    try:
        assert idx.shm_path == "" and pb.path == "" and torch.equal(ST.block_view(pb, idx, 1), _file_block(path, 1))
    finally:
        pb.release()


def _check_slot(ck, tmp_path, o=0):
    d, truth, path, _ = _built(ck, tmp_path)
    st = _stage()
    pb, idx = ST.load_rotating(path, [1, 0], str(tmp_path / "s.blk"), ckpt=d)
    try:
        slot = torch.empty(idx.block_bytes, dtype=torch.uint8)
        blk0 = ST.slot_block(st, slot, idx)                         # once a slot
        slot.copy_(ST.block_view(pb, idx, o))                       # a block streamed into it
        blk = ST.with_side(blk0, idx, o, ST.checkpoint_raw(d, H, I))
        latent, ids, w = _route()
        got = MO.routed_tm(latent, ids, w, blk, _act, st)
        want = _exact_ref(_raw(truth, o), latent, ids, w)
        assert rel(got, want) < 2e-3, f"{rel(got, want):.2e}"
        return blk, idx
    finally:
        pb.release()


def test_slot_block_computes_the_checkpoints_experts(ck, tmp_path):
    for o in (0, 1):
        _check_slot(ck, tmp_path, o)


def test_refused_expert_is_a_named_zero_record_computed_beside(ck_low, tmp_path):
    d, truth, path, _ = _built(ck_low, tmp_path)
    hdr = FS.read_header(path)
    assert [b[:2] for b in hdr["bad"]] == [[0, 3]] and "refused" in hdr["bad"][0][2]
    _, _, stride = ST.record_fields(_stage())
    assert not bool(_file_block(path, 0)[3 * stride:4 * stride].any())
    blk, idx = _check_slot(ck_low, tmp_path, 0)
    assert idx.bad_of(0) == [3] and sorted(blk.side) == [3] and bool(blk.refused[3])


def test_flipped_byte_fails_its_crc(ck, tmp_path):
    d, truth, path, _ = _built(ck, tmp_path)
    hdr = FS.read_header(path)
    _, _, stride = ST.record_fields(_stage())
    with open(path, "r+b") as f:
        off = int(hdr["data_off"]) + (1 * E + 6) * stride + 77
        f.seek(off)
        b = f.read(1)
        f.seek(off)
        f.write(bytes([b[0] ^ 0x10]))
    shm = str(tmp_path / "c.blk")
    with pytest.raises(ST.StoreError, match=r"crc .*\(1, 6\)"):
        ST.load_rotating(path, [0, 1], shm, ckpt=d)
    assert not os.path.exists(shm)


def test_foreign_file_and_layout_are_refused(ck, tmp_path):
    d, truth, path, _ = _built(ck, tmp_path)
    other = str(tmp_path / "other")
    V1.ml5_checkpoint(other, H=H, I=I, E=E, K=K, seed=9, pattern="M-*EMEME")
    with pytest.raises(ST.StoreError, match="fingerprint"):
        ST.load_rotating(path, [0], str(tmp_path / "f.blk"), ckpt=other)

    class OtherLayout(TmOpsIds):
        @staticmethod
        def _perm(n, seed):
            return torch.randperm(n, generator=torch.Generator().manual_seed(seed + 1))

    why = ST.check_for_stage(FS.read_header(path), _stage(OtherLayout()))
    assert why is not None and "layout" in why


# ---------------------------------------------------------------------------------------------------------------------------------------
# mutants
# ---------------------------------------------------------------------------------------------------------------------------------------
def _mutant(fn, old: str, new: str):
    import inspect

    src = inspect.getsource(fn)
    assert old in src, f"the mutation point {old!r} is gone from {fn.__name__}"
    ns = dict(sys.modules[fn.__module__].__dict__)
    exec(compile(src.replace(old, new, 1), f"<mutant {fn.__name__}>", "exec"), ns)
    return ns[fn.__name__]


def test_mutant_block_placed_by_ordinal_is_caught(ck, tmp_path, monkeypatch):
    monkeypatch.setattr(ST, "load_rotating", _mutant(ST.load_rotating, "jobs.append((i * blk_bytes + c0,", "jobs.append((min(o, len(ords) - 1) * blk_bytes + c0,"))
    with pytest.raises((AssertionError, ST.StoreError)):
        test_boot_load_in_plan_order_and_attach(ck, tmp_path)


def test_mutant_views_strided_by_the_field_is_caught(ck, tmp_path, monkeypatch):
    monkeypatch.setattr(ST, "slot_views", _mutant(ST.slot_views, "(int(stride), 1), slot.storage_offset()", "(int(f[\"nbytes\"]), 1), slot.storage_offset()"))
    with pytest.raises((AssertionError, RuntimeError, ST.StoreError)):
        test_slot_block_computes_the_checkpoints_experts(ck, tmp_path)


def test_memfd_block_is_shared_outside_dev_shm(tmp_path):
    """The middle's experts are shared through a memfd (the operation's /dev/shm tmpfs is too small for them beside the K / V host copy):
    the bytes one mapping writes, another process's mapping of /proc/<pid>/fd/<fd> reads; no file under /dev/shm."""
    import subprocess
    import sys as _sys

    before = set(os.listdir("/dev/shm")) if os.path.isdir("/dev/shm") else set()
    pb, path = ST.memfd_block(1 << 20)
    assert path.startswith(f"/proc/{os.getpid()}/fd/")
    pb.t[:8] = torch.arange(8, dtype=torch.uint8) + 3
    code = ("import mmap, os, sys; fd = os.open(sys.argv[1], os.O_RDWR); m = mmap.mmap(fd, 1 << 20, flags=mmap.MAP_SHARED); "
            "print(list(m[:8])); m[8] = 99")
    out = subprocess.run([_sys.executable, "-c", code, path], capture_output=True, text=True, timeout=60)
    assert out.stdout.strip() == str([3, 4, 5, 6, 7, 8, 9, 10]), out.stderr
    assert int(pb.t[8]) == 99                                  # the other process's write is seen here
    after = set(os.listdir("/dev/shm")) if os.path.isdir("/dev/shm") else set()
    assert after == before
    pb.release()


def test_memfd_without_os_memfd_create(monkeypatch):
    """The P venv's Python (miniforge, old sysroot) has no os.memfd_create (device 21.12.) -- glibc's call through ctypes."""
    monkeypatch.delattr(os, "memfd_create", raising=False)
    fd = ST._memfd_create("pdv100-test")
    try:
        os.ftruncate(fd, 4096)
        assert os.fstat(fd).st_size == 4096 and os.path.exists(f"/proc/{os.getpid()}/fd/{fd}")
    finally:
        os.close(fd)


def test_index_saves_into_a_missing_mailbox(tmp_path):
    """pd62: stage 1 saves the shared store's index into the group's mailbox before stage 2 (or rank 0) created it -- the save makes the
    directory (test_boot_from_disk_and_serve_a_job[True-True]: FileNotFoundError on tmstore.json.<pid>.<tid>.tmp)."""
    idx = ST.StoreIndex(shm_path="", nbytes=0, ordinals=[3, 4], stride=0, n_experts=0, fields=[], bad=[], geometry={}, file="",
                        fingerprint="")
    p = str(tmp_path / "grp" / "deeper" / "tmstore.json")
    assert idx.save(p) == p and os.path.exists(p)
    assert not [x for x in os.listdir(os.path.dirname(p)) if x.endswith(".tmp")]
    assert ST.StoreIndex.load(p).ordinals == [3, 4]

