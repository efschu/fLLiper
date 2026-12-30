"""pd-v100 B1d (21.12.2026): the P processes' boot from disk (formhp_pdv100_proc.boot) -- a small Mistral-format checkpoint, its TM form file
built by formhp_pdv100_store.build (line v100's emulation of 1Cat's ops on the CPU), stage 1 and stage 2 booted from them (the link made
and attached), one job of rank 0's mailbox served end to end: both packages, equal to the one-stage block program over the same model."""

from __future__ import annotations

import os
import sys
import threading
import time

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_formhp_pdv100_worker_1221 as WT  # noqa: E402
from test_formhp_pdv100_moe_1221 import TmOpsIds  # noqa: E402

from flliper.srt import formhp_pdv100_adopt as AD  # noqa: E402
from flliper.srt import formhp_pdv100_block as B  # noqa: E402
from flliper.srt import formhp_pdv100_handoff as HO  # noqa: E402
from flliper.srt import formhp_pdv100_moe as MO  # noqa: E402
from flliper.srt import formhp_pdv100_proc as PR  # noqa: E402
from flliper.srt import formhp_pdv100_store as ST  # noqa: E402
from flliper.srt import formhp_pdv100_worker as W  # noqa: E402
from flliper.srt.mem_cache.sparse_mqa_kv_pool import KV_ROW_ALIGN  # noqa: E402
from flliper.srt.models import mistral_large_5 as M  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=40, suite="base-a-test-cpu")

ckpt = WT.ckpt


def _tm_open(H, I, dev, log=None):
    return MO.TmStage(TmOpsIds(), H, I, dev)


@pytest.mark.parametrize("with_dense,dynamic", [(False, False), (True, False), (True, True)])
def test_boot_from_disk_and_serve_a_job(ckpt, tmp_path, with_dense, dynamic):
    """dynamic: the fixed blocks at the ends, both stages hold the middle, the middle's experts in ONE shared host
    store (stage 1 loads it into the group's /dev/shm path, stage 2 maps it), the job runs at the boot's default split."""
    params, w, cfg = ckpt
    d = str(tmp_path / "ck")
    WT._write_ckpt(d, params, w)
    m0 = WT._model(ckpt)
    moe0 = m0.blocks[str(WT._moe_blocks(m0)[0])].moe
    ST.build(d, stage=_tm_open(int(moe0.down_proj.shape[0]), int(moe0.experts_w1_packed.shape[1]), "cpu"), device="cpu", log=lambda s: None)
    if with_dense:
        from flliper.srt import formhp_pdv100_densestore as DS

        DS.build(d, log=lambda s: None)
    root = str(tmp_path / "grp")
    ids = m0.block_ids
    split = len(ids) // 2
    procs = {}

    def boot(role, fixed, peer):
        procs[role] = PR.boot(d, role, root, split, fixed, 8, None, device="cpu", log=lambda s: None, tm_open=_tm_open,
                              peer_fixed=peer if dynamic else None)

    t2 = threading.Thread(target=boot, args=("s2", [ids[-1]] if dynamic else [], [ids[0]]))
    t2.start()
    boot("s1", [ids[0]], [ids[-1]])
    t2.join(120)
    assert set(procs) == {"s1", "s2"}
    g = torch.Generator().manual_seed(3)
    toks = torch.randint(0, cfg.vocab_size, (19,), generator=g).tolist()
    rows = torch.arange(19, dtype=torch.int64) + 50
    AD.post_job(root, "b1", toks, rows, "", 4)
    stop = threading.Event()
    th = [threading.Thread(target=procs[r].serve, args=(stop,)) for r in ("s1", "s2")]
    for t in th:
        t.start()
    deadline = time.time() + 120
    while time.time() < deadline and not all(os.path.exists(AD.package_path(root, "b1", s)) for s in AD.STAGES):
        time.sleep(0.1)
    stop.set()
    for t in th:
        t.join(30)
    views = {}
    for s in AD.STAGES:
        _blk, hdr, v = HO.open_package(AD.package_path(root, "b1", s))
        views.update(v)
    # the reference: one stage over every block of the same model (the TM form of the same file's bytes)
    mr, sr = WT._stage_of(ckpt, ids, [])
    sd = [b for b in ids if mr.blocks[str(b)].spec.mixer != M.MIXER_GDP]
    rr = B.RowsPool(20, sd, 1, cfg.head_dim, cfg.index_head_dim, KV_ROW_ALIGN, torch.device("cpu"))
    jr = W.new_job(sr, 1, PR.chunk_bounds(18, 8), rr)
    emb = mr.embed(torch.tensor(toks[:18]))
    W.run_stage(sr, jr, lambda i: emb[jr.bounds[i]:jr.bounds[i + 1]], lambda i, out, last: None)
    for L in sd:
        assert torch.equal(views[f"index.{L}"], rr.ik[L][:18]) and torch.equal(views[f"kv.{L}.k"], rr.k[L][:18])
    for b, st in jr.gdp.items():
        assert torch.equal(views[f"gdp.{b}.S"], st.S)
    assert "mtp.hidden" in views and tuple(views["mtp.hidden"].shape) == (4, cfg.hidden_size)
