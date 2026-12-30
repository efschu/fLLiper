"""pd-v100 B1d (21.12.2026): the P processes of the V100 prefill group (formhp_pdv100_proc.Proc) on rank 0's mailbox -- here two threads (stage 1
and stage 2 of the small model) on a file mailbox, the chunks over a Link, K / V into a host copy addressed by rank 0's rows.

Pinned: a job rank 0 posts is claimed once by stage 1, served by stage 2 in the same order; the packages of both stages carry the index rows
and GDP states of positions [0, N-1) and stage 2 the last W hidden states; the K / V rows land in the host copy AT THE JOB'S ROWS; all of it
equal to the one-stage block program over the same positions (index rows, GDP states, K / V bytes). A second job behind the first comes
through the same way; the heartbeats are fresh while serving."""

from __future__ import annotations

import json
import os
import sys
import threading
from types import SimpleNamespace
import time

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_formhp_pdv100_worker_1221 as WT  # noqa: E402

from flliper.srt import formhp_pdv100_adopt as AD  # noqa: E402
from flliper.srt import formhp_pdv100_block as B  # noqa: E402
from flliper.srt import formhp_pdv100_handoff as HO  # noqa: E402
from flliper.srt import formhp_pdv100_link as LK  # noqa: E402
from flliper.srt import formhp_pdv100_proc as PR  # noqa: E402
from flliper.srt import formhp_pdv100_worker as W  # noqa: E402
from flliper.srt.mem_cache.sparse_mqa_kv_pool import KV_ROW_ALIGN  # noqa: E402
from flliper.srt.models import mistral_large_5 as M  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

ckpt = WT.ckpt


def _post(root, rid, tokens, rows, w):
    os.makedirs(os.path.join(root, "jobs"), exist_ok=True)
    AD.post_job(root, rid, tokens, rows, "kv-list", w)


def test_two_procs_serve_rank0s_jobs(ckpt, tmp_path):
    params, w, cfg = ckpt
    root = str(tmp_path / "grp")
    ids_all = WT._model(ckpt).block_ids
    k = len(ids_all) // 2
    m1, s1 = WT._stage_of(ckpt, ids_all[:k], [ids_all[0]])
    m2, s2 = WT._stage_of(ckpt, ids_all[k:], [])
    sd_all = [b for b in ids_all if m1.blocks[str(b)].spec.mixer != M.MIXER_GDP]
    rb = B.RowsPool(1, sd_all[:1], 1, cfg.head_dim, cfg.index_head_dim, KV_ROW_ALIGN, torch.device("cpu")).kv_int8_geometry.row_bytes
    host = {L: (torch.zeros(400, 1, rb, dtype=torch.uint8), torch.zeros(400, 1, rb, dtype=torch.uint8)) for L in sd_all}

    def rows_pool(layers, n_rows, kv, page):
        bufs = {L: kv[0][L] for L in layers} if kv is not None else None
        return B.RowsPool(n_rows, layers, 1, cfg.head_dim, cfg.index_head_dim, KV_ROW_ALIGN, torch.device("cpu"), kv_bufs=bufs, kv_page=page)

    S, D = cfg.num_residual_streams, cfg.hidden_size
    link_path = os.path.join(str(tmp_path), "link.blk")
    out_link = LK.Link.create(link_path, 2, 8, S, D)
    in_link = LK.Link.attach(link_path, 2, 8, S, D)
    attach = lambda idx: (host, {})                                         # noqa: E731 -- the host copy rank 0 shares
    p1 = PR.Proc(root, "s1", s1, rows_pool, 8, link=out_link, embed=lambda t: m1.embed(t), kv_attach=attach, log=lambda s: None)
    p2 = PR.Proc(root, "s2", s2, rows_pool, 8, link=in_link, final_hidden=lambda x: m2.final_hidden(x), conv_dtype=torch.float16,
                 kv_attach=attach, log=lambda s: None)
    g = torch.Generator().manual_seed(5)
    jobs = []
    for rid, n in (("j1", 21), ("j2", 12)):
        toks = torch.randint(0, cfg.vocab_size, (n,), generator=g).tolist()
        rows = torch.randperm(400, generator=g)[:n].to(torch.int64)
        _post(root, rid, toks, rows, 5)
        jobs.append((rid, toks, rows))
    stop = threading.Event()
    t1 = threading.Thread(target=p1.serve, args=(stop,))
    t2 = threading.Thread(target=p2.serve, args=(stop,))
    t1.start()
    t2.start()
    deadline = time.time() + 120
    while time.time() < deadline and not all(os.path.exists(AD.package_path(root, r, s)) for r, _, _ in jobs for s in AD.STAGES):
        time.sleep(0.1)
    assert AD.alive(root)
    stop.set()
    t1.join(30)
    t2.join(30)
    for rid, toks, rows in jobs:
        n_kv = len(toks) - 1
        # the reference: one stage over all blocks, positions [0, n_kv), rows by position, over THE JOB'S OWN chunks (the passes share their
        # rows between the jobs waiting together: the chunk bounds are the package's)
        mr, sr = WT._stage_of(ckpt, ids_all, [])
        ref_rows = B.RowsPool(n_kv + 2, sd_all, 1, cfg.head_dim, cfg.index_head_dim, KV_ROW_ALIGN, torch.device("cpu"))
        _b, _h, _v = HO.open_package(AD.package_path(root, rid, "s1"))
        jr = W.new_job(sr, 1, list(_h["bounds"]), ref_rows)
        assert jr.bounds[-1] == n_kv
        emb = mr.embed(torch.tensor(toks[:n_kv]))
        outs = []
        W.run_stage(sr, jr, lambda i: emb[jr.bounds[i]:jr.bounds[i + 1]], lambda i, out, last: outs.append(out))
        views = {}
        blocks = []
        for s in AD.STAGES:
            blk, hdr, v = HO.open_package(AD.package_path(root, rid, s))
            blocks.append(blk)
            views.update(v)
        for L in sd_all:
            assert torch.equal(views[f"index.{L}"], ref_rows.ik[L][:n_kv]), f"{rid} index {L}"
            assert torch.equal(host[L][0][rows[:n_kv]], ref_rows.k[L][:n_kv]) and torch.equal(host[L][1][rows[:n_kv]], ref_rows.v[L][:n_kv])
        for b, st in jr.gdp.items():
            assert torch.equal(views[f"gdp.{b}.S"], st.S), f"{rid} GDP {b}"
        hid = mr.final_hidden(torch.cat(outs)[-5:])
        assert torch.equal(views["mtp.hidden"], hid), f"{rid} hidden"
        assert not any(k.startswith("kv.") for k in views)                      # K / V never in the package: they are in the host copy
        for blk in blocks:
            blk.release()
    in_link.close()
    out_link.close()


def test_stop_at_a_chunk_boundary_packages_the_done_part(ckpt, tmp_path):
    """User F1: rank 0's stop request (stop-<rid>.json {"at": c}) ends the job at the first chunk boundary >= c that stage 1 has not begun:
    stage 1 sends the END slot, stage 2 stops there too, both packages cover [0, boundary) -- the index rows, the GDP states after exactly
    those positions, the last W hidden states of them -- and the progress files name the done positions. Mutant: a stage 2 that ignores the
    END slot (waits for the next chunk) never writes its package."""
    params, w, cfg = ckpt
    root = str(tmp_path / "grp")
    ids_all = WT._model(ckpt).block_ids
    k = len(ids_all) // 2
    m1, s1 = WT._stage_of(ckpt, ids_all[:k], [ids_all[0]])
    m2, s2 = WT._stage_of(ckpt, ids_all[k:], [])
    sd_all = [b for b in ids_all if m1.blocks[str(b)].spec.mixer != M.MIXER_GDP]
    S, D = cfg.num_residual_streams, cfg.hidden_size
    link_path = os.path.join(str(tmp_path), "link.blk")
    out_link = LK.Link.create(link_path, 2, 8, S, D)
    in_link = LK.Link.attach(link_path, 2, 8, S, D)

    def rows_pool(layers, n_rows, kv, page):
        return B.RowsPool(n_rows, layers, 1, cfg.head_dim, cfg.index_head_dim, KV_ROW_ALIGN, torch.device("cpu"))

    p1 = PR.Proc(root, "s1", s1, rows_pool, 8, link=out_link, embed=lambda t: m1.embed(t), log=lambda s: None)
    p2 = PR.Proc(root, "s2", s2, rows_pool, 8, link=in_link, final_hidden=lambda x: m2.final_hidden(x), conv_dtype=torch.float16,
                 log=lambda s: None)
    g = torch.Generator().manual_seed(9)
    toks = torch.randint(0, cfg.vocab_size, (25,), generator=g).tolist()          # n_kv 24: chunks [0, 8) [8, 16) [16, 24)
    rows = torch.arange(25, dtype=torch.int64)
    _post(root, "f1", toks, rows, 5)
    with open(AD.stop_path(root, "f1"), "w") as f:
        json.dump({"at": 5}, f)                                                     # the first boundary >= 5 after chunk 0: 8
    stop = threading.Event()
    th = [threading.Thread(target=p.serve, args=(stop,)) for p in (p1, p2)]
    for t in th:
        t.start()
    deadline = time.time() + 120
    while time.time() < deadline and not all(os.path.exists(AD.package_path(root, "f1", s)) for s in AD.STAGES):
        time.sleep(0.1)
    stop.set()
    for t in th:
        t.join(30)
    views, hdrs = {}, []
    for s in AD.STAGES:
        _blk, hdr, v = HO.open_package(AD.package_path(root, "f1", s))
        views.update(v)
        hdrs.append(hdr)
    assert [h["n_kv"] for h in hdrs] == [8, 8]
    with open(AD.progress_path(root, "f1", "s2")) as f:
        assert json.load(f)["done"] == 8
    mr, sr = WT._stage_of(ckpt, ids_all, [])
    ref_rows = B.RowsPool(10, sd_all, 1, cfg.head_dim, cfg.index_head_dim, KV_ROW_ALIGN, torch.device("cpu"))
    jr = W.new_job(sr, 1, [0, 8], ref_rows)
    emb = mr.embed(torch.tensor(toks[:8]))
    outs = []
    W.run_stage(sr, jr, lambda i: emb[jr.bounds[i]:jr.bounds[i + 1]], lambda i, out, last: outs.append(out))
    for L in sd_all:
        assert torch.equal(views[f"index.{L}"], ref_rows.ik[L][:8]), f"index {L}"
    for b, st in jr.gdp.items():
        assert torch.equal(views[f"gdp.{b}.S"], st.S), f"GDP {b}"
    assert torch.equal(views["mtp.hidden"], mr.final_hidden(torch.cat(outs)[-5:]))
    in_link.close()
    out_link.close()


def test_stage2_follows_stage1s_planned_chunks(ckpt, tmp_path):
    """Stage 1 chooses each job's chunk (here a planner that says 5 for 20 positions: four chunks of 5); stage 2 runs
    with ANOTHER boot chunk (8) and follows the chunks over the link -- both packages are the one-stage program over chunks of 5."""
    params, w, cfg = ckpt
    root = str(tmp_path / "grp")
    ids_all = WT._model(ckpt).block_ids
    k = len(ids_all) // 2
    m1, s1 = WT._stage_of(ckpt, ids_all[:k], [ids_all[0]])
    m2, s2 = WT._stage_of(ckpt, ids_all[k:], [])
    sd_all = [b for b in ids_all if m1.blocks[str(b)].spec.mixer != M.MIXER_GDP]
    S, D = cfg.num_residual_streams, cfg.hidden_size
    link_path = os.path.join(str(tmp_path), "link.blk")
    out_link = LK.Link.create(link_path, 2, 8, S, D)
    in_link = LK.Link.attach(link_path, 2, 8, S, D)

    def rows_pool(layers, n_rows, kv, page):
        return B.RowsPool(n_rows, layers, 1, cfg.head_dim, cfg.index_head_dim, KV_ROW_ALIGN, torch.device("cpu"))

    asked = []
    p1 = PR.Proc(root, "s1", s1, rows_pool, 8, link=out_link, embed=lambda t: m1.embed(t), log=lambda s: None,
                 chunk_for=lambda n: (asked.append(n), 5)[1])
    p2 = PR.Proc(root, "s2", s2, rows_pool, 8, link=in_link, final_hidden=lambda x: m2.final_hidden(x), conv_dtype=torch.float16,
                 log=lambda s: None)
    g = torch.Generator().manual_seed(13)
    toks = torch.randint(0, cfg.vocab_size, (21,), generator=g).tolist()
    _post(root, "pl", toks, torch.arange(21, dtype=torch.int64), 5)
    stop = threading.Event()
    th = [threading.Thread(target=p.serve, args=(stop,)) for p in (p1, p2)]
    for t in th:
        t.start()
    deadline = time.time() + 120
    while time.time() < deadline and not all(os.path.exists(AD.package_path(root, "pl", s)) for s in AD.STAGES):
        time.sleep(0.1)
    stop.set()
    for t in th:
        t.join(30)
    assert asked == [20]
    views = {}
    for s in AD.STAGES:
        _blk, hdr, v = HO.open_package(AD.package_path(root, "pl", s))
        views.update(v)
        assert hdr["n_kv"] == 20
    mr, sr = WT._stage_of(ckpt, ids_all, [])
    ref_rows = B.RowsPool(22, sd_all, 1, cfg.head_dim, cfg.index_head_dim, KV_ROW_ALIGN, torch.device("cpu"))
    jr = W.new_job(sr, 1, PR.chunk_bounds(20, 5), ref_rows)
    emb = mr.embed(torch.tensor(toks[:20]))
    W.run_stage(sr, jr, lambda i: emb[jr.bounds[i]:jr.bounds[i + 1]], lambda i, out, last: None)
    assert jr.bounds == [0, 5, 10, 15, 20]
    for L in sd_all:
        assert torch.equal(views[f"index.{L}"], ref_rows.ik[L][:20]), f"index {L}"
    for b, st in jr.gdp.items():
        assert torch.equal(views[f"gdp.{b}.S"], st.S), f"GDP {b}"
    in_link.close()
    out_link.close()


def test_split_per_job(ckpt, tmp_path):
    """The fixed blocks at the ends, every block between them on BOTH stages; stage 1
    plans each job's split k and chunk and publishes them with the running job, stage 2 runs [k, n). Two jobs with different k: each
    package pair is the one-stage program over the job's chunks (the GDP states of both stages together, every index row)."""
    params, w, cfg = ckpt
    root = str(tmp_path / "grp")
    ids_all = WT._model(ckpt).block_ids
    lo, hi = ids_all[1], ids_all[-1]                  # stage 1 holds [0, hi), stage 2 [lo, n): the middle on both
    m1, s1 = WT._stage_of(ckpt, [b for b in ids_all if b < hi], [ids_all[0]])
    m2, s2 = WT._stage_of(ckpt, [b for b in ids_all if b >= lo], [ids_all[-1]])
    sd_all = [b for b in ids_all if m1.blocks[str(b)].spec.mixer != M.MIXER_GDP] if all(str(b) in m1.blocks for b in ids_all) else \
        [b for b in ids_all if WT._model(ckpt).blocks[str(b)].spec.mixer != M.MIXER_GDP]
    S, D = cfg.num_residual_streams, cfg.hidden_size
    link_path = os.path.join(str(tmp_path), "link.blk")
    out_link = LK.Link.create(link_path, 2, 8, S, D)
    in_link = LK.Link.attach(link_path, 2, 8, S, D)

    def rows_pool(layers, n_rows, kv, page):
        return B.RowsPool(n_rows, layers, 1, cfg.head_dim, cfg.index_head_dim, KV_ROW_ALIGN, torch.device("cpu"))

    plans = {20: (lo, 7), 15: (hi - 1, 8)}            # n_kv -> (k, chunk)
    p1 = PR.Proc(root, "s1", s1, rows_pool, 8, link=out_link, embed=lambda t: m1.embed(t), log=lambda s: None,
                 chunk_for=lambda n: plans[n], split=lo)
    p2 = PR.Proc(root, "s2", s2, rows_pool, 8, link=in_link, final_hidden=lambda x: m2.final_hidden(x), conv_dtype=torch.float16,
                 log=lambda s: None, split=lo)
    g = torch.Generator().manual_seed(17)
    jobs = []
    for rid, n in (("d1", 21), ("d2", 16)):
        toks = torch.randint(0, cfg.vocab_size, (n,), generator=g).tolist()
        _post(root, rid, toks, torch.arange(n, dtype=torch.int64), 5)
        jobs.append((rid, toks))
    stop = threading.Event()
    th = [threading.Thread(target=p.serve, args=(stop,)) for p in (p1, p2)]
    for t in th:
        t.start()
    deadline = time.time() + 180
    while time.time() < deadline and not all(os.path.exists(AD.package_path(root, r, s)) for r, _ in jobs for s in AD.STAGES):
        time.sleep(0.1)
    stop.set()
    for t in th:
        t.join(30)
    for rid, toks in jobs:
        n_kv = len(toks) - 1
        k, t = plans[n_kv]
        views = {}
        for s in AD.STAGES:
            _blk, hdr, v = HO.open_package(AD.package_path(root, rid, s))
            views.update(v)
        gdp_blocks = {int(x.split(".")[1]) for x in views if x.startswith("gdp.") and x.endswith(".S")}
        mr, sr = WT._stage_of(ckpt, ids_all, [])
        ref_rows = B.RowsPool(n_kv + 2, sd_all, 1, cfg.head_dim, cfg.index_head_dim, KV_ROW_ALIGN, torch.device("cpu"))
        _b, _h, _v = HO.open_package(AD.package_path(root, rid, "s1"))
        jr = W.new_job(sr, 1, list(_h["bounds"]), ref_rows)           # the job's own chunks (shared passes)
        emb = mr.embed(torch.tensor(toks[:n_kv]))
        W.run_stage(sr, jr, lambda i: emb[jr.bounds[i]:jr.bounds[i + 1]], lambda i, out, last: None)
        assert gdp_blocks == set(jr.gdp), f"{rid}: GDP states of {sorted(gdp_blocks)}, the model has {sorted(jr.gdp)}"
        for b, st in jr.gdp.items():
            assert torch.equal(views[f"gdp.{b}.S"], st.S), f"{rid} (k={k}) GDP {b}"
        for L in sd_all:
            assert torch.equal(views[f"index.{L}"], ref_rows.ik[L][:n_kv]), f"{rid} (k={k}) index {L}"
    in_link.close()
    out_link.close()


def test_prefix_job_continues_from_rank0s_prefix(ckpt, tmp_path):
    """A job of 24 positions whose first 9 are rank 0's: their K / V
    in the host copy at the job's slots, their index rows and the GDP states at 9 in the prefix package (pool form). Both stages compute
    [9, 23) only; the packages carry [9, 23)'s index rows and the GDP states after 23 -- the one-stage program over all 23, bit for bit."""
    params, w, cfg = ckpt
    root = str(tmp_path / "grp")
    ids_all = WT._model(ckpt).block_ids
    k = len(ids_all) // 2
    m1, s1 = WT._stage_of(ckpt, ids_all[:k], [ids_all[0]])
    m2, s2 = WT._stage_of(ckpt, ids_all[k:], [])
    sd_all = [b for b in ids_all if m1.blocks[str(b)].spec.mixer != M.MIXER_GDP]
    rb = B.RowsPool(1, sd_all[:1], 1, cfg.head_dim, cfg.index_head_dim, KV_ROW_ALIGN, torch.device("cpu")).kv_int8_geometry.row_bytes
    host = {L: (torch.zeros(300, 1, rb, dtype=torch.uint8), torch.zeros(300, 1, rb, dtype=torch.uint8)) for L in sd_all}
    g = torch.Generator().manual_seed(23)
    toks = torch.randint(0, cfg.vocab_size, (24,), generator=g).tolist()
    slots = torch.randperm(300, generator=g)[:24].to(torch.int64)
    n_kv, pre = 23, 9
    # the reference: one stage over every block, [0, 9) then [9, 23) -- K / V by slot in the host copy as rank 0 would hold them
    mr, sr = WT._stage_of(ckpt, ids_all, [])
    ref_rows = B.RowsPool(n_kv + 2, sd_all, 1, cfg.head_dim, cfg.index_head_dim, KV_ROW_ALIGN, torch.device("cpu"),
                          kv_bufs={L: host[L] for L in sd_all}, kv_page=slots[:n_kv])
    jr = W.new_job(sr, 1, [0] + [pre + x for x in PR.chunk_bounds(n_kv - pre, 8)], ref_rows)   # the P stages' chunks after the prefix
    emb = mr.embed(torch.tensor(toks[:n_kv]))
    snap = {}

    def give(i, out, last):
        if i == 0:                                         # the prefix's anchor and index rows, rank 0's pool form
            for b, st_ in jr.gdp.items():
                width, chans = HO._conv_geometry(HO.stage_shapes(sr, b))
                snap[f"gdp.{b}.S"], snap[f"gdp.{b}.conv"] = B.state_for_pool(st_, torch.float16, width, chans)
            for L in sd_all:
                snap[f"index.{L}"] = ref_rows.ik[L][:pre].clone()
            snap["_kv"] = {L: (host[L][0].clone(), host[L][1].clone()) for L in sd_all}
    W.run_stage(sr, jr, lambda i: emb[jr.bounds[i]:jr.bounds[i + 1]], give)
    # the host copy as rank 0 holds it when the job comes: the prefix's K / V only
    for L in sd_all:
        host[L][0].copy_(snap["_kv"][L][0])
        host[L][1].copy_(snap["_kv"][L][1])
    pkg = os.path.join(str(tmp_path), "prefix.blk")
    pblk = HO.write_package(pkg, {k_: v for k_, v in snap.items() if not k_.startswith("_")}, {"rid": "pf", "prefix": pre})
    pblk.owner = False
    pblk.release()

    def rows_pool(layers, n_rows, kv, page):
        bufs = {L: kv[0][L] for L in layers} if kv is not None else None
        return B.RowsPool(n_rows, layers, 1, cfg.head_dim, cfg.index_head_dim, KV_ROW_ALIGN, torch.device("cpu"), kv_bufs=bufs, kv_page=page)

    S, D = cfg.num_residual_streams, cfg.hidden_size
    link_path = os.path.join(str(tmp_path), "link.blk")
    out_link = LK.Link.create(link_path, 2, 8, S, D)
    in_link = LK.Link.attach(link_path, 2, 8, S, D)
    attach = lambda idx: (host, {})                                         # noqa: E731
    p1 = PR.Proc(root, "s1", s1, rows_pool, 8, link=out_link, embed=lambda t: m1.embed(t), kv_attach=attach, log=lambda s: None)
    p2 = PR.Proc(root, "s2", s2, rows_pool, 8, link=in_link, final_hidden=lambda x: m2.final_hidden(x), conv_dtype=torch.float16,
                 kv_attach=attach, log=lambda s: None)
    os.makedirs(os.path.join(root, "jobs"), exist_ok=True)
    jp = AD.post_job(root, "pf", toks, slots, "kv-list", 5)
    with open(jp) as fh:
        jj = json.load(fh)
    jj.update(prefix=pre, prefix_pkg=pkg)
    with open(jp, "w") as fh:
        json.dump(jj, fh)
    stop = threading.Event()
    th = [threading.Thread(target=p.serve, args=(stop,)) for p in (p1, p2)]
    for t in th:
        t.start()
    deadline = time.time() + 120
    while time.time() < deadline and not all(os.path.exists(AD.package_path(root, "pf", s)) for s in AD.STAGES):
        time.sleep(0.1)
    stop.set()
    for t in th:
        t.join(30)
    views = {}
    for s in AD.STAGES:
        _blk, hdr, v = HO.open_package(AD.package_path(root, "pf", s))
        views.update(v)
        assert hdr["prefix"] == pre and hdr["n_kv"] == n_kv
    for L in sd_all:
        assert views[f"index.{L}"].shape[0] == n_kv - pre
        assert torch.equal(views[f"index.{L}"], ref_rows.ik[L][pre:n_kv]), f"index {L}"
    for b, st_ in jr.gdp.items():
        assert torch.equal(views[f"gdp.{b}.S"], st_.S), f"GDP {b}"
    in_link.close()
    out_link.close()


def test_mutant_prefix_job_without_the_anchor_is_caught(ckpt, tmp_path, monkeypatch):
    """The mutant starts the prefix job's GDP blocks from zeros instead of rank 0's anchor -- caught."""
    real = B.state_from_pool
    monkeypatch.setattr(B, "state_from_pool", lambda S, conv, dtype, device=None: B.GdpState(torch.zeros_like(real(S, conv, dtype, device).S), None))
    with pytest.raises(AssertionError):
        test_prefix_job_continues_from_rank0s_prefix(ckpt, tmp_path)


def test_serve_ends_cleanly_when_the_mailbox_goes(tmp_path):
    """Device 21.12.: a stage still serving when the rollback removed the group crashed at FileNotFoundError jobs/ -- it ends cleanly."""
    import shutil

    root = str(tmp_path / "grp")
    said = []
    p = PR.Proc(root, "s1", SimpleNamespace(order=[], fixed=set(), slots=[], dev=torch.device("cpu")), lambda *a: None, 8,
                log=lambda s: said.append(s))
    stop = threading.Event()
    th = threading.Thread(target=p.serve, args=(stop,))
    th.start()
    time.sleep(0.3)
    shutil.rmtree(root)
    th.join(10)
    alive = th.is_alive()
    stop.set()
    assert not alive and any("mailbox" in s and "gone" in s for s in said)


def _two(ckpt, tmp_path, host):
    params, w, cfg = ckpt
    root = str(tmp_path / "grp")
    ids_all = WT._model(ckpt).block_ids
    k = len(ids_all) // 2
    m1, s1 = WT._stage_of(ckpt, ids_all[:k], [ids_all[0]])
    m2, s2 = WT._stage_of(ckpt, ids_all[k:], [])

    def rows_pool(layers, n_rows, kv, page):
        bufs = {L: kv[0][L] for L in layers} if kv is not None else None
        return B.RowsPool(n_rows, layers, 1, cfg.head_dim, cfg.index_head_dim, KV_ROW_ALIGN, torch.device("cpu"), kv_bufs=bufs, kv_page=page)

    S, D = cfg.num_residual_streams, cfg.hidden_size
    link_path = os.path.join(str(tmp_path), "link.blk")
    out_link = LK.Link.create(link_path, 2, 8, S, D)
    in_link = LK.Link.attach(link_path, 2, 8, S, D)
    attach = lambda idx: (host, {})                                         # noqa: E731
    said = []
    p1 = PR.Proc(root, "s1", s1, rows_pool, 8, link=out_link, embed=lambda t: m1.embed(t), kv_attach=attach, log=said.append)
    p2 = PR.Proc(root, "s2", s2, rows_pool, 8, link=in_link, final_hidden=lambda x: m2.final_hidden(x), conv_dtype=torch.float16,
                 kv_attach=attach, log=said.append)
    return root, p1, p2, s2, out_link, in_link, said


def _reference(ckpt, toks, n_kv, sd_all, chunk=8):
    params, w, cfg = ckpt
    ids_all = WT._model(ckpt).block_ids
    mr, sr = WT._stage_of(ckpt, ids_all, [])
    ref_rows = B.RowsPool(n_kv + 2, sd_all, 1, cfg.head_dim, cfg.index_head_dim, KV_ROW_ALIGN, torch.device("cpu"))
    jr = W.new_job(sr, 1, PR.chunk_bounds(n_kv, chunk), ref_rows)
    emb = mr.embed(torch.tensor(toks[:n_kv]))
    W.run_stage(sr, jr, lambda i: emb[jr.bounds[i]:jr.bounds[i + 1]], lambda i, out, last: None)
    return ref_rows, jr


def test_a_job_failing_on_stage2_leaves_the_link_clean_for_the_next_jobs(ckpt, tmp_path, monkeypatch):
    """Candidate aaeae2c6f2 21.12.: stage 2 died mid-job (OOM), the chunks stage 1 had sent stayed in the link, the NEXT two jobs
    read them ("it starts at 129574, 31540 was next"). Now: stage 2's failure stops stage 1 at its next chunk (an END at -1, no package),
    stage 2 reads the failed job's chunks off up to that END, a chunk of another job is dropped by its key -- the next job and a prefix job
    behind it come through bit for bit. Mutant: no clean-up and one key for every job -> the next job fails."""
    _failing_then_two(ckpt, tmp_path, monkeypatch)


def _failing_then_two(ckpt, tmp_path, monkeypatch):
    params, w, cfg = ckpt
    ids_all = WT._model(ckpt).block_ids
    m0, _s0 = WT._stage_of(ckpt, ids_all, [])
    sd_all = [b for b in ids_all if m0.blocks[str(b)].spec.mixer != M.MIXER_GDP]
    rb = B.RowsPool(1, sd_all[:1], 1, cfg.head_dim, cfg.index_head_dim, KV_ROW_ALIGN, torch.device("cpu")).kv_int8_geometry.row_bytes
    host = {L: (torch.zeros(400, 1, rb, dtype=torch.uint8), torch.zeros(400, 1, rb, dtype=torch.uint8)) for L in sd_all}
    root, p1, p2, s2, out_link, in_link, said = _two(ckpt, tmp_path, host)
    real = s2.run_chunks
    calls = {"n": 0}

    def run_chunks(items, ids=None):
        calls["n"] += 1
        if calls["n"] == 2:                                   # the bad job's second chunk (its pass)
            raise RuntimeError("OutOfMemoryError (test): stage 2 dies in the bad job's second chunk")
        return real(items, ids=ids)

    s2.run_chunks = run_chunks
    g = torch.Generator().manual_seed(31)
    bad = torch.randint(0, cfg.vocab_size, (33,), generator=g).tolist()          # 32 positions: 4 chunks of 8
    ok = torch.randint(0, cfg.vocab_size, (21,), generator=g).tolist()
    _post(root, "bad", bad, torch.arange(100, 133, dtype=torch.int64), 5)
    stop = threading.Event()
    th = [threading.Thread(target=p.serve, args=(stop,)) for p in (p1, p2)]
    for t in th:
        t.start()
    deadline = time.time() + 120
    while time.time() < deadline and not os.path.exists(AD.failure_path(root, "bad", "s2")):
        time.sleep(0.05)
    _post(root, "ok", ok, torch.arange(200, 221, dtype=torch.int64), 5)          # the job BEHIND the failed one
    deadline = time.time() + 180
    while time.time() < deadline and not all(os.path.exists(AD.package_path(root, "ok", s)) for s in AD.STAGES):
        time.sleep(0.1)
    stop.set()
    for t in th:
        t.join(30)
    out_link.close()
    in_link.close()
    assert os.path.exists(AD.failure_path(root, "bad", "s2"))
    assert not any(os.path.exists(AD.package_path(root, "bad", s)) for s in AD.STAGES), "a failed job wrote a package"
    assert any("rid=bad gone" in x for x in said), "stage 1 did not stop the failed job"
    assert all(os.path.exists(AD.package_path(root, "ok", s)) for s in AD.STAGES), "the job behind the failed one did not come through"
    views = {}
    for s in AD.STAGES:
        _blk, hdr, v = HO.open_package(AD.package_path(root, "ok", s))
        views.update(v)
    ref_rows, jr = _reference(ckpt, ok, 20, sd_all)
    for L in sd_all:
        assert torch.equal(views[f"index.{L}"], ref_rows.ik[L][:20]), f"index {L}"
    for b, st in jr.gdp.items():
        assert torch.equal(views[f"gdp.{b}.S"], st.S), f"GDP {b}"
    assert not os.listdir(os.path.join(root, "running")), "stage 2 left running/ files"


def _stale_slot_case(ckpt, tmp_path):
    """A slot of ANOTHER job left in the link (what a failed pass can leave: an END at -1 of key 99) before a job's chunks: stage 2 drops it
    by its key (named) and the job comes through bit for bit."""
    params, w, cfg = ckpt
    ids_all = WT._model(ckpt).block_ids
    m0, _s0 = WT._stage_of(ckpt, ids_all, [])
    sd_all = [b for b in ids_all if m0.blocks[str(b)].spec.mixer != M.MIXER_GDP]
    rb = B.RowsPool(1, sd_all[:1], 1, cfg.head_dim, cfg.index_head_dim, KV_ROW_ALIGN, torch.device("cpu")).kv_int8_geometry.row_bytes
    host = {L: (torch.zeros(400, 1, rb, dtype=torch.uint8), torch.zeros(400, 1, rb, dtype=torch.uint8)) for L in sd_all}
    root, p1, p2, s2, out_link, in_link, said = _two(ckpt, tmp_path, host)
    out_link.put_end(-1, 99)                                              # the stale slot, first in the link
    g = torch.Generator().manual_seed(37)
    ok = torch.randint(0, cfg.vocab_size, (21,), generator=g).tolist()
    _post(root, "ok", ok, torch.arange(200, 221, dtype=torch.int64), 5)
    stop = threading.Event()
    th = [threading.Thread(target=p.serve, args=(stop,)) for p in (p1, p2)]
    for t in th:
        t.start()
    deadline = time.time() + 120
    while time.time() < deadline and not all(os.path.exists(AD.package_path(root, "ok", s_)) for s_ in AD.STAGES):
        time.sleep(0.1)
    stop.set()
    for t in th:
        t.join(30)
    out_link.close()
    in_link.close()
    assert all(os.path.exists(AD.package_path(root, "ok", s_)) for s_ in AD.STAGES), "the job behind the stale slot did not come through"
    assert any("dropped a stale slot of job key 99" in x for x in said)
    _check_pkg(root, "ok", ok, ckpt, sd_all)


def test_a_stale_slot_of_another_job_is_dropped_by_its_key(ckpt, tmp_path):
    _stale_slot_case(ckpt, tmp_path)


def test_mutant_without_the_key_check_is_caught(ckpt, tmp_path, monkeypatch):
    """The mutant takes the link's next slot whatever its key: the stale END is taken as the job's chunk -- caught."""
    monkeypatch.setattr(PR.Proc, "_take_key", WT._mutant(PR.Proc._take_key, "if int(k) == int(key):", "if True:"))
    with pytest.raises(AssertionError):
        _stale_slot_case(ckpt, tmp_path)


def test_a_prefix_job_behind_a_failed_job(ckpt, tmp_path, monkeypatch):
    """Two jobs in a row and a prefix job -- the prefix job after a failed one comes through bit for bit."""
    params, w, cfg = ckpt
    ids_all = WT._model(ckpt).block_ids
    m0, _s0 = WT._stage_of(ckpt, ids_all, [])
    sd_all = [b for b in ids_all if m0.blocks[str(b)].spec.mixer != M.MIXER_GDP]
    rb = B.RowsPool(1, sd_all[:1], 1, cfg.head_dim, cfg.index_head_dim, KV_ROW_ALIGN, torch.device("cpu")).kv_int8_geometry.row_bytes
    host = {L: (torch.zeros(300, 1, rb, dtype=torch.uint8), torch.zeros(300, 1, rb, dtype=torch.uint8)) for L in sd_all}
    g = torch.Generator().manual_seed(23)
    toks = torch.randint(0, cfg.vocab_size, (24,), generator=g).tolist()
    slots = torch.randperm(300, generator=g)[:24].to(torch.int64)
    n_kv, pre = 23, 9
    mr, sr = WT._stage_of(ckpt, ids_all, [])
    ref_rows = B.RowsPool(n_kv + 2, sd_all, 1, cfg.head_dim, cfg.index_head_dim, KV_ROW_ALIGN, torch.device("cpu"),
                          kv_bufs={L: host[L] for L in sd_all}, kv_page=slots[:n_kv])
    jr = W.new_job(sr, 1, [0] + [pre + x for x in PR.chunk_bounds(n_kv - pre, 8)], ref_rows)
    emb = mr.embed(torch.tensor(toks[:n_kv]))
    snap = {}

    def give(i, out, last):
        if i == 0:
            for b, st_ in jr.gdp.items():
                width, chans = HO._conv_geometry(HO.stage_shapes(sr, b))
                snap[f"gdp.{b}.S"], snap[f"gdp.{b}.conv"] = B.state_for_pool(st_, torch.float16, width, chans)
            for L in sd_all:
                snap[f"index.{L}"] = ref_rows.ik[L][:pre].clone()
            snap["_kv"] = {L: (host[L][0].clone(), host[L][1].clone()) for L in sd_all}
    W.run_stage(sr, jr, lambda i: emb[jr.bounds[i]:jr.bounds[i + 1]], give)
    for L in sd_all:
        host[L][0].copy_(snap["_kv"][L][0])
        host[L][1].copy_(snap["_kv"][L][1])
    pkg = os.path.join(str(tmp_path), "prefix.blk")
    pblk = HO.write_package(pkg, {k_: v for k_, v in snap.items() if not k_.startswith("_")}, {"rid": "pf", "prefix": pre})
    pblk.owner = False
    pblk.release()
    root, p1, p2, s2, out_link, in_link, said = _two(ckpt, tmp_path, host)
    real_rc = s2.run_chunks
    calls = {"n": 0}

    def run_chunks(items, ids=None):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("OutOfMemoryError (test): stage 2 dies in the bad job's first chunk")
        return real_rc(items, ids=ids)

    s2.run_chunks = run_chunks
    bad = torch.randint(0, cfg.vocab_size, (25,), generator=g).tolist()
    free = torch.tensor([r for r in range(300) if r not in set(slots.tolist())], dtype=torch.int64)
    _post(root, "bad", bad, free[:25], 5)                   # rank 0's allocator: the jobs' rows never overlap
    stop = threading.Event()
    th = [threading.Thread(target=p.serve, args=(stop,)) for p in (p1, p2)]
    for t in th:
        t.start()
    deadline = time.time() + 120
    while time.time() < deadline and not os.path.exists(AD.failure_path(root, "bad", "s2")):
        time.sleep(0.05)
    jp = AD.post_job(root, "pf", toks, slots, "kv-list", 5)
    with open(jp) as fh:
        jj = json.load(fh)
    jj.update(prefix=pre, prefix_pkg=pkg)
    with open(jp + ".x", "w") as fh:
        json.dump(jj, fh)
    os.replace(jp + ".x", jp)
    deadline = time.time() + 180
    while time.time() < deadline and not all(os.path.exists(AD.package_path(root, "pf", s)) for s in AD.STAGES):
        time.sleep(0.1)
    stop.set()
    for t in th:
        t.join(30)
    out_link.close()
    in_link.close()
    assert os.path.exists(AD.failure_path(root, "bad", "s2"))
    assert all(os.path.exists(AD.package_path(root, "pf", s)) for s in AD.STAGES), "the prefix job did not come through"
    views = {}
    for s in AD.STAGES:
        _blk, hdr, v = HO.open_package(AD.package_path(root, "pf", s))
        views.update(v)
        assert hdr["prefix"] == pre and hdr["n_kv"] == n_kv
    for L in sd_all:
        assert torch.equal(views[f"index.{L}"], ref_rows.ik[L][pre:n_kv]), f"index {L}"
    for b, st_ in jr.gdp.items():
        assert torch.equal(views[f"gdp.{b}.S"], st_.S), f"GDP {b}"


def test_a_dead_job_is_stopped_by_both_stages(ckpt, tmp_path):
    """Rank 0 gave the job back while stage 1 ran it (its dead marker): stage 1 stops at its next chunk with an END at -1, stage 2 stops
    there too, neither writes a package, neither writes a failure; a dead job not yet claimed is dropped at the claim."""
    params, w, cfg = ckpt
    ids_all = WT._model(ckpt).block_ids
    m0, _s0 = WT._stage_of(ckpt, ids_all, [])
    sd_all = [b for b in ids_all if m0.blocks[str(b)].spec.mixer != M.MIXER_GDP]
    rb = B.RowsPool(1, sd_all[:1], 1, cfg.head_dim, cfg.index_head_dim, KV_ROW_ALIGN, torch.device("cpu")).kv_int8_geometry.row_bytes
    host = {L: (torch.zeros(400, 1, rb, dtype=torch.uint8), torch.zeros(400, 1, rb, dtype=torch.uint8)) for L in sd_all}
    root, p1, p2, s2, out_link, in_link, said = _two(ckpt, tmp_path, host)
    real_embed = p1.embed
    seen = {"n": 0}

    def embed(t):
        seen["n"] += 1
        if seen["n"] == 2:                                   # rank 0 gives "dd" back while its second chunk is embedded
            with open(AD.dead_path(root, "dd"), "w") as f:
                f.write("dd\ntest\n")
        return real_embed(t)

    p1.embed = embed
    g = torch.Generator().manual_seed(41)
    _post(root, "dd", torch.randint(0, cfg.vocab_size, (33,), generator=g).tolist(), torch.arange(0, 33, dtype=torch.int64), 5)
    time.sleep(0.02)
    _post(root, "d0", torch.randint(0, cfg.vocab_size, (12,), generator=g).tolist(), torch.arange(40, 52, dtype=torch.int64), 5)
    with open(AD.dead_path(root, "d0"), "w") as f:
        f.write("d0\ntest\n")
    time.sleep(0.02)
    _post(root, "ok", torch.randint(0, cfg.vocab_size, (12,), generator=g).tolist(), torch.arange(60, 72, dtype=torch.int64), 5)
    stop = threading.Event()
    th = [threading.Thread(target=p.serve, args=(stop,)) for p in (p1, p2)]
    for t in th:
        t.start()
    deadline = time.time() + 180
    while time.time() < deadline and not all(os.path.exists(AD.package_path(root, "ok", s)) for s in AD.STAGES):
        time.sleep(0.1)
    stop.set()
    for t in th:
        t.join(30)
    out_link.close()
    in_link.close()
    for r in ("dd", "d0"):
        assert not any(os.path.exists(AD.package_path(root, r, s)) for s in AD.STAGES), f"{r}: a package"
        assert not any(os.path.exists(AD.failure_path(root, r, s)) for s in AD.STAGES), f"{r}: a failure"
    assert any("s1 rid=dd gone" in x for x in said)
    assert any("s2 rid=dd gone" in x for x in said) or any("s2 rid=dd: rank 0 gave it back" in x for x in said)
    assert any("rid=d0" in x and "dropped" in x for x in said)
    assert all(os.path.exists(AD.package_path(root, "ok", s)) for s in AD.STAGES), "the job behind the dead ones did not come through"


def test_the_job_key_is_the_same_in_every_process():
    """Candidate aaeae2c6f2: abs(hash(rid)) differed between the two stage processes (Python's string hash is seeded per process) -- the
    link's job key is now crc32: the same in a process with another hash seed."""
    import subprocess

    here = PR.job_key("0f3a-rid")
    src = os.path.dirname(os.path.dirname(os.path.abspath(PR.__file__)))
    out = subprocess.run([sys.executable, "-c", "import sys; sys.path.insert(0, sys.argv[1]); "
                          "from flliper.srt import formhp_pdv100_proc as P; print(P.job_key('0f3a-rid'), hash('0f3a-rid'))", os.path.dirname(src)],
                         env=dict(os.environ, PYTHONHASHSEED="12345"), capture_output=True, text=True, timeout=120)
    key, h = out.stdout.split()
    assert int(key) == here and int(h) != hash("0f3a-rid")


def test_the_planners_chunk_limit_books_the_jobs_depth():
    """Candidate aaeae2c6f2 21.12.: the 200k job's last chunk ran out of memory on stage 2 -- the planner's chunk limit came from the
    boot's numbers, the depth posts of a sparse-MQA layer (index keys fp16, staged rows, the pick maps) were nowhere. Now each job's limit is
    taken at ITS depth: deeper = a shorter chunk on a card with sparse-MQA layers; a card without them is not affected."""
    from flliper.srt import formhp_pdv100_plan as P

    cp = object.__new__(PR.ChunkPlanner)
    cp.depth_bytes = lambda ctx: B.sdsa_depth_bytes(ctx, 128, 272)
    cp.chunk_max = 1 << 20                                  # not the cap here: the card's memory decides
    cp._fixed_mib = {"s1": 4000.0, "s2": 4000.0}
    cp._attn = {20: {"s1": 3, "s2": 0}}
    cp.cards = {c: P.CardRates(name=c, h2d_gbs=13.0, us_per_token={}, idx_us_per_row={}, attn_us_per_row=2.5, convert_ms_per_block=0.0,
                               kv_gather_gbs=10.0, room_mib=12000.0, act_mib_per_row=0.04, work_mib=800.0, slots_mib=0.0) for c in ("s1", "s2")}
    shallow, deep = cp.rows_at(20, 4096), cp.rows_at(20, 1 << 20)
    assert deep < shallow
    want = cp.cards["s1"].max_rows(4000.0 + 3 * 132 * (1 << 20) / 2**20 + B.sdsa_depth_bytes(1 << 20, 128, 272) / 2**20)
    assert deep == min(want, 1 << 20)
    cp._attn = {20: {"s1": 0, "s2": 0}}
    assert cp.rows_at(20, 4096) == cp.rows_at(20, 1 << 20)


def test_the_planner_takes_the_cards_measured_room():
    """With the cards' measured room (stage 1's own card
    live, stage 2's from its heartbeat) the chunk limit is (room - two slots - the corridor - the job's index and depth posts - the
    pieces' work) / a row's bytes; without it, the boot's constants."""
    from flliper.srt import formhp_pdv100_plan as P

    cp = object.__new__(PR.ChunkPlanner)
    cp.depth_bytes = lambda ctx: B.sdsa_depth_bytes(ctx, 128, 272)
    cp.chunk_max = 1 << 20
    cp._fixed_mib = {"s1": 4000.0, "s2": 4000.0}
    cp._attn = {20: {"s1": 3, "s2": 2}}
    cp.cards = {c: P.CardRates(name=c, h2d_gbs=13.0, us_per_token={}, idx_us_per_row={}, attn_us_per_row=2.5, convert_ms_per_block=0.0,
                               kv_gather_gbs=10.0, room_mib=12000.0, act_mib_per_row=0.04, work_mib=800.0, slots_mib=0.0) for c in ("s1", "s2")}
    const = cp.rows_at(20, 200000)
    cp.have_mib = {"s1": lambda: (11000.0, 2183.0), "s2": lambda: (9000.0, 2183.0)}
    ctx = 200000

    def lim(have, a):
        extra = a * 132 * ctx / 2**20 + B.sdsa_depth_bytes(ctx, 128, 272) / 2**20
        return int((have - 2 * 2183.0 - PR.ChunkPlanner.CORRIDOR_MIB - extra - 800.0) / 0.04)

    assert cp.rows_at(20, ctx) == min(lim(11000.0, 3), lim(9000.0, 2)) != const
    cp.have_mib = {"s1": lambda: None, "s2": lambda: (9000.0, 2183.0)}         # a card without a reading: its constants
    assert cp.rows_at(20, ctx) == min(cp.cards["s1"].max_rows(4000.0 + 3 * 132 * ctx / 2**20 + B.sdsa_depth_bytes(ctx, 128, 272) / 2**20),
                                      lim(9000.0, 2))


def _ref_by_bounds(ckpt, toks, bounds, sd_all):
    params, w, cfg = ckpt
    ids_all = WT._model(ckpt).block_ids
    mr, sr = WT._stage_of(ckpt, ids_all, [])
    n_kv = bounds[-1]
    ref_rows = B.RowsPool(n_kv + 2, sd_all, 1, cfg.head_dim, cfg.index_head_dim, KV_ROW_ALIGN, torch.device("cpu"))
    jr = W.new_job(sr, 1, list(bounds), ref_rows)
    emb = mr.embed(torch.tensor(toks[:n_kv]))
    W.run_stage(sr, jr, lambda i: emb[jr.bounds[i]:jr.bounds[i + 1]], lambda i, out, last: None)
    return ref_rows, jr


def _check_pkg(root, rid, toks, ckpt, sd_all):
    views, hdr0 = {}, None
    for s in AD.STAGES:
        _blk, hdr, v = HO.open_package(AD.package_path(root, rid, s))
        views.update(v)
        hdr0 = hdr0 or hdr
    ref_rows, jr = _ref_by_bounds(ckpt, toks, hdr0["bounds"], sd_all)
    n_kv = hdr0["bounds"][-1]
    for L in sd_all:
        assert torch.equal(views[f"index.{L}"], ref_rows.ik[L][:n_kv]), f"{rid} index {L}"
    for b, st in jr.gdp.items():
        assert torch.equal(views[f"gdp.{b}.S"], st.S), f"{rid} GDP {b}"
    return hdr0["bounds"]


def _pass_procs(ckpt, tmp_path, chunk_for, boot_chunk):
    params, w, cfg = ckpt
    root = str(tmp_path / "grp")
    ids_all = WT._model(ckpt).block_ids
    k = len(ids_all) // 2
    m1, s1 = WT._stage_of(ckpt, ids_all[:k], [ids_all[0]])
    m2, s2 = WT._stage_of(ckpt, ids_all[k:], [])
    sd_all = [b for b in ids_all if WT._model(ckpt).blocks[str(b)].spec.mixer != M.MIXER_GDP]
    S, D = cfg.num_residual_streams, cfg.hidden_size
    link_path = os.path.join(str(tmp_path), "link.blk")
    out_link = LK.Link.create(link_path, 2, 8, S, D)
    in_link = LK.Link.attach(link_path, 2, 8, S, D)

    def rows_pool(layers, n_rows, kv, page):
        return B.RowsPool(n_rows, layers, 1, cfg.head_dim, cfg.index_head_dim, KV_ROW_ALIGN, torch.device("cpu"))

    said = []
    p1 = PR.Proc(root, "s1", s1, rows_pool, boot_chunk, link=out_link, embed=lambda t: m1.embed(t), log=said.append, chunk_for=chunk_for)
    p2 = PR.Proc(root, "s2", s2, rows_pool, boot_chunk, link=in_link, final_hidden=lambda x: m2.final_hidden(x), conv_dtype=torch.float16,
                 log=said.append)
    return root, p1, p2, out_link, in_link, said, sd_all


def test_waiting_jobs_share_one_pass(ckpt, tmp_path):
    """(lever 0, bundling): three jobs waiting when stage 1 looks -- ONE pass (one stream of the blocks) takes all three;
    every package is the one-stage program over the job's own chunks, bit for bit."""
    params, w, cfg = ckpt
    root, p1, p2, out_link, in_link, said, sd_all = _pass_procs(ckpt, tmp_path, lambda n: 8, 32)
    g = torch.Generator().manual_seed(71)
    jobs = {}
    for rid, n in (("j1", 9), ("j2", 7), ("j3", 9)):
        jobs[rid] = torch.randint(0, cfg.vocab_size, (n,), generator=g).tolist()
        _post(root, rid, jobs[rid], torch.arange(n, dtype=torch.int64), 3)
    stop = threading.Event()
    th = [threading.Thread(target=p.serve, args=(stop,)) for p in (p1, p2)]
    for t in th:
        t.start()
    deadline = time.time() + 180
    while time.time() < deadline and not all(os.path.exists(AD.package_path(root, r, s)) for r in jobs for s in AD.STAGES):
        time.sleep(0.1)
    stop.set()
    for t in th:
        t.join(30)
    out_link.close()
    in_link.close()
    assert any("s1 pass 0: 3 job(s)" in x for x in said), [x for x in said if "pass" in x][:4]
    for rid, toks in jobs.items():
        _check_pkg(root, rid, toks, ckpt, sd_all)


def test_a_small_job_rides_in_a_big_jobs_next_pass(ckpt, tmp_path):
    """A big job in passes of 8; a small job
    arriving after its first pass rides in its next pass (the big job's chunk shortened by the small one's rows) -- both packages the
    one-stage program over their own chunks, bit for bit; the small one done long before the big one."""
    params, w, cfg = ckpt
    root, p1, p2, out_link, in_link, said, sd_all = _pass_procs(ckpt, tmp_path, lambda n: 8, 8)
    g = torch.Generator().manual_seed(73)
    big = torch.randint(0, cfg.vocab_size, (41,), generator=g).tolist()          # 40 positions: 5 passes of 8 alone
    small = torch.randint(0, cfg.vocab_size, (4,), generator=g).tolist()         # 3 positions
    _post(root, "big", big, torch.arange(41, dtype=torch.int64), 3)
    stop = threading.Event()
    th = [threading.Thread(target=p.serve, args=(stop,)) for p in (p1, p2)]
    for t in th:
        t.start()
    deadline = time.time() + 120
    while time.time() < deadline and not os.path.exists(AD.progress_path(root, "big", "s1")):
        time.sleep(0.02)
    _post(root, "small", small, torch.arange(50, 54, dtype=torch.int64), 3)
    deadline = time.time() + 180
    while time.time() < deadline and not all(os.path.exists(AD.package_path(root, r, s)) for r in ("big", "small") for s in AD.STAGES):
        time.sleep(0.1)
    stop.set()
    for t in th:
        t.join(30)
    out_link.close()
    in_link.close()
    rode = [x for x in said if "s1 pass" in x and "2 job(s)" in x]
    assert rode, [x for x in said if "pass" in x][:8]
    bb = _check_pkg(root, "big", big, ckpt, sd_all)
    sb = _check_pkg(root, "small", small, ckpt, sd_all)
    assert sb == [0, 3] and any(b - a < 8 for a, b in zip(bb, bb[1:-1])), (bb, sb)   # the big job's chunk shortened in the shared pass
