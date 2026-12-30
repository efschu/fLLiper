# SPDX-License-Identifier: Apache-2.0
"""formhp-hostleak-1027: the CPU warm-up's selection never runs on a layer or a row it did not validate.

The host-RAM explosion of formb101 (ed66dd7540, 27.10.: TP0 malloc in use 3.3 -> 118 GiB in a minute,
glibc mmapped chunks of exactly 1, 16, 32, 64, 128 GiB, no gc-visible owner, CPU-WARM jobs=0 skip_busy=6016 from the same
second on; same signature on formb94/95/96a and both 753fd0c404 boots of 26.10., never on a boot without formhp-cputuer-1027)
is ``WarmJob::PoolRd::list`` (16-byte ``WarmRd`` entries) doubling inside ``warm_build_lists`` on a garbage ``ExpertRef``:

  * the poller's ``warm_snapshot`` (every request entry) wrote ``j.layer = -1`` into the job of slot ``cur`` -- exactly the
    job whose selector (a predictor thread on an SMT sibling, ``router_us`` 100-500 us against a ~150 us request gap) may
    still be inside. ``warm_select`` then took ``row_of + (size_t) -1 * E`` and ``refs + (size_t) -1 * n_experts``: the heap
    in front of both tables, whose bytes passed ``r < n_experts && gu != nullptr`` and whose ``n_ff`` / ``n_embd`` bounded
    the push_back loops (int loop, per = 1: up to 2^32 entries = 64 GiB, then the down rows -> 128 GiB; ``clear()`` keeps
    the capacity, so the RAM never came back);
  * the selection re-read ``row_of[best[i]]`` WITHOUT the check the scoring made (the swap cascade edits the table in place:
    an expert moved to a card in between gives ``refs[-1]``).

Pinned here (CPU only, one file, plain pytest, never -n):
  * a selector parked before the selection while the next request's entry accounts its job selects for ITS layer, with a
    read list no larger than its reserve -- run in a child process under RLIMIT_DATA (VmData + 2 GiB), so the unfixed code
    dies of bad_alloc instead of eating the host;
  * a selector parked between scoring and selection whose experts all moved to a card meanwhile selects nothing (never row -1);
  * a ref whose geometry the kernel cannot take is never turned into read chunks.
"""

from __future__ import annotations

import ctypes
import json
import os
import subprocess
import sys
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import pytest
import torch

from flliper.srt.layers.moe import formhp_cpu_nvfp4_avx2 as k
from flliper.srt.layers.moe import formhp_cpu_tier as T
from flliper.srt.layers.moe import formhp_cpu_warm as CW  # noqa: F401  (binds the warm-up ABI incl. the test hooks)
from flliper.srt.layers.moe import formhp_door_runtime as R

try:
    from flliper.test.ci.ci_register import register_cpu_ci

    register_cpu_ci(est_time=30, suite="base-a-test-cpu")
except Exception:  # noqa: BLE001 -- the child process runs this file as a script
    pass

pytestmark = pytest.mark.skipif(not k.cpu_has_avx2(), reason="needs avx2/fma/f16c")

H, I, L, E, NCPU, K, MAX_SEL = 512, 128, 3, 12, 6, 4, 3
#: the read list reserve per pool (formhp_warm_config): a job of MAX_SEL experts of this geometry stays far below it
RESERVE = 1024


def proj(n, kk, seed):
    g = torch.Generator().manual_seed(seed)
    w = torch.randint(0, 256, (n, kk // 2), dtype=torch.uint8, generator=g)
    s = (torch.rand((n, kk // 16), generator=g) * 0.2 + 0.01).to(torch.float8_e4m3fn)
    return (w, s, 0.0021 * (1 + seed % 3))


def expert(seed, h=H, i=I):
    return k.expert_from_native_projections(proj(i, h, seed), proj(i, h, seed + 1), proj(h, i, seed + 2))


def _cpus(n):
    allowed = sorted(os.sched_getaffinity(0))
    if len(allowed) < n:
        pytest.skip(f"needs {n} allowed cpus, have {len(allowed)}")
    return allowed[:n]


def two_ccds():
    c = _cpus(4)
    return [T.Ccd(0, (c[0], c[1]), (c[0], c[1])), T.Ccd(1, (c[2], c[3]), (c[2], c[3]))]


def pred_cpus():
    allowed = sorted(os.sched_getaffinity(0))
    return allowed[4:6] if len(allowed) >= 6 else []


def routers(seed=7):
    g = torch.Generator().manual_seed(seed)
    return [torch.randn(E, H, generator=g).to(torch.bfloat16) for _ in range(L)]


def rows_table():
    rows = np.full((L, E), -1, dtype=np.int32)
    for l in range(L):
        for r, e in enumerate([(e + l) % E for e in range(NCPU)]):
            rows[l, e] = r
    return rows


def door(tier, experts):
    d = R.DoorCpuTier.__new__(R.DoorCpuTier)   # the adapter over an existing tier (close() would close the tier: not used)
    d._k, d.tier, d.n_layers, d.n_experts = k, tier, L, NCPU
    d._h = k.lib().formhp_tier_adapter_create(tier.group_handle, L, NCPU)
    d._experts, d.warm, d.only_its_rows = {}, None, False
    d.fn_ptr = int(ctypes.cast(k.lib().formhp_door_tier_fn, ctypes.c_void_p).value)
    for l in range(L):
        for r, e in enumerate(experts):
            d.register(l, r, e)
    return d


def drop(d):
    k.lib().formhp_tier_adapter_destroy(d._h)
    d._h, d.warm = None, None


def call(d, layer, x, ids, w):
    fn = ctypes.cast(k.lib().formhp_door_tier_fn, R.TIER_FN)
    out = torch.full((x.shape[0], H), float("nan"))
    c = R.TierCall(1, layer, x.shape[0], x.data_ptr(), ids.data_ptr(), w.contiguous().data_ptr(), out.data_ptr(),
                   R.Geom(x.shape[0], H, ids.shape[1], 0))
    assert fn(d._h, ctypes.byref(c)) == 0
    return out


def expected_selection(d, layer, x, rows, max_sel):
    lg = torch.empty(x.shape[0], E)
    assert k.lib().formhp_warm_logits(d._h, layer, x.data_ptr(), x.shape[0], lg.data_ptr()) == 0
    score = np.zeros(E)
    for t in range(x.shape[0]):
        v, idx = lg[t].topk(K)
        w = torch.exp(v - v[0])
        w = w / w.sum()
        for j in range(K):
            if rows[layer, int(idx[j])] >= 0:
                score[int(idx[j])] += float(w[j])
    order = [e for e in np.argsort(-score, kind="stable") if score[e] > 0][:max_sel]
    return [int(rows[layer, e]) for e in order]


def job(d, slot):
    buf = (ctypes.c_int64 * (5 + 16))()
    n = k.lib().formhp_warm_test_job(d._h, slot, buf, len(buf))
    assert n >= 5
    v = list(buf)[:n]
    return {"busy": v[0], "sel_ready": v[1], "nsel": v[2], "cap": v[3], "size": v[4], "rows": v[5:]}


def wait_for(pred, timeout_s):
    t_end = time.monotonic() + timeout_s
    while time.monotonic() < t_end:
        if pred():
            return True
        time.sleep(0.001)
    return pred()


def install(d, rows, pc):
    st = d.warm_install(routers(), rows, topk=K, max_sel=MAX_SEL, pred_cpus=pc)
    assert st["mode"] == "on", st
    k.lib().formhp_warm_set_ctl(d._h, 0, 24, 8, 10)   # the round-time control off: every request launches
    return st


def parked_slot(d):
    busy = [s for s in range(4) if job(d, s)["busy"] > 0]
    assert len(busy) == 1, busy
    return busy[0]


def vm_data_bytes() -> int:
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("VmData:"):
                return int(line.split()[1]) * 1024
    return 0


# -- the race of formb101, in a child under RLIMIT_DATA ---------------------------------------------------------------
def _race_snapshot_child() -> dict:
    import resource

    pc = pred_cpus()
    with T.CpuTier(ccds=two_ccds(), knobs=dict(hugepages=0)) as tier:
        experts = tier.place([expert(10 * i) for i in range(NCPU)])
        d = door(tier, experts)
        rows = rows_table()
        install(d, rows, pc)
        g = torch.Generator().manual_seed(11)
        x = (torch.randn(3, H, generator=g) * 0.5).to(torch.bfloat16)
        want = expected_selection(d, 1, x, rows, MAX_SEL)
        # from here on every allocation above VmData + 2 GiB fails (bad_alloc in the selector = the process aborts)
        limit = vm_data_bytes() + (2 << 30)
        resource.setrlimit(resource.RLIMIT_DATA, (limit, resource.getrlimit(resource.RLIMIT_DATA)[1]))
        assert k.lib().formhp_warm_test_pause(d._h, 1) == 0
        ids0 = torch.full((3, 2), -1, dtype=torch.int32)
        ids0[0, 0] = 0
        call(d, 0, x, ids0, torch.ones(3, 2))   # launches the job of layer 1; its selector parks before the selection
        parked = wait_for(lambda: k.lib().formhp_warm_test_paused(d._h) == 1, 10.0)
        slot = parked_slot(d) if parked else -1
        ids1 = torch.full((3, 2), -1, dtype=torch.int32)
        ids1[0, 0] = want[0] if want else 0
        call(d, 1, x, ids1, torch.ones(3, 2))   # the entry of layer 1: halts + accounts the parked job (formb101's race)
        assert k.lib().formhp_warm_test_pause(d._h, 0) == 0
        done = slot >= 0 and wait_for(lambda: job(d, slot)["busy"] == 0, 30.0)
        st = job(d, slot) if slot >= 0 else {}
        k.lib().formhp_warm_halt(d._h)
        drop(d)
    return {"parked": parked, "done": done, "want": want, **st}


def test_selector_parked_across_the_next_entry_selects_its_own_layer_and_never_grows_the_read_list():
    if not pred_cpus():
        pytest.skip("needs 6 allowed cpus (4 workers + 2 predictor threads)")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    p = subprocess.run([sys.executable, os.path.abspath(__file__), "race-snapshot"], capture_output=True, text=True,
                       timeout=300, env=env)
    tail = (p.stdout[-2000:] + p.stderr[-3000:])
    assert p.returncode == 0, f"child died (rc={p.returncode}: bad_alloc under RLIMIT_DATA = the read list exploded)\n{tail}"
    res = json.loads(p.stdout.strip().splitlines()[-1])
    assert res["parked"], res
    assert res["done"], f"the selector never left (a build loop on a garbage ref): {res}"
    assert res["sel_ready"] == 1, res
    assert res["rows"] == res["want"], res          # layer 1's selection, not the heap in front of the tables
    assert res["cap"] <= RESERVE, res               # no growth beyond the config's reserve


# -- the unchecked second read --------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def placed2():
    with T.CpuTier(ccds=two_ccds(), knobs=dict(hugepages=0)) as t:
        yield t, t.place([expert(10 * i) for i in range(NCPU)])


def test_rows_moved_to_a_card_between_scoring_and_selection_are_never_selected(placed2):
    tier, experts = placed2
    pc = pred_cpus()
    if not pc:
        pytest.skip("needs 6 allowed cpus (4 workers + 2 predictor threads)")
    d = door(tier, experts)
    try:
        rows = rows_table()
        install(d, rows, pc)
        g = torch.Generator().manual_seed(11)
        x = (torch.randn(3, H, generator=g) * 0.5).to(torch.bfloat16)
        assert expected_selection(d, 1, x, rows, MAX_SEL)
        assert k.lib().formhp_warm_test_pause(d._h, 2) == 0
        ids0 = torch.full((3, 2), -1, dtype=torch.int32)
        ids0[0, 0] = 0
        call(d, 0, x, ids0, torch.ones(3, 2))
        assert wait_for(lambda: k.lib().formhp_warm_test_paused(d._h) == 2, 10.0)
        slot = parked_slot(d)
        rows[1, :] = -1                      # the swap cascade moved every layer-1 CPU expert to a card (edit in place)
        assert k.lib().formhp_warm_test_pause(d._h, 0) == 0
        assert wait_for(lambda: job(d, slot)["busy"] == 0, 10.0)
        st = job(d, slot)
        assert st["sel_ready"] == 1, st
        assert all(r >= 0 for r in st["rows"]), st   # never refs[-1] (the previous layer's last row)
        assert st["nsel"] == 0 and st["size"] == 0, st
    finally:
        k.lib().formhp_warm_test_pause(d._h, 0)
        k.lib().formhp_warm_halt(d._h)
        drop(d)


def test_geometry_the_kernel_cannot_take_never_becomes_read_chunks(placed2):
    """A registered ref is always within kMaxN (formhp_tier_adapter_register checks it); the read-list builder must hold the
    same line on its own, because a selection that read a stale or foreign slot hands it whatever bytes are there."""
    tier, experts = placed2
    pc = pred_cpus()
    if not pc:
        pytest.skip("needs 6 allowed cpus (4 workers + 2 predictor threads)")
    CW._bind(k.lib())
    d = door(tier, experts)
    try:
        good = k.ExpertRef(experts[0].gu.data_ptr(), experts[0].down.data_ptr(), 1.0, 1.0, 1.0, H, I)
        assert k.lib().formhp_warm_build_check(d._h, ctypes.byref(good)) > 0                # a real expert: its chunks
        bad = k.ExpertRef(experts[0].gu.data_ptr(), experts[0].down.data_ptr(), 1.0, 1.0, 1.0, 1 << 30, (1 << 31) - 64)
        assert k.lib().formhp_tier_adapter_register(d._h, 1, 0, ctypes.byref(bad)) != 0   # the adapter refuses it
        assert k.lib().formhp_warm_build_check(d._h, ctypes.byref(bad)) == 0             # and the builder makes no chunk
    finally:
        drop(d)


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "race-snapshot":
    print(json.dumps(_race_snapshot_child()), flush=True)
