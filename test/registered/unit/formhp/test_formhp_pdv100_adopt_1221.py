"""pd-v100 B2 v1 (21.12.2026): rank 0 takes the V100 prefill group's finished state back as a device prefix (formhp_pdv100_adopt).

On the REAL UnifiedRadixCache with its allocators (the fixture of test_pdflip_l15_tree_rewrite_1001, bigram and plain), plain tensors for
the index pool and the GDP state pool:
* import_state writes the packages' index rows into the index pool BY SLOT, drops the ring blocks of those rows, puts the GDP states after
  N-1 tokens into a free mamba slot, and adopts the prefix: a later match of the prompt is a device hit of the job's rows with that slot
  as its anchor, no mamba slot double-claimed, no KV row leaked (the one a bigram tree drops is free again);
* maybe_divert takes a request only when the group is alive AND D decodes AND the prompt has no cached prefix -- rows allocated, the job
  written, the request parked; poll re-queues it after the import, and a job without packages past its time is given back (rows freed,
  the request re-queued untouched);
* a package whose index rows do not match the job is refused (fallback), never half-imported into the tree.
"""

from __future__ import annotations

import importlib.util
import json
import os
import time
from types import SimpleNamespace

import pytest
import torch

from flliper.srt import formhp_pdv100_adopt as AD
from flliper.srt.mem_cache.unified_cache_components.tree_component import ComponentType
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

_PDF = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "pdflip")


def _fx(bigram=True):
    spec = importlib.util.spec_from_file_location("test_pdflip_l15_tree_rewrite_1001", os.path.join(_PDF, "test_pdflip_l15_tree_rewrite_1001.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m, m._fixture(bigram=bigram)


class Pools:
    def __init__(self, fx, slots=600, H=2, V=4, K=8, C=40):
        self.index = torch.zeros(slots, 132, dtype=torch.uint8)
        self.temporal = torch.zeros(10, H, V, K, dtype=torch.float32)
        self.conv = torch.zeros(10, C, 3, dtype=torch.bfloat16)
        self.invalidated = []
        self.targets = AD.Targets(fx.cache, fx.allocator, fx.pool.mamba_allocator, lambda L: self.index,
                                  lambda L, rows: self.invalidated.append((L, rows.clone())), lambda L: (self.conv, self.temporal))


def _views(n_kv, H=2, V=4, K=8, C=40, seed=1):
    g = torch.Generator().manual_seed(seed)
    return {"index.3": torch.randint(0, 255, (n_kv, 132), generator=g, dtype=torch.uint8),
            "gdp.0.S": torch.randn(H, V, K, generator=g), "gdp.0.conv": torch.randn(C, 3, generator=g).to(torch.bfloat16)}


@pytest.mark.parametrize("bigram", [True, False])
def test_import_adopts_the_prefix_with_its_anchor(bigram):
    m, fx = _fx(bigram)
    pools = Pools(fx)
    ids = list(range(700, 741))                                         # N = 41 tokens, the group computed [0, 40)
    n = len(ids)
    rows = fx.allocator.alloc(n).to(torch.int64)
    views = _views(n - 1)
    free_mb = set(int(x) for x in fx.pool.mamba_allocator.free_slots.tolist())
    res = AD.import_state(pools.targets, views, rows, n - 1, ids, bigram)
    assert torch.equal(pools.index[rows[:n - 1]], views["index.3"])
    assert len(pools.invalidated) == 1 and torch.equal(pools.invalidated[0][1], rows[:n - 1])
    hit = m._match(fx, ids)
    assert len(hit.device_indices) == n - 1 and hit.device_indices.tolist() == rows[:n - 1].tolist()
    anchor = int(hit.last_device_node.component_data[ComponentType.MAMBA].value.flatten()[0])
    assert anchor in free_mb
    assert torch.equal(pools.temporal[anchor], views["gdp.0.S"]) and torch.equal(pools.conv[anchor], views["gdp.0.conv"])
    free_kv = set(int(x) for x in fx.allocator.free_pages.tolist())
    assert not (free_kv & set(rows[:n - 1].tolist())), "adopted rows still free"
    assert int(rows[-1]) in free_kv, "the row the tree does not file must be free again"
    from flliper.srt.managers.scheduler_components.invariant_checker import SchedulerInvariantChecker as IC

    dup, _ids, shared = IC._mamba_double_claimed(fx.pool.mamba_allocator, fx.cache)
    assert dup == 0 and shared == 0


class FakeBatch:
    def __init__(self, n):
        self.n = n

    def is_empty(self):
        return self.n == 0


def _sched(fx, decoding=True):
    return SimpleNamespace(tree_cache=fx.cache, token_to_kv_pool_allocator=fx.allocator, running_batch=FakeBatch(1 if decoding else 0),
                           waiting_queue=[])


def _req(ids, rid="r9"):
    return SimpleNamespace(rid=rid, origin_input_ids=list(ids), multimodal_inputs=None, return_logprob=False, extra_key=None)


@pytest.fixture
def group(tmp_path, monkeypatch):
    root = str(tmp_path / "grp")
    os.makedirs(root)
    monkeypatch.setenv(AD.ENV, root)
    monkeypatch.setattr(AD, "_PARKED", {})
    monkeypatch.setattr(AD, "_HELD", {})
    monkeypatch.setattr(AD, "_ALARMED", {})
    monkeypatch.setattr(AD, "F2_GATE", False)             # the divert mechanics here; F2's time comparison: test_formhp_pdv100_f2gate_1221.py
    for s in AD.STAGES:
        open(os.path.join(root, f"alive.{s}"), "w").close()
    return root


def test_divert_only_when_alive_decoding_and_fresh(group):
    m, fx = _fx(True)
    ids = list(range(800, 820))
    assert not AD.maybe_divert(_sched(fx, decoding=False), _req(ids))           # D idle: D prefills itself (F2)
    free0 = int(fx.allocator.available_size())
    s = _sched(fx)
    assert AD.maybe_divert(s, _req(ids))
    p = AD._PARKED["r9"]
    assert p.n == 20 and int(fx.allocator.available_size()) == free0 - 20
    job = json.load(open(p.job))
    assert job["tokens"] == ids and job["rows"] == p.rows.tolist()
    os.utime(os.path.join(group, "alive.s2"), (time.time() - 60, time.time() - 60))
    assert not AD.maybe_divert(s, _req(range(900, 920), "r10"))               # a stale stage: not taken


def test_poll_requeues_after_import_and_gives_back_on_timeout(group, monkeypatch):
    m, fx = _fx(True)
    ids = list(range(500, 521))
    s = _sched(fx)
    assert AD.maybe_divert(s, _req(ids, "a"))
    assert AD.maybe_divert(s, _req(range(600, 621), "b"))
    from flliper.srt import formhp_pdv100_handoff as HO

    v = _views(19)                                                                # claim_positions(21) on the bigram tree
    keep = [HO.write_package(AD.package_path(group, "a", "s1"), {"index.3": v["index.3"]}, {"rid": "a"}),
            HO.write_package(AD.package_path(group, "a", "s2"), {"gdp.0.S": v["gdp.0.S"], "gdp.0.conv": v["gdp.0.conv"]}, {"rid": "a"})]
    pools = Pools(fx)
    monkeypatch.setattr(AD.Targets, "of_scheduler", classmethod(lambda cls, sched: pools.targets))
    AD._PARKED["b"].t_post -= 10_000                                              # b's job is long overdue
    free_before = int(fx.allocator.available_size())
    assert AD.poll(s) == 2
    assert [r.rid for r in s.waiting_queue] == ["a", "b"] and not AD._PARKED
    assert len(m._match(fx, ids).device_indices) == 19
    assert "b" in AD._HELD                                                        # b's rows wait for both stages to be through
    for x in AD.STAGES:
        open(AD.end_path(group, "b", x), "w").close()
    AD._release_held(s, force=True)
    assert int(fx.allocator.available_size()) >= free_before + 21               # b's rows back (+ a's dropped bigram row)
    assert not os.path.exists(AD.package_path(group, "a", "s1"))
    del keep


def test_mismatched_package_falls_back_untouched(group, monkeypatch):
    m, fx = _fx(True)
    ids = list(range(300, 321))
    s = _sched(fx)
    assert AD.maybe_divert(s, _req(ids, "c"))
    from flliper.srt import formhp_pdv100_handoff as HO

    v = _views(7)                                                                 # 7 index rows for a job of 20
    keep = [HO.write_package(AD.package_path(group, "c", "s1"), {"index.3": v["index.3"]}, {}),
            HO.write_package(AD.package_path(group, "c", "s2"), {"gdp.0.S": v["gdp.0.S"], "gdp.0.conv": v["gdp.0.conv"]}, {})]
    pools = Pools(fx)
    monkeypatch.setattr(AD.Targets, "of_scheduler", classmethod(lambda cls, sched: pools.targets))
    assert AD.poll(s) == 1 and [r.rid for r in s.waiting_queue] == ["c"]
    assert len(m._match(fx, ids).device_indices) == 0                            # nothing adopted
    del keep


def test_refused_adopt_gives_the_rows_back_once(group, monkeypatch):
    """adopt refuses after import_state handed the rows back: the fallback must not free them a second time."""
    m, fx = _fx(True)
    s = _sched(fx)
    assert AD.maybe_divert(s, _req(range(400, 421), "d"))
    from flliper.srt import formhp_pdv100_handoff as HO
    from flliper.srt.pdflip import l15_p_adopt

    v = _views(19)
    keep = [HO.write_package(AD.package_path(group, "d", "s1"), {"index.3": v["index.3"]}, {}),
            HO.write_package(AD.package_path(group, "d", "s2"), {"gdp.0.S": v["gdp.0.S"], "gdp.0.conv": v["gdp.0.conv"]}, {})]
    pools = Pools(fx)
    monkeypatch.setattr(AD.Targets, "of_scheduler", classmethod(lambda cls, sched: pools.targets))

    def refuse(*a, **kw):
        raise l15_p_adopt.L15AdoptRefused("test refusal")

    monkeypatch.setattr(l15_p_adopt, "adopt", refuse)
    free_before = int(fx.allocator.available_size())
    assert AD.poll(s) == 1 and [r.rid for r in s.waiting_queue] == ["d"]
    after = int(fx.allocator.available_size())
    assert after == free_before + 21, f"{after - free_before} rows back (21 expected: no double free)"
    assert len(set(int(x) for x in fx.allocator.free_pages.tolist())) == len(fx.allocator.free_pages.tolist())
    del keep


def test_a_named_group_failure_falls_back_at_once(group):
    m, fx = _fx(True)
    s = _sched(fx)
    assert AD.maybe_divert(s, _req(range(200, 221), "e"))
    with open(AD.failure_path(group, "e", "s2"), "w") as f:
        f.write("RuntimeError: test")
    free_before = int(fx.allocator.available_size())
    assert AD.poll(s) == 1 and [r.rid for r in s.waiting_queue] == ["e"] and not AD._PARKED
    assert not os.path.exists(AD.failure_path(group, "e", "s2"))
    # the rows wait for both stages (21.12.: a stage still computing writes K / V there); both through -> back
    assert int(fx.allocator.available_size()) == free_before and "e" in AD._HELD
    for x in AD.STAGES:
        open(AD.end_path(group, "e", x), "w").close()
    AD._release_held(s, force=True)
    assert int(fx.allocator.available_size()) == free_before + 21 and "e" not in AD._HELD


def test_mtp_fill_writes_the_rings_own_cells():
    """MTP v1: the ring cells of the last W prompt positions from the package's hidden states = what the MTP block's ring_mix writes for
    those rows (its own projections on attn_norm(fuse(embed(next), hidden))); the seat valid from the first of them; the carried state
    is consumed."""
    from types import SimpleNamespace

    from flliper.srt.configs.mistral_large_5 import mistral_large_5_config_from_params
    from flliper.srt.models import mistral_large_5 as M
    from flliper.srt.speculative import formhp_mtp_ring as R

    sys_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models")
    import sys as _sys

    _sys.path.insert(0, sys_path)
    import nc_ref as NR

    params = NR.small_params()
    params["head_dim"] = 64
    params["dsa"] = dict(params["dsa"], head_dim=16)
    cfg = mistral_large_5_config_from_params(params)
    head = M.MistralLarge5MTPHead(cfg, torch.bfloat16)
    g = torch.Generator().manual_seed(4)
    for n_, p_ in head.named_parameters():
        if p_.dtype == torch.uint8:
            p_.data.copy_(torch.randint(118, 124, p_.shape, generator=g, dtype=torch.uint8))
        else:
            p_.data.copy_((torch.randn(p_.shape, generator=g) * (1.0 if p_.dim() == 1 else p_.shape[-1] ** -0.5)).to(p_.dtype))
    table = torch.randn(cfg.vocab_size, cfg.hidden_size, generator=g).to(torch.bfloat16)
    mtp = SimpleNamespace(head=head, embed_tokens=table, config=cfg)
    ring = R.MtpDraftRing(R.geometry(4, window=64, max_t=4, kv_heads=1, head_dim=int(head.mixer.hd), fmt="bf16"))
    tokens = torch.randint(0, cfg.vocab_size, (30,), generator=g).tolist()
    hidden = torch.randn(9, cfg.hidden_size, generator=g)                     # positions [20, 29) of n_kv = 29
    req = SimpleNamespace()
    AD.attach_mtp(req, hidden, 29, tokens)
    assert AD.mtp_fill(ring, mtp, req, seat=2) == 9 and not hasattr(req, AD.ATTR_MTP)
    x0 = head.fuse(table[torch.tensor(tokens[21:30])], hidden.to(torch.bfloat16))
    xn = M._rms(x0, head.attn_norm, head.eps, torch.bfloat16)
    k, v = M.F.linear(xn, head.mixer.wk), M.F.linear(xn, head.mixer.wv)
    cells = ring.slots(torch.full((9,), 2), torch.arange(20, 29))
    assert torch.equal(ring.k[cells], R.pack_rows(k.reshape(9, 1, -1), "bf16")) and torch.equal(ring.v[cells], R.pack_rows(v.reshape(9, 1, -1), "bf16"))
    assert int(ring.valid_from[2]) == 20 and AD.mtp_fill(ring, mtp, req, seat=2) == 0


def test_mutant_mtp_fill_one_position_late_is_caught(monkeypatch):
    import inspect

    src = inspect.getsource(AD.mtp_fill)
    old = "pos = torch.arange(first, first + n,"
    assert old in src
    ns = dict(AD.__dict__)
    exec(compile(src.replace(old, "pos = torch.arange(first + 1, first + 1 + n,", 1), "<mutant mtp_fill>", "exec"), ns)
    monkeypatch.setattr(AD, "mtp_fill", ns["mtp_fill"])
    with pytest.raises(AssertionError):
        test_mtp_fill_writes_the_rings_own_cells()


def test_mutant_mtp_fill_twice_a_request_is_caught(monkeypatch):
    """The hook in _draft_extend_for_prefill sits before the skippable-chunk exit, so it runs on every chunk of the
    request -- mtp_fill must work ONCE (it drops the carried states after writing). The mutant keeps them: the second call writes again."""
    import inspect

    src = inspect.getsource(AD.mtp_fill)
    old = "delattr(req, ATTR_MTP)"
    assert old in src
    ns = dict(AD.__dict__)
    exec(compile(src.replace(old, "pass", 1), "<mutant mtp_fill>", "exec"), ns)
    monkeypatch.setattr(AD, "mtp_fill", ns["mtp_fill"])
    with pytest.raises(AssertionError):
        test_mtp_fill_writes_the_rings_own_cells()


_COSTS = {"import_ms": 300.0, "mtp_ms": 100.0}


def test_f1_hands_over_only_when_d_is_faster():
    """F1 (21.12.): T_D = the hand-over (P drains to the first boundary after the chunk stage 1 computes, the measured import + adopt,
    the measured MTP fill) + the rest on D at D's price, against T_P = P's rest at this job's measured rate. 100k positions in chunks of
    25k, stage 1 computing [50k, 75k), stage 2 done 25k in 10 s: T_P 30 s, the drain 20 s, D 2 s for the last 25k -> 22.4 s: hand over at
    75k. Few tokens pending (stage 1 on the LAST chunk): nothing to hand over. No D price / no measured import: no hand-over, named."""
    price = lambda n, d: 2.0                                                        # noqa: E731
    v = AD.f1_verdict(100000, 25000, 50000, 25000, 10.0, None, 12.0, price, _COSTS)
    assert v["at"] == 75000 and v["t_p"] == pytest.approx(30.0) and v["t_d"] == pytest.approx(20.0 + 0.4 + 2.0)
    assert v["decision"] == "hand_to_d" and v["handover_ms"] == pytest.approx(20400.0)
    slow = AD.f1_verdict(100000, 25000, 50000, 25000, 10.0, None, 12.0, lambda n, d: 10.0, _COSTS)
    assert slow["decision"] == "finish_on_p"                                       # 20.4 + 10 > 30
    last = AD.f1_verdict(100000, 25000, 75000, 50000, 20.0, None, 22.0, price, _COSTS)
    assert last["decision"] == "finish_on_p" and "last chunk" in last["why"]
    assert AD.f1_verdict(100000, 25000, 50000, 25000, 10.0, None, 12.0, None, _COSTS)["why"].startswith("no measured D price")
    assert AD.f1_verdict(100000, 25000, 50000, 25000, 10.0, None, 12.0, price, {"import_ms": None})["decision"] == "finish_on_p"
    planned = AD.f1_verdict(100000, 25000, 0, 0, 0.0, 40.0, 5.0, price, _COSTS)       # before the first chunk: the plan's rest
    assert planned["t_p"] == pytest.approx(35.0) and planned["at"] == 25000


def test_mutant_f1_comparison_turned_round_is_caught(monkeypatch):
    import inspect

    src = inspect.getsource(AD.f1_verdict)
    old = 'out["decision"] = "hand_to_d" if out["t_d"] < t_p else "finish_on_p"'
    assert old in src
    ns = dict(AD.__dict__)
    exec(compile(src.replace(old, 'out["decision"] = "hand_to_d" if out["t_d"] > t_p else "finish_on_p"'), "<mutant f1>", "exec"), ns)
    monkeypatch.setattr(AD, "f1_verdict", ns["f1_verdict"])
    with pytest.raises(AssertionError):
        test_f1_hands_over_only_when_d_is_faster()


def test_f1_check_writes_the_stop_while_d_is_free(group, monkeypatch):
    """The scheduler side: while D decodes nothing is decided; once D is free the parked job's published plan and progress give the
    verdict, the line is logged, the stop file names the boundary."""
    import json as _json

    root = group
    os.makedirs(os.path.join(root, "running"), exist_ok=True)
    p = AD.Parked(_req(range(100001), "f"), torch.arange(100001), 100001, time.time() - 12.0, os.path.join(root, "jobs", "f.json"))
    monkeypatch.setattr(AD, "_PARKED", {"f": p})
    monkeypatch.setattr(AD, "D_PRICE", lambda n, d: 2.0)
    monkeypatch.setattr(AD, "_COST", {})
    monkeypatch.setattr(AD, "_F1_SEEN", {})
    AD.note_cost("import_ms", 300.0)
    AD.note_cost("mtp_ms", 100.0)
    with open(os.path.join(root, "running", "f.json"), "w") as fh:
        _json.dump({"rid": "f", "chunk": 25000, "plan_s": 40.0, "t_claim": time.time() - 12.0}, fh)
    for s, done, sec in (("s1", 50000, 11.0), ("s2", 25000, 10.0)):
        with open(AD.progress_path(root, "f", s), "w") as fh:
            _json.dump({"done": done, "s": sec, "t": time.time()}, fh)
    said = []
    monkeypatch.setattr(AD, "_say", lambda text: said.append(text))
    assert AD.f1_check(SimpleNamespace(running_batch=FakeBatch(1))) == 0 and not said    # D decodes: no decision
    assert AD.f1_check(SimpleNamespace(running_batch=FakeBatch(0))) == 1
    assert said and said[-1].startswith(f"{AD.F1_MARK} rid=f t_p=30.0 t_d=22.4 handover_ms=20400 at=75000 decision=hand_to_d")
    with open(AD.stop_path(root, "f")) as fh:
        assert _json.load(fh) == {"at": 75000}


def test_f1_at_the_first_job_decides_with_start_values(group, monkeypatch):
    """pd55: a boot's FIRST job -- no import / adopt / fill measured, no D curve -- is decided by the start values
    (import 300 ms, fill 40 ms, D 5900 tok/s) instead of staying on P "not measured yet" (the 58k needle 29.4 s on P, ~10 s on D);
    the line names the start values; a measured cost replaces its start value. Mutant (no start values): finish_on_p -- caught."""
    import json as _json

    root = group
    os.makedirs(os.path.join(root, "running"), exist_ok=True)
    n = 58872
    p = AD.Parked(_req(range(n), "g"), torch.arange(n), n - 2, time.time() - 2.0, os.path.join(root, "jobs", "g.json"))
    monkeypatch.setattr(AD, "_PARKED", {"g": p})
    monkeypatch.setattr(AD, "D_PRICE", None)
    monkeypatch.setattr(AD, "_COST", {"_dcurve_tried": True})                 # nothing measured, no curve file
    monkeypatch.setattr(AD, "_F1_SEEN", {})
    monkeypatch.setattr(AD, "_F1_SAID", {})
    with open(os.path.join(root, "running", "g.json"), "w") as fh:          # the plan: 3 chunks of 19624, 26.2 s
        _json.dump({"rid": "g", "chunk": 19624, "plan_s": 26.2, "t_claim": time.time() - 2.0}, fh)
    said = []
    monkeypatch.setattr(AD, "_say", lambda text: said.append(text))
    assert AD.f1_check(SimpleNamespace(running_batch=FakeBatch(0))) == 1
    assert "decision=hand_to_d" in said[-1] and "[start values: import 300 ms, mtp 40 ms, D 5900 tok/s]" in said[-1], said[-1]
    with open(AD.stop_path(root, "g")) as fh:
        assert _json.load(fh) == {"at": 19623}                                 # the balanced bounds of 58870 (at=19623)
    # a measured import replaces its start value (the line names only what is still a start value)
    os.unlink(AD.stop_path(root, "g"))
    monkeypatch.setattr(AD, "_F1_SEEN", {})
    monkeypatch.setattr(AD, "_F1_SAID", {})
    AD.note_cost("import_ms", 210.0)
    said.clear()
    assert AD.f1_check(SimpleNamespace(running_batch=FakeBatch(0))) == 1
    assert "import 210 ms" in said[-1] and "[start values: mtp 40 ms, D 5900 tok/s]" in said[-1], said[-1]
    # the mutant: no start values -> the first job stays on P
    os.unlink(AD.stop_path(root, "g"))
    monkeypatch.setattr(AD, "_F1_SEEN", {})
    monkeypatch.setattr(AD, "_F1_SAID", {})
    monkeypatch.setattr(AD, "_COST", {"_dcurve_tried": True})
    for k in ("F1_D_TOKS_PRIOR", "F1_IMPORT_MS_PRIOR", "F1_MTP_MS_PRIOR"):
        monkeypatch.setattr(AD, k, 0.0)
    said.clear()
    assert AD.f1_check(SimpleNamespace(running_batch=FakeBatch(0))) == 0 and "decision=finish_on_p" in said[-1]
    monkeypatch.setattr(AD, "D_PRICE", lambda n_, d_: n_ / 5900.0)           # a curve, but the import still unmeasured, no start value
    monkeypatch.setattr(AD, "_F1_SEEN", {})
    monkeypatch.setattr(AD, "_F1_SAID", {})
    said.clear()
    assert AD.f1_check(SimpleNamespace(running_batch=FakeBatch(0))) == 0 and "not measured yet" in said[-1]


def test_d_price_from_a_measured_curve(tmp_path):
    """F1's D price: the curve file (dcurve_build.py from the operation's own chunk lines) through pdflip.x_curves.request_ms -- a
    request summed chunk by chunk at its depths; a row that never measured a whole chunk is dropped (flat above its n)."""
    import json as _json

    p = tmp_path / "dc.json"
    _json.dump({"chunk_tokens": 4096, "instrument": "t", "rows": [
        {"depth": 0, "n": [1024, 4096], "ms": [250.0, 500.0]},
        {"depth": 65536, "n": [64, 256], "ms": [130.0, 400.0]},              # only fragments: dropped
        {"depth": 131072, "n": [1024, 4096], "ms": [400.0, 900.0]}]}, open(p, "w"))
    price = AD.load_d_price(str(p))
    assert price(4096, 0) == pytest.approx(0.5)
    assert price(8192, 0) == pytest.approx((500.0 + (500.0 + (900.0 - 500.0) * 4096 / 131072)) / 1000.0)
    _json.dump({"chunk_tokens": 4096, "instrument": "t", "rows": [{"depth": 0, "n": [64, 256], "ms": [1.0, 2.0]}]}, open(p, "w"))
    assert AD.load_d_price(str(p)) is None


def _prefix_case(bigram, monkeypatch=None, mutant=False):
    """A tree holding [0, 20) (a first job adopted), a second request sharing those 20 tokens: its packages carry [20, 40) only, its rows =
    the tree's prefix rows + 21 new ones; the import adopts the suffix ON the held prefix."""
    from flliper.srt.pdflip import l15_p_adopt

    if mutant:
        import inspect

        src = inspect.getsource(l15_p_adopt.adopt)
        assert "prev_prefix_len=p))" in src
        ns = dict(l15_p_adopt.__dict__)
        exec(compile(src.replace("prev_prefix_len=p))", "prev_prefix_len=0))"), "<mutant adopt>", "exec"), ns)
        monkeypatch.setattr(l15_p_adopt, "adopt", ns["adopt"])
    m, fx = _fx(bigram)
    pools = Pools(fx)
    first = list(range(700, 721))                                       # 21 tokens: the tree files [0, 20)
    r1 = fx.allocator.alloc(len(first)).to(torch.int64)
    AD.import_state(pools.targets, _views(20, seed=2), r1, 20, first, bigram)
    shared = 21 if bigram else 20                                       # a bigram tree keys [t19, t20] at depth 20: one more token
    ids = first[:shared] + list(range(900, 900 + 41 - shared))          # N = 41
    hit = m._match(fx, ids)
    p = len(hit.device_indices)
    assert p == 20
    fx.cache.inc_lock_ref(hit.last_device_node)
    r2 = fx.allocator.alloc(len(ids) - p).to(torch.int64)
    rows = torch.cat([hit.device_indices.to(torch.int64), r2])
    views = _views(40 - p, seed=3)
    AD.import_state(pools.targets, views, rows, 40, ids, bigram, prefix=p)
    fx.cache.dec_lock_ref(hit.last_device_node)
    return m, fx, pools, rows, views, p


@pytest.mark.parametrize("bigram", [True, False])
def test_prefix_job_adopts_the_suffix_on_the_held_prefix(bigram):
    """main / the prefix's rows ARE the tree's -- never freed, never reserved again; the suffix's rows adopted; the
    index rows land at the suffix's rows; the whole prompt now matches on the device with the prefix's rows first."""
    m, fx, pools, rows, views, p = _prefix_case(bigram)
    shared = 21 if bigram else 20
    hit = m._match(fx, list(range(700, 700 + shared)) + list(range(900, 900 + 41 - shared)))
    assert hit.device_indices.tolist() == rows[:40].tolist()
    free_kv = set(int(x) for x in fx.allocator.free_pages.tolist())
    assert not (free_kv & set(rows[:40].tolist())), "a prefix or suffix row is free"
    assert torch.equal(pools.index[rows[p:40]], views["index.3"])


def test_mutant_prefix_adopt_without_the_protected_length_is_caught(monkeypatch):
    """The mutant inserts with prev_prefix_len=0: the insert takes the prefix's rows for duplicates and frees the tree's own rows."""
    m, fx, pools, rows, views, p = _prefix_case(True, monkeypatch, mutant=True)
    free_kv = set(int(x) for x in fx.allocator.free_pages.tolist())
    assert free_kv & set(rows[:p].tolist()), "the mutant should have freed the tree's prefix rows"


def _locks(node):
    cds = node.component_data.values() if hasattr(node.component_data, "values") else node.component_data
    return sum(int(getattr(cd, "lock_ref", 0) or 0) for cd in cds if cd is not None)


def test_prefix_hit_goes_as_a_prefix_job(group, monkeypatch):
    """(the operation's normal case: a short rest on a long cached prefix): a prefix hit (>= PREFIX_MIN, its node holds
    the GDP anchor) is diverted as a PREFIX job -- the node locked, rows only for the rest, the prefix package (every SDSA layer's index
    rows of the prefix's slots, every GDP layer's state at the anchor), the job names prefix + package; the packages of [p, N-1) come back
    -> the suffix adopted on the prefix, the lock released, the prefix package gone, the request re-queued. Mutant: no unlock -> caught."""
    from flliper.srt import formhp_pdv100_handoff as HO

    monkeypatch.setattr(AD, "PREFIX_MIN", 16)
    m, fx = _fx(True)
    pools = Pools(fx)
    pools.targets.index_layers, pools.targets.mamba_layers = [3], [0]
    monkeypatch.setattr(AD.Targets, "of_scheduler", classmethod(lambda cls, sched: pools.targets))
    first = list(range(700, 731))                                       # the tree files [0, 30) with its anchor
    r1 = fx.allocator.alloc(len(first)).to(torch.int64)
    AD.import_state(pools.targets, _views(30, seed=5), r1, 30, first, True)
    pools.index[r1[:30]] = torch.arange(30, dtype=torch.uint8)[:, None].expand(30, 132)
    ids = first + list(range(900, 920))                                 # N = 51: [0, 30) cached (bigram: 31 tokens shared)
    s = _sched(fx)
    assert AD.maybe_divert(s, _req(ids, "px"))
    pk = AD._PARKED["px"]
    assert pk.prefix == 30 and pk.node is not None and _locks(pk.node) > 0
    with open(pk.job) as fh:
        job = json.load(fh)
    assert job["prefix"] == 30 and os.path.exists(job["prefix_pkg"]) and job["rows"][:30] == r1[:30].tolist()
    blk, _h, pv = HO.open_package(job["prefix_pkg"])
    assert torch.equal(pv["index.3"], pools.index[r1[:30]])
    anchor = AD._anchor_of(pk.node)
    assert torch.equal(pv["gdp.0.S"], pools.temporal[anchor]) and torch.equal(pv["gdp.0.conv"], pools.conv[anchor])
    blk.release()
    assert job["n_kv"] == 49                                            # claim_positions(51) on the bigram tree
    v = _views(49 - 30, seed=6)
    keep = [HO.write_package(AD.package_path(group, "px", "s1"), {"index.3": v["index.3"]}, {"rid": "px", "n_kv": 49}),
            HO.write_package(AD.package_path(group, "px", "s2"), {"gdp.0.S": v["gdp.0.S"], "gdp.0.conv": v["gdp.0.conv"]},
                             {"rid": "px", "n_kv": 49})]
    node = pk.node
    assert AD.poll(s) == 1 and [r.rid for r in s.waiting_queue] == ["px"] and not AD._PARKED
    assert _locks(node) == 0, "the prefix node is still locked"
    assert not os.path.exists(job["prefix_pkg"])
    hit = m._match(fx, ids)
    assert len(hit.device_indices) == 49 and hit.device_indices[:30].tolist() == r1[:30].tolist()
    req = m._req(fx, ids, "px-claim")                                   # the request's own claim accepts all of it
    req.init_next_round_input(fx.cache)
    assert len(req.prefix_indices) == 49
    del keep


def test_mutant_prefix_job_never_unlocked_is_caught(group, monkeypatch):
    monkeypatch.setattr(AD, "_unlock", lambda sched, p: None)
    with pytest.raises(AssertionError):
        test_prefix_hit_goes_as_a_prefix_job(group, monkeypatch)


def test_targets_invalidate_names_the_full_pools_local_slot():
    """Candidate b7958af6e5 (21.12.): every import fell back at "list index out of range" -- the ring rows of a global QSA layer
    were dropped at full.local_slot(layer) = layer - start_layer (36 for the last of 8 layers). The full pool's local slot is the layer's
    rank among the full-attention layers (the hybrid pool's mapping), as the operation's loaders pass it."""
    calls = []
    full = SimpleNamespace(invalidate_layer_rows=lambda slot, rows: calls.append(int(slot)), local_slot=lambda L: int(L))
    kv = SimpleNamespace(full_kv_pool=full, full_attention_layer_id_mapping={3: 0, 7: 1, 36: 7}, get_index_k_buffer=lambda L: None)
    alloc = SimpleNamespace(get_kvcache=lambda: kv)
    rtp = SimpleNamespace(mamba_allocator=None, mamba_map={0: 0}, mamba2_layer_cache=lambda L: None)
    sched = SimpleNamespace(token_to_kv_pool_allocator=alloc, req_to_token_pool=rtp, tree_cache=None)
    t = AD.Targets.of_scheduler(sched)
    t.invalidate(36, torch.tensor([5, 6]))
    t.invalidate(3, torch.tensor([1]))
    assert calls == [7, 0]
    assert t.index_layers == [3, 7, 36] and t.mamba_layers == [0]


def _import_real_pools(monkeypatch, mutant):
    """(after candidate b7958af6e5): the import against REAL pool objects -- Targets.of_scheduler over a real hybrid
    sparse-MQA KV pool (full-attention layers 1 and 3 of 4: the full pool holds 2 local slots) and the real hybrid request pool with its
    mamba cache: the index rows land in the real pool's buffer of the GLOBAL layer, the ring rows are dropped at the full pool's LOCAL slot
    (global 3 -> local 1), the GDP state in the real mamba cache at the anchor, the prefix adopted. Mutant 'the global id as the slot'
    (the candidate's bug: full.local_slot(layer)) -> red."""
    from flliper.srt import formhp_kvint8 as ki
    from flliper.srt.mem_cache.sparse_mqa_kv_pool import KV_ROW_ALIGN, SparseMqaTokenToKVPool

    m, fx = _fx(True)
    plan = ki.pool_plan(1, 64, align=KV_ROW_ALIGN, force=True)
    kv = SparseMqaTokenToKVPool(dtype=plan.dtype, head_num=1, head_dim=plan.head_dim, full_kv_pool_class=plan.pool_class,
                                sparse_mqa_index_head_dim=128, sparse_mqa_index_fp8=True, size=600, page_size=1,
                                full_attention_layer_ids=list(m.FULL_LAYER_IDS), device="cpu", mamba_pool=None)
    slots_seen = []
    kv.full_kv_pool.invalidate_layer_rows = lambda slot, rows: slots_seen.append(int(slot))
    if mutant:
        monkeypatch.setattr(AD, "_full_slot", lambda kv_, full, layer: int(full.local_slot(layer)) if hasattr(full, "local_slot") else int(layer))
    alloc = fx.allocator
    monkeypatch.setattr(alloc, "get_kvcache", lambda: kv, raising=False)
    sched = SimpleNamespace(token_to_kv_pool_allocator=alloc, req_to_token_pool=fx.pool, tree_cache=fx.cache)
    t = AD.Targets.of_scheduler(sched)
    assert t.index_layers == sorted(m.FULL_LAYER_IDS)
    L_m = sorted(fx.pool.mamba_map)[0]
    c = fx.pool.mamba2_layer_cache(L_m)
    g = torch.Generator().manual_seed(9)
    ids = list(range(800, 821))
    rows = alloc.alloc(len(ids)).to(torch.int64)
    views = {"index.3": torch.randint(0, 255, (20, int(kv.get_index_k_buffer(3).shape[-1])), generator=g, dtype=torch.uint8),
             f"gdp.{L_m}.S": torch.randn(*c.temporal.shape[1:], generator=g),
             f"gdp.{L_m}.conv": torch.randn(*c.conv[0].shape[1:], generator=g).to(c.conv[0].dtype)}
    AD.import_state(t, views, rows, 20, ids, True)
    assert torch.equal(kv.get_index_k_buffer(3)[rows[:20]], views["index.3"])
    assert slots_seen == [1], f"ring rows dropped at slot {slots_seen} (the full pool's local slot of global layer 3 is 1)"
    hit = m._match(fx, ids)
    anchor = AD._anchor_of(hit.last_device_node)
    c = fx.pool.mamba2_layer_cache(L_m)
    assert torch.equal(c.temporal[anchor].float(), views[f"gdp.{L_m}.S"].to(c.temporal.dtype).float())


def test_import_through_the_real_pools(monkeypatch):
    _import_real_pools(monkeypatch, mutant=False)


def test_mutant_import_with_the_global_layer_id_is_red(monkeypatch):
    """The candidate's bug as a mutant: the full pool's slot = full.local_slot(global layer) -- the real-pool import must turn red."""
    with pytest.raises((AssertionError, IndexError)):
        _import_real_pools(monkeypatch, mutant=True)


def test_pgroup_snapshot_for_the_displays(group, monkeypatch):
    """anzeige 21.12.: the "pgroup" section of /v1/loads -- rank 0's own state only (the caches the scheduler round fills at most once a
    second), ints and strings only (no float: no NaN), the stage's card from its alive file, the running job's progress, the totals; None
    when the group is off; never raises."""
    import json as _json

    def ints_and_strs(x):
        if isinstance(x, dict):
            return all(isinstance(k, str) and ints_and_strs(v) for k, v in x.items())
        if isinstance(x, list):
            return all(ints_and_strs(v) for v in x)
        return isinstance(x, (int, str)) and not isinstance(x, float)

    root = group
    for s in AD.STAGES:
        with open(os.path.join(root, f"alive.{s}"), "w") as fh:
            _json.dump({"role": s, "pid": 1, "card": "00000000:14:00.0" if s == "s1" else "00000000:11:00.0"}, fh)
    os.makedirs(os.path.join(root, "running"), exist_ok=True)
    p = AD.Parked(_req(range(5000), "q"), torch.arange(5000), 5000, time.time() - 3.0, os.path.join(root, "jobs", "q.json"))
    monkeypatch.setattr(AD, "_PARKED", {"q": p})
    monkeypatch.setattr(AD, "_SEEN_T", [0.0])
    with open(os.path.join(root, "running", "q.json"), "w") as fh:
        _json.dump({"rid": "q", "k": 35, "chunk": 4999, "plan_s": 5.0, "t_claim": time.time() - 2.0}, fh)
    with open(AD.progress_path(root, "q", "s1"), "w") as fh:
        _json.dump({"done": 4999, "s": 1.5, "t": time.time()}, fh)
    AD._look(root, time.time())
    snap = AD.pgroup_snapshot()
    assert snap["v"] == 1 and ints_and_strs(snap)
    assert [st["card"] for st in snap["stages"]] == ["00000000:14:00.0", "00000000:11:00.0"]
    run = snap["running"][0]
    assert run["rid"] == "q" and run["k"] == 35 and run["chunk"] == 4999 and run["s1_done"] == 4999 and run["s1_ms"] == 1500
    assert run["n_kv"] == 4999                                           # anzeige: the stages' target (an older Parked: N - 1)
    assert snap["queue"] == 0 and "diverted" in snap["totals"]
    monkeypatch.delenv(AD.ENV)
    assert AD.pgroup_snapshot() is None


def test_hold_file_keeps_every_request_on_d(group, monkeypatch):
    """(A/B in the same boot, an instrument; the group stays ON by default): while <root>/hold exists rank 0 diverts
    nothing -- not even a request the group would take -- and counts it; the file gone, the same request goes to the group."""
    m, fx = _fx(True)
    s = _sched(fx)
    open(AD.hold_path(group), "w").close()
    h0 = int(AD._STATS.get("held", 0))
    assert not AD.maybe_divert(s, _req(range(800, 820), "h1"))
    assert int(AD._STATS["held"]) == h0 + 1 and "h1" not in AD._PARKED
    os.unlink(AD.hold_path(group))
    assert AD.maybe_divert(s, _req(range(800, 820), "h1"))


def test_a_given_back_job_is_marked_dead_and_its_late_files_swept(group, monkeypatch):
    """Candidate aaeae2c6f2 21.12.: a stage failed mid-job, the other one went on. Rank 0's fallback marks the job dead (the stages
    stop it at their next chunk, write no package); a stage's file written AFTER the fallback (a package, a failure, a progress file) is
    swept in the scheduler round; the marker itself goes after DEAD_KEEP_S."""
    m, fx = _fx(True)
    s = _sched(fx)
    assert AD.maybe_divert(s, _req(range(500, 521), "dj"))
    with open(AD.failure_path(group, "dj", "s2"), "w") as f:
        f.write("OutOfMemoryError: test")
    AD.poll(s)
    assert "dj" not in AD._PARKED and s.waiting_queue and s.waiting_queue[-1].rid == "dj"
    with open(AD.dead_path(group, "dj")) as f:
        assert f.readline().strip() == "dj"
    late = [AD.package_path(group, "dj", "s1"), AD.failure_path(group, "dj", "s1"), AD.progress_path(group, "dj", "s1")]
    for x in late:
        open(x, "w").close()
    monkeypatch.setattr(AD, "_SEEN_T", [0.0])
    AD._look(group, time.time())
    assert not any(os.path.exists(x) for x in late) and os.path.exists(AD.dead_path(group, "dj"))
    AD._sweep_dead(group, time.time() + AD.DEAD_KEEP_S + 1)
    assert not os.path.exists(AD.dead_path(group, "dj"))


def test_a_given_back_jobs_rows_wait_for_both_stages(group, monkeypatch):
    """A stage may still compute the given-back job (until its next chunk) and write K / V into the job's rows of the host copy: rank 0
    holds the rows until EACH stage is through -- its end mark, or the death certificate of the very process (the supervisor's, after the
    pid is gone); a stale heartbeat alone is no proof.
    Past HELD_MAX_S: a loud alarm, the counter, a kill request with the stage's exact pid, the group degraded
    (no divert) -- the rows stay until the certificate. The request itself goes back to rank 0's own prefill at once (new rows)."""
    _held_case(group, monkeypatch)


def _held_case(group, monkeypatch):
    for x, pid in (("s1", 4241), ("s2", 4242)):
        with open(os.path.join(group, f"alive.{x}"), "w") as fh:
            json.dump({"role": x, "pid": pid}, fh)
    m, fx = _fx(True)
    s = _sched(fx)
    free0 = int(fx.allocator.available_size())
    assert AD.maybe_divert(s, _req(range(500, 521), "hq"))
    with open(AD.failure_path(group, "hq", "s1"), "w") as f:
        f.write("RuntimeError: test")
    AD.poll(s)
    assert s.waiting_queue and s.waiting_queue[-1].rid == "hq" and "hq" in AD._HELD
    assert int(fx.allocator.available_size()) == free0 - 21, "the rows went back while a stage may still write them"
    open(AD.end_path(group, "hq", "s1"), "w").close()
    AD._release_held(s, force=True)
    assert "hq" in AD._HELD                                                   # stage 2 is alive and not through
    open(AD.end_path(group, "hq", "s2"), "w").close()
    AD._release_held(s, force=True)
    assert "hq" not in AD._HELD and int(fx.allocator.available_size()) == free0
    assert not os.path.exists(AD.end_path(group, "hq", "s1"))
    # a stale heartbeat is NO proof; the death certificate of the pid that ran is
    assert AD.maybe_divert(s, _req(range(600, 621), "hr"))
    with open(AD.failure_path(group, "hr", "s2"), "w") as f:
        f.write("RuntimeError: test")
    AD.poll(s)
    open(AD.end_path(group, "hr", "s2"), "w").close()
    os.utime(os.path.join(group, "alive.s1"), (time.time() - 60, time.time() - 60))
    AD._release_held(s, force=True)
    assert "hr" in AD._HELD, "freed on a stale heartbeat alone"
    with open(AD.stage_dead_path(group, "s1", 4241), "w") as fh:
        json.dump({"stage": "s1", "pid": 4241}, fh)
    AD._release_held(s, force=True)
    assert "hr" not in AD._HELD
    # a stage alive past HELD_MAX_S: alarm, kill request (exact pid), degraded -- the rows stay
    for x in AD.STAGES:
        os.utime(os.path.join(group, f"alive.{x}"), None)
    assert AD.maybe_divert(s, _req(range(700, 721), "hs"))
    with open(AD.failure_path(group, "hs", "s2"), "w") as f:
        f.write("RuntimeError: test")
    AD.poll(s)
    open(AD.end_path(group, "hs", "s1"), "w").close()
    said = []
    monkeypatch.setattr(AD, "_say", said.append)
    a0 = int(AD._STATS.get("held_alarms", 0))
    later = time.time() + AD.HELD_MAX_S + 1
    AD._release_held(s, now=later, force=True)
    assert "hs" in AD._HELD and any("HELD ALARM rid=hs" in x for x in said) and int(AD._STATS["held_alarms"]) == a0 + 1
    with open(AD.kill_path(group, "s2")) as fh:
        k = json.load(fh)
    assert k["pid"] == 4242 and k["rid"] == "hs"
    assert not AD.maybe_divert(s, _req(range(800, 821), "ht")), "diverted while degraded"
    snap = AD.pgroup_snapshot()
    assert snap["state"] == "degraded" and snap["totals"]["held_alarms"] == a0 + 1
    with open(AD.stage_dead_path(group, "s2", 4242), "w") as fh:
        json.dump({"stage": "s2", "pid": 4242}, fh)
    AD._release_held(s, now=later + 2, force=True)
    assert "hs" not in AD._HELD and not AD._ALARMED
    assert AD.maybe_divert(s, _req(range(800, 821), "ht"))


def test_mutant_freeing_beside_a_living_stage_is_caught(group, monkeypatch):
    """The mutant takes every stage for dead (its certificate 'found') -- the rows go while stage 2 lives: caught."""
    monkeypatch.setattr(AD, "stage_dead_path", lambda root, stage, pid: os.path.join(root, f"alive.{stage}"))
    with pytest.raises(AssertionError):
        _held_case(group, monkeypatch)


def _claim_case(bigram, geometry, drop_state=False):
    """The adopt as poll runs it, then the re-queued request's OWN claim -- Req.init_next_round_input on the real tree (the scheduler's
    N-1 raw-token limit, the bigram keying, the mamba acceptance)."""
    m, fx = _fx(bigram)
    pools = Pools(fx)
    ids = list(range(700, 741))                                         # N = 41
    n = len(ids)
    n_kv = geometry(n, bigram)
    rows = fx.allocator.alloc(n).to(torch.int64)
    views = _views(n_kv)
    AD.import_state(pools.targets, views, rows, n_kv, ids, bigram)
    if drop_state:                                                      # the mutant: the KV adopted, the recurrent state left out
        node = m._match(fx, ids[:n_kv + 1] if bigram else ids[:n_kv]).last_device_node
        node.component_data[ComponentType.MAMBA].value = None
    req = m._req(fx, ids, "claim")
    req.init_next_round_input(fx.cache)
    got = len(req.prefix_indices)
    assert got == n_kv, f"the request's own claim accepted {got} of the {n_kv} adopted positions -- D would re-prefill {n - got}"
    assert torch.equal(req.prefix_indices.to(torch.int64), rows[:n_kv])
    return n, n_kv


@pytest.mark.parametrize("bigram", [True, False])
def test_the_requests_own_claim_accepts_the_adopted_prefix(bigram):
    """Candidate 71b34335fc 21.12.: after EVERY adopt D re-prefilled the whole prompt (MATCH-BRANCH-RANKS reached=13552
    accepted=0, REPREFILL computed=13554): the anchor was filed at N-1 units, the request's own claim (N-1 RAW tokens = N-2 units on the
    exact-bigram tree) never reached it, and the walk split the node short of the state. The group now computes claim_positions(N) = N-2 on a
    bigram tree (N-1 on a plain one): the re-queued request's own claim accepts all of it and D forwards 2 (1) token(s)."""
    n, n_kv = _claim_case(bigram, AD.claim_positions)
    assert n - n_kv == (2 if bigram else 1)


def test_mutant_the_old_geometry_is_caught():
    """The old geometry (N-1 positions on a bigram tree): the claim accepts nothing -- caught."""
    with pytest.raises(AssertionError):
        _claim_case(True, lambda n, bigram: n - 1)


def test_mutant_without_the_state_is_caught():
    """The KV adopted without the recurrent state at its end: the claim accepts nothing -- caught."""
    with pytest.raises(AssertionError):
        _claim_case(True, AD.claim_positions, drop_state=True)


def test_divert_posts_the_claim_geometry(group):
    """maybe_divert names the positions the group computes in the job (n_kv) and parks with them: N-2 on a bigram tree, N-1 plain."""
    for bigram, want in ((True, 2), (False, 1)):
        m, fx = _fx(bigram)
        s = _sched(fx)
        rid = f"g{int(bigram)}"
        assert AD.maybe_divert(s, _req(range(300, 330), rid))
        job = json.load(open(AD._PARKED[rid].job))
        assert job["n_kv"] == 30 - want and AD._PARKED[rid].computed() == 30 - want


def _sched_busy(fx, decoding=False, chunked=None, budget=0, queue=()):
    s = _sched(fx, decoding=decoding)
    s.chunked_req = chunked
    s.server_args = SimpleNamespace(chunked_prefill_size=budget)
    s.waiting_queue = list(queue)
    return s


def test_d_busy_also_while_d_prefills_or_its_round_is_full(group):
    """While the group of Marlin cards reads one prompt, the V100 can already begin
    with the next one (21.12.): a prompt goes to the group while D decodes, OR prefills another request across rounds (a
    chunked request in flight), OR the prefills waiting ahead of it fill D's round (only what D would not take this round
    counts); D idle with room this round: D prefills it itself."""
    m, fx = _fx(True)
    other = _req(range(100, 140), "other")
    assert not AD.maybe_divert(_sched_busy(fx), _req(range(800, 820), "i0"))                       # D idle, room
    assert AD.maybe_divert(_sched_busy(fx, chunked=other), _req(range(820, 840), "i1"))            # D prefills another one
    small = [_req(range(200, 210), f"w{i}") for i in range(3)]                                      # 30 tokens ahead
    assert not AD.maybe_divert(_sched_busy(fx, budget=64, queue=small), _req(range(840, 860), "i2"))
    big = [_req(range(300, 350), "w9"), _req(range(400, 430), "w8")]                                # 80 tokens ahead of a 64 round
    assert AD.maybe_divert(_sched_busy(fx, budget=64, queue=big), _req(range(860, 880), "i3"))


def test_waiting_prompts_d_will_not_start_this_round_go_to_the_group(group):
    """Each round, while D is busy: the waiting prompts beyond D's round go to the group and leave the queue; the ones D takes stay."""
    m, fx = _fx(True)
    q = [_req(range(1000 + 50 * i, 1040 + 50 * i), f"q{i}") for i in range(3)]                     # 40 tokens each, a 64-token round
    s = _sched_busy(fx, budget=64, queue=q)
    assert AD.redivert_waiting(s) == 1
    assert [r.rid for r in s.waiting_queue] == ["q0", "q1"] and "q2" in AD._PARKED


def test_d_free_takes_back_the_jobs_no_stage_began(group):
    """User F1: D free again -- a parked job stage 1 has not claimed comes back to D at once, without a copy (its job file
    taken back, its rows freed at once, the request re-queued); a job stage 1 has claimed stays the group's."""
    m, fx = _fx(True)
    s = _sched(fx, decoding=True)
    free0 = int(fx.allocator.available_size())
    assert AD.maybe_divert(s, _req(range(500, 521), "tb1")) and AD.maybe_divert(s, _req(range(600, 621), "tb2"))
    claimed = AD._PARKED["tb2"].job
    os.makedirs(os.path.join(group, "running"), exist_ok=True)
    os.rename(claimed, os.path.join(group, "running", os.path.basename(claimed) + ".claim"))   # stage 1 took tb2
    s.running_batch = FakeBatch(0)                                                         # D free
    s.chunked_req, s.server_args = None, SimpleNamespace(chunked_prefill_size=0)
    assert AD.take_back_unclaimed(s) == 1
    assert "tb1" not in AD._PARKED and "tb2" in AD._PARKED and [r.rid for r in s.waiting_queue] == ["tb1"]
    assert "tb1" not in AD._HELD and int(fx.allocator.available_size()) == free0 - 21     # tb1's rows back at once, tb2's still out
    assert not os.path.exists(AD._PARKED["tb2"].job.replace("jobs", "x"))                 # (tb2 untouched)
