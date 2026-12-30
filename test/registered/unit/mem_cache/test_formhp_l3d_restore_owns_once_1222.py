# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1222 (CPU only): an L3D restore leaves every K/V row with exactly ONE owner.

Every operation since 7eb1a1e675 (never 77940b7d7f) went out of balance at the end of one request: 9daa13d28b "FORMHP-L3D RESTORE
rid=annahme-1856413a16c5476c depth=52709 rows=0 (card had 52709, dup 0)" "PDFLIP-POOL-LEAK WARN overshoot_pages=+52709 ...
census=enumerated:1797959" (the union = the sum: no id twice in the free lists -- 52709 ids in the tree AND in the free list; the decode of that
60k request read "#full token: 7351", after its finish "-52599"). The restore's insert carried the card's OWN rows of the path (prefix_vals) in
its value without prev_prefix_len, and _insert_helper frees value[prev_prefix_len:] of every node the tree holds already; for restored rows the
tree gained during the read the caller freed them a second time on top.

Driven on the REAL UnifiedRadixCache + TokenToKVPoolAllocator of test_formhp_l3d_1221 (its _Server harness). Mutants: the insert without
prev_prefix_len (the tree's rows go free while the tree keeps them), the caller's second free of the gained rows (ids twice in the lists)."""

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(__file__)

from array import array

import torch

from flliper.srt.managers.schedule_batch import Req
from flliper.srt.mem_cache import base_prefix_cache as bpc
from flliper.srt.mem_cache.allocator import free_trail as FT
from flliper.srt.mem_cache.unified_cache_components.tree_component import ComponentType
from flliper.srt.sampling.sampling_params import SamplingParams

from test_formhp_l3d_1221 import L3, _drop_card_state, _Server, _session, _turn
from test_formhp_l3d_and_the_rebuild_1224 import _fresh_rebuild  # noqa: F401 -- (rows with two owners are a finding: the file behind this one would find its lists lost)


# ------------------------------------------------------------------------------------------------------------- the owners of a row
def _tree_rows(cache) -> torch.Tensor:
    """Every K/V row a live (not evicted) node of the tree holds."""
    out = []
    stack = [cache.root_node]
    while stack:
        node = stack.pop()
        for ch in node.children.values():
            stack.append(ch)
            if getattr(ch, "evicted", False):
                continue
            v = ch.component_data[ComponentType.FULL].value
            if v is not None and v.numel():
                out.append(v.reshape(-1).to(torch.int64))
    return torch.cat(out) if out else torch.empty((0,), dtype=torch.int64)


def _free_rows(alloc) -> torch.Tensor:
    parts = [t.reshape(-1).to(torch.int64) for t in (getattr(alloc, "free_pages", None), getattr(alloc, "release_pages", None))
             if t is not None and t.numel()]
    return torch.cat(parts) if parts else torch.empty((0,), dtype=torch.int64)


def _owned_and_free(server) -> torch.Tensor:
    """Rows the tree holds that sit in the free list too (the 52709 population)."""
    held = _tree_rows(server.cache)
    return held[torch.isin(held, _free_rows(server.allocator))]


def _surplus(server) -> int:
    """The O(1) ledger's surplus (PDFLIP-POOL-LEAK overshoot): free + evictable + protected above the pool. > 0 = a row counted twice."""
    c, a = server.cache, server.allocator
    return int(a.available_size()) + int(c.full_evictable_size()) + int(c.full_protected_size()) - int(a.size)


def _one_owner(server, where: str) -> None:
    both = _owned_and_free(server)
    dups = FT.duplicated_ids(server.allocator)
    assert both.numel() == 0, f"{where}: {both.numel()} row(s) in the tree AND free (first {both[:8].tolist()}), surplus {_surplus(server)}"
    assert dups.numel() == 0, f"{where}: {dups.numel()} row(s) twice in the free lists (first {dups[:8].tolist()})"
    assert _surplus(server) <= 0, f"{where}: ledger surplus {_surplus(server)}"


# ------------------------------------------------------------------------------------------------------------- the operation's case
def _state_only_restore(monkeypatch, root):
    """The card holds the session's rows past the disk's state, the per-path cap gave the state at the disk's depth back on the card, and a
    prompt branches inside the card-only part: the restore reads the STATE only ("rows=0 (card had d, dup 0)"). -> (server, prompt, job)."""
    s1, prompt, out, _states = _session(monkeypatch, root)               # turn 1: 200 + 6, persisted
    p2 = list(prompt) + list(out) + [8001 + i for i in range(30)]
    monkeypatch.setenv(L3.ENV_PERSIST, "0")                              # turn 2 on the card only
    _turn(s1, "t2", p2, [9101, 9102, 9103, 9104], ())
    monkeypatch.setenv(L3.ENV_PERSIST, "1")
    _drop_card_state(s1, 205)                                            # turn 1's end state given back on the card, its rows stay
    _one_owner(s1, "before the restore")
    monkeypatch.setenv(L3.ENV_MIN_GAIN, "8")                             # the disk's 205 is worth reading over the card's 192
    p3 = p2[:220] + [6001 + i for i in range(60)]
    _req, lk, rj = s1.arrive_and_restore("t3-arrive", p3)
    assert lk is not None and rj is not None and rj.ok, (lk and lk.answer, rj and rj.why)
    assert rj.m == rj.d and rj.slots is None, (rj.m, rj.d)               # the card had every row: the state only
    return s1, p3, rj


def test_a_state_only_restore_leaves_the_cards_rows_owned_by_the_tree_alone(monkeypatch, tmp_path):
    (tmp_path / "l3").mkdir()
    s1, p3, rj = _state_only_restore(monkeypatch, tmp_path / "l3" / "nc-direct")
    _one_owner(s1, f"after the restore (card had {rj.m})")
    # the request runs to its end the way the prosa request did: match at the restored state, two chunks, the finish
    r3 = s1.req("t3", p3)
    assert len(r3.prefix_indices) == rj.d
    mid = rj.d + (len(p3) - rj.d) // 2
    s1.chunk(r3, mid, mid - 1)
    _one_owner(s1, "after the chunk")
    s1.finish(r3, p3, [9201, 9202, 9203], track=len(p3) + 3 - 1)
    _one_owner(s1, "after the finish")


def _drop_prev_prefix_len_of_the_restore(monkeypatch):
    """MUTANT helper: the restore's insert as it was (no prev_prefix_len); every other insert untouched."""
    orig = bpc.InsertParams

    def params(*a, **k):
        if str(k.get("mamba_state_rid", "") or "").startswith("l3d:"):
            k.pop("prev_prefix_len", None)
        return orig(*a, **k)

    monkeypatch.setattr(bpc, "InsertParams", params)


def test_mutant_the_restore_insert_without_prev_prefix_len_frees_the_trees_own_rows(monkeypatch, tmp_path):
    """MUTANT (formhp_l3d before nemochonk-1222): the card's rows of the path go to the free list while the tree keeps them -- exactly the
    card's depth, the operation's "overshoot_pages=+52709" for "card had 52709"; the test above catches it."""
    (tmp_path / "l3").mkdir()
    _drop_prev_prefix_len_of_the_restore(monkeypatch)
    s1, _p3, rj = _state_only_restore(monkeypatch, tmp_path / "l3" / "nc-direct")
    both = _owned_and_free(s1)
    assert both.numel() == rj.m and _surplus(s1) == rj.m, (both.numel(), _surplus(s1), rj.m)
    assert FT.duplicated_ids(s1.allocator).numel() == 0                   # not twice in the lists: the dedup of 81e3e0fb1a is blind to it


# ------------------------------------------------------------------------------------------------------------- rows the tree gained during the read
def _plan_and_read(server, rid, prompt):
    """The arrival, the lookup, the plan and the read of a restore -- not yet inserted (the read thread's job done, the scheduler's pass not)."""
    req = Req(rid=rid, origin_input_text="", origin_input_ids=array("q", prompt), sampling_params=SamplingParams(temperature=0,
                                                                                                               max_new_tokens=8))
    req.extra_key = None
    server.l3.on_arrival(req)
    if server.l3.lookup_q:
        server.l3._run_lookup(server.l3.lookup_q.popleft())
    server.l3.service(server.sched)                                      # plan
    rj = server.l3.restore_q.popleft()
    server.l3._restore(rj)
    rj.ok = True
    return req, rj


def _gained_meanwhile(monkeypatch, root):
    """Boot 2 (empty tree, the same store): the restore of the session's 205 rows is read while another request of the session prefills
    its first 64 rows into the tree; then the restore's insert. -> (server, job, the other request)."""
    s1, prompt, out, _states = _session(monkeypatch, root)
    s2 = _Server(monkeypatch, root)
    nxt = list(prompt) + list(out) + [7001 + i for i in range(40)]
    _req, rj = _plan_and_read(s2, "b-arrive", nxt)
    assert rj.m == 0 and rj.slots is not None and rj.d > 64, (rj.m, rj.d)
    other = s2.req("o", nxt)                                             # meanwhile: the same session's rows 0..64 enter the tree
    assert len(other.prefix_indices) == 0
    s2.chunk(other, 64, 64)
    s2.l3.done_q.append(rj)
    s2.l3.service(s2.sched)                                              # the restore's insert: rows 0..64 are the tree's already
    assert s2.l3.stats["restores_done"] == 1, s2.l3.stats
    return s2, rj, other


def test_restored_rows_the_tree_gained_during_the_read_are_freed_once(monkeypatch, tmp_path):
    (tmp_path / "l3").mkdir()
    s2, rj, _other = _gained_meanwhile(monkeypatch, tmp_path / "l3" / "nc-direct")
    gained = rj.slots.reshape(-1)[:64].to(torch.int64)
    assert int(torch.isin(gained, _free_rows(s2.allocator)).sum()) == 64  # the duplicates went back to the free list ...
    _one_owner(s2, "after the restore over the gained rows")              # ... once, and nothing the tree holds went with them


def test_mutant_the_callers_second_free_of_the_gained_rows_puts_them_twice_into_the_lists(monkeypatch, tmp_path):
    """MUTANT (formhp_l3d before nemochonk-1222, its own ``alloc.free(rj.slots[:dup])`` after an insert that had freed them already): the
    gained rows sit twice in the free lists -- two later allocations would share them."""
    (tmp_path / "l3").mkdir()
    real = {}

    def second_free(server):
        orig = server.cache.insert

        def insert(params):
            res = orig(params)
            if str(getattr(params, "mamba_state_rid", "") or "").startswith("l3d:"):
                m = int(getattr(params, "prev_prefix_len", 0) or 0)
                dup = max(0, min(int(res.prefix_len), len(params.key)) - m)
                if dup:
                    server.allocator.free(params.value.reshape(-1)[m:m + dup])
                    real["dup"] = dup
            return res

        monkeypatch.setattr(server.cache, "insert", insert)

    orig_server = _Server.__init__

    def init(self, *a, **k):
        orig_server(self, *a, **k)
        second_free(self)

    monkeypatch.setattr(_Server, "__init__", init)
    s2, _rj, _other = _gained_meanwhile(monkeypatch, tmp_path / "l3" / "nc-direct")
    assert real.get("dup") == 64
    assert FT.duplicated_ids(s2.allocator).numel() == 64


# ------------------------------------------------------------------------------------------------------------- the idle net on that population
def test_the_idle_net_takes_the_trees_rows_out_of_the_free_list_by_name(monkeypatch, tmp_path):
    """The population of the unfixed restore (mutant: no prev_prefix_len) is what the idle check's diagnosis repairs in a boot without the fix:
    the tree's rows out of the free list, the free() call named (the insert helper under the restore), then one owner again."""
    (tmp_path / "l3").mkdir()
    _drop_prev_prefix_len_of_the_restore(monkeypatch)
    s1, _p3, rj = _state_only_restore(monkeypatch, tmp_path / "l3" / "nc-direct")
    assert _owned_and_free(s1).numel() == rj.m
    FT.reset_for_tests()
    line = FT.diagnose(s1.allocator, tree=s1.cache)
    print(line)
    assert line is not None and f"{rj.m} row id(s) the TREE holds sit in the free lists too" in line and f"REMOVED {rj.m} entr" in line, line
    assert "_insert_helper" in line, line
    _one_owner(s1, "after the idle net")
