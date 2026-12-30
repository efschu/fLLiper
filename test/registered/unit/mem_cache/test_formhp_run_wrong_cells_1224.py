# SPDX-License-Identifier: Apache-2.0
"""qwen-1224 (FORMHP-RUN-WRONG-ROW, the last guard, found by experten): a decode RUN has computed at another request's position. Its rounds have written K/V where it is not theirs: into pages the
tree hands to the next conversation, or, over old entries of the row's table, into another conversation's. Here the guard is made to strike, and then the same conversation, one with the same beginning and a foreign one
ask on: every token as the Python rounds give it.

Real are the tree, the page lists, the row table, the release, the host arena (its C library), the guard and the clean-up. The model is a small one whose every token depends on every K/V cell the row's table names."""
from __future__ import annotations

import collections
import hashlib
import importlib.util
import os
import types
from array import array

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import pytest
import torch

from flliper.srt import formhp_pool_rebuild as R
from flliper.srt.layers.moe import formhp_nan_response as NR
from flliper.srt.mem_cache import l3_write_behind as WB
from flliper.srt.mem_cache.base_prefix_cache import EvictParams, MatchPrefixParams
from flliper.srt.mem_cache.common import release_kv_cache
from flliper.srt.mem_cache.radix_cache import RadixKey
from flliper.srt.mem_cache.storage.file.hicache_arena import ShmArena
from flliper.srt.mem_cache.unified_cache_components.tree_component import ComponentType
from flliper.srt.runtime_context import get_context
from flliper.srt.speculative import formhp_df_run as dfr
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=30, suite="base-a-test-cpu")


def _load(name):
    spec = importlib.util.spec_from_file_location("_t_" + name, os.path.join(os.path.dirname(__file__), name + ".py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


T, RB = _load("test_park_tail_double_owner_poolleak_1011"), _load("test_formhp_pool_rebuild_1224")
PS, BLOCK = T.PS, 8
COMPLETE = 2                                                                             # (arena.c: the state a reader may take)


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    from flliper.srt.managers import schedule_batch as SB

    monkeypatch.delenv(R.ENV, raising=False)
    monkeypatch.setattr(SB, "get_parallel", lambda: types.SimpleNamespace(tp_rank=1))
    ctx = get_context()
    monkeypatch.setattr(ctx, "_server_args", ctx._server_args)                           # (what a test publishes is taken back behind it)
    R.reset_for_tests()
    dfr.WRONG_ROWS[0] = 0
    yield
    R.reset_for_tests()
    dfr.WRONG_ROWS[0] = 0


# ------------------------------------------------------------------------------------------------------------------------ the model
def _cell(before, tok, i):
    return (int(before) * 1000003 + int(tok) * 7919 + i) % 1000000007


def _next(cells):
    return int(np.sum(np.asarray(cells, np.int64) * (np.arange(len(cells)) % 97 + 1)) % 899) + 100


def python_way(prompt, new):
    """Every token from the text alone."""
    cells, out = [], []
    for i, t in enumerate(prompt):
        cells.append(_cell(cells[-1] if cells else 1, t, i))
    for _ in range(new):
        out.append(_next(cells))
        cells.append(_cell(cells[-1], out[-1], len(cells)))
    return out


class House:
    """One server's memory: K/V cells by page, the tree over them, copies in host RAM by content."""

    def __init__(self, tmp_path):
        self.cache, self.alloc, self.pool = T._tree()
        T.set_global_server_args_for_scheduler(T.ServerArgs(model_path="dummy", page_size=PS, speculative_algorithm="DFLASH2"))      # (rows are reserved ahead of the answer; the release gives the rest back)
        self.cells = np.full(T.POOL + 2 * PS, 5, np.int64)
        self.arena = ShmArena(str(tmp_path / "kv.bin"), PS * 8, 64)
        self.sched, self.n, self.under_way = RB.Sched(self.cache, self.pool, self.alloc), 0, []

    def tick(self, now):
        """The clean-up's step between two rounds; it finds the host arenas where the server has them."""
        self.cache.cache_controller = types.SimpleNamespace(storage_backend=types.SimpleNamespace(_arenas={"kv": self.arena, "none yet": None}, _evictor=getattr(self, "disk", None)), reset=lambda: None, enable_storage=False,
                                                            mem_pool_host=types.SimpleNamespace(clear=lambda: None))
        try:
            return R.tick(self.sched, now=now)
        finally:
            self.cache.cache_controller = None

    def row(self, req):
        return self.pool.req_to_token[req.req_pool_idx].numpy()

    @staticmethod
    def _stem(tokens):
        return hashlib.sha256(np.asarray(tokens, np.int64).tobytes()).hexdigest()

    def copy_to_host(self):
        """The copies that were under way: a page's cells AS THEY ARE NOW, under its content's name."""
        for stem, slots in self.under_way:
            (slot, _i, gen), = self.arena.claim_slots([stem], [PS * 8])[:1]
            if slot < 0 or gen < 0:
                continue                                                                 # (it is there already)
            self.arena.slot_view(int(slot), PS * 8)[:] = self.cells[slots].tobytes()
            self.arena.complete_slots([slot], [gen], [(0, PS * 8)])
        self.under_way = []

    def _from_host(self, stem):
        slots, states = self.arena.find_slots_np([stem])
        return np.frombuffer(bytes(self.arena.slot_view(int(slots[0]), PS * 8)), np.int64) if int(slots[0]) >= 0 and int(states[0]) == COMPLETE else None

    def begin(self, prompt, room=64):
        """Admission and prompt: what the tree has, then what host RAM has, the rest computed; the prompt goes into the tree, its copies to host RAM are under way."""
        self.n += 1
        req = T._req(self.pool, self.cache, prompt)
        req.rid = f"agent-{self.n}"
        got = self.cache.match_prefix(MatchPrefixParams(key=RadixKey(array("q", prompt), is_bigram=True)))
        m, n = len(got.device_indices), len(prompt)
        self.cache.dec_lock_ref(req.last_node)
        req.last_node, req.prefix_indices, req.cache_protected_len = got.last_device_node, got.device_indices, m
        self.cache.inc_lock_ref(req.last_node)
        rows = self.alloc.alloc(-(-(n + room - m) // PS) * PS)
        self.pool.write((req.req_pool_idx, slice(0, m)), got.device_indices)
        self.pool.write((req.req_pool_idx, slice(m, m + len(rows))), rows)
        row, k = self.row(req), m
        while k + PS < n and (page := self._from_host(self._stem(prompt[: k + PS]))) is not None:
            self.cells[row[k: k + PS]] = page
            k += PS
        for i in range(k, n):
            self.cells[row[i]] = _cell(self.cells[row[i - 1]] if i else 1, prompt[i], i)
        req.from_tree, req.from_host, req.its_row = m, k - m, req.req_pool_idx
        req.set_extend_range(m, n)
        req.kv_committed_len, req.kv_allocated_len = n, m + len(rows)
        self.cache.cache_unfinished_req(req)
        for p in range(0, n - PS, PS):
            self.under_way.append((self._stem(prompt[: p + PS]), self.row(req)[p: p + PS].copy()))
        return req

    def write_on(self, req, new):
        for _ in range(new):
            row, n = self.row(req), req.kv_committed_len
            tok = _next(self.cells[row[:n]])
            req.output_ids.append(tok)
            self.cells[row[n]] = _cell(self.cells[row[n - 1]], tok, n)
            req.kv_committed_len = n + 1
        return list(req.output_ids)

    def finish(self, req):
        release_kv_cache(req, self.cache, is_insert=True)                                # (as batch_result_processor._release calls it, whatever the reason)

    def ask(self, prompt, new=24):
        req = self.begin(prompt)
        out = self.write_on(req, new)
        self.finish(req)
        self.copy_to_host()
        return out, req


def _text(seed, n):
    r = np.random.default_rng(seed)
    return [int(x) for x in r.integers(100, 30000, n)]


def _guard(req, says, first=40, consumed=40):
    """The real guard over a RUN whose first round came back with ``says`` tokens for this request."""
    run = dfr.DfRun.__new__(dfr.DfRun)
    run.counts, run.disabled, run._lag0, run._len0_from, asked = {}, None, 0, None, []
    cur = types.SimpleNamespace(batch=types.SimpleNamespace(reqs=[req]), first=first, block=BLOCK, te=types.SimpleNamespace(key=(1, True, 256, True, None)),
                                ent=types.SimpleNamespace(driver=types.SimpleNamespace(request=asked.append)))
    run._len0 = run._first_lengths([req], BLOCK)
    R.first_round(True)
    run._first_round_right(cur, types.SimpleNamespace(nsl=torch.tensor([says]), round=consumed))
    return run, asked


def _the_wrong_run(h, req, at):
    """Two rounds of a RUN that goes on from ``at``: they write where the row's table points there, whoever has those pages now."""
    row = h.row(req)
    for p in range(at, at + 2 * BLOCK):
        h.cells[row[p]] = 777000000 + p


def _until_it_strikes(tmp_path, where):
    """A and B begin alike, C is somebody else and longer. A asks on; its RUN goes on from another request's length. -> (house, A's request, that length, the three conversations)"""
    h = House(tmp_path)
    a, c = _text(1, 5 * PS + 20), _text(3, 11 * PS + 9)
    b = a[: 4 * PS + 1] + _text(2, 2 * PS)                                               # (the tree's keys are pairs of tokens: one more than four pages)
    talks = {}
    for name, prompt in (("b", b), ("c", c)):
        out, req = h.ask(prompt)
        assert out == python_way(prompt, 24)
        talks[name] = prompt + out + _text(9, 30)                                        # what comes next: the question, the answer and another question
        row_c = req.its_row
    h.pool.free_slots.remove(row_c)
    h.pool.free_slots.insert(0, row_c)                                                   # A gets the row C had: behind A's own length its table still names C's pages
    req = h.begin(a)
    assert req.req_pool_idx == row_c and req.from_tree == 4 * PS
    h.write_on(req, 6)
    talks["a"] = a + python_way(a, 24) + _text(8, 30)
    at = 2 * PS + 5 if where == "in its own prompt" else 8 * PS
    _the_wrong_run(h, req, at)
    h.copy_to_host()                                                                     # A's copies to host RAM were still under way
    h.sched.running_batch.reqs.append(req)
    return h, req, at, talks


def _ask_all(h, talks):
    out = {}
    for name in ("a", "b", "c"):
        got, req = h.ask(talks[name])
        out[name] = (got == python_way(talks[name], 24), req.from_tree, req.from_host)
    return out


WHERE = ["in its own prompt", "behind its own length"]


@pytest.mark.parametrize("where", WHERE)
def test_after_the_guard_struck_everybody_reads_right_cells(tmp_path, where, caplog):
    h, req, at, talks = _until_it_strikes(tmp_path, where)
    run, asked = _guard(req, at + 3)
    assert dfr.WRONG_ROWS[0] == 1 and run.disabled and asked == ["wrong_row"] and R.closed() and "the RUN's first round says" in caplog.text
    assert WB.quiet_reason() == "wrong-cells" and NR.kv_l3_blocked()                      # from here on nobody writes a page to the disk store
    prompt = list(req.origin_input_ids)
    req.update_finish_state()
    assert req.finished() and int(req.finished_reason.status_code) == 503 and "ask again" in req.finished_reason.message and list(req.origin_input_ids) == prompt and len(prompt) > 5 * PS
    assert h.tick(100.0) is False                                           # it still holds its pages
    h.finish(req)
    h.sched.running_batch.reqs.clear()
    assert h.tick(101.0) is True and not R.closed()
    assert len(h.arena.complete_census()[0]) == 0 and "page(s) taken out of host RAM)" in caplog.text and "no page goes to the disk store until the next start" in caplog.text
    assert _ask_all(h, talks) == {"a": (True, 0, 0), "b": (True, 4 * PS, 0), "c": (True, 0, 0)}      # nothing but what was computed since
    assert _ask_all(h, talks)["a"][0] and h.ask(talks["b"])[1].from_tree >= 6 * PS        # and it is a cache again
    assert WB.quiet_reason() == "wrong-cells" and NR.kv_l3_blocked()                      # (the disk store opens with the next start)


@pytest.mark.parametrize("where", WHERE)
def test_mutant_the_tree_is_left_as_it_is(tmp_path, where, monkeypatch):
    """The state of bfb27eed6b: the request ends, no RUN starts any more, and the cells stay in the tree."""
    monkeypatch.setattr(R, "wrong_cells", lambda why: True)
    h, req, at, talks = _until_it_strikes(tmp_path, where)
    _guard(req, at + 3)
    req.update_finish_state()
    h.finish(req)
    h.sched.running_batch.reqs.clear()
    right = {k: v[0] for k, v in _ask_all(h, talks).items()}
    assert right == ({"a": False, "b": False, "c": True} if where == WHERE[0] else {"a": True, "b": True, "c": False})      # the other conversation reads them, not (only) the one that broke


def test_mutant_only_the_tree_is_made_anew(tmp_path, monkeypatch):
    """The copies in host RAM are found by their content's name: the reset alone brings the wrong cells back from there."""
    monkeypatch.setattr(R, "_empty_host", lambda sched, force: (0, 0))
    h, req, at, talks = _until_it_strikes(tmp_path, WHERE[0])
    h.arena.free_slots([int(s) for s in h.arena.complete_census()[0]], reason="test")     # nothing of the first pages had reached host RAM before
    h.under_way = [(h._stem(talks["a"][: p + PS]), h.row(req)[p: p + PS].copy()) for p in range(0, 5 * PS, PS)]
    h.copy_to_host()
    _guard(req, at + 3)
    req.update_finish_state()
    h.finish(req)
    h.sched.running_batch.reqs.clear()
    assert h.tick(100.0) is True
    got = _ask_all(h, talks)
    assert got["a"] == (False, 0, 5 * PS) and not got["b"][0]


def test_a_page_somebody_still_holds_keeps_the_door_closed(tmp_path, caplog):
    """The writer to disk holds a slice's pages while it writes them. Whoever holds one for longer than that loses it."""
    h, req, at, _talks = _until_it_strikes(tmp_path, WHERE[0])
    slots = [int(s) for s in h.arena.complete_census()[0]]
    gens = [int(g) for g in h.arena.complete_census()[1]]
    h.arena.ref_slots(slots[:2], +1)
    _guard(req, at + 3)
    req.update_finish_state()
    h.finish(req)
    h.sched.running_batch.reqs.clear()
    assert h.tick(100.0) is False and R.closed() and len(h.arena.complete_census()[0]) == 2 and R._ST["n"] == 0
    root = h.cache.root_node
    h.arena.ref_slots(slots[:1], -1)
    assert h.tick(100.0 + R.HELD_S / 2) is False and len(h.arena.complete_census()[0]) == 1 and h.cache.root_node is root      # (the lists are made anew once)
    assert h.tick(100.0 + R.HELD_S) is True and not R.closed() and len(h.arena.complete_census()[0]) == 0
    assert "1 page(s) in" in caplog.text and "taken from him" in caplog.text and R.status()["host_pages"] == len(slots) and R.status()["failed"] == 0
    assert h.arena.slot_gens_np(slots[1:2]).tolist() != gens[1:2]                         # his release finds another generation


# ------------------------------------------------------------------------------------------------------------------------ what the request leaves behind
def _owners(cache):
    n, todo = collections.Counter(), [cache.root_node]
    while todo:
        x = todo.pop()
        todo += list(x.children.values())
        v = x.component_data[ComponentType.FULL].value if x is not cache.root_node else None
        if v is not None:
            n.update(set((v // PS).tolist()))
    return n


@pytest.mark.parametrize("way", ["as it is", "as it was"])
def test_the_ended_request_leaves_no_page_with_two_owners(way):
    """experten's test (24.12.): ``set_finish_with_abort`` puts one token in the prompt's place; the finish entered the answer under that key, with the cells of the real prompt's beginning."""
    cache, alloc, pool = T._tree()
    prompt = list(range(1000, 1000 + 6 * PS + 20))
    req = T._req(pool, cache, prompt)
    done = T._run_chunks(cache, alloc, pool, req, chunks=3, chunk_len=2 * PS)
    total = len(prompt) + 150
    rest = alloc.alloc(-(-(total - done) // PS) * PS)
    pool.write((req.req_pool_idx, slice(done, total)), rest[: total - done])
    req.output_ids = array("q", range(5000, 5000 + 151))
    req.kv_committed_len = req.kv_allocated_len = total
    if way == "as it was":
        req.set_finish_with_abort("FORMHP-RUN-WRONG-ROW")
    else:
        dfr._end_without_a_trace(req)
    req.update_finish_state()
    release_kv_cache(req, cache, is_insert=True)
    two = [p for p, n in _owners(cache).items() if n > 1]
    books = alloc.available_size() + cache.full_evictable_size() + cache.full_protected_size() - T.POOL
    cache.evict(EvictParams(num_tokens=10 ** 6))
    twice = [p for p, n in collections.Counter(alloc.free_pages.tolist() + alloc.release_pages.tolist()).items() if n > 1]
    assert (bool(two), books != 0, bool(twice)) == ((True, True, True) if way == "as it was" else (False, False, False))


# ------------------------------------------------------------------------------------------------------------------------ the disk store
def test_no_page_goes_to_disk_while_the_first_round_is_out_nor_behind_a_wrong_one(tmp_path, monkeypatch):
    """The real store: its writer behind the arenas, and the one way past it, for the pages an arena refused: those come fresh from the card."""
    P = _load("test_l3_qsa_pair_writers_0930")
    WB._reset_for_tests()
    be = P._boot(tmp_path, monkeypatch, "wrongcells")
    P._prefill_with_gap(be, P._hashes("n"))
    vals = [torch.full((P.KV_TOTAL,), 7, dtype=torch.uint8) for _ in range(3)]

    def direct(keys):
        with monkeypatch.context() as m:
            m.setattr(be, "_arena_dir", lambda: None)
            res = be._batch_set_each(keys, vals)
        assert [bool(x) for x in res] == [P._on_disk(be, be._get_suffixed_key(k)) for k in keys]
        return [bool(x) for x in res]

    keys, later = P._hashes("w")[:3], P._hashes("x")[:3]
    R.first_round(True)
    tot = be.l3_write_behind_pass()
    assert (tot["paused"], tot["written"]) == ("a-run's-first-round", 0) and P._pairs_on_disk(be, P._hashes("n"))[0] == 0 and direct(keys) == [False] * 3
    R.first_round(False)
    tot = be.l3_write_behind_pass()
    assert tot["paused"] is None and tot["written"] > 0 and P._pairs_on_disk(be, P._hashes("n"))[0] > 0 and direct(keys) == [True] * 3
    P._prefill_with_gap(be, P._hashes("m"))
    R.wrong_cells("test")
    tot = be.l3_write_behind_pass()
    assert (tot["paused"], tot["written"]) == ("wrong-cells", 0) and P._pairs_on_disk(be, P._hashes("m"))[0] == 0 and direct(later) == [False] * 3
    assert be.l3_write_behind_pass(quiet=lambda: None)["written"] == 0                    # the last pass at the server's end asks nobody: closed all the same
    WB._reset_for_tests()


# ------------------------------------------------------------------------------------------------------------------------ the guard's own edges
def _req_of(n):
    return types.SimpleNamespace(rid="x", kv_committed_len=n, to_finish=None, finished=lambda: False)


def test_a_right_first_round_opens_the_disk_again_and_touches_nobody():
    r = _req_of(900)
    run, asked = _guard(r, 903)
    assert run.counts == {"rows_first": 1} and not asked and r.to_finish is None and not hasattr(r, "skip_radix_cache_insert") and WB.quiet_reason() is None and not R.closed() and not NR.kv_l3_blocked()
    R.first_round(True)
    assert WB.quiet_reason() == "a-run's-first-round" and not NR.kv_l3_blocked()          # a pause, not a refusal


def test_the_disk_waits_on_for_a_change_nobody_has_looked_at():
    """A change is composed ahead of its round: whoever looked at the round before says nothing about it. The RUN's end does."""
    run = dfr.DfRun.__new__(dfr.DfRun)
    run.cur = types.SimpleNamespace(comps={2: {}})
    R.first_round(True)
    run._first_looked_at()
    assert WB.quiet_reason() == "a-run's-first-round"
    run.cur.comps.clear()
    run._first_looked_at()
    assert WB.quiet_reason() is None
    R.first_round(True)
    run.cur = None                                                                       # (``end`` and ``cancel`` take the RUN away first)
    run._first_looked_at()
    assert WB.quiet_reason() is None


def test_rounds_in_front_of_a_switch_count_as_much_as_they_can_have_written():
    assert _guard(_req_of(900), 900 + 3 * BLOCK + 2)[0].disabled is None
    assert _guard(_req_of(900), 900 + 7 * BLOCK, first=40, consumed=44)[0].disabled is None      # four rounds nobody consumed: a switch came first
    assert _guard(_req_of(900), 900 + 8 * BLOCK, first=40, consumed=44)[0].disabled


def test_every_boot_empties_the_host_arenas_once(tmp_path, caplog):
    """The proof's made-up finding takes the same way, before anybody is in."""
    h = House(tmp_path)
    h.ask(_text(1, 5 * PS))
    n = len(h.arena.complete_census()[0])
    R.order(R.FINDING + "1")
    assert R.closed() and WB.quiet_reason() == "lists-lost" and h.tick(100.0) is True
    assert n == 4 and len(h.arena.complete_census()[0]) == 0 and R.status()["host_pages"] == n and not R.closed()
    assert f"{n} page(s) taken out of host RAM" in caplog.text and "until the next start" not in caplog.text and WB.quiet_reason() is None      # the disk is open again
    h.ask(_text(1, 5 * PS))
    R.lost("a page twice")                                                               # a damaged list: the page has had two owners, and one's cells were copied under the other's name
    assert h.tick(200.0) is True and len(h.arena.complete_census()[0]) == 0 and R.status()["host_pages"] == n


def test_switched_off_the_server_ends(monkeypatch):
    """Nothing else would keep those cells from the next conversation."""
    monkeypatch.setenv(R.ENV, "0")
    r = _req_of(900)
    with pytest.raises(RuntimeError, match="the server ends"):
        _guard(r, 200)
    assert int(r.to_finish.status_code) == 503 and r.skip_radix_cache_insert and WB.quiet_reason() == "wrong-cells"
