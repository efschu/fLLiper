# SPDX-License-Identifier: Apache-2.0
"""FORMHP-PAGE-AGAIN (qwen-1226): a page that goes from the disk past the full host cache to the card and is not what was written is computed again; before, the server ended there, or answered from wrong numbers.

The arena, the store, its files, the C helper, the controller's read and the pool's load are the real ones (those of test_pdflip_s36_kv_passthrough_1018), the tree is a real UnifiedRadixCache, the way back is pdflip/prefill_oom_retreat's own.
The card is host memory. Not covered here: the scheduler's pass as a whole; that its load and the load ahead of a pass ask for this is read off the source."""

from __future__ import annotations

import ast
import importlib.util
import logging
import os
import pathlib
import shutil
import sys
import types
from array import array

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt import formhp_page_again as A  # noqa: E402
from flliper.srt.layers.moe import formhp_nan_purge as NP  # noqa: E402
from flliper.srt.mem_cache import common as mc  # noqa: E402
from flliper.srt.mem_cache import hicache_storage as HS  # noqa: E402
from flliper.srt.mem_cache.base_prefix_cache import InsertParams, MatchPrefixParams  # noqa: E402
from flliper.srt.mem_cache.radix_cache import RadixKey  # noqa: E402
from flliper.srt.mem_cache.unified_cache_components.tree_component import BASE_COMPONENT_TYPE  # noqa: E402
from flliper.srt.pdflip import kv_passthrough as kd  # noqa: E402
from flliper.srt.pdflip import pp_slot_fidelity as SF  # noqa: E402
from flliper.srt.pdflip import prefill_oom_retreat as R  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=20, suite="base-a-test-cpu")
pytestmark = pytest.mark.skipif(shutil.which("gcc") is None, reason="needs gcc")

UNIT = pathlib.Path(__file__).resolve().parents[1]
SRT = pathlib.Path(mc.__file__).resolve().parents[1]


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


S = _load("_page_again_s36", UNIT / "pdflip" / "test_pdflip_s36_kv_passthrough_1018.py")
T = _load("_page_again_tree", UNIT / "mem_cache" / "_hybrid_tree_builder.py")
P, L, H, D = S.P, S.L, S.H, S.D


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    from flliper.srt.mem_cache import l3_write_behind as gate

    for k in (R.FORMHP_DEFER_ENV, "FLLIPER_FORMHP_NAN_PURGE", "FLLIPER_HICACHE_L3_PAGE_SUM"):
        monkeypatch.delenv(k, raising=False)
    for reset in (gate._reset_for_tests, kd._reset_for_tests, NP._reset_for_tests, A._reset_for_tests):
        reset()
    yield
    for reset in (gate._reset_for_tests, kd._reset_for_tests, NP._reset_for_tests, A._reset_for_tests):
        reset()


def host(tree=None, solo=True):
    """The Form B host's scheduler as the way back sees it."""
    tree = tree if tree is not None else types.SimpleNamespace(tp_world_size=1)
    setattr(tree, SF.FLOOR_LOCAL_PP_ATTR, True)
    s = types.SimpleNamespace(_formhp_solo=solo, ps=types.SimpleNamespace(pp_rank=0, tp_size=1, pp_size=1), tree_cache=tree, waiting_queue=[], chunked_req=None, anchor_tails=None, running_batch=None, last_batch=None,
                              max_total_num_tokens=4096, queued=[], aborts=[])
    s._add_request_to_queue = lambda req, is_retracted=False: (s.queued.append((req, is_retracted)), s.waiting_queue.append(req))
    s.abort_request = s.aborts.append
    return s


def read(tmp_path, n=6):
    """A conversation comes back while the host cache is full: its pages are held open on the disk, none is loaded yet."""
    arena, be, hs, data = S._setup(tmp_path, n=n)
    pool = S._pool(arena)
    rows = pool.alloc_read(n * P)
    assert S._read_on_prefetch_thread(S._controller(pool, be), S._Op(), hs, rows)["n"] == n and bool(kd.disk_mask(rows).all())
    return be, hs, data, pool, rows


def file_of(be, h):
    return be._sharded_path(be._get_suffixed_key(h))


def other_byte(path, at=17):
    fd = os.open(path, os.O_RDWR)
    b = os.pread(fd, 1, at)
    os.pwrite(fd, bytes([b[0] ^ 1]), at)
    os.close(fd)


def load(pool, rows, at=40):
    dev = S._dev_pool()
    for layer in range(L):
        pool.load_to_device_per_layer(dev, rows, torch.arange(at, at + len(rows), dtype=torch.int64), layer, "direct")
    return dev


def cells(dev, data, page, at=40):
    """Does the card hold what was written for this page, every layer, K and V?"""
    return all(torch.equal(buf[layer][at + page * P + t].reshape(-1), S._expect_cells(data, page, t, layer, kv)) for t in range(P) for layer in range(L) for kv, buf in (("k", dev.k_buffer), ("v", dev.v_buffer)))


# ---------------------------------------------------------------------------------------------------------------- 1. the load
def _spoil(be, path, how, monkeypatch):
    if how == "other bytes":
        other_byte(path)
        return 5
    if how == "the file of another page":
        shutil.copyfile(path + ".other", path)          # in place: the held file has these bytes now
        return 5
    if how == "too short":
        os.truncate(path, S.TOTAL // 2)
        return 3
    from flliper.srt.mem_cache.storage.file import pageio

    real = pageio.PageIO.read_fds                       # the disk cannot read it

    def broken(self, fds, offs, lens, ptrs, paths=None):
        st, dr = real(self, fds, offs, lens, ptrs, paths)
        return [4 if p == path else s for s, p in zip(st, paths)], dr

    monkeypatch.setattr(pageio.PageIO, "read_fds", broken)
    return 4


HOWS = ("other bytes", "the file of another page", "too short", "unreadable")


@pytest.mark.parametrize("how", HOWS)
def test_the_load_goes_on_and_the_page_is_named(tmp_path, monkeypatch, how, caplog):
    be, hs, data, pool, rows = read(tmp_path)
    bad = file_of(be, hs[2])
    if how == "the file of another page":
        shutil.copyfile(file_of(be, hs[4]), bad + ".other")
        os.setxattr(bad + ".other", "user.flliper.sum", os.getxattr(file_of(be, hs[4]), "user.flliper.sum"))
        os.setxattr(bad, "user.flliper.sum", os.getxattr(file_of(be, hs[4]), "user.flliper.sum"))     # whole and right in itself, under the wrong name
    status = _spoil(be, bad, how, monkeypatch)
    with caplog.at_level(logging.WARNING), A.asked(host()):
        dev = load(pool, rows)
    d = int(kd.pages_of_rows(rows[2 * P:2 * P + 1], P)[0][0])
    assert A.BAD == {d: ("kv", status)}
    assert [cells(dev, data, i) for i in range(6)] == [True, True, False, True, True, True]
    assert all(bool((buf[layer][40 + 2 * P:40 + 3 * P] == 0xFF).all()) for buf in (dev.k_buffer, dev.v_buffer) for layer in range(L)), "whoever read these rows all the same would compute numbers that are none"
    assert not os.path.exists(bad) and os.path.exists(bad + HS.L3_CSUM_BAD_SUFFIX) and all(os.path.exists(file_of(be, h)) for i, h in enumerate(hs) if i != 2)
    assert any("FORMHP-PAGE-SUM WRONG" in r.getMessage() and f"status={status} " in r.getMessage() for r in caplog.records)


@pytest.mark.parametrize("why", ["nobody asked", "another form", "no way back", "no marks", "a group"])
def test_where_nobody_looks_the_loader_stops_by_name_as_before(tmp_path, monkeypatch, why):
    be, hs, _data, pool, rows = read(tmp_path)
    other_byte(file_of(be, hs[2]))
    s = host(solo=why != "another form")
    if why == "no way back":
        monkeypatch.setenv(R.FORMHP_DEFER_ENV, "0")
    if why == "no marks":
        monkeypatch.setenv("FLLIPER_FORMHP_NAN_PURGE", "0")
    if why == "a group":
        s.tree_cache.tp_world_size = 2
    with pytest.raises(RuntimeError, match="KV-DURCHLAUF READ FAILED: 1 of 6"):
        if why == "nobody asked":
            load(pool, rows)
        else:
            with A.asked(s):
                load(pool, rows)
    assert A.BAD == {} and A._ASKED == []
    assert not os.path.exists(file_of(be, hs[2])), "the next start would end over the same file"


def test_with_the_sums_off_a_wrong_page_goes_through_as_before(tmp_path, monkeypatch):
    be, hs, data, pool, rows = read(tmp_path)
    other_byte(file_of(be, hs[2]))
    monkeypatch.setenv("FLLIPER_HICACHE_L3_PAGE_SUM", "0")
    with A.asked(host()):
        dev = load(pool, rows)
    assert A.BAD == {} and not cells(dev, data, 2)


@pytest.mark.parametrize("held", [True, False])
def test_a_wrong_index_page_is_found_too(tmp_path, monkeypatch, held):
    """Its file held since the read, or found through the store when it is loaded."""
    from flliper.srt.mem_cache.hicache_storage import PoolName, PoolTransfer

    be, hs, _data, _pool, rows = read(tmp_path, n=3)
    q, qdata = S._qsa_pool_and_files(be, hs, monkeypatch)
    assert be.batch_get_v2([PoolTransfer(name=PoolName.QSA_INDEXER, host_indices=rows, keys=list(hs))])[PoolName.QSA_INDEXER] == [True] * 3
    path = file_of(be, be._log_key(PoolName.QSA_INDEXER, hs[1]))
    ds = kd.pages_of_rows(rows, P)[0].reshape(-1, P)[:, 0].tolist()
    if not held:
        kd.REGISTRY.entry(ds[1]).qsa_mode = "store"
        be._arena_dir = lambda: None
    other_byte(path)
    to = torch.arange(4 * P, 7 * P, dtype=torch.int64)
    with A.asked(host()):
        for layer in range(2):
            q.load_to_device_per_layer(None, rows, to, layer, "direct")
    assert A.BAD == {ds[1]: ("index", 5 if held else 4)} and not os.path.exists(path)
    assert [all(torch.equal(q.device_buffers[l][4 + i], qdata[i][l * 16:(l + 1) * 16]) for l in range(2)) for i in (0, 2)] == [True, True]
    A._reset_for_tests()
    q._s36_disk_stage = None
    with pytest.raises(RuntimeError, match="QSA READ FAILED: 1 of 3" if not held else "QSA READ FAILED"):
        q.load_to_device_per_layer(None, rows, to, 0, "direct")


# ---------------------------------------------------------------------------------------------------------------- 2. the tree
CHUNK = 64


def tree_on_disk_pages(tmp_path, nodes=4, on_disk=(1, 2)):
    """A real tree, a chain of ``nodes`` nodes with a state each; those of ``on_disk`` stand on disk pages (one token a page)."""
    cache, pool, kalloc = T._build()
    toks = list(range(1000, 1000 + nodes * CHUNK))
    for k in range(1, nodes + 1):
        slot = pool.mamba_allocator.alloc(1)
        cache.insert(InsertParams(key=RadixKey(array("q", toks[:k * CHUNK])), value=kalloc.alloc(k * CHUNK), mamba_value=slot.reshape(1)))
    path = [n for n, _s, _e in NP.path_nodes(cache, req("x", toks))]
    assert len(path) == nodes
    f = tmp_path / "a-page"
    f.write_bytes(b"x" * 64)
    pages = {}
    for i in on_disk:
        ds = kd.REGISTRY.alloc([f"{i}-{j}" for j in range(CHUNK)], [f"{i}-{j}" for j in range(CHUNK)], [str(f)] * CHUNK, 64)
        pages[i] = ds
        path[i].component_data[BASE_COMPONENT_TYPE].host_value = torch.cat([kd.disk_ids(d, 1) for d in ds])
    return cache, toks, path, pages


def req(rid, toks, last_node=None):
    r = types.SimpleNamespace(rid=rid, full_untruncated_fill_ids=array("q", toks), extra_key=None, origin_input_ids=list(toks), output_ids=[], last_node=last_node, req_pool_idx=0, to_finish=None, skip_radix_cache_insert=False,
                              kv_spill_state=None, prefix_indices=torch.arange(0), inflight_middle_chunks=0, resets=0)
    r.finished = lambda: False
    r.reset_for_retract = lambda: setattr(r, "resets", r.resets + 1)
    return r


def matched(cache, toks):
    return len(cache.match_prefix(MatchPrefixParams(key=RadixKey(array("q", list(toks) + [7])))).device_indices)


def test_the_nodes_on_the_page_are_matched_no_more_and_the_pass_gets_no_pages(tmp_path, caplog):
    cache, toks, path, pages = tree_on_disk_pages(tmp_path)
    assert matched(cache, toks) == 4 * CHUNK
    A.BAD[pages[2][5]] = ("kv", 5)
    with caplog.at_level(logging.ERROR), pytest.raises(mc.PrefillOutOfPages) as e:
        A.check(cache)
    assert e.value.reason == "page_not_as_written" and A.BAD == {}
    assert matched(cache, toks) == 2 * CHUNK, "at once: the request is queued again, and asks the tree, before the next round"
    assert [n._nan_poisoned for n in path] == [False, False, True, True], "the node on the page and what hangs below it; its neighbour stands on other disk pages"
    assert "is taken back before its launch: 1 page(s)" in caplog.text and "2 node(s)" in caplog.text


def test_a_page_nobody_stands_on_any_more_marks_nothing(tmp_path):
    cache, toks, _path, _pages = tree_on_disk_pages(tmp_path)
    A.BAD[10 ** 6] = ("index", 3)
    with pytest.raises(mc.PrefillOutOfPages):
        A.check(cache)
    assert matched(cache, toks) == 4 * CHUNK and not NP.pending()


def test_the_marked_nodes_go_as_soon_as_nothing_holds_them_and_nobody_is_ended(tmp_path, caplog):
    cache, toks, path, pages = tree_on_disk_pages(tmp_path)
    cache.cache_controller = types.SimpleNamespace(evict_host=lambda rows, *a, **k: kd.REGISTRY.release_rows(rows, 1), mem_pool_host=types.SimpleNamespace(free=lambda rows: kd.REGISTRY.release_rows(rows, 1)))
    waiting, running = req("waits", toks), req("runs", toks, last_node=path[1])
    s = host(cache)
    s.waiting_queue, s.running_batch = [waiting], types.SimpleNamespace(reqs=[running])
    A.BAD[pages[2][0]] = ("kv", 5)
    held = cache.inc_lock_ref(path[2]).to_dec_params()       # the load has not been acknowledged yet
    with pytest.raises(mc.PrefillOutOfPages):
        A.check(cache)
    with caplog.at_level(logging.ERROR):
        NP.scheduler_tick(s)
        assert path[2].parent is path[1] and NP.pending(), "still held"
        cache.dec_lock_ref(path[2], held)
        NP.scheduler_tick(s)
    assert not NP.pending() and list(path[1].children.values()) == []
    assert s.aborts == [], "the one that waits asks again; the one that runs stands in front of the page"
    assert "L3 closed" not in caplog.text and "DONE" in caplog.text


def test_a_request_that_runs_on_the_page_all_the_same_is_ended_with_the_reason(tmp_path):
    cache, toks, path, pages = tree_on_disk_pages(tmp_path)
    s = host(cache)
    s.running_batch = types.SimpleNamespace(reqs=[req("runs", toks, last_node=path[3])])
    A.BAD[pages[2][0]] = ("kv", 5)
    with pytest.raises(mc.PrefillOutOfPages):
        A.check(cache)
    NP.scheduler_tick(s)
    assert [a.rid for a in s.aborts] == ["runs"] and "did not come as they were written" in s.aborts[0].finished_reason["message"] and "please ask again" in s.aborts[0].finished_reason["message"]


# ---------------------------------------------------------------------------------------------------------------- 3. the way back
def test_a_pass_that_asks_for_pages_gets_none_and_waits_in_front_of_the_queue(tmp_path, monkeypatch, caplog):
    """From the allocation on: its requests have their rows (so the ordinary release is the right one), no page is taken, the pass is taken back, the next one is served."""
    cache, toks, _path, pages = tree_on_disk_pages(tmp_path)
    s, r, behind, seen = host(cache), req("conversation", toks), req("behind", [1]), []
    s.waiting_queue = [behind]
    monkeypatch.setattr(mc, "alloc_req_slots", lambda pool, reqs, tree: seen.append("rows") or [3])
    monkeypatch.setattr(mc, "alloc_paged_token_slots_extend", lambda **kw: seen.append("pages") or torch.arange(4))
    monkeypatch.setattr(mc, "write_cache_indices", lambda *a, **k: None)
    monkeypatch.setattr(mc, "release_kv_cache", lambda q, tree, is_insert=True: seen.append(("release", q.rid, is_insert)))
    batch = types.SimpleNamespace(maybe_evict_swa=lambda: None, reqs=[r], prefix_lens=[0], extend_lens=[4], seq_lens=torch.tensor([4]), seq_lens_cpu=torch.tensor([4]), extend_num_tokens=4, device="cpu", tree_cache=cache,
                                  req_to_token_pool=None, token_to_kv_pool_allocator=types.SimpleNamespace(page_size=64))
    monkeypatch.setattr(mc, "_alloc_page_size", lambda b: 64)
    monkeypatch.setattr(mc, "_compute_dsv4_state_lens", lambda *a, **k: None)
    A.BAD[pages[1][0]] = ("kv", 5)
    with caplog.at_level(logging.WARNING):
        with pytest.raises(mc.PrefillOutOfPages) as e:
            mc.alloc_for_extend(batch)
        assert seen == ["rows"]
        assert R.retreat(s, e.value, batch, [r], types.SimpleNamespace(new_chunked_req=None, new_anchor_tails=None)) is True
    assert s.waiting_queue == [r, behind] and s.queued == [(r, True)] and r.resets == 1 and seen == ["rows", ("release", "conversation", False)]
    assert "reason=page_not_as_written" in caplog.text and "PrefillOutOfPages" not in caplog.text
    assert matched(cache, toks) == CHUNK
    mc.alloc_for_extend(batch)
    assert seen[-1] == "pages", "the next pass gets its pages"


def test_the_store_has_what_lies_in_front_of_the_page_and_takes_it_anew(tmp_path):
    """What the request finds when it asks again, and that the page heals: computed, written, read."""
    be, hs, data, pool, rows = read(tmp_path)
    other_byte(file_of(be, hs[2]))
    with A.asked(host()):
        load(pool, rows)
    A._reset_for_tests()
    stems = [be._get_suffixed_key(h) for h in hs]
    assert sorted(be._stat_stems(stems)) == sorted(s for i, s in enumerate(stems) if i != 2)
    rows = pool.alloc_read(6 * P)
    assert S._read_on_prefetch_thread(S._controller(pool, be), S._Op("again"), hs, rows)["n"] == 2, "up to the page"
    S._put_l3(be, hs[2], data[2])
    rows = pool.alloc_read(6 * P)
    assert S._read_on_prefetch_thread(S._controller(pool, be), S._Op("later"), hs, rows)["n"] == 6
    with A.asked(host()):
        dev = load(pool, rows)
    assert A.BAD == {} and all(cells(dev, data, i) for i in range(6))


# ---------------------------------------------------------------------------------------------------------------- 4. who asks
@pytest.mark.parametrize("name, whom", [("managers/scheduler.py", "self"), ("formhp_preload.py", "sched")])
def test_both_loads_of_the_form_b_host_say_that_they_look_afterwards(name, whom):
    tree = ast.parse((SRT / name).read_text(encoding="utf-8"))
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "attr", None) == "ready_to_load_host_cache"]
    asked = [w for w in ast.walk(tree) if isinstance(w, ast.With) and any(getattr(getattr(i.context_expr, "func", None), "attr", None) == "asked" and getattr(i.context_expr.args[0], "id", None) == whom for i in w.items)]
    assert len(calls) == 1 and len(asked) == 1 and calls[0] in list(ast.walk(asked[0]))


def test_nothing_is_asked_while_every_page_is_right(tmp_path):
    _be, _hs, data, pool, rows = read(tmp_path)
    with A.asked(host()):
        dev = load(pool, rows)
    assert A.BAD == {} and all(cells(dev, data, i) for i in range(6)) and A._ASKED == []
