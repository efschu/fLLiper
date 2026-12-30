# SPDX-License-Identifier: Apache-2.0
"""FORMHP-L3D (line l3, 21.12.): the disk tier without an L2 arena -- the turn's K/V rows from the host copy, its index keys and the states
the tree keeps go to the NVMe at a turn end, and come back into a FRESH server's tree (a restart) on the next prompt of the session.

Driven on the REAL UnifiedRadixCache with the operation's keying (EAGLE bigram keys, exact anchors, the extra-buffer track; the harness of
test_formb_repeat_prompt_resume_1221) and a stand-in for the streamed K/V pool (``host_k`` / ``host_v`` per layer, the index keys, the
ring's ``invalidate_layer_rows``). The state pool is the fixture's own. Every byte that comes back is compared with what the "forward"
wrote. Mutants: a torn page (crc), a page of another chain under the same 64-bit name, an event that is not waited (G2), a restore that
skips the index keys. CPU only.
"""
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(__file__)

import ctypes
import json
import os
import threading
import time
import types
from array import array

import numpy as np
import pytest
import torch

from flliper.srt import formhp_l3d as L3
from flliper.srt import formhp_prefill_tempo as T
from flliper.srt.managers.schedule_batch import Req
from flliper.srt.mem_cache import unified_radix_cache as urc
from flliper.srt.mem_cache.base_prefix_cache import MatchPrefixParams
from flliper.srt.mem_cache.radix_cache import RadixKey
from flliper.srt.mem_cache.storage.file import l3d_native as nat
from flliper.srt.mem_cache.unified_cache_components.tree_component import ComponentType
from flliper.srt.sampling.sampling_params import SamplingParams

from test_formhp_ankerlimit_1110 import _d_env
from test_unified_radix_cache_unittest import CacheConfig, build_fixture

LAYERS, ROW_KV, ROW_IDX = 2, 48, 16
P = 16


@pytest.fixture(autouse=True)
def _no_tier_left_behind():
    """No attached tier outlives its test (the module global serves every tree / scheduler hook of the process), nor do the server's arguments the tree's fixture publishes for the whole process.
    None starts with a disk that somebody's finding closed for the rest of the process: it takes no page then."""
    from flliper.srt.layers.moe import formhp_nan_response
    from flliper.srt.runtime_context import get_context

    args = get_context()._server_args
    formhp_nan_response._reset_for_tests()
    L3._reset_for_tests()
    yield
    L3._reset_for_tests()
    get_context()._server_args = args


# ------------------------------------------------------------------------------------------------------------- the stand-ins
class _Stream:
    def __init__(self, rows):
        self.host_k = torch.zeros((rows, ROW_KV), dtype=torch.uint8)
        self.host_v = torch.zeros((rows, ROW_KV), dtype=torch.uint8)
        self.row_bytes = ROW_KV
        self.arena_k = torch.zeros((1,), dtype=torch.uint8)


class _Full:
    kv_streamed = True

    def __init__(self, rows):
        self.layer_streams = [_Stream(rows) for _ in range(LAYERS)]
        self.invalidated = []

    def invalidate_layer_rows(self, layer, rows):
        self.invalidated.append((int(layer), [int(x) for x in rows.tolist()]))

    def invalidate_layers_rows(self, layers, rows):     # the kvstream pool's one-conversion form (formhp-l3d-1221)
        self.multi = getattr(self, "multi", 0) + 1
        for layer in layers:
            self.invalidate_layer_rows(layer, rows)


class _KV:
    def __init__(self, rows):
        self.full_kv_pool = _Full(rows)
        self.index_k_buffer_pool = [torch.zeros((rows, ROW_IDX), dtype=torch.uint8) for _ in range(LAYERS)]


class _AllocView:
    def __init__(self, kv):
        self._kv = kv

    def get_kvcache(self):
        return self._kv


def _pattern(layer, pos, tok, kind, n):
    return ((np.arange(n) * 7 + layer * 131 + pos * 17 + tok * 3 + kind * 59) % 251).astype(np.uint8)


class _Server:
    """One boot: the tree (operation keying), the K/V stand-in, the disk tier attached to ``root`` (threads off: the test drives the jobs)."""

    def __init__(self, monkeypatch, root, gib="0.25"):
        monkeypatch.setattr(urc, "_PDFLIP_END_ANCHOR", False)
        _d_env(monkeypatch)
        monkeypatch.setenv(L3.ENV_DIR, str(root))
        monkeypatch.setenv(L3.ENV_ALLOW_ROOTFS, "1")
        monkeypatch.setenv(L3.ENV_GIB, gib)
        monkeypatch.setenv(L3.ENV_MIN_FREE_GIB, "0")
        monkeypatch.setenv(L3.ENV_MIN_TOKENS, "16")
        monkeypatch.setenv(L3.ENV_MIN_GAIN, "16")
        cfg = CacheConfig(components=(ComponentType.FULL, ComponentType.MAMBA), enable_mamba_extra_buffer=True, is_eagle=True,
                          mamba_cache_size=48, kv_size=4096, max_context_len=1024)
        self.cache, self.allocator, self.pool = build_fixture(cfg)
        self.kv = _KV(4096 + 64)
        sa = types.SimpleNamespace(mamba_track_interval=P, context_length=1024, model_path="dummy", kv_cache_dtype="auto",
                                   json_model_override_args=None)
        self.sched = types.SimpleNamespace(tree_cache=self.cache, token_to_kv_pool_allocator=_AllocView(self.kv), server_args=sa,
                                           model_config=None, tp_rank=0, forward_stream=None, _formhp_solo=True)
        L3._reset_for_tests()
        self.l3 = L3.L3D()
        assert self.l3.attach(self.sched, start=False), self.l3.why
        self.verdict = self.l3.store.open(self.l3.ident)
        self.l3.state = "ready"
        L3._L3D = self.l3

    # ---- the scheduler's way through a round (test_formb_repeat_prompt_resume_1221._Op)
    def req(self, rid, prompt, mm=None):
        req = Req(rid=rid, origin_input_text="", origin_input_ids=array("q", prompt), sampling_params=SamplingParams(temperature=0,
                                                                                                                   max_new_tokens=8))
        req.multimodal_inputs = mm
        self.pool.alloc([req])
        req.output_ids = array("q")
        req.full_untruncated_fill_ids = array("q", prompt)
        req.swa_uuid_for_lock = None
        req.extra_key = None
        mr = self.cache.match_prefix(MatchPrefixParams(key=RadixKey(array("q", prompt), limit=len(prompt) - 1), req=req, cow_mamba=True))
        req.prefix_indices = mr.device_indices.to(torch.int64)
        req.cache_protected_len = len(req.prefix_indices)
        req.last_node = mr.last_device_node
        self.cache.inc_lock_ref(req.last_node)
        if len(req.prefix_indices):
            self.pool.write((req.req_pool_idx, slice(0, len(req.prefix_indices))), req.prefix_indices)
        return req

    def chunk(self, req, end, track):
        start = len(req.prefix_indices)
        self.pool.write((req.req_pool_idx, slice(start, end)), self.allocator.alloc(end - start))
        self.forward(req, start, end, list(req.origin_input_ids))
        req.set_extend_range(start, end)
        req.mamba_last_track_seqlen = track
        self.cache.cache_unfinished_req(req, chunked=True)

    def finish(self, req, prompt, out, track):
        start = len(req.prefix_indices)
        total = len(prompt) + len(out)
        self.pool.write((req.req_pool_idx, slice(start, total)), self.allocator.alloc(total - start))
        self.forward(req, start, total, list(prompt) + list(out))
        req.set_extend_range(start, total)
        req.output_ids = array("q", out)
        req.full_untruncated_fill_ids = array("q", list(prompt) + list(out))
        req.kv_committed_len = total
        req.kv_allocated_len = total
        req.mamba_last_track_seqlen = track
        self.cache.cache_finished_req(req, is_insert=True)

    def forward(self, req, start, end, tokens):
        """What the card would write: the K/V rows of positions [start, end) into the host copy, their index keys."""
        slots = self.pool.req_to_token[req.req_pool_idx, start:end].tolist()
        for layer, s in enumerate(self.kv.full_kv_pool.layer_streams):
            for i, slot in enumerate(slots):
                pos = start + i
                s.host_k[slot] = torch.from_numpy(_pattern(layer, pos, tokens[pos], 0, ROW_KV))
                s.host_v[slot] = torch.from_numpy(_pattern(layer, pos, tokens[pos], 1, ROW_KV))
                self.kv.index_k_buffer_pool[layer][slot] = torch.from_numpy(_pattern(layer, pos, tokens[pos], 2, ROW_IDX))

    def path_states(self):
        """(depth, state id) of every node holding a state."""
        out = []
        stack = [(self.cache.root_node, 0)]
        while stack:
            node, d = stack.pop()
            for ch in node.children.values():
                dd = d + len(ch.key)
                v = ch.component_data[ComponentType.MAMBA].value
                if v is not None:
                    out.append((dd, int(v.reshape(-1)[0])))
                stack.append((ch, dd))
        return sorted(out)

    def write_states(self):
        """The states the tree holds get distinct contents per depth (what the forward computed there)."""
        mp = self.cache.req_to_token_pool.mamba_pool
        for d, sid in self.path_states():
            t = mp.mamba_cache.temporal
            t[:, sid] = (torch.arange(t[:, sid].numel(), dtype=torch.float32).reshape(t[:, sid].shape) * 1e-3 + d).to(t.dtype)
            for c in mp.mamba_cache.conv:
                c[:, sid] = (torch.arange(c[:, sid].numel(), dtype=torch.float32).reshape(c[:, sid].shape) * 1e-2 - d).to(c.dtype)

    def state_of(self, sid):
        mp = self.cache.req_to_token_pool.mamba_pool
        return mp.mamba_cache.temporal[:, sid].clone(), [c[:, sid].clone() for c in mp.mamba_cache.conv]

    def drain_persist(self):
        n = 0
        while self.l3.persist_q:
            self.l3._run_persist(self.l3.persist_q.popleft())
            n += 1
        self.l3.service(self.sched)          # the locks go back on the scheduler thread
        return n

    def arrive_and_restore(self, rid, prompt, mm=None):
        """The scheduler's arrival -> lookup -> plan -> read -> insert, each step where its thread would run it."""
        req = Req(rid=rid, origin_input_text="", origin_input_ids=array("q", prompt), sampling_params=SamplingParams(temperature=0,
                                                                                                                   max_new_tokens=8))
        req.extra_key = None
        req.multimodal_inputs = mm
        self.l3.on_arrival(req)
        lk = self.l3.lookups.get(rid)        # a hit at the arrival (held, planned at the next pass) or a deferred lookup
        if self.l3.lookup_q:                 # the lookup thread's way (the store not ready / its lock busy at the arrival)
            lk = self.l3.lookup_q.popleft()
            assert self.l3.holds(req)
            self.l3._run_lookup(lk)
        if lk is not None:
            assert self.l3.holds(req)        # held only while a read is going to happen (or the deferred lookup runs)
        else:
            assert not self.l3.holds(req)    # the card covers it / a miss at the arrival: never held
        self.l3.service(self.sched)          # plan
        rj = self.l3.restore_q.popleft() if self.l3.restore_q else None
        if rj is not None:
            try:
                self.l3._restore(rj)
                rj.ok = True
            except Exception as exc:  # noqa: BLE001 -- the read thread's way
                rj.ok, rj.why = False, f"{type(exc).__name__}: {exc}"
            self.l3.done_q.append(rj)
            self.l3.service(self.sched)      # insert
        assert not self.l3.holds(req)
        return req, lk, rj


def _turn(server, rid, prompt, out, tracks, mm=None):
    r = server.req(rid, prompt, mm)
    for end, track in tracks:
        if end > len(r.prefix_indices):
            server.chunk(r, end, track)
    server.finish(r, prompt, out, track=len(prompt) + len(out) - 1)
    server.write_states()
    return r


def _check_rows(server, req, prompt, upto):
    """Positions [0, upto) of ``req`` hold the K/V rows and index keys the first server's forward wrote."""
    slots = server.pool.req_to_token[req.req_pool_idx, :upto].tolist()
    for layer, s in enumerate(server.kv.full_kv_pool.layer_streams):
        for pos, slot in enumerate(slots):
            assert bytes(s.host_k[slot].numpy()) == bytes(_pattern(layer, pos, prompt[pos], 0, ROW_KV)), (layer, pos, slot)
            assert bytes(s.host_v[slot].numpy()) == bytes(_pattern(layer, pos, prompt[pos], 1, ROW_KV)), (layer, pos, slot)
            assert bytes(server.kv.index_k_buffer_pool[layer][slot].numpy()) == bytes(_pattern(layer, pos, prompt[pos], 2, ROW_IDX))


def _session(monkeypatch, root):
    """Boot 1: one turn of a 200-token prompt + 6 output tokens, persisted. -> (server, prompt, output, the states with contents)."""
    s1 = _Server(monkeypatch, root)
    prompt = [1000 + (i * 37) % 911 for i in range(200)]
    out = [9001, 9002, 9003, 9004, 9005, 9006]
    _turn(s1, "a", prompt, out, ((64, 64), (130, 128), (200, 192)))
    states = {d: s1.state_of(sid) for d, sid in s1.path_states()}
    assert s1.drain_persist() >= 1
    return s1, prompt, out, states


# ------------------------------------------------------------------------------------------------------------- the round trip
def test_a_session_comes_back_after_a_restart_byte_for_byte(monkeypatch, tmp_path):
    root = tmp_path / "l3" / "nc-direct"
    (tmp_path / "l3").mkdir()
    s1, prompt, out, states = _session(monkeypatch, root)
    assert s1.verdict == "new"
    files = sorted(os.listdir(root / "st"))
    assert files, "no state file written"
    deepest = max(states)
    # boot 2: an empty tree, the same store
    s2 = _Server(monkeypatch, root)
    assert s2.verdict == "match"
    assert s2.l3.store.census["pages"] >= deepest // P and s2.l3.store.census["states"] == len(files)
    nxt = list(prompt) + list(out) + [7001 + i for i in range(40)]       # the next turn of the session
    req, lk, rj = s2.arrive_and_restore("b-arrive", nxt)
    assert lk.answer is not None and rj is not None and rj.ok, (lk.answer, rj and rj.why)
    d = rj.d
    print(f"L3D round trip: states {sorted(states)} files {files} census {s2.l3.store.census} restored d={d} m={rj.m} read={rj.bytes} B "
          f"geometry page={s2.l3.geo.page_file} B state={s2.l3.geo.state_file(rj.tail)} B")
    assert d == deepest, (d, sorted(states))
    r2 = s2.req("b", nxt)
    assert len(r2.prefix_indices) == d, (len(r2.prefix_indices), s2.path_states())
    _check_rows(s2, r2, nxt, d)
    sid = dict(s2.path_states())[d]
    t_now, c_now = s2.state_of(sid)
    t_was, c_was = states[d]
    assert torch.equal(t_now, t_was) and all(torch.equal(a, b) for a, b in zip(c_now, c_was))
    # the ring dropped the blocks of exactly the restored rows, every layer
    rows = sorted(s2.pool.req_to_token[r2.req_pool_idx, :d].tolist())
    for layer in range(LAYERS):
        got = sorted(x for lay, xs in s2.kv.full_kv_pool.invalidated if lay == layer for x in xs)
        assert got == rows
    assert req._l3d_restored == d


def test_a_torn_page_is_refused_and_the_request_prefills_as_before(monkeypatch, tmp_path):
    """Mutant: one byte of a page flipped on the disk -> crc refusal, nothing inserted, every row and the state id given back."""
    root = tmp_path / "l3" / "nc-direct"
    (tmp_path / "l3").mkdir()
    _s1, prompt, out, _states = _session(monkeypatch, root)
    pages = sorted((root / "kv").rglob("*" + L3.PAGE_EXT))
    with open(pages[len(pages) // 2], "r+b") as f:
        f.seek(L3.PAGE_HDR + 5)
        b = f.read(1)
        f.seek(L3.PAGE_HDR + 5)
        f.write(bytes([b[0] ^ 0x40]))
    s2 = _Server(monkeypatch, root)
    free0 = s2.allocator.available_size()
    mfree0 = s2.cache.req_to_token_pool.mamba_allocator.available_size()
    nxt = list(prompt) + list(out) + [7001 + i for i in range(40)]
    _req, lk, rj = s2.arrive_and_restore("b-arrive", nxt)
    assert lk.answer is not None and rj is not None and not rj.ok and "crc" in rj.why, rj and rj.why
    assert s2.allocator.available_size() == free0
    assert s2.cache.req_to_token_pool.mamba_allocator.available_size() == mfree0
    r2 = s2.req("b", nxt)
    assert len(r2.prefix_indices) == 0


def test_a_page_of_another_chain_under_the_same_name_is_refused(monkeypatch, tmp_path):
    """Mutant: the 64-bit file name is shared, the header's 256-bit hash is not -- the read refuses instead of restoring foreign rows."""
    root = tmp_path / "l3" / "nc-direct"
    (tmp_path / "l3").mkdir()
    _s1, prompt, out, _states = _session(monkeypatch, root)
    page = sorted((root / "kv").rglob("*" + L3.PAGE_EXT))[0]
    with open(page, "r+b") as f:
        f.seek(struct_offset_of_hash())
        f.write(b"\x00" * 32)
    s2 = _Server(monkeypatch, root)
    nxt = list(prompt) + list(out) + [7001 + i for i in range(40)]
    _req, _lk, rj = s2.arrive_and_restore("b-arrive", nxt)
    assert rj is not None and not rj.ok and "does not match its key" in rj.why, rj and rj.why


def struct_offset_of_hash():
    import struct

    return struct.calcsize("<8sIIIIIQI")


def test_the_card_already_holding_part_of_the_prefix_reads_only_the_rest(monkeypatch, tmp_path):
    root = tmp_path / "l3" / "nc-direct"
    (tmp_path / "l3").mkdir()
    _s1, prompt, out, states = _session(monkeypatch, root)
    s2 = _Server(monkeypatch, root)
    # the new boot computed the first 100 tokens of the prompt itself (another request), no state deep enough
    _turn(s2, "x", prompt[:101], [5], ((64, 64),))
    have = len(s2.req("probe", prompt[:101]).prefix_indices)
    nxt = list(prompt) + list(out) + [7001 + i for i in range(40)]
    _req, _lk, rj = s2.arrive_and_restore("b-arrive", nxt)
    assert rj is not None and rj.ok, rj and rj.why
    assert rj.m >= 64 and rj.d == max(states), (rj.m, rj.d, have)
    r2 = s2.req("b", nxt)
    assert len(r2.prefix_indices) == rj.d
    _check_rows(s2, r2, nxt, rj.d)


def _forecast(server, req):
    """What the pass's width and booking are decided on (formhp_scheduler_hooks): (cached, rows left) of the waiting request, and its rows left."""
    from flliper.srt import formhp_scheduler_hooks as H
    from flliper.srt.formhp_chunk_fit import uncached_rows

    s = types.SimpleNamespace(chunked_req=None, waiting_queue=[req], max_running_requests=8, running_batch=types.SimpleNamespace(reqs=[], batch_is_full=False))
    return H.pass_staging_forecast(s), H.pass_prefix_forecast(s), H.pass_shape_forecast(s)[0], uncached_rows(req)


def test_the_width_is_decided_on_the_restored_depth(monkeypatch, tmp_path):
    """nemochonk-1222, c12: 208 862 of 208 896 tokens came back from the disk, the pass was forecast as 208 896 rows without a prefix (the match on the
    request was older than the restore): booked for 8192 rows, ran 34, and the 41 MiB of its picks stood in no booking."""
    root = tmp_path / "l3" / "nc-direct"
    (tmp_path / "l3").mkdir()
    _s1, prompt, out, states = _session(monkeypatch, root)
    s2 = _Server(monkeypatch, root)
    nxt = list(prompt) + list(out) + [7001 + i for i in range(40)]
    fresh = Req(rid="n", origin_input_text="", origin_input_ids=array("q", nxt), sampling_params=SamplingParams(temperature=0, max_new_tokens=8))
    assert _forecast(s2, fresh) == ([(0, len(nxt))], 0, len(nxt), len(nxt))
    req, _lk, rj = s2.arrive_and_restore("b-arrive", nxt)
    assert rj is not None and rj.ok, rj and rj.why
    left = len(nxt) - rj.d
    assert rj.d == max(states) and _forecast(s2, req) == ([(rj.d, left)], rj.d, left, left)
    s2.l3.service(s2.sched)                                                       # still waiting: still held, still counted
    assert _forecast(s2, req)[3] == left
    assert len(s2.req("b", nxt).prefix_indices) == rj.d                           # and that is what the admission finds
    req.req_pool_idx = 3                                                          # seated: its own match says it from here on
    s2.l3.service(s2.sched)
    assert not s2.l3.hold_locks and req._l3d_depth == 0


def test_the_restored_depth_ends_with_its_hold(monkeypatch, tmp_path):
    """No longer held in the tree (the hold's time is up, the tree was reset) = no forecast: the path may be gone."""
    root = tmp_path / "l3" / "nc-direct"
    (tmp_path / "l3").mkdir()
    _s1, prompt, out, _states = _session(monkeypatch, root)
    nxt = list(prompt) + list(out) + [7001 + i for i in range(40)]
    for end in ("time", "reset"):
        s2 = _Server(monkeypatch, root)
        req, _lk, rj = s2.arrive_and_restore("b-arrive", nxt)
        assert rj.ok and _forecast(s2, req)[3] == len(nxt) - rj.d
        if end == "time":
            rj.hold_t -= L3.HOLD_LOCK_MAX_S + 1
            s2.l3.service(s2.sched)
        else:
            s2.cache.reset()
        assert _forecast(s2, req)[3] == len(nxt), end


def test_a_state_the_card_holds_already_is_not_read_again(monkeypatch, tmp_path):
    """The card covers the rows and the state at their end -> no lookup, no hold, no read; a rest the card does not
    cover is looked up only above the card's own resume (+ MIN_GAIN) -- the disk's state at the card's own depth is no answer."""
    root = tmp_path / "l3" / "nc-direct"
    (tmp_path / "l3").mkdir()
    s1, prompt, out, _states = _session(monkeypatch, root)
    near = list(prompt) + list(out) + [7001 + i for i in range(5)]       # 4 units past the card's state at 205: less than MIN_GAIN 16
    _req, lk, rj = s1.arrive_and_restore("b-near", near)
    assert lk is None and rj is None
    assert s1.l3.stats["arrival_card_covers"] == 1 and s1.l3.stats["lookups"] == 0
    nxt = list(prompt) + list(out) + [7001 + i for i in range(40)]       # 39 units past it: the disk is asked for >= 205 + 16
    _req, lk, rj = s1.arrive_and_restore("b-arrive", nxt)     # the same boot: the tree holds the session, the disk the same state
    assert lk is None and rj is None
    assert s1.l3.stats["lookups"] == 1 and s1.l3.stats["lookup_miss_now"] == 1 and s1.l3.stats["restores_planned"] == 0
    assert s1.l3.stats["restore_not_needed"] == 0 and not s1.l3.held_since


def _two_turns_disk_one_behind(monkeypatch, root, gain="8"):
    """v100's needle chain (b455429624, 21.12.): turn 1 persisted, turn 2 on the card only (the disk one turn behind) -> the third
    prompt's arrival. -> (server, prompt 3, the card's states)."""
    s1, prompt, out, _states = _session(monkeypatch, root)
    monkeypatch.setenv(L3.ENV_MIN_GAIN, gain)
    p2 = list(prompt) + list(out) + [8001 + i for i in range(30)]
    out2 = [9101, 9102, 9103, 9104]
    monkeypatch.setenv(L3.ENV_PERSIST, "0")                              # turn 2 not on the disk yet
    _turn(s1, "t2", p2, out2, ())
    monkeypatch.setenv(L3.ENV_PERSIST, "1")
    _drop_card_state(s1, 205)        # what the operation's per-path cap did: turn 1's end anchor given back, its K/V rows kept
    p3 = p2 + out2 + [7001 + i for i in range(40)]
    return s1, p3, [d for d, _sid in s1.path_states()]


def _drop_card_state(server, depth):
    """The per-path cap's release of the state at ``depth`` (its copies given back; the node and its K/V stay)."""
    mc = server.cache.components.get(ComponentType.MAMBA)
    stack = [(server.cache.root_node, 0)]
    while stack:
        node, d = stack.pop()
        for ch in node.children.values():
            dd = d + len(ch.key)
            if dd == depth and ch.component_data[ComponentType.MAMBA].value is not None:
                assert server.cache._pdflip_cap_release(ch, mc)
                assert ch.component_data[ComponentType.MAMBA].value is None
                return
            stack.append((ch, dd))
    raise AssertionError(f"no state at {depth}: {server.path_states()}")


def test_a_newer_state_on_the_card_than_on_the_disk_reads_nothing(monkeypatch, tmp_path):
    """The bug v100 found: "RESTORE ... rows=0 (card had 59364) state_at=59364 read=27.3 MiB" while the request's own match resumed at
    59492 -- the plan compared the disk's state with the card's states up to d only. Now the card's resume over the request's limit counts:
    nothing is held, nothing read, and the request resumes from the card's newer state."""
    root = tmp_path / "l3" / "nc-direct"
    (tmp_path / "l3").mkdir()
    s1, p3, card_states = _two_turns_disk_one_behind(monkeypatch, root)
    assert max(card_states) == 206 + 30 + 4 - 1 and 205 not in card_states, card_states   # turn 2's end on the card, 205 only on the disk
    _req, lk, rj = s1.arrive_and_restore("t3-arrive", p3)
    assert rj is None and lk is None
    assert s1.l3.stats["restores_planned"] == 0 and s1.l3.stats["bytes_read"] == 0 and not s1.l3.held_since
    r3 = s1.req("t3", p3)
    assert len(r3.prefix_indices) == max(card_states)                     # the card's own newer state


def test_mutant_a_tier_blind_to_the_card_reads_the_older_state(monkeypatch, tmp_path):
    """Without the card's resume (arrival and plan both blind to it) the disk's older state is read although the card has every row:
    the RESTORE line v100 found (rows 0, a state file read) -- the test above catches it."""
    root = tmp_path / "l3" / "nc-direct"
    (tmp_path / "l3").mkdir()
    s1, p3, _card_states = _two_turns_disk_one_behind(monkeypatch, root)
    monkeypatch.setattr(L3.L3D, "_card_cover", lambda self, tree, tokens, extra_key, units: (0, 0))
    _req, lk, rj = s1.arrive_and_restore("t3-arrive", p3)
    assert rj is not None and rj.ok and rj.m == rj.d and rj.d == 205       # rows=0 (the card had them all), the state file read
    assert s1.l3.stats["restores_planned"] == 1 and s1.l3.stats["bytes_read"] > 0


def test_a_second_persist_of_the_same_path_writes_nothing(monkeypatch, tmp_path):
    root = tmp_path / "l3" / "nc-direct"
    (tmp_path / "l3").mkdir()
    s1, prompt, out, _states = _session(monkeypatch, root)
    w0 = s1.l3.stats["pages_written"], s1.l3.stats["states_written"]
    assert w0[0] > 0 and w0[1] > 0
    node = urc_last_node(s1, list(prompt) + list(out))
    key = urc.bigram_anchor_key(array("q", list(prompt) + list(out)), len(prompt) + len(out) - 1, None, is_bigram=True, exact=True,
                                page_size=1)
    s1.l3.on_finished(s1.cache, types.SimpleNamespace(rid="again", multimodal_inputs=None), key)
    assert s1.drain_persist() == 1
    assert (s1.l3.stats["pages_written"], s1.l3.stats["states_written"]) == w0
    assert node is not None


def urc_last_node(server, tokens):
    path = L3._inserted_path(server.cache, urc.bigram_anchor_key(array("q", tokens), len(tokens) - 1, None, is_bigram=True, exact=True,
                                                                  page_size=1))
    return path[-1] if path else None


# ------------------------------------------------------------------------------------------------------------- G2: the order of the CPU read
class _Ev:
    def __init__(self, log, polls=3):
        self.log, self.polls = log, polls

    def query(self):
        self.polls -= 1
        if self.polls <= 0:
            self.log.append("event")
            return True
        return False


def test_g2_the_cpu_reads_a_state_only_after_the_event_and_under_the_lock(monkeypatch, tmp_path):
    root = tmp_path / "l3" / "nc-direct"
    (tmp_path / "l3").mkdir()
    s1 = _Server(monkeypatch, root)
    prompt = [1000 + (i * 37) % 911 for i in range(200)]
    log = []
    monkeypatch.setattr(L3.L3D, "_events_now", lambda self: [_Ev(log)])
    orig_ssm, orig_pages = L3.L3D._ssm_out, L3.L3D._gather_pages

    def ssm_out(self, sid, dst, stream):
        node_locked = any(n.component_data[ComponentType.MAMBA].lock_ref > 0 for n, _r in self._cur.locks)
        log.append(("ssm", node_locked))
        return orig_ssm(self, sid, dst, stream)

    def gather_pages(self, pages, slots_np, stream):
        log.append(("pages", all(n.component_data[ComponentType.FULL].lock_ref > 0 for n, _r in self._cur.locks)))
        return orig_pages(self, pages, slots_np, stream)

    orig_run = L3.L3D._run_persist

    def run_persist(self, job):
        self._cur = job
        return orig_run(self, job)

    monkeypatch.setattr(L3.L3D, "_ssm_out", ssm_out)
    monkeypatch.setattr(L3.L3D, "_gather_pages", gather_pages)
    monkeypatch.setattr(L3.L3D, "_run_persist", run_persist)
    _turn(s1, "a", prompt, [9001, 9002], ((64, 64), (130, 128), (200, 192)))
    s1.drain_persist()
    assert log and log[0] == "event", log
    reads = [x for x in log if isinstance(x, tuple)]
    assert reads and all(locked for _k, locked in reads), log
    # the locks are back after the persist: nothing of the turn stays pinned
    assert all(n.component_data[ComponentType.MAMBA].lock_ref == 0 for _d, n in _state_nodes(s1))


def test_g2_mutant_without_the_event_wait_the_order_check_fails(monkeypatch, tmp_path):
    root = tmp_path / "l3" / "nc-direct"
    (tmp_path / "l3").mkdir()
    s1 = _Server(monkeypatch, root)
    prompt = [1000 + (i * 37) % 911 for i in range(200)]
    log = []
    monkeypatch.setattr(L3.L3D, "_events_now", lambda self: [_Ev(log)])
    monkeypatch.setattr(L3.L3D, "_wait", lambda self, events, what: None)        # the mutant
    orig_ssm = L3.L3D._ssm_out

    def ssm_out(self, sid, dst, stream):
        log.append(("ssm", True))
        return orig_ssm(self, sid, dst, stream)

    monkeypatch.setattr(L3.L3D, "_ssm_out", ssm_out)
    _turn(s1, "a", prompt, [9001, 9002], ((64, 64), (130, 128), (200, 192)))
    s1.drain_persist()
    assert not log or log[0] != "event"


def _state_nodes(server):
    out = []
    stack = [(server.cache.root_node, 0)]
    while stack:
        node, d = stack.pop()
        for ch in node.children.values():
            dd = d + len(ch.key)
            if ch.component_data[ComponentType.MAMBA].value is not None:
                out.append((dd, ch))
            stack.append((ch, dd))
    return out


def test_mutant_a_restore_without_the_index_keys_is_caught(monkeypatch, tmp_path):
    root = tmp_path / "l3" / "nc-direct"
    (tmp_path / "l3").mkdir()
    _s1, prompt, out, _states = _session(monkeypatch, root)
    s2 = _Server(monkeypatch, root)
    s2.l3._idx2d = [torch.zeros_like(b) for b in s2.l3._idx2d]           # the mutant writes the keys somewhere nobody reads
    nxt = list(prompt) + list(out) + [7001 + i for i in range(40)]
    _req, _lk, rj = s2.arrive_and_restore("b-arrive", nxt)
    assert rj is not None and rj.ok
    r2 = s2.req("b", nxt)
    with pytest.raises(AssertionError):
        _check_rows(s2, r2, nxt, rj.d)


# ------------------------------------------------------------------------------------------------------------- the store
def test_the_budget_evicts_the_oldest_session_first(monkeypatch, tmp_path):
    """The session not used for the longest goes first, the other stays whole."""
    root = tmp_path / "l3" / "nc-direct"
    (tmp_path / "l3").mkdir()
    s1 = _Server(monkeypatch, root, gib="0.25")
    st = s1.l3.store
    pa = [2000 + (i * 13) % 701 for i in range(200)]
    pb = [3000 + (i * 29) % 613 for i in range(200)]
    _turn(s1, "a", pa, [9001], ((64, 64), (200, 192)))
    s1.drain_persist()
    with st.lock:
        states_a = {(fh, t) for fh, ent in st.states.items() for t in ent}
    used_a = st.bytes_used()
    _turn(s1, "b", pb, [9002], ((64, 64), (200, 192)))
    s1.drain_persist()
    keys_a = [L3.key64(h) for h in L3.page_hexes(array("q", pa), 200 // P, P, None)]
    keys_b = [L3.key64(h) for h in L3.page_hexes(array("q", pb), 200 // P, P, None)]
    with st.lock:
        run_a, run_b = st.idx.run(keys_a), st.idx.run(keys_b)
        assert run_a >= 4 and run_b >= 4
        st.idx.set(keys_a, [1000] * len(keys_a))                 # session a was used long ago
        for fh, t in states_a:
            st.states[fh][t] = (st.states[fh][t][0], 1000)
    with st.lock:
        states_b = {(fh, t) for fh, ent in st.states.items() for t in ent} - states_a
    st.budget = st.bytes_used() - used_a // 2
    s1.l3._evict()
    with st.lock:
        left_a = {(fh, t) for fh, t in states_a if t in st.states.get(fh, {})}
        # the session not used for the longest goes first (its states before its pages on equal age): nothing of it is restorable any more
        assert not left_a or st.idx.run(keys_a) < run_a, (left_a, st.idx.run(keys_a), run_a)
        # the other stays whole: every page of its run and every state
        assert st.idx.run(keys_b) == run_b and all(t in st.states.get(fh, {}) for fh, t in states_b)
        assert st.bytes_used() <= st.budget


def test_another_identity_moves_the_store_aside_by_name(monkeypatch, tmp_path):
    root = tmp_path / "l3" / "nc-direct"
    (tmp_path / "l3").mkdir()
    from flliper.srt.pdflip import launcher as Lc

    monkeypatch.setattr(Lc, "l3_weights_fingerprint", lambda model, env=None: "fp")      # (only a store that is provably this model's is moved; another model's: test_formhp_l3d_owner_1224)
    _s1, _prompt, _out, _states = _session(monkeypatch, root)

    with open(root / Lc.L3_IDENTITY_FILE) as f:
        ident = json.load(f)
    ident["l3d"]["row_kv"] = 1                     # another geometry: another identity
    with open(root / Lc.L3_IDENTITY_FILE, "w") as f:
        json.dump(ident, f)
    s2 = _Server(monkeypatch, root)
    assert s2.verdict == "new" and s2.l3.store.replaced and os.path.isdir(s2.l3.store.replaced)
    assert s2.l3.store.census["pages"] == 0 and any((tmp_path / "l3").glob("nc-direct.replaced-*"))


def test_a_store_on_the_root_filesystem_is_refused_by_name(monkeypatch, tmp_path):
    """150 GiB into a container's writable layer would fill the docker disk: without the NVMe volume mounted the tier stays off, named."""
    root = tmp_path / "l3" / "nc-direct"
    (tmp_path / "l3").mkdir()
    s1 = _Server(monkeypatch, root)
    monkeypatch.setattr(L3, "_on_rootfs", lambda p: True)
    monkeypatch.setenv(L3.ENV_ALLOW_ROOTFS, "0")
    inst = L3.L3D()
    assert not inst.attach(s1.sched, start=False)
    assert "root filesystem" in inst.why and inst.state == "failed"
    monkeypatch.setenv(L3.ENV_ALLOW_ROOTFS, "1")
    inst2 = L3.L3D()
    assert inst2.attach(s1.sched, start=False), inst2.why


def test_the_sigterm_drain_writes_the_queued_turn(monkeypatch, tmp_path):
    root = tmp_path / "l3" / "nc-direct"
    (tmp_path / "l3").mkdir()
    s1 = _Server(monkeypatch, root)
    prompt = [1000 + (i * 37) % 911 for i in range(200)]
    _turn(s1, "a", prompt, [9001, 9002], ((64, 64), (200, 192)))
    assert len(s1.l3.persist_q) >= 1
    from flliper.srt.mem_cache import l3_final_drain as fd

    import time as _t

    # the deadline is generous: V2 queues the chunk anchors too, and a test box shared with other runs is slow (the drain must END
    # with everything written -- "done" -- not be fast here)
    res = fd.drain_backend(s1.l3, _t.monotonic() + 30.0)
    assert res["stopped"] == "done" and res["written"] > 0 and not s1.l3.persist_q, res


# ------------------------------------------------------------------------------------------------------------- hold / epoch / switches
def test_the_hold_ends_with_the_lookup_and_moves_the_epoch(monkeypatch, tmp_path):
    root = tmp_path / "l3" / "nc-direct"
    (tmp_path / "l3").mkdir()
    s1 = _Server(monkeypatch, root)
    req = Req(rid="q", origin_input_text="", origin_input_ids=array("q", list(range(5000, 5100))),
              sampling_params=SamplingParams(temperature=0, max_new_tokens=8))
    req.extra_key = None
    e0 = L3.hold_epoch()
    s1.l3.store.ready.clear()                 # the census after the boot still runs: the lookup thread's way
    monkeypatch.setenv(L3.ENV_READY_WAIT_S, "0")
    s1.l3.on_arrival(req)
    assert L3.holds(req) and s1.l3.stats["lookup_deferred"] == 1
    s1.l3._run_lookup(s1.l3.lookup_q.popleft())
    assert L3.holds(req)                      # until the scheduler's service reads the answer
    s1.l3.service(s1.sched)
    assert not L3.holds(req) and L3.hold_epoch() > e0
    from flliper.srt import formhp_room_gate as rg

    k1 = rg.state_key(s1.sched)
    s1.l3.epoch += 1
    assert rg.state_key(s1.sched) != k1      # a RUN's refusal memo sees the hold end


def test_who_came_while_the_store_was_opened_gets_what_it_has(monkeypatch, tmp_path):
    """A request waits for the store. The lookup thread hears of it from the store, the scheduler from the write thread, some lines of the log later: its answer may be here first. RED before: the answer was thrown away, and the
    first conversation after a start was computed from its beginning."""
    (tmp_path / "l3").mkdir()
    _s1, prompt, out, _states = _session(monkeypatch, tmp_path / "l3" / "nc-direct")
    s2 = _Server(monkeypatch, tmp_path / "l3" / "nc-direct")
    s2.l3.state = "starting"
    nxt = list(prompt) + list(out) + [7001 + i for i in range(40)]
    _req, lk, rj = s2.arrive_and_restore("b", nxt)
    assert s2.l3.stats["lookup_deferred"] == 1 and lk.answer is not None and rj is not None and rj.ok and s2.l3.state == "ready"
    s2.l3.done_q.append(("ready",)), s2.l3.service(s2.sched)               # (the write thread's word)
    assert s2.l3.state == "ready"
    s3 = _Server(monkeypatch, tmp_path / "l3" / "nc-direct")               # a store that is not open yet, and the wait for it is over: nothing is read
    s3.l3.state = "starting"
    s3.l3.store.ready.clear(), monkeypatch.setenv(L3.ENV_READY_WAIT_S, "0")
    _req, lk, rj = s3.arrive_and_restore("c", nxt)
    assert lk.answer is None and rj is None and s3.l3.state == "starting"


def test_the_hold_is_bounded(monkeypatch, tmp_path):
    root = tmp_path / "l3" / "nc-direct"
    (tmp_path / "l3").mkdir()
    s1 = _Server(monkeypatch, root)
    monkeypatch.setenv(L3.ENV_HOLD_MAX_S, "0")
    req = Req(rid="q", origin_input_text="", origin_input_ids=array("q", list(range(5000, 5100))),
              sampling_params=SamplingParams(temperature=0, max_new_tokens=8))
    req.extra_key = None
    s1.l3.store.ready.clear()                 # a deferred lookup holds -- bounded
    s1.l3.on_arrival(req)
    assert s1.l3.held_since and not L3.holds(req) and s1.l3.stats["hold_expired"] == 1


# ------------------------------------------------------------------------------------------------------------- a write thread that does not come on
def _said(caplog, word):
    return [r.getMessage() for r in caplog.records if f"{L3.MARK} {word} " in r.getMessage()]


def test_what_waits_long_for_the_write_thread_leaves_three_quarters_free(monkeypatch, tmp_path, caplog):
    """A disk that does not answer: every turn that ends keeps its rows and states in the tree until the write thread has them, so at last no prompt would find room. What has waited longest is not written then. The
    conversation itself stays, and its next turn writes what is missing."""
    root = tmp_path / "l3" / "nc-direct"
    (tmp_path / "l3").mkdir()
    s = _Server(monkeypatch, root)
    l3, texts, go = s.l3, [], threading.Event()
    for k in range(5):
        prompt, out = [1000 * (k + 1) + (i * 37) % 911 for i in range(200)], [9001 + 10 * k + i for i in range(6)]
        _turn(s, f"t{k}", prompt, out, ((64, 64), (130, 128), (200, 192)))
        texts.append(prompt + out)
    jobs = list(l3.persist_q)
    l3._threads = [threading.Thread(target=go.wait, name="l3d-write", daemon=True), threading.Thread(target=int, name="l3d-read")]
    [t.start() for t in l3._threads], l3._threads[1].join()
    l3.in_hand = l3.persist_q.popleft(), time.monotonic()                    # it has begun with the first one, and the disk does not answer
    few = next(n for n in range(len(jobs)) if l3._share(jobs[1 + n:]) <= L3.WAITING_SHARE)
    assert 0 < few < len(jobs) - 1, "the test's conversations do not reach the bound, or all of them would have to go"
    with caplog.at_level("WARNING"):
        l3.service(s.sched)
        assert not _said(caplog, "WAITS") and not l3.unwritten and len(l3.persist_q) == len(jobs) - 1       # a lot at once, but not for long: nothing of it is given up
        for j in jobs:
            j.t0 -= L3.WAITS_LONG_S + 1
        l3.service(s.sched), l3.service(s.sched)
    assert list(l3.persist_q) == jobs[1 + few:] and l3.unwritten == few == l3.stats["persist_unwritten"] == len(_said(caplog, "NOT")), "the oldest go, and no more of them than must"
    assert len(_said(caplog, "WAITS")) == 1 and "it has been at rid=t0 for" in _said(caplog, "WAITS")[0], "once a minute"
    assert "l3d-write: threading.py:" in _said(caplog, "WAITS")[0] and "l3d-read: it has ended" in _said(caplog, "WAITS")[0], "and where the threads stand"
    assert jobs[0].locks and not any(j.locks for j in jobs[1:1 + few]) and all(j.locks for j in jobs[1 + few:]) and not l3.stats["service_error"]
    away = [k for k in range(1, 5) if f"t{k}" not in {j.rid for j in l3.persist_q}]
    assert away and away[0] == 1
    held = {n.id for j in [jobs[0], *l3.persist_q] for n, _r in j.locks}
    assert all((n.component_data[ComponentType.MAMBA].lock_ref > 0) == (n.id in held) for _d, n in _state_nodes(s))            # what was given up can be evicted like anything else
    with caplog.at_level("INFO"):
        l3._min_line(time.monotonic())
        assert f" unwritten since the start={few} " in _said(caplog, "MIN")[-1] and f" errors={few} " in _said(caplog, "MIN")[-1]
    # the disk answers again: what still waits is written, and the conversation that was given up goes on from the tree and is written whole
    go.set()
    l3.in_hand = None
    l3._run_persist(jobs[0])
    s.drain_persist()
    more = [7001 + i for i in range(40)]
    r = s.req("again", texts[1] + more)
    assert len(r.prefix_indices) == 205
    s.finish(r, texts[1] + more, [9901, 9902], track=247)
    s.write_states()
    s.drain_persist()
    assert not any(n.component_data[ComponentType.MAMBA].lock_ref for _d, n in _state_nodes(s))
    s2 = _Server(monkeypatch, root)
    nxt = texts[1] + more + [9901, 9902] + [7101 + i for i in range(40)]
    _req, _lk, rj = s2.arrive_and_restore("b-arrive", nxt)
    assert rj is not None and rj.ok and rj.d == 247
    _check_rows(s2, s2.req("b", nxt), nxt, rj.d)


def test_who_has_not_waited_long_stays_however_much_is_waiting(monkeypatch, tmp_path):
    """More than a quarter waits, and one turn has waited long: it goes alone. The others came a moment ago, and the thread may come on."""
    (tmp_path / "l3").mkdir()
    s = _Server(monkeypatch, tmp_path / "l3" / "nc-direct")
    l3 = s.l3
    for k in range(5):
        _turn(s, f"t{k}", [1000 * (k + 1) + (i * 37) % 911 for i in range(200)], [9001 + 10 * k + i for i in range(6)], ((64, 64), (130, 128), (200, 192)))
    jobs = list(l3.persist_q)
    assert l3._share(jobs[1:]) > L3.WAITING_SHARE, "the others are more than may wait for long"
    jobs[0].t0 -= L3.WAITS_LONG_S + 1
    l3.service(s.sched), l3.service(s.sched)
    assert list(l3.persist_q) == jobs[1:] and l3.unwritten == 1 and not l3.stats["service_error"]
    assert not jobs[0].locks and all(j.locks for j in jobs[1:])


def test_what_the_turns_of_a_conversation_have_in_common_counts_once(monkeypatch, tmp_path):
    (tmp_path / "l3").mkdir()
    s = _Server(monkeypatch, tmp_path / "l3" / "nc-direct")
    l3, prompt, out = s.l3, [1000 + (i * 37) % 911 for i in range(200)], [9001 + i for i in range(6)]
    _turn(s, "first", prompt, out, ((64, 64), (130, 128), (200, 192)))
    more = prompt + out + [7001 + i for i in range(40)]
    s.finish(s.req("second", more), more, [9901, 9902], track=247)
    s.write_states()
    jobs = list(l3.persist_q)                                                # (the prompt's first chunk, the turn, the next turn)
    monkeypatch.setattr(l3, "mamba", None)                                   # (the rows alone, not the states)
    rows = lambda *jobs: round(l3._share(jobs) * l3.tree.token_to_kv_pool_allocator.size)  # noqa: E731
    each = [rows(j) for j in jobs]
    assert len(jobs) > 1 and each == sorted(each) and each[0] < each[-1] and 206 < each[-1] <= 248, "a turn keeps its path, whatever number of states lie on it"
    assert rows(*jobs) == rows(*reversed(jobs)) == each[-1]


# ------------------------------------------------------------------------------------------------------------- a request waits no longer than computing takes
class _Back:
    """The second start: the session is on the disk, the 205 tokens of it that come from there are computed in two seconds here, and the tier's clock is in the test's hand."""

    def __init__(self, monkeypatch, tmp_path):
        root = tmp_path / "l3" / "nc-direct"
        (tmp_path / "l3").mkdir()
        _s1, prompt, out, _states = _session(monkeypatch, root)
        self.server = _Server(monkeypatch, root)
        self.l3, self.sched, self.now = self.server.l3, self.server.sched, 1000.0
        self.l3.t_min = 1e18                                                       # (no minute line, which begins to count anew)
        T._LAST.update({8: (205, 2.0)})
        monkeypatch.setattr(L3, "time", types.SimpleNamespace(**{**{k: getattr(time, k) for k in dir(time) if k[0] != "_"}, "monotonic": lambda: self.now}))
        self.text = list(prompt) + list(out) + [7001 + i for i in range(40)]         # 246 tokens
        self.free = self.room()

    def arrives(self, rid):
        req = Req(rid=rid, origin_input_text="", origin_input_ids=array("q", self.text), sampling_params=SamplingParams(temperature=0, max_new_tokens=8))
        req.extra_key = None
        self.l3.on_arrival(req)
        return req

    def service(self, failed=0):
        self.l3.service(self.sched)
        assert not self.l3.stats["service_error"] and self.l3.stats["restore_failed"] == failed

    def out(self):
        """(K/V rows, state slots) that conversations on their way back have taken."""
        on = [rj for rj in self.l3.restores.values()]
        return sum(len(rj.slots) for rj in on), sum(rj.sid is not None for rj in on)

    def seat(self, req):
        """The admission takes it. -> what it found in the tree"""
        r = self.server.req(req.rid, self.text)
        req.req_pool_idx = r.req_pool_idx
        return r

    def room(self):
        a = self.server.allocator
        free = sorted(torch.cat((a.free_pages, a.release_pages)).tolist())
        assert len(set(free)) == len(free), "a row is free twice"
        return free, self.server.cache.req_to_token_pool.mamba_allocator.available_size()

    def rows(self, ids, mark=None):
        """All that stands in these rows, of every layer; ``mark``: somebody writes this there."""
        at = [x for s in self.server.kv.full_kv_pool.layer_streams for x in (s.host_k, s.host_v)] + self.server.kv.index_k_buffer_pool
        for x in at if mark is not None else ():
            x[ids] = mark
        return torch.cat([x[ids].reshape(-1) for x in at])


def test_a_request_waits_for_the_disk_as_long_as_computing_takes(monkeypatch, tmp_path, caplog):
    """A minute for what is computed in four seconds: such a request had its answer long ago without the disk. How long that is stands nowhere in the code, the server's own prompts say it."""
    b = _Back(monkeypatch, tmp_path)
    req = b.arrives("b")
    b.now += 2.3                                                                  # (the store has a hit, the read is planned at the next pass: up to 245 tokens may come, 2.4 s)
    assert L3.holds(req)
    b.service()
    rj = b.l3.restores["b"]
    assert rj.d == 205 and b.out() == (205, 1) and len(b.room()[0]) == len(b.free[0]) - 205
    b.now += 1.9                                                                  # from the plan on for what is really there: 205 tokens, 2 s
    assert L3.holds(req) and not b.l3.stats["hold_expired"]
    b.now += 0.2
    e0 = L3.hold_epoch()
    with caplog.at_level("INFO"):
        assert not L3.holds(req) and L3.hold_epoch() == e0 + 1 and b.l3.stats["hold_expired"] == 1
        said = _said(caplog, "TOO")
        assert len(said) == 1 and "rid=b has waited 4.4 s for 205 tokens" in said[0] and "takes about 2.0 s here" in said[0] and "had not begun" in said[0]
        assert not b.l3.restore_q and not L3.holds(req)                            # nobody reads what nobody waits for
        b.service()
        assert "LET GO" in _said(caplog, "RESTORE")[-1]
    assert b.room() == b.free and b.out() == (0, 0) and not b.l3.restores and not b.l3.inflight and not b.l3.held_since and not b.l3.hold_until
    assert b.l3.stats["restore_let_go"] == 1 and len(b.seat(req).prefix_indices) == 0
    with caplog.at_level("INFO"):
        b.l3._min_line(b.now)
        assert " let_go=1 " in _said(caplog, "MIN")[-1] and " expired=1 " in _said(caplog, "MIN")[-1] and " errors=0 " in _said(caplog, "MIN")[-1]


@pytest.mark.parametrize("why", ["its time is up", "its client hangs up", "he does, and somebody else waits for the disk"])
@pytest.mark.parametrize("comes", ["the disk answers", "the disk reports an error"])
def test_what_comes_too_late_never_lands_in_rows_of_somebody_else(monkeypatch, tmp_path, caplog, comes, why):
    """In the middle of a read its request goes, every row that can be had is given to other conversations, and THEN the read thread's batch comes in: it writes where it was told to when it began. Whoever had got one of
    those rows meanwhile would go on with somebody else's tokens. So they are nobody's until that thread is through."""
    b = _Back(monkeypatch, tmp_path)
    b.l3.batch_pages = 4                                                          # (twelve pages in three batches)
    req = b.arrives("b")
    b.sched.waiting_queue = [req]
    b.service()
    rj, native, at_it, answers = b.l3.restore_q.popleft(), b.l3.nat.restore_pages, threading.Event(), threading.Event()

    def slow(paths, *a):
        at_it.set()
        assert answers.wait(60)
        return native(paths, *a) if comes == "the disk answers" else (0, [4] * len(paths))

    monkeypatch.setattr(b.l3.nat, "restore_pages", slow)
    go_on, asked = b.l3._go_on, []
    monkeypatch.setattr(b.l3, "_go_on", lambda rj: (go_on(rj), asked.append(1)))
    reads = threading.Thread(target=b.l3._run_restore, args=(rj,), daemon=True)
    reads.start()
    assert at_it.wait(60)
    for _ in range(60_000):                                                        # (it waits for the first batch now, and does not look whether somebody waits for it before that has come)
        if len(asked) == 2:
            break
        time.sleep(0.001)
    assert len(asked) == 2
    b.service()
    assert b.l3.held_since
    e0 = L3.hold_epoch()
    if why == "its time is up":
        b.now += 60
    else:                                                                          # (``Scheduler._abort_request_now`` takes him out of the queue, that is all)
        b.sched.waiting_queue = []
        b.l3.restore_q.extend(["somebody else's"] * ("somebody else" in why))
    b.service()                                                                    # (nobody asks for the request while nothing has changed: that is a change)
    assert L3.hold_epoch() == e0 + 1 and not b.l3.held_since and not L3.holds(req)
    b.service()
    assert b.out() == (205, 1) and not b.l3.stats["restore_let_go"], "the read thread is at it: its rows are not given back"
    if why == "its time is up":
        b.seat(req)
    others = b.server.allocator.alloc(b.server.allocator.available_size())         # the request itself and everybody else who wants one: nothing is left
    assert len(others) == len(b.free[0]) - 205 and b.server.allocator.alloc(1) is None
    was = b.rows(others, mark=0xA5).clone()
    answers.set()
    reads.join(60)
    assert not reads.is_alive()
    failed = int(comes != "the disk answers")
    came = why == "its client hangs up" and not failed                             # (he may ask again at once)
    b.service(failed)
    assert torch.equal(b.rows(others), was), "it has written into rows of somebody else"
    free = b.room()[0]
    assert len(free) == 205 * (not came) and set(free) | set(others.tolist()) <= set(b.free[0]) and not set(free) & set(others.tolist()), "every row has one owner: the restore's are back, or the tree's"
    assert b.room()[1] >= b.free[1] - 3 and b.out() == (0, 0) and not b.l3.hold_locks
    assert b.l3.stats["restore_let_go"] == int(not failed and not came) and (came or rj.bytes <= 4 * b.l3.geo.page_file), "it ends behind the batch it was at"
    assert not failed or "page read status [4]" in _said(caplog, "RESTORE")[-1], "a disk that is ill is said to be, whoever waits for it"
    assert b.l3.stats["restores_done"] == int(came)


@pytest.mark.parametrize("when", ["nobody has begun to read", "it has come"])
def test_what_is_for_a_client_who_hangs_up_is_locked_for_nobody(monkeypatch, tmp_path, when):
    """He is taken out of the scheduler's queue while he waits, and nobody tells the tier. What had come for him was locked for two minutes, and a long prompt that needed those rows stood before them."""
    b = _Back(monkeypatch, tmp_path)
    req = b.arrives("b")
    b.sched.waiting_queue = [req]
    b.service()
    if when == "it has come":
        b.l3._run_restore(b.l3.restore_q.popleft())
        b.service(), b.service()
        assert b.l3.stats["restores_done"] == 1 and [rj.req for rj in b.l3.hold_locks] == [req], "it stays until he has his seat"
    b.sched.waiting_queue = [Req(rid="another", origin_input_text="", origin_input_ids=array("q", [1, 2, 3]), sampling_params=SamplingParams(temperature=0, max_new_tokens=8))]
    b.service()
    assert not b.l3.held_since and not b.l3.hold_locks and not b.l3.restores and not b.l3.restore_q
    assert not any(n.component_data[ComponentType.MAMBA].lock_ref for _d, n in _state_nodes(b.server))
    if when == "it has come":                                                      # (it is there like any other conversation, for whoever comes back to it)
        assert not b.l3.stats["restore_let_go"] and len(b.server.req("back", b.text).prefix_indices) == 205
    else:
        assert b.l3.stats["restore_let_go"] == 1 and b.room()[0] == b.free[0]
    b.service()
    assert not b.l3.stood and not b.l3.left


@pytest.mark.parametrize("when", ["while it is read", "when it has come"])
def test_who_hangs_up_and_asks_again_finds_what_was_read_for_him(monkeypatch, tmp_path, when):
    """He stops the answer before it has begun and says it better: the conversation is the same up to there."""
    b = _Back(monkeypatch, tmp_path)
    req = b.arrives("b")
    b.sched.waiting_queue = [req]
    b.service()
    rj = b.l3.restore_q.popleft()                                                  # (the read thread has it)
    b.sched.waiting_queue = []
    b.service()
    assert b.out() == (205, 1) and not b.l3.held_since
    again = b.arrives("again") if when == "while it is read" else None
    b.sched.waiting_queue = [r for r in (again,) if r is not None]
    b.service()
    assert b.l3.stats["restore_waits"] == int(again is not None) and not b.l3.restore_q, "one read is enough"
    b.l3.restore_q.extend(["somebody else's"] * (again is not None))               # (it goes on then, whoever else waits for the disk)
    b.l3._run_restore(rj)
    b.l3.restore_q.clear()
    b.service()
    assert b.l3.stats["restores_done"] == 1 and not b.l3.stats["restore_let_go"] and not b.l3.hold_locks
    again = again or b.arrives("again")
    assert not L3.holds(again)
    found = b.seat(again)
    assert len(found.prefix_indices) == 205
    _check_rows(b.server, found, b.text, 205)


@pytest.mark.parametrize("when", ["nobody has begun to read", "it has come"])
def test_who_steps_aside_for_one_plan_has_not_left(monkeypatch, tmp_path, when):
    """An image that is still to be encoded, everybody who came behind one that has waited long, the second of two twins: they are out of the queue while a plan is made, and the tier is asked in the middle of that."""
    b = _Back(monkeypatch, tmp_path)
    req = b.arrives("b")
    b.sched.waiting_queue = [req]
    b.service()
    if when == "it has come":
        b.l3._run_restore(b.l3.restore_q.popleft())
        b.service()
    b.sched.waiting_queue, b.sched._pdflip_vision_parked_reqs = [], [req]
    b.service()
    assert L3.holds(req) == (when != "it has come") == bool(b.l3.restore_q) and bool(b.l3.hold_locks) == (when == "it has come")
    assert not b.l3.left and not b.l3.stats["restore_let_go"]
    b.sched._pdflip_vision_parked_reqs = []                                        # (and hangs up)
    b.service()
    assert not b.l3.held_since and not b.l3.hold_locks and not b.l3.restore_q and not b.l3.restores


def test_who_gets_his_seat_has_not_left(monkeypatch, tmp_path):
    """Whoever is admitted is taken out of the queue as well."""
    b = _Back(monkeypatch, tmp_path)
    req = b.arrives("b")
    b.sched.waiting_queue = [req]
    b.service()
    b.l3._run_restore(b.l3.restore_q.popleft())
    b.service()
    assert len(b.seat(req).prefix_indices) == 205
    b.sched.waiting_queue = []
    b.service()
    assert b.l3.stats["restores_done"] == 1 and not b.l3.hold_locks and not b.l3.left and not b.l3.stats["restore_let_go"]


def test_an_error_in_the_batch_behind_the_last_one_is_counted(monkeypatch, tmp_path, caplog):
    """The read ends because nobody waits for it, and the disk has not given what was asked for meanwhile: that is said, or a disk that is ill looks well."""
    b = _Back(monkeypatch, tmp_path)
    b.l3.batch_pages = 4
    req = b.arrives("b")
    b.service()
    rj, native, index_rows, n = b.l3.restore_q.popleft(), b.l3.nat.restore_pages, b.l3._h2d_idx, []

    def ill(paths, *a):
        n.append(1)
        return native(paths, *a) if len(n) == 1 else (0, [4] * len(paths))

    def seated(*a):                                                                # (by the read thread itself, between the first pages and its next look whether anybody waits: the second ones are on their way)
        index_rows(*a)
        if getattr(req, "req_pool_idx", None) is None:
            b.seat(req)                                                            # (computed from here on)

    monkeypatch.setattr(b.l3.nat, "restore_pages", ill)
    monkeypatch.setattr(b.l3, "_h2d_idx", seated)
    b.l3._run_restore(rj)
    b.service()
    assert len(n) == 2 and rj.let_go and b.l3.stats["restore_let_go"] == 1 and b.l3.stats["read_error"] == 1 and "page read status [4]" in _said(caplog, "READ")[0]
    assert b.room()[0] == b.free[0]


def test_what_is_ready_before_the_request_has_its_seat_is_taken(monkeypatch, tmp_path):
    """The time is up, but there is no room for the request yet: what comes until then saves it the computing."""
    b = _Back(monkeypatch, tmp_path)
    req = b.arrives("b")
    b.service()
    rj = b.l3.restore_q.popleft()                                                  # the read thread has it
    b.now += 60
    assert not L3.holds(req)
    b.l3._run_restore(rj)
    b.service()
    assert b.l3.stats["restores_done"] == 1 and req._l3d_restored == 205 and len(b.seat(req).prefix_indices) == 205
    _check_rows(b.server, b.server.req("same", b.text), b.text, 205)


def test_a_read_goes_on_for_somebody_else_who_waits_for_the_same(monkeypatch, tmp_path):
    b = _Back(monkeypatch, tmp_path)
    first = b.arrives("b")
    b.service()
    rj = b.l3.restore_q.popleft()
    b.now += 1.5
    second = b.arrives("c")
    b.service()
    assert b.l3.stats["restore_waits"] == 1 and L3.holds(second)
    b.now += 1.0
    assert not L3.holds(first) and L3.holds(second)
    b.seat(first)
    assert not b.l3._unwanted(rj)
    b.l3._run_restore(rj)
    b.service()
    assert rj.ok and b.l3.stats["restores_done"] == 1 and not L3.holds(second) and not b.l3.waiters
    assert first._l3d_restored == 0 and not getattr(first, "_l3d_depth", 0)          # it is computed: nothing of its prompt came from the disk
    assert len(b.seat(second).prefix_indices) == 205


def test_a_request_that_ends_leaves_its_read_to_the_one_who_waits_for_the_same(monkeypatch, tmp_path):
    b = _Back(monkeypatch, tmp_path)
    first = b.arrives("b")
    b.service()
    second = b.arrives("c")
    b.service()
    first.to_finish = True                                                         # (whoever asked has hung up)
    b.l3._run_restore(b.l3.restore_q.popleft())
    b.service()
    assert b.l3.stats["restores_done"] == 1 and not L3.holds(second) and len(b.seat(second).prefix_indices) == 205


def test_a_read_does_not_go_on_for_somebody_who_has_stopped_waiting(monkeypatch, tmp_path):
    b = _Back(monkeypatch, tmp_path)
    first = b.arrives("b")
    b.service()
    b.arrives("c")
    b.service()
    rj = b.l3.restore_q[0]
    b.now += 60
    b.service()                                                                    # both of them are computed: the second one's time was up as well, whichever is looked at first
    assert not b.l3.held_since and b.l3._unwanted(rj) == ""                         # (neither has its seat yet)
    b.seat(first)
    b.l3.restore_q.clear()
    b.l3._run_restore(rj)
    b.service()
    assert rj.let_go and not b.l3.waiters and not b.l3.restores and b.out() == (0, 0) and b.room()[0] == b.free[0]


def test_an_answer_that_comes_when_the_time_is_up_plans_nothing(monkeypatch, tmp_path):
    b = _Back(monkeypatch, tmp_path)
    with b.l3.store.lock:                                                          # the write thread is at the store: the lookup thread has to ask
        req = b.arrives("b")
    assert L3.holds(req)
    b.now += 3
    assert not L3.holds(req)
    b.l3._run_lookup(b.l3.lookup_q.popleft())
    b.service()
    assert b.room() == b.free and not b.l3.stats["restores_planned"] and not b.l3.lookups and not b.l3.restores and not b.l3.held_since


def test_nobody_waits_for_a_disk_that_does_not_answer(monkeypatch, tmp_path):
    """Each prompt would wait its time for nothing as long as that lasts."""
    b = _Back(monkeypatch, tmp_path)
    for rid, since, held in (("r0", None, True), ("r1", b.now - 2.0, True), ("r2", b.now - 3.0, False)):          # the read thread is at nothing, at a step for two seconds, for three
        b.l3.t_step = since
        assert L3.holds(b.arrives(rid)) == held and b.l3.stats["arrival_reader_stands"] == int(not held), rid


def test_the_server_is_not_idle_while_a_conversation_is_on_its_way_back(monkeypatch, tmp_path):
    """Its request has been computed and answered, the disk has not answered yet. Who resets the tree then (a flush, free lists made anew) waits for the read thread's step, that one waits for the disk, and the whole
    server stands. Now it is not idle, by name, and a flush comes behind the read."""
    from flliper.srt.managers.io_struct import FlushCacheReqInput
    from flliper.srt.managers.scheduler import DisaggregationMode, Scheduler
    from flliper.srt.managers.scheduler_components.flush_wrapper import SchedulerFlushWrapper

    b, flushed, told = _Back(monkeypatch, tmp_path), [], []
    s = types.SimpleNamespace(
        running_batch=types.SimpleNamespace(is_empty=lambda: True), waiting_queue=[], last_batch=None, enable_overlap=False, result_queue=[], chunked_req=None, anchor_tails=[], kv_session_offload=None,
        dllm_manager=types.SimpleNamespace(any_staging_reqs=lambda: False), grammar_manager=types.SimpleNamespace(grammar_queue=[]), disaggregation_mode=DisaggregationMode.NULL, enable_hisparse=False,
        enable_hierarchical_cache=False, _pp_microbatches_drained=lambda: True)
    flush = SchedulerFlushWrapper(flush_cache=lambda **_k: flushed.append(1) or True, is_fully_idle=lambda: Scheduler.is_fully_idle(s),
                                  ipc_channels=types.SimpleNamespace(send_to_tokenizer=types.SimpleNamespace(send_output=lambda out, _req: told.append(out.success))))
    assert Scheduler.is_fully_idle(s) and Scheduler.idle_blockers(s) == []
    req = b.arrives("b")
    b.service()
    rj = b.l3.restore_q.popleft()                                                  # the read thread has it
    b.now += 60
    b.service()
    b.seat(req)                                                                    # computed, and answered
    assert not Scheduler.is_fully_idle(s) and Scheduler.idle_blockers(s) == ["l3d_restore(1)"] and Scheduler.is_fully_idle(s, for_health_check=True)
    assert flush.handle(FlushCacheReqInput(timeout_s=60.0)) is None and not flushed
    flush.check_pending()
    assert not flushed and not told
    b.l3._run_restore(rj)                                                          # the disk has answered
    b.service()
    assert Scheduler.is_fully_idle(s) and Scheduler.idle_blockers(s) == []
    flush.check_pending()
    assert flushed == [1] and told == [True]


def test_a_miss_at_the_arrival_holds_nothing(monkeypatch, tmp_path):
    """With the store ready the
    disk is asked at the arrival: a miss never holds the request (the admission of the same pass takes it)."""
    root = tmp_path / "l3" / "nc-direct"
    (tmp_path / "l3").mkdir()
    s1 = _Server(monkeypatch, root)
    req = Req(rid="q", origin_input_text="", origin_input_ids=array("q", list(range(5000, 5100))),
              sampling_params=SamplingParams(temperature=0, max_new_tokens=8))
    req.extra_key = None
    e0 = L3.hold_epoch()
    s1.l3.on_arrival(req)
    assert not L3.holds(req) and not s1.l3.lookup_q and not s1.l3.done_q and L3.hold_epoch() == e0
    assert s1.l3.stats["lookups"] == 1 and s1.l3.stats["lookup_miss_now"] == 1


def test_the_page_hash_is_loaded_before_the_store_is_open(monkeypatch, tmp_path):
    """A process loads the extension that hashes pages at its first use, or builds it where it is new: some seconds, half a minute on a machine with other work, and the first request waited for that compiler. Now
    the write thread sees to it, and nobody asks a store that is not open yet."""
    from flliper.srt.mem_cache.cpp_utils import native_hash

    (tmp_path / "l3").mkdir()
    l3, seen = _Server(monkeypatch, tmp_path / "l3" / "nc-direct").l3, []
    l3.store.ready.clear()
    l3.state = "starting"
    monkeypatch.setattr(native_hash, "prewarm_native_hash", lambda site: seen.append((site, l3.store.ready.is_set())))
    l3._l3wb_stop.set()                                                            # (it opens the store and ends)
    l3._write_loop(l3.ident)
    assert seen == [("formhp_l3d", False)] and l3.store.ready.is_set() and l3.done_q[-1] == ("ready",)


def test_a_busy_store_lock_defers_the_lookup_instead_of_waiting(monkeypatch, tmp_path):
    """The scheduler thread never waits for the write thread: the store's lock busy at the arrival -> the lookup thread's way."""
    root = tmp_path / "l3" / "nc-direct"
    (tmp_path / "l3").mkdir()
    _s1, prompt, out, _states = _session(monkeypatch, root)
    s2 = _Server(monkeypatch, root)
    nxt = list(prompt) + list(out) + [7001 + i for i in range(40)]
    req = Req(rid="b", origin_input_text="", origin_input_ids=array("q", nxt), sampling_params=SamplingParams(temperature=0, max_new_tokens=8))
    req.extra_key = None
    with s2.l3.store.lock:                    # the write thread notes a page batch right now
        s2.l3.on_arrival(req)
    assert L3.holds(req) and len(s2.l3.lookup_q) == 1 and s2.l3.stats["lookup_deferred"] == 1
    s2.l3._run_lookup(s2.l3.lookup_q.popleft())
    assert s2.l3.lookups["b"].answer is not None


def test_the_switch_file_sets_the_l3d_runtime_switches(monkeypatch, tmp_path):
    from flliper.srt import formhp_pf2b_switches as sw

    f = tmp_path / "switches.json"
    f.write_text(json.dumps({"label": "ab", "FLLIPER_FORMHP_L3D_PERSIST": "0", "FLLIPER_FORMHP_L3D_RESTORE": "0",
                             "FLLIPER_OTHER": "1"}))
    monkeypatch.setenv(sw.FILE_ENV, str(f))
    monkeypatch.delenv("FLLIPER_FORMHP_L3D_PERSIST", raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_L3D_RESTORE", raising=False)
    sw._ST.update(sig=None, boot={}, set={})
    try:
        changed = sw.apply("test")
        assert changed.get("FLLIPER_FORMHP_L3D_PERSIST") == "0" and not L3.persist_on() and not L3.restore_on()
        assert "FLLIPER_OTHER" not in changed and "FLLIPER_OTHER" not in os.environ
        f.write_text(json.dumps({"label": "back"}))
        os.utime(f, (1, 1))
        sw.apply("test")
        assert L3.persist_on() and L3.restore_on()
    finally:
        for k in ("FLLIPER_FORMHP_L3D_PERSIST", "FLLIPER_FORMHP_L3D_RESTORE"):
            os.environ.pop(k, None)
        sw._ST.update(sig=None, boot={}, set={})


# ------------------------------------------------------------------------------------------------------------- the native helper
def test_native_crc32c_index_census_and_files(tmp_path):
    lib = nat.lib()
    assert lib is not None, nat.failure()
    buf = ctypes.create_string_buffer(b"123456789", 9)
    assert nat.crc32c(ctypes.addressof(buf), 9) == 0xE3069283          # the Castagnoli check value (RFC 3720)
    idx = nat.KeyIndex(1024)
    keys = [0, 1, 2, (1 << 64) - 1, 12345678901234567]
    assert idx.put(keys, [4096] * 5, [10, 20, 30, 40, 50]) == 4       # key 0 is stored as key 1: one entry for both
    assert idx.has([1, 2, 3]) == [1, 1, 0] and idx.run([1, 2, 3, 0]) == 2
    assert [k for k, _m in idx.oldest(2)] == [1, 2]
    assert idx.set([2, 12345678901234567], [100, 45], forward=True) == 1 and dict(idx.oldest(9))[2] == 100 and dict(idx.oldest(9))[12345678901234567] == 50
    assert idx.delete([2]) == 1 and idx.has([2, (1 << 64) - 1]) == [0, 1] and idx.count() == 3
    d = tmp_path / "kv" / "ab"
    d.mkdir(parents=True)
    (d / ("ab" + "0" * 14 + ".p")).write_bytes(b"x" * 8192)
    (d / ("ab" + "0" * 13 + "1.p.part")).write_bytes(b"y")
    (d / "not-a-page.p").write_bytes(b"z")
    idx2 = nat.KeyIndex(1024)
    n, parts = idx2.census(str(tmp_path / "kv"), ".p")
    assert (n, parts) == (1, 1) and idx2.has([int("ab" + "0" * 14, 16)]) == [1] and idx2.bytes() == 8192
    import mmap

    mm = mmap.mmap(-1, 8192)
    addr = ctypes.addressof(ctypes.c_char.from_buffer(mm))
    mm[:4] = b"abcd"
    final = str(tmp_path / "w" / "x" / "f.bin")
    st, _dr = nat.write_files([final], [final + ".part"], [addr], [8192])
    assert st == [0] and os.path.getsize(final) == 8192 and not os.path.exists(final + ".part")
    st, _dr = nat.write_files([final], [final + ".part"], [addr], [8192])
    assert st == [2]                                                  # content-addressed: never written twice
    mm2 = mmap.mmap(-1, 8192)
    addr2 = ctypes.addressof(ctypes.c_char.from_buffer(mm2))
    st, _dr = nat.read_files([final, final + ".nope"], [addr2, addr2], [8192, 8192], 2)
    assert st == [0, 1] and mm2[:4] == b"abcd"


# ------------------------------------------------------------------------------------------------------------- eviction / wiring
def test_a_prefix_the_card_evicted_comes_back_from_the_disk_in_the_same_boot(monkeypatch, tmp_path):
    """The acceptance case "Präfix nach Verdrängung": the tree gave the session's rows and states away, its next turn reads them back."""
    from flliper.srt.mem_cache.base_prefix_cache import EvictParams

    root = tmp_path / "l3" / "nc-direct"
    (tmp_path / "l3").mkdir()
    s1, prompt, out, states = _session(monkeypatch, root)
    s1.cache.evict(EvictParams(num_tokens=1 << 20, mamba_num=1 << 10))
    assert not s1.path_states()
    nxt = list(prompt) + list(out) + [7001 + i for i in range(40)]
    _req, lk, rj = s1.arrive_and_restore("b-arrive", nxt)
    assert lk.answer is not None and rj is not None and rj.ok, rj and rj.why
    assert rj.m == 0 and rj.d == max(states)
    r2 = s1.req("b", nxt)
    assert len(r2.prefix_indices) == rj.d
    _check_rows(s1, r2, nxt, rj.d)


def test_the_hooks_sit_where_the_design_puts_them():
    """The four call sites: the finish hook AFTER the per-path cap (only what the tree keeps), the arrival in the queue intake, the hold in
    the admission loop, the service where every iteration of the Form B host passes."""
    import inspect

    from flliper.srt.managers.scheduler import Scheduler

    fin = inspect.getsource(urc.UnifiedRadixCache.cache_finished_req)
    assert "_formhp_l3d.on_finished(self, req, _l3d_key)" in fin
    assert fin.index("self._pdflip_cap_retry_busy()") < fin.index("_formhp_l3d.on_finished(self, req, _l3d_key)")
    assert "_formhp_l3d.on_arrival(req)" in inspect.getsource(Scheduler._add_request_to_queue)
    svc = inspect.getsource(Scheduler._hicache_iteration_service)
    assert "_formhp_l3d.service(self)" in svc
    assert svc.index("_formhp_l3d.service(self)") < svc.index("if self.enable_hierarchical_cache")
    adm = inspect.getsource(Scheduler._get_new_batch_prefill_raw)
    assert '_note_skip("l3d_restore", req.rid)' in adm
    plan = inspect.getsource(Scheduler.get_new_batch_prefill)
    assert plan.index("self._pdflip_vision_parked_reqs = [") < plan.index("self._get_new_batch_prefill_raw("), "who steps aside for this plan still waits (FORMHP-L3D: _who_has_left)"


# ------------------------------------------------------------------------------------------------------------- a reset of the tree
def _counters_sane(cache):
    for d in (getattr(cache, "component_evictable_size_", {}), getattr(cache, "component_protected_size_", {})):
        vals = d.values() if hasattr(d, "values") else d
        assert all(int(v) >= 0 for v in vals), dict(d) if hasattr(d, "items") else list(d)


def test_a_reset_of_the_tree_voids_a_queued_persist_and_its_locks(monkeypatch, tmp_path):
    """A flush / the VRAM dial's shrink resets the tree while a turn waits for its persist: the job never reads the (given away) rows, its
    locks are not decremented on the dead tree -- the new tree's accounting stays whole."""
    root = tmp_path / "l3" / "nc-direct"
    (tmp_path / "l3").mkdir()
    s1 = _Server(monkeypatch, root)
    prompt = [1000 + (i * 37) % 911 for i in range(200)]
    _turn(s1, "a", prompt, [9001, 9002], ((64, 64), (200, 192)))
    n = len(s1.l3.persist_q)
    assert n >= 1
    s1.cache.reset()
    assert s1.l3.gen == 1
    s1.drain_persist()
    assert s1.l3.stats["persist_void"] == n and s1.l3.stats["pages_written"] == 0
    _counters_sane(s1.cache)
    assert not list((root / "kv").rglob("*" + L3.PAGE_EXT))


def test_mutant_unlocking_on_the_dead_tree_breaks_the_accounting(monkeypatch, tmp_path):
    root = tmp_path / "l3" / "nc-direct"
    (tmp_path / "l3").mkdir()
    s1 = _Server(monkeypatch, root)
    prompt = [1000 + (i * 37) % 911 for i in range(200)]
    _turn(s1, "a", prompt, [9001, 9002], ((64, 64), (200, 192)))
    job = s1.l3.persist_q.popleft()
    s1.cache.reset()
    job.gen = s1.l3.gen                       # the mutant: the job believes its locks are of the new tree
    s1.l3._post_gathered(job)
    s1.l3.service(s1.sched)
    # caught either way: the dead tree's unlock breaks on its detached chain (the tree's own guard, named unlock_error) or drives the new
    # tree's counters negative
    broke = s1.l3.stats["unlock_error"] >= 1
    try:
        _counters_sane(s1.cache)
        insane = False
    except AssertionError:
        insane = True
    assert broke or insane


def test_a_reset_of_the_tree_voids_a_restore_in_flight(monkeypatch, tmp_path):
    root = tmp_path / "l3" / "nc-direct"
    (tmp_path / "l3").mkdir()
    _s1, prompt, out, _states = _session(monkeypatch, root)
    s2 = _Server(monkeypatch, root)
    nxt = list(prompt) + list(out) + [7001 + i for i in range(40)]
    req = Req(rid="b-arrive", origin_input_text="", origin_input_ids=array("q", nxt),
              sampling_params=SamplingParams(temperature=0, max_new_tokens=8))
    req.extra_key = None
    s2.l3.on_arrival(req)
    if s2.l3.lookup_q:
        s2.l3._run_lookup(s2.l3.lookup_q.popleft())
    s2.l3.service(s2.sched)                   # planned: rows + a state id taken, the read queued
    rj = s2.l3.restore_q.popleft()
    s2.cache.reset()                          # ... and the tree is reset before the read thread runs
    with pytest.raises(L3._Void):
        s2.l3._restore(rj)
    rj.ok, rj.why = False, "the tree was reset"
    s2.l3.done_q.append(rj)
    s2.l3.service(s2.sched)
    assert s2.l3.stats["restore_void"] == 1 and not s2.l3.holds(req) and not s2.path_states()
    assert not any(any(x for _l, x in [(lay, xs)] if xs) for lay, xs in s2.kv.full_kv_pool.invalidated)
    _counters_sane(s2.cache)



# ------------------------------------------------------------------------------------------------------------- V2 / the faster restore / MIN
def _state_files(root):
    out = {}
    for nm in os.listdir(root / "st"):
        if nm.endswith(L3.STATE_EXT):
            fh, tail, _sk = nm[:-len(L3.STATE_EXT)].split("_")
            out.setdefault(fh, set()).add(int(tail))
    return out


def test_v2_chunk_anchors_reach_the_disk_before_the_cap_takes_them(monkeypatch, tmp_path):
    """V2 (main G3): the chunk anchors at 64 / 128 are taken by the per-path cap before the turn ends (V1 never saw them); filed to the disk
    at their chunk, a later prompt that parts from the session after 140 tokens resumes at 128 from the disk -- and the tree keeps exactly
    the anchors it keeps without L3D (the cap takes what it skipped under L3D's lock once the lock is gone)."""
    root = tmp_path / "l3" / "nc-direct"
    (tmp_path / "l3").mkdir()
    s1 = _Server(monkeypatch, root)
    prompt = [1000 + (i * 37) % 911 for i in range(200)]
    r = s1.req("a", prompt)
    for end, track in ((64, 64), (130, 128), (200, 192)):
        s1.chunk(r, end, track)
        s1.write_states()
        s1.drain_persist()                    # each chunk's anchor: gathered while it still is the cap's tail
    s1.finish(r, prompt, [9001, 9002, 9003], track=202)
    s1.write_states()
    s1.drain_persist()
    assert s1.l3.stats["persist_chunk"] == 3 and s1.l3.stats["persist_end"] == 1
    assert [d for d, _sid in s1.path_states()] == [192, 202], s1.path_states()      # the tree's own choice, unchanged
    files = _state_files(root)
    assert sum(len(t) for t in files.values()) == 4, files      # 64 / 128 / 192 (tail 0 on the page raster) + the turn end 202 (tail 10)
    assert set().union(*files.values()) == {0, 10}
    s2 = _Server(monkeypatch, root)
    other = prompt[:140] + [6000 + i for i in range(60)]
    _req2, lk, rj = s2.arrive_and_restore("b", other)
    assert lk.answer is not None and rj is not None and rj.ok and rj.d == 128, (lk.answer, rj and (rj.d, rj.why))
    r2 = s2.req("b2", other)
    assert len(r2.prefix_indices) == 128
    _check_rows(s2, r2, other, 128)


def test_v2_mutant_without_the_chunk_hook_the_parted_prompt_finds_nothing(monkeypatch, tmp_path):
    root = tmp_path / "l3" / "nc-direct"
    (tmp_path / "l3").mkdir()
    monkeypatch.setattr(L3.L3D, "on_unfinished", lambda self, tree, req, key: None)     # the mutant: V1 only
    s1 = _Server(monkeypatch, root)
    prompt = [1000 + (i * 37) % 911 for i in range(200)]
    r = s1.req("a", prompt)
    for end, track in ((64, 64), (130, 128), (200, 192)):
        s1.chunk(r, end, track)
    s1.finish(r, prompt, [9001, 9002, 9003], track=202)
    s1.write_states()
    s1.drain_persist()
    s2 = _Server(monkeypatch, root)
    other = prompt[:140] + [6000 + i for i in range(60)]
    _req2, lk, rj = s2.arrive_and_restore("b", other)
    assert rj is None                         # 64 / 128 were never filed to the disk: no state on the shared run


def test_the_double_buffered_restore_in_small_batches_is_byte_exact_and_timed(monkeypatch, tmp_path):
    """Basalt's mechanism (read + check + copy per page in the readers, one call per batch) in 4 batches, the index rows of batch k moved
    while the readers fill batch k+1's staging: every row and index key back byte for byte, every link timed."""
    root = tmp_path / "l3" / "nc-direct"
    (tmp_path / "l3").mkdir()
    _s1, prompt, out, states = _session(monkeypatch, root)
    s2 = _Server(monkeypatch, root)
    s2.l3.batch_pages = 3                     # 12 pages: 4 batches, each read into the other buffer while the one before is scattered
    nxt = list(prompt) + list(out) + [7001 + i for i in range(40)]
    _req, _lk, rj = s2.arrive_and_restore("b-arrive", nxt)
    assert rj is not None and rj.ok, rj and rj.why
    r2 = s2.req("b", nxt)
    assert len(r2.prefix_indices) == rj.d
    _check_rows(s2, r2, nxt, rj.d)
    for k in ("events", "slots", "pages", "read_wait", "h2d", "state_io", "state_check", "scatter", "ssm", "conv"):
        assert k in rj.tm, (k, dict(rj.tm))
    assert getattr(s2.kv.full_kv_pool, "multi", 0) == 5      # 4 page batches + the state's tail: one call for all layers each
    assert len(s2.l3.touch_q) == 1             # the files' recency goes to the write thread, not the restore's path
    s2.l3._run_touches()
    assert not s2.l3.touch_q


def test_the_minute_line_names_the_restores_hold(monkeypatch, tmp_path, caplog):
    import logging

    root = tmp_path / "l3" / "nc-direct"
    (tmp_path / "l3").mkdir()
    _s1, prompt, out, _states = _session(monkeypatch, root)
    s2 = _Server(monkeypatch, root)
    nxt = list(prompt) + list(out) + [7001 + i for i in range(40)]
    with caplog.at_level(logging.INFO, logger=L3.__name__):
        s2.arrive_and_restore("b-arrive", nxt)
        s2.l3._min_line(s2.l3.t_min + 61.0)
    restore = [r.getMessage() for r in caplog.records if "FORMHP-L3D RESTORE" in r.getMessage()]
    mins = [r.getMessage() for r in caplog.records if "FORMHP-L3D MIN" in r.getMessage()]
    assert restore and " hold=" in restore[-1] and "ms per link:" in restore[-1] and "pages=" in restore[-1] and "h2d=" in restore[-1]
    assert mins and "restore_hold_ms n/p50/max=1/" in mins[-1] and "hold_ms p50/p90/max=" in mins[-1]
    assert "(end/chunk/turn " in mins[-1]



def test_the_readers_check_every_page_and_a_failure_stops_the_batch(monkeypatch, tmp_path):
    """l3d_restore_pages_mt (Basalt's read_parts for page files): a page with a foreign key or a flipped payload byte fails the batch
    (status 5 / 6, the restore named), the other readers stop taking pages; a row id below 0 is refused before anything is read."""
    from flliper.srt.mem_cache.storage.file import l3d_native as nat

    root = tmp_path / "l3" / "nc-direct"
    (tmp_path / "l3").mkdir()
    _s1, prompt, out, _states = _session(monkeypatch, root)
    s2 = _Server(monkeypatch, root)
    g, st = s2.l3.geo, s2.l3.store
    hexes = L3.page_hexes(array("q", prompt), 12, P, None)
    keys = b"".join(bytes.fromhex(h) for h in hexes)
    paths = [st.page_path(h) for h in hexes]
    rows = np.arange(12 * P, dtype=np.int64) + 100
    stage = torch.zeros(g.L * 12 * P * g.row_idx, dtype=torch.uint8)

    def run(paths_, keys_, rows_):
        return nat.restore_pages(paths_, g.page_file, keys_, P, g.L, g.row_kv, g.row_idx, g.page_payload, L3.PAGE_HDR, [0] * 12, [P] * 12,
                                 [i * P for i in range(12)], int(rows_.ctypes.data), s2.l3.kbase, s2.l3.vbase, int(stage.data_ptr()),
                                 12 * P, 4)

    rc, stv = run(paths, keys, rows)
    assert rc == 12 and stv == [0] * 12
    for layer, s in enumerate(s2.kv.full_kv_pool.layer_streams):                # the readers copied every row where the ids say
        for pos in (0, 17, 12 * P - 1):
            assert bytes(s.host_k[int(rows[pos])].numpy()) == bytes(_pattern(layer, pos, prompt[pos], 0, ROW_KV))
            assert bytes(stage[(layer * 12 * P + pos) * ROW_IDX:(layer * 12 * P + pos + 1) * ROW_IDX].numpy()) == \
                bytes(_pattern(layer, pos, prompt[pos], 2, ROW_IDX))
    rc, stv = run(paths, keys[:32 * 5] + bytes(32) + keys[32 * 6:], rows)        # page 5 under a foreign key
    assert rc < 12 and stv[5] == 5
    with open(paths[7], "r+b") as fh:                                           # page 7's payload: one byte flipped
        fh.seek(L3.PAGE_HDR + 100)
        b = fh.read(1)
        fh.seek(L3.PAGE_HDR + 100)
        fh.write(bytes([b[0] ^ 0xFF]))
    rc, stv = run(paths, keys, rows)
    assert rc < 12 and stv[7] == 6
    bad = rows.copy()
    bad[30] = -1
    rc, stv = run(paths, keys, bad)
    assert rc == -2 and set(stv) == {7}


def test_a_reset_waits_for_the_readers_batch_and_voids_the_next(monkeypatch, tmp_path):
    """The steps share the gate (the readers' batch beside the index rows), a reset of the tree takes it alone: it waits for a step in
    flight, and a step after it is void."""
    import threading as _th
    import time as _t

    root = tmp_path / "l3" / "nc-direct"
    (tmp_path / "l3").mkdir()
    s1 = _Server(monkeypatch, root)
    l3 = s1.l3
    entered, release, order = _th.Event(), _th.Event(), []

    def a_step():
        with l3._step(l3.gen, "readers"):
            entered.set()
            release.wait(5)
            order.append("step done")

    def b_step():
        with l3._step(l3.gen, "index rows"):          # a second step at the same time: shared, not serialised
            order.append("second step")

    t1 = _th.Thread(target=a_step)
    t1.start()
    assert entered.wait(5)
    b_step()
    assert order == ["second step"]
    t2 = _th.Thread(target=lambda: (s1.cache.reset(), order.append("reset")))
    t2.start()
    _t.sleep(0.2)
    assert "reset" not in order                    # the reset waits for the step in flight
    release.set()
    t1.join(5)
    t2.join(5)
    assert order == ["second step", "step done", "reset"]
    with pytest.raises(L3._Void):
        with l3._step(l3.gen - 1, "after"):
            pass



# ------------------------------------------------------------------------------------------------------------- the index rows in one launch
def _interpreted_idx_kernel():
    from triton.runtime.interpreter import InterpretedFunction

    from flliper.srt import formhp_l3d_kernels as K

    return InterpretedFunction(K.l3d_idx_rows.fn)


def test_the_one_launch_index_copy_writes_every_layers_rows():
    """formhp_l3d_kernels.l3d_idx_rows (Triton, run here by its interpreter on host memory): row j of layer l of the layer-major staging
    lands in layer l's buffer at row ids[j] -- 132-byte rows (not a power of two), rows out of order, every other row untouched."""
    k = _interpreted_idx_kernel()
    L_, n, row = 3, 5, 132
    dst = [torch.zeros(40, row, dtype=torch.uint8) for _ in range(L_)]
    src = torch.randint(0, 255, (L_, n, row), dtype=torch.uint8, generator=torch.Generator().manual_seed(4))
    ids = torch.tensor([7, 3, 30, 0, 12], dtype=torch.int64)
    tab = torch.tensor([d.data_ptr() for d in dst], dtype=torch.int64)
    k[(n, L_)](src.reshape(-1), tab, ids, n, ROW=row, BLOCK=256)
    for lay in range(L_):
        for j in range(n):
            assert torch.equal(dst[lay][int(ids[j])], src[lay, j]), (lay, j)
        rest = [r for r in range(40) if r not in set(ids.tolist())]
        assert int(dst[lay][rest].sum()) == 0


def test_a_restore_moves_the_index_rows_in_one_launch_per_batch(monkeypatch, tmp_path):
    """The restore with the one-launch copy (the interpreted kernel on the harness; on the card the compiled one): every index key back
    byte for byte, one launch per batch instead of one copy per layer. Mutant: the pointer table names the layers in the wrong order --
    caught by the same check."""
    root = tmp_path / "l3" / "nc-direct"
    (tmp_path / "l3").mkdir()
    _s1, prompt, out, _states = _session(monkeypatch, root)
    nxt = list(prompt) + list(out) + [7001 + i for i in range(40)]
    for mutant in (False, True):
        s2 = _Server(monkeypatch, root)
        s2.l3.batch_pages = 3
        tab = torch.zeros(LAYERS, dtype=torch.int64)
        s2.l3._ptab = (tab.numpy(), tab)
        s2.l3._idx_kernel = _interpreted_idx_kernel()
        if mutant:
            s2.l3.idx_bufs = list(reversed(s2.l3.idx_bufs))
        _req, _lk, rj = s2.arrive_and_restore(f"b-{int(mutant)}", nxt)
        assert rj is not None and rj.ok, rj and rj.why
        assert s2.l3.stats["idx_one_launch"] == 5                 # 4 page batches + the state's tail
        r2 = s2.req(f"b2-{int(mutant)}", nxt)
        if mutant:
            with pytest.raises(AssertionError):
                _check_rows(s2, r2, nxt, rj.d)
        else:
            _check_rows(s2, r2, nxt, rj.d)
