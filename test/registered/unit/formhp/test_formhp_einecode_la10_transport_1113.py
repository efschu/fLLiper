# SPDX-License-Identifier: Apache-2.0
"""formhp-einecode LA10 (E11 / E12 first form; CPU only): the V100 WORLD MEMBER's transport and codec.

What a V100 rank of the rank world could not do before this stage, and what is pinned now:
  * E10 the swap codec: a 1cat tier module has no Marlin fields, ``MarlinPayloadCodec.from_blocks`` died there; the card profile answers (``CardProfile.swap_codec``, byte for byte the
    codec of a real Marlin block) and ``_swap_codec_uniform`` also refuses -- on every rank, by name -- when the ranks disagree on the payload bytes;
  * E11 the BAR1 peers: ``formhp_topology.member_ranks`` / ``bar1_peer_ranks`` (no members: ``peer_ranks``, the world as before);
  * E12 first form: ``select_exchange_link(members=...)`` -- the members join every collective with a size-0 region, ride the host-staged windows both ways, the 3080s keep host -> peer
    over BAR1, the push region is not opened while a member exists (a member cannot write the 5090's), one FORMHP-TRANSPORT line names the members.
What stays UNTESTED here (no card): the V100 end of the staged windows (cudaHostRegister under driver 580) and the pin routes that would give a member BAR1 speed (the next stage).
"""
from __future__ import annotations

import ast
import json
import os
import pathlib
import threading
from types import SimpleNamespace

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest
import torch

from flliper.srt import formhp_card_profile as cp
from flliper.srt import formhp_construct as fc
from flliper.srt import formhp_topology as topo
from flliper.srt.layers.moe import formhp_arena_1cat as ar
from flliper.srt.layers.moe import formhp_transport as ft
from flliper.srt.layers.moe.formhp_exchange import FormhpExchangeGeometry, FormhpExchangeV2
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

H, K = 16, 3
FOREIGN = "FLLIPER_FOREIGN_RANKS"


def _foreign_env(ranks):
    return {FOREIGN: json.dumps([{"mode": "scheduler", "tp_rank": r, "bdf": f"0000:1{r}:00.0"} for r in ranks])}


# ---------------------------------------------------------------------------------------------------------------- E11 topology
def test_without_members_the_bar1_peers_are_the_peers():
    assert topo.member_ranks(3, {}) == () and topo.bar1_peer_ranks(3, {}) == topo.peer_ranks(3) == (1, 2)
    assert topo.bar1_peer_ranks(5, {}) == (1, 2, 3, 4)


def test_the_last_ranks_are_the_members_and_leave_the_bar1_peers():
    env = _foreign_env([3, 4])
    assert topo.member_ranks(5, env) == (3, 4)
    assert topo.bar1_peer_ranks(5, env) == (1, 2)
    assert topo.member_ranks(4, _foreign_env([3])) == (3,) and topo.bar1_peer_ranks(4, _foreign_env([3])) == (1, 2)


def test_a_world_that_would_be_all_members_is_named():
    with pytest.raises(ValueError, match="host"):
        topo.member_ranks(2, _foreign_env([1, 2]))


def test_external_foreign_modes_are_not_world_members():
    env = {FOREIGN: json.dumps([{"mode": "peer", "tp_rank": 3}])}
    assert topo.member_ranks(5, env) == () and topo.bar1_peer_ranks(5, env) == (1, 2, 3, 4)


# ---------------------------------------------------------------------------------------------------------------- E10 profile codec
def _blocks(n_layers=3, H_=2560, I_=640, rec=True):
    out = []
    for lid in range(n_layers):
        ex = SimpleNamespace(_formhp_onecat_shape=(128, H_, I_)) if rec else SimpleNamespace()
        out.append((lid, SimpleNamespace(experts=ex)))
    return out


def test_the_sm86_profile_keeps_the_from_blocks_path():
    assert cp.SM86.swap_codec(_blocks()) is None and cp.SM120.swap_codec(_blocks()) is None


def test_the_sm70_profile_builds_the_nvfp4_codec_of_the_declared_shape():
    c = cp.SM70.swap_codec(_blocks(3, 2560, 640))
    ref = ar.marlin_codec(2560, 640)
    assert c is ref and c.nbytes == ref.nbytes and dict(c.offsets) == dict(ref.offsets) and c.fields == ref.fields
    assert cp.SM70.swap_codec(_blocks(2, 2048, 512)).nbytes == ar.marlin_codec(2048, 512).nbytes != ref.nbytes


def test_the_sm70_codec_refuses_by_name():
    with pytest.raises(ValueError, match="no OneCatTierMoEMethod record"):
        cp.SM70.swap_codec(_blocks(rec=False))
    with pytest.raises(ValueError, match="different .hidden, intermediate. shapes"):
        cp.SM70.swap_codec(_blocks(1, 2560, 640) + [(1, SimpleNamespace(experts=SimpleNamespace(_formhp_onecat_shape=(128, 2560, 512))))])
    with pytest.raises(ValueError, match="nvfp4, exl3 and gguf expert formats only"):      # (exl3, gguf: one form on every card)
        cp.SM70.swap_codec(_blocks(), "int4g128")
    with pytest.raises(ValueError, match="no MoE blocks"):
        cp.SM70.swap_codec([])


def test_construct_picks_the_profile_codec_only_on_a_1cat_process(monkeypatch):
    monkeypatch.setattr(fc, "_PROCESS_PROFILE", cp.SM70, raising=False)
    monkeypatch.setattr(fc, "_PROFILE_SET", True, raising=False)
    assert fc._swap_codec_of_blocks(_blocks(2, 2560, 640)) is ar.marlin_codec(2560, 640)
    # a Marlin process must reach the from-blocks path: a block without Marlin fields raises THERE (not in the profile branch)
    monkeypatch.setattr(fc, "_PROCESS_PROFILE", cp.SM86, raising=False)
    with pytest.raises(Exception) as ei:
        fc._swap_codec_of_blocks(_blocks(1))
    assert "OneCat" not in str(ei.value) and "profile" not in str(ei.value).lower()


# ---------------------------------------------------------------------------------------------------------------- the codec vote carries the bytes
class _Group:
    def __init__(self, shared, rank, world):
        self._s, self.rank_in_group, self.world_size, self.cpu_group = shared, rank, world, None
        self.gathers = 0

    def all_gather_object(self, obj):
        self.gathers += 1
        self._s["slots"][self.rank_in_group] = obj
        self._s["bar"].wait()
        out = list(self._s["slots"])
        self._s["bar"].wait()
        return out


def _vote_world(builders):
    world = len(builders)
    shared = {"bar": threading.Barrier(world, timeout=30.0), "slots": [None] * world}
    groups = [_Group(shared, r, world) for r in range(world)]
    res = [None] * world

    def run(r):
        res[r] = fc._swap_codec_uniform(groups[r], builders[r])

    ts = [threading.Thread(target=run, args=(r,)) for r in range(world)]
    [t.start() for t in ts]
    [t.join(60) for t in ts]
    assert not any(t.is_alive() for t in ts)
    return groups, res


def test_ranks_that_agree_on_the_payload_bytes_get_their_codec():
    c = ar.marlin_codec(2560, 640)
    groups, res = _vote_world([lambda: c] * 5)
    assert [g.gathers for g in groups] == [1] * 5 and all(r == (c, "") for r in res)


def test_ranks_that_disagree_on_the_payload_bytes_all_get_the_same_named_refusal():
    a, b = ar.marlin_codec(2560, 640), ar.marlin_codec(2560, 512)
    groups, res = _vote_world([lambda: a, lambda: a, lambda: a, lambda: b, lambda: b])
    assert [g.gathers for g in groups] == [1] * 5, "one gather on every rank"
    assert all(r[0] is None for r in res) and len({r[1] for r in res}) == 1
    msg = res[0][1]
    assert "disagree on the swap payload bytes" in msg and f"rank 0: {a.nbytes} B" in msg and f"rank 3: {b.nbytes} B" in msg


def test_a_stand_in_codec_without_nbytes_is_not_compared():
    groups, res = _vote_world([lambda: "codec"] * 3)
    assert all(r == ("codec", "") for r in res)


# ---------------------------------------------------------------------------------------------------------------- E12 the link
def _geometry(peers):
    base = dict(host_rank=0, peers=tuple(peers), hidden_size=H, top_k=K, dtype_bytes=2, max_decode_rows=4,
                prefill_sub_chunk_rows=8, buffer_depth=2, layers_per_round=4, window_bytes=1)
    probe = FormhpExchangeGeometry(**base)
    base["window_bytes"] = max(probe.required_host_window_bytes, probe.required_peer_window_bytes)
    return FormhpExchangeGeometry(**base)


def _run_ranks(fn, world):
    rvs = ft.ThreadRendezvous.make(world)
    out, errs = [None] * world, []

    def body(r):
        try:
            out[r] = fn(rvs[r])
        except BaseException as e:  # noqa: BLE001
            errs.append((r, e))
            try:
                rvs[r]._s.bar.abort()
            except Exception:  # noqa: BLE001
                pass

    ts = [threading.Thread(target=body, args=(r,), name=f"rank{r}") for r in range(world)]
    [t.start() for t in ts]
    [t.join(120) for t in ts]
    if errs:
        raise errs[0][1]
    return out


class _Region:
    """The ``DirectedRegion`` surface (``tensor`` for an owner, ``put`` through the raw pointer, ``fence``, ``close``)."""

    def __init__(self, rank, sizes, registry):
        self.rank = rank
        self.tensor = torch.zeros(sizes[rank], dtype=torch.uint8) if sizes[rank] else None
        self.registry = registry
        registry[rank] = self
        self.log = []

    def put(self, dst, source_ptr, nbytes, offset=0, stream=None):
        import ctypes

        raw = ctypes.string_at(source_ptr, nbytes)
        self.registry[dst].tensor[offset: offset + nbytes] = torch.frombuffer(bytearray(raw), dtype=torch.uint8)
        self.log.append(("put", dst, nbytes, offset))

    def fence(self, dst, stream=None):
        self.log.append(("fence", dst))

    def close(self):
        pass


def _opener(calls, registry):
    def opener(cpu_group, device, sizes, edges, report):
        calls.append((tuple(sizes), tuple(edges)))
        rank = int(threading.current_thread().name.removeprefix("rank"))
        return _Region(rank, sizes, registry)

    return opener


def _select(tmp_path, world=5, peers=(1, 2), members=(3, 4), registry=None, calls=None, extra=None):
    lines = []
    registry = {} if registry is None else registry
    calls = [] if calls is None else calls
    geo = _geometry(tuple(range(1, world)))

    def rank(rv):
        return ft.select_exchange_link(rv, geo.window_bytes, group=object(), device=torch.device("cpu"), directory=str(tmp_path),
                                       bar1_opener=_opener(calls, registry), log=lines.append, peers=peers, members=members, **(extra or {}))

    return _run_ranks(rank, world), lines, registry, calls, geo


def test_members_join_the_directed_region_collective_with_size_zero_and_own_no_edge(tmp_path):
    links, lines, _reg, calls, _geo = _select(tmp_path)
    assert len(calls) == 5, "every rank calls the opener: one sequence on every rank"
    for sizes, edges in calls:
        assert edges == ((0, 1), (0, 2)) and sizes[0] == 0 and sizes[3] == sizes[4] == 0 and sizes[1] == sizes[2] > 0
    assert all(l.members == (3, 4) for l in links)


def test_the_routes_keep_the_3080s_on_bar1_and_put_the_members_on_the_staged_windows(tmp_path):
    links, lines, _reg, _calls, _geo = _select(tmp_path)
    routes = [l.make(r).route_names() for r, l in enumerate(links)]
    assert routes[0] == {1: "bar1", 2: "bar1", 3: "host_staged", 4: "host_staged"}
    assert routes[1] == {0: "host_staged"} and routes[2] == {0: "host_staged"}
    assert routes[3] == {0: "host_staged", 1: "host_staged", 2: "host_staged", 4: "host_staged"}
    assert routes[4] == {0: "host_staged", 1: "host_staged", 2: "host_staged", 3: "host_staged"}


def test_no_push_region_is_opened_while_a_member_exists_and_the_line_names_them(tmp_path):
    up_calls = []
    links, lines, _reg, _calls, _geo = _select(tmp_path, extra={"bar1_up_opener": lambda *a: up_calls.append(a)})
    assert up_calls == [], "the peer -> host push region (a 5090 region) is never opened: a member cannot write it"
    assert all(not l.push for l in links)
    assert len(lines) == 1 and "members=3:host_staged,4:host_staged" in lines[0] and "world members [3, 4] write the host's inbox" in lines[0]


def test_without_members_the_line_and_the_push_gate_are_exactly_what_they_were(tmp_path):
    lines = []
    registry = {}
    geo = _geometry((1, 2))

    def rank(rv):
        return ft.select_exchange_link(rv, geo.window_bytes, group=object(), device=torch.device("cpu"), directory=str(tmp_path),
                                       bar1_opener=_opener([], registry), log=lines.append)

    links = _run_ranks(rank, 3)
    assert all(l.members == () for l in links) and "members=" not in lines[0]
    assert links[0].make(0).route_names() == {1: "bar1", 2: "bar1"}


def test_overlap_and_a_member_host_are_named(tmp_path):
    with pytest.raises(ft.FormhpTransportUnavailable, match="overlap"):
        _select(tmp_path, peers=(1, 2, 3), members=(3, 4))
    with pytest.raises(ft.FormhpTransportUnavailable, match="no world member"):
        _select(tmp_path, peers=(1, 2), members=(0, 3, 4))


def test_the_exchange_runs_end_to_end_with_two_bar1_peers_and_two_staged_members(tmp_path):
    links, _lines, registry, _calls, geo = _select(tmp_path)
    h = torch.randn(3, H).to(torch.bfloat16)
    ids = torch.randint(0, 12, (3, K), dtype=torch.int32)
    w = torch.rand(3, K)
    got, total = {}, {}
    barrier = threading.Barrier(5, timeout=60)

    def body(rank):
        ex = FormhpExchangeV2(links[rank].make(rank), geo, rank, dtype=torch.bfloat16)
        if rank in (1, 2):   # a 3080: its inbox is its BAR1 region
            assert ex.window.data_ptr() == registry[rank].tensor.data_ptr()
        ex.set_push_peers([3, 4])   # on every rank, as construct_rank does: the members push their partials (PeerCard pull=0) into the host's staged inbox
        barrier.wait()
        if rank == 0:
            plan = ex.send_request(h, ids, w, 0, 2)
            total["t"] = ex.collect_partials(0, 2, torch.zeros(3, H), plan.n_chunks, deadline_s=30.0)
        else:
            gh, gi, gw, n = ex.await_request(0, 2, 0, deadline_s=30.0)
            got[rank] = (gh, gi, gw)
            ex.send_partial(torch.full((3, H), float(rank)), 0, 2, 0, n, deadline_s=30.0)

    errs = []

    def run(r):
        try:
            body(r)
        except BaseException as e:  # noqa: BLE001
            errs.append((r, repr(e)))
            barrier.abort()

    ts = [threading.Thread(target=run, args=(r,)) for r in range(5)]
    [t.start() for t in ts]
    [t.join(120) for t in ts]
    assert not errs, errs
    for r in (1, 2, 3, 4):
        assert torch.equal(got[r][0], h) and torch.equal(got[r][1], ids) and torch.equal(got[r][2], w)
    assert torch.equal(total["t"], torch.full((3, H), 1.0 + 2.0 + 3.0 + 4.0)), "fixed seat order, every partner's partial summed"
    host_log = registry[0].log
    assert host_log and {e[1] for e in host_log if e[0] == "put"} == {1, 2}, "the host's BAR1 puts go to the 3080s only; the members' puts are staged writes"
    assert registry[1].log == [] and registry[2].log == []
    assert registry[0].tensor is None and registry[3].tensor is None and registry[4].tensor is None, "only the two 3080s own a landing region"


# ---------------------------------------------------------------------------------------------------------------- the construction passes it
def _construct_src():
    return pathlib.Path(fc.__file__).read_text()


def test_the_construction_hands_the_link_peers_and_members_only_when_members_exist():
    src = _construct_src()
    a = src.index("_members_l = _topo_l.member_ranks(")
    b = src.index("link = select_exchange_link(", a)
    seg = src[a:b]
    assert '"members": _members_l} if _members_l else {}' in seg, "no members: no extra argument, the call is the old one"
    assert src[b:b + 400].count("**_link_kw") == 1


def test_the_three_born_arena_swap_collectives_run_over_the_bar1_peers():
    tree = ast.parse(_construct_src())
    seen = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and getattr(node.func, "attr", "") in ("open_swap_direct", "bar1_slots_for_group", "open_swap_bar1"):
            for kw in node.keywords:
                if kw.arg == "peers":
                    seen[node.func.attr] = ast.unparse(kw.value)
    assert seen == {"open_swap_direct": "_topo.bar1_peer_ranks(_world)", "bar1_slots_for_group": "_topo.bar1_peer_ranks(_world)",
                    "open_swap_bar1": "_topo.bar1_peer_ranks(_world)"}


def test_no_marlin_block_is_read_from_a_module_outside_the_one_codec_helper_of_the_swap_path():
    src = _construct_src()
    a = src.index("def construct_for_model_runner(")
    body = src[a:src.index("\ndef ", a + 10)]
    # the up-zone codec and the mailbox codec both go through the helper; the host-only direct blocks stay Marlin (the host is a Marlin card)
    assert body.count("_swap_codec_of_blocks(blocks)") == 2
    assert "MarlinPayloadCodec.from_blocks" not in body


# ---------------------------------------------------------------------------------------------------------------- the named halt
def test_construct_rank_refuses_a_1cat_card_without_its_library_by_name_before_any_marlin_call(monkeypatch):
    monkeypatch.setattr(fc, "_PROCESS_PROFILE", cp.SM70, raising=False)
    monkeypatch.setattr(fc, "_PROFILE_SET", True, raising=False)
    boot = SimpleNamespace(num_layers=2)
    blocks = [(0, SimpleNamespace()), (1, SimpleNamespace())]
    with pytest.raises(fc.FormhpConstructError) as ei:
        fc.construct_rank("peer3", boot, blocks, make_transport=lambda r: None, gather=lambda x: [x], use_cuda=True)
    msg = str(ei.value)   # LA11: the halt is gone; a 1cat rank without its library is refused by name (test_formhp_einecode_la11_members_1113 pins the library path)
    assert "rank 3 role=peer3" in msg and "1cat expert library is missing" in msg and "MarlinExpertBlock" not in msg


def test_a_marlin_card_and_a_cpu_desk_do_not_meet_the_halt(monkeypatch):
    src = _construct_src()
    a = src.index("_prof_r = process_profile() if use_cuda else None")
    seg = src[a:a + 400]
    assert 'kernel_lib != "sglang"' in seg and "use_cuda" in seg.splitlines()[0]
    monkeypatch.setattr(fc, "_PROCESS_PROFILE", cp.SM86, raising=False)
    monkeypatch.setattr(fc, "_PROFILE_SET", True, raising=False)
    boot = SimpleNamespace(num_layers=2)
    with pytest.raises(fc.FormhpConstructError, match="MoE blocks"):   # the first stock check (blocks vs plan layers) is what a Marlin card reaches
        fc.construct_rank("peer1", boot, [(0, SimpleNamespace())], make_transport=lambda r: None, gather=lambda x: [x], use_cuda=True)


# ---------------------------------------------------------------------------------------------------------------- the member's total is NVML's, not vram=
_CARDS = ("name=3080a,link=20.45,prefill=1;name=3080b,link=20.45,prefill=1;"
          "name=v100a,kernel=sm70_nvfp4_fp16,dtype=fp16,link=11.1,prefill=1,pull=0,lane_d=0,swaps=1,bdf=0000:14:00.0;"
          "name=v100b,kernel=sm70_nvfp4_fp16,dtype=fp16,link=3.3,prefill=1,rows=compact,pull=0,lane_d=0,swaps=1,bdf=0000:11:00.0")
_ENV_NOVRAM = {**_foreign_env([3, 4]), "FLLIPER_FORMHP_PEER_CARDS": _CARDS, "FLLIPER_FORMHP_EXTERNAL_PEERS": "0"}


def test_the_rank_side_needs_no_vram_for_a_member_the_launcher_side_still_does():
    with pytest.raises(ValueError, match="name no vram"):
        topo.world_member_cards(3, _ENV_NOVRAM)   # the launcher: --rank-gpu-memory-mib needs a number for the card behind the second driver
    cards = topo.world_member_cards(3, _ENV_NOVRAM, need_vram=False)   # the rank: its total is in the plan gather (NVML of its own process)
    assert [c.name for c in cards] == ["v100a", "v100b"] and all(int(c.vram_mib) == 0 for c in cards)


def test_the_boot_plan_asks_for_the_members_without_vram():
    src = _construct_src()
    a = src.index("n_members = _topo_x.world_member_count()")
    assert "world_member_cards(n_host, need_vram=False)" in src[a:a + 1500]
