# SPDX-License-Identifier: Apache-2.0
"""formhp-pf2b-layerbound-1121 (19): the 5090's own stage MoE of a layer-bound episode (formhp_pf2b_lbswap.host_sender / FormWave).

The 5090 computes its stage layers ALONE: the experts it holds (the live tier map at the call) + every other expert of the layer streamed host -> device
from the form ring in waves. Pinned here, CPU only, on the REAL tier map: the sum IS the full MoE of the layer whatever the 5090 holds; a wave never holds
more than its size; every record taken from the ring is given back; a record the ring cannot give ends the layer BY NAME; an expert that left the 5090
since the placement is streamed (the map of the call decides, not a snapshot).
"""
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from types import SimpleNamespace

import pytest
import torch

from flliper.srt import formhp_pf2b_lbswap as LS
from flliper.srt.formhp_placement import NO_ROW, NO_SLOT, TIER_CPU, TIER_HOST, TIER_PEER1, TIER_PEER2
from flliper.srt.formhp_worker_forward import reference_masked_partial
from flliper.srt.layers.moe import formhp_swap_cascade as SC
from flliper.srt.layers.moe.formhp_tier_map import ExpertTierMap

L, E, H, K, T = 3, 12, 8, 3, 10


def _scale(l, e):
    return float(1 + l * E + e)             # the "weights" of expert (l, e): scale x identity


class _Store:
    """The form ring: record of (l, e) = one float32 (its scale). Counts what is taken and given back."""

    def __init__(self, bad=()):
        self.bad, self.out, self.taken, self.pre = set(bad), {}, [], []

    def ready_or_prefetch(self, keys):
        self.pre.append(list(keys))
        return True

    def get_many(self, keys):
        recs = []
        for k in keys:
            k = (int(k[0]), int(k[1]))
            self.taken.append(k)
            if k in self.bad:
                recs.append(None)
                continue
            self.out[k] = self.out.get(k, 0) + 1
            recs.append(torch.tensor([_scale(*k)], dtype=torch.float32))
        return recs

    def release_now(self, l, e):
        self.out[(int(l), int(e))] -= 1

    def release_after(self, l, e, ev):
        self.release_now(l, e)


def _rig(monkeypatch, host, *, cpu=(), wave=4, bad=(), cache=0):
    """``host[l]`` = experts the 5090 holds; ``cpu`` = {(l, e)} lent to the CPU tier; every other expert lives on a 3080."""
    tier = torch.full((L, E), TIER_PEER1, dtype=torch.uint8)
    slot = torch.full((L, E), NO_SLOT, dtype=torch.int16)
    row = torch.full((L, E), NO_ROW, dtype=torch.int32)
    at = {}
    for l in range(L):
        for s, e in enumerate(host[l]):
            tier[l, e], slot[l, e] = TIER_HOST, s
            at[(l, s)] = e
        for e in range(E):
            if (l, e) in cpu:
                tier[l, e], row[l, e] = TIER_CPU, e
            elif e not in host[l]:
                tier[l, e], slot[l, e] = (TIER_PEER1 if e % 2 else TIER_PEER2), e
    tm = ExpertTierMap(tier, slot, row, device="cpu")
    calls = {"host": 0, "waves": []}

    def host_experts(layer, h, slots, weights):
        calls["host"] += 1
        return reference_masked_partial(lambda ll, s, x: x * _scale(ll, at[(ll, s)]), layer, h, slots, weights)

    rt = SimpleNamespace(tier_map=tm, host_experts=host_experts, layer_ordinal=lambda lid: int(lid) - 100,
                         route_fn=None, shared_fn=None)
    monkeypatch.setattr(SC, "land_records", lambda blk, plan, recs, addrs, codec: [blk.s.__setitem__(int(a), float(r[0])) for r, a in zip(recs, addrs)] and 4 * len(recs))
    st = _Store(bad)

    def tier_fn(blk, h, slots, w):
        calls["waves"].append(int((slots >= 0).any(dim=0).sum()) and sorted({int(x) for x in slots[slots >= 0].tolist()}))
        return reference_masked_partial(lambda _l, s, x: x * float(blk.s[int(s)]), 0, h, slots, w)

    # ``cache=0`` = the block holds ONE wave (the form before (54), every wave computed and overwritten); the cached form: test_54_* below
    fw = LS.FormWave(st, lambda l: SimpleNamespace(fields=("w",)), torch.device("cpu"), wave=wave, tier_fn=tier_fn, n_experts=E, cache=cache)
    fw._block = lambda codec: fw.__dict__.setdefault("blk", None) or fw.__dict__.__setitem__("blk", SimpleNamespace(s=torch.zeros(fw.cap))) or fw.blk
    fw.plan = ["plan"]
    g = torch.Generator().manual_seed(2)
    ids = torch.stack([torch.randperm(E, generator=g)[:K] for _ in range(T)]).to(torch.int32)
    w = torch.rand(T, K, generator=g)
    h = torch.randn(T, H, generator=g)
    sh = torch.randn(T, H, generator=g)
    rt.route_fn = lambda mlp, hs, fb: (ids, w)
    rt.shared_fn = lambda mlp, hs: sh
    return SimpleNamespace(rt=rt, fw=fw, st=st, ids=ids, w=w, h=h, sh=sh, calls=calls, tier=tier)


def _full(r, layer):
    out = torch.zeros(T, H)
    for t in range(T):
        for j in range(K):
            out[t] += r.w[t, j] * r.h[t] * _scale(layer, int(r.ids[t, j]))
    return out + r.sh


HOST = {0: [0, 1, 2, 3, 4], 1: [], 2: list(range(E))}


@pytest.mark.parametrize("layer", range(L))
@pytest.mark.parametrize("wave", [1, 4, 64])
def test_the_5090_alone_computes_the_full_moe_of_its_layer_whatever_it_holds(monkeypatch, layer, wave):
    r = _rig(monkeypatch, HOST, wave=wave)
    parts = LS.host_parts(r.rt, r.fw, TIER_HOST)
    own, rest = parts(layer, r.h, r.ids, r.w)
    tot = own + (rest if rest is not None else 0) + r.sh
    assert torch.allclose(tot, _full(r, layer), atol=1e-3)
    routed = {int(e) for e in r.ids.reshape(-1).tolist()}
    need = sorted(routed - set(HOST[layer]))
    assert sorted({e for _l, e in r.st.taken}) == need, "exactly the routed experts the 5090 does not hold are streamed"
    assert all(v == 0 for v in r.st.out.values()), "a record was not given back to the ring"
    assert (rest is None) == (not need)
    if need:
        assert r.fw.stats["waves"] == -(-len(need) // wave) and all(len(x) <= wave for x in r.calls["waves"] if x)
        assert r.st.pre and sorted(e for _l, e in r.st.pre[0]) == need, "the ring's readers are told the whole layer before its waves"


def test_the_sender_at_the_seam_names_the_layer_by_its_ordinal_and_adds_the_shared_expert(monkeypatch):
    r = _rig(monkeypatch, HOST)
    snd = LS.host_sender(r.rt, None, store=r.st, codec_fn=r.fw.codec_fn, device=torch.device("cpu"), hidden=H, host_tier=TIER_HOST, episode=7, wave=4)
    _fw = snd.form_wave                                              # (54): the sender's own wave holds a layer's experts -- its block is of ITS size
    _blk = SimpleNamespace(s=torch.zeros(_fw.cap))
    _fw._block, _fw.plan, _fw.tier_fn = (lambda codec: _blk), ["plan"], (lambda blk, h, slots, w: r.fw.tier_fn(blk, h, slots, w))
    y = snd.moe(None, r.h, None, 100)                 # decoder layer id 100 = MoE layer ordinal 0
    assert torch.allclose(y, _full(r, 0).to(r.h.dtype), atol=1e-3)
    assert snd.bound(0) == (5, [5, 6, 7, 8, 9, 10, 11]) and snd.card == "5090" and snd.frame_bad() == 0
    assert "card=5090 episode=7" in snd.line(7) and "streamed=7" in snd.line(7)


def test_an_expert_that_left_the_5090_since_the_placement_is_streamed(monkeypatch):
    """The live map at the CALL decides (a room lend demotes experts to the CPU tier during a prefill): such a lane is no host lane any more."""
    r = _rig(monkeypatch, HOST, cpu={(0, 9)})
    own, rest = LS.host_parts(r.rt, r.fw, TIER_HOST)(0, r.h, r.ids, r.w)
    assert torch.allclose(own + rest + r.sh, _full(r, 0), atol=1e-3)
    if 9 in {int(e) for e in r.ids.reshape(-1).tolist()}:
        assert (0, 9) in r.st.taken


def test_a_record_the_ring_cannot_give_ends_the_layer_by_name_and_gives_the_others_back(monkeypatch):
    r = _rig(monkeypatch, HOST, bad={(1, 5)})
    with pytest.raises(LS.LayerSwapRefused) as ei:
        LS.host_parts(r.rt, r.fw, TIER_HOST)(1, r.h, r.ids, r.w)
    assert "no readable record" in str(ei.value) and "(1, 5)" in str(ei.value)
    assert all(v == 0 for v in r.st.out.values())


def test_padding_lanes_route_no_expert(monkeypatch):
    r = _rig(monkeypatch, HOST)
    r.ids[3:, :] = -1                                  # rows 3.. are padding (topk id -1)
    own, rest = LS.host_parts(r.rt, r.fw, TIER_HOST)(0, r.h, r.ids, r.w)
    tot = own + (rest if rest is not None else 0)
    assert float(tot[3:].abs().sum()) == 0.0 and float(tot[:3].abs().sum()) > 0.0


def test_the_stream_block_is_booked_by_its_size(monkeypatch):
    monkeypatch.delenv(LS.LAYER_AHEAD_ENV, raising=False)
    monkeypatch.delenv(LS.LAYER_WHOLE_ENV, raising=False)
    monkeypatch.setenv(LS.RAW_ROWS_ENV, "0")        # (310) the blocks alone; the conversion batch of raw CPU rows is pinned by test_formhp_pf2b_rawrows_1128
    monkeypatch.setattr(LS, "_room_measured", lambda: False)
    assert LS.host_stream_mib() == pytest.approx(512 * 2.75)        # (117): a boot's first episode (the room on today's ask) books ONE block
    monkeypatch.setattr(LS, "_room_measured", lambda: True)
    assert LS.host_stream_mib() == pytest.approx(2 * 512 * 2.75)    # (111): TWO blocks of a layer's experts -- the next layer is landed ahead
    monkeypatch.setenv(LS.LAYER_AHEAD_ENV, "0")
    assert LS.host_stream_mib() == pytest.approx(512 * 2.75)        # (54): the block holds a layer's experts
    monkeypatch.setenv(LS.CACHE_ENV, "0")
    assert LS.host_stream_mib() == pytest.approx(64 * 2.75)         # the form before: one wave
    monkeypatch.delenv(LS.LAYER_AHEAD_ENV, raising=False)
    monkeypatch.setenv(LS.LAYER_WHOLE_ENV, "0")
    assert LS.host_stream_mib() == pytest.approx(64 * 2.75)         # no whole layers, nothing landed ahead: one block


def test_54_the_block_carries_a_layers_experts_and_a_later_block_of_the_layer_lands_only_what_is_new(monkeypatch):
    """formhp-pf2b-pieces-1123 (54), plan step 3: Z1B80 landed 12 512 experts (32 GiB) for EVERY 2048-row block -- the same ~465 experts of a layer again and
    again. The block carries the current layer's experts: the second block of the same layer lands nothing it already has, computes all its lanes in ONE tier
    call, and the result is the full MoE; another layer starts over."""
    r = _rig(monkeypatch, HOST, wave=4, cache=E)
    assert r.fw.cap == E
    parts = LS.host_parts(r.rt, r.fw, TIER_HOST)
    layer = 1                                                        # the 5090 holds nothing of it: every routed expert is streamed
    routed = sorted({int(e) for e in r.ids.reshape(-1).tolist()})
    own, rest = parts(layer, r.h, r.ids, r.w)
    assert torch.allclose(own + rest + r.sh, _full(r, layer), atol=1e-3)
    assert sorted(e for _l, e in r.st.taken) == routed and r.fw.stats["landed"] == len(routed) and r.fw.stats["reused"] == 0
    assert r.fw.stats["waves"] == -(-len(routed) // 4)               # landed in waves of 4 ...
    assert len(r.calls["waves"]) == 1 and r.calls["waves"][0] == sorted(r.fw._slot[e] for e in routed)   # ... computed in ONE tier call
    # the next block of the SAME layer (other rows, the same experts): nothing is read from the ring, nothing landed
    taken0 = len(r.st.taken)
    own2, rest2 = parts(layer, r.h[:3], r.ids[:3], r.w[:3])
    assert len(r.st.taken) == taken0 and r.fw.stats["landed"] == len(routed)
    assert r.fw.stats["reused"] == len({int(e) for e in r.ids[:3].reshape(-1).tolist()})
    assert torch.allclose(own2 + rest2 + r.sh[:3], _full(r, layer)[:3], atol=1e-3)
    assert all(v == 0 for v in r.st.out.values()), "a record was not given back to the ring"
    # another layer: the block starts over (layer 0: the 5090 holds experts 0-4 of it, the rest is streamed again -- with layer 0's records)
    resets0 = r.fw.stats["resets"]
    own3, rest3 = parts(0, r.h, r.ids, r.w)
    assert r.fw.stats["resets"] == resets0 + 1
    assert torch.allclose(own3 + (rest3 if rest3 is not None else 0) + r.sh, _full(r, 0), atol=1e-3)
    assert sorted(e for l_, e in r.st.taken[taken0:] if l_ == 0) == sorted(set(routed) - set(HOST[0]))


def test_54_a_block_smaller_than_the_layers_experts_falls_back_to_waves(monkeypatch):
    """cap < the experts a call needs: wave by wave, each wave computed and overwritten (the form before) -- the full MoE all the same."""
    r = _rig(monkeypatch, HOST, wave=4, cache=6)
    parts = LS.host_parts(r.rt, r.fw, TIER_HOST)
    own, rest = parts(1, r.h, r.ids, r.w)
    assert torch.allclose(own + rest + r.sh, _full(r, 1), atol=1e-3)
    assert all(len(x) <= 4 for x in r.calls["waves"] if x) and len(r.calls["waves"]) > 1
    assert r.fw._slot == {}


# ---- (21) the host's K/V under FORMHP-KVSTREAM: the write-back reads and writes the POOL's rows, not the resident ring -----------------------------

class _FakeStream:
    """formhp_kvstream.LayerStream as the write-back uses it: a host copy of ``rows`` cells, a small ring that is NOT the pool."""

    def __init__(self, rows=4096, rb=16):
        self.rows, self.row_bytes = rows, rb
        g = torch.Generator().manual_seed(9)
        self.hk = torch.randint(0, 255, (rows, rb), dtype=torch.uint8, generator=g)
        self.hv = torch.randint(0, 255, (rows, rb), dtype=torch.uint8, generator=g)
        self.arena_k = torch.zeros(64, rb, dtype=torch.uint8)          # the ring: 64 cells, indexed by slot, never by token
        self.appends = []

    def gather_rows(self, idx, half, count_bytes=True, out=None):
        assert idx.dtype == torch.int32
        return (self.hk if half == "k" else self.hv).index_select(0, idx.long()).clone()

    def append(self, loc, k_rows, v_rows):
        assert loc.dtype == torch.int32 and k_rows.shape == v_rows.shape == (int(loc.shape[0]), self.row_bytes)
        self.hk[loc.long()] = k_rows
        self.hv[loc.long()] = v_rows
        self.appends.append(int(loc.shape[0]))


def _host_pools(monkeypatch, ls):
    from flliper.srt import formhp_kvstream as KVS
    from flliper.srt import formhp_pf2b_exec as EX

    monkeypatch.setattr(KVS, "pool_streamed", lambda pool: True)
    monkeypatch.setattr(KVS, "layer_stream", lambda pool, lid: ls)
    kvp = SimpleNamespace(get_key_buffer=lambda l: ls.arena_k, get_value_buffer=lambda l: ls.arena_k)
    return EX, EX.HostPools(SimpleNamespace(token_to_kv_pool=kvp, req_to_token_pool=SimpleNamespace()))


def test_under_the_kv_stream_the_prefix_rows_are_read_from_the_pool_not_from_the_ring(monkeypatch):
    from flliper.srt.formhp_pf2b_program import payload_spec
    from flliper.srt.pdflip import p_layer_split as PLS

    ls = _FakeStream()
    EX, hp = _host_pools(monkeypatch, ls)
    locs = torch.tensor([5, 70, 2049, 4095, 64], dtype=torch.int64)      # token slots far beyond the 64-cell ring
    pay = PLS.writeback_payload([3], [], hp.kv_of, None, locs, None, False)
    assert torch.equal(pay[f"{PLS.WB_K}3"], ls.hk[locs]) and torch.equal(pay[f"{PLS.WB_V}3"], ls.hv[locs])
    spec = payload_spec([3], [], hp.kv_of, None, len(locs), 0, gdn_wb=False)
    assert [(s, d) for _k, s, d in spec] == [((5, 16), torch.uint8)] * 2, "the wire carries the pool's cell bytes"
    assert hp.kv_of(3)[0] is hp.kv_of(3)[0], "one pair per layer (K and V of a landing meet in it)"


def test_under_the_kv_stream_a_stages_rows_land_in_the_pool_as_a_pair(monkeypatch):
    from flliper.srt.formhp_pf2b_program import payload_spec
    from flliper.srt.pdflip import p_layer_split as PLS

    ls = _FakeStream()
    EX, hp = _host_pools(monkeypatch, ls)
    locs = torch.tensor([100, 101, 3000], dtype=torch.int64)
    k_new = torch.full((3, 1, 16), 7, dtype=torch.uint8)                  # the stage card's buffer shape: [n, head_num 1, row_bytes]
    v_new = torch.full((3, 1, 16), 9, dtype=torch.uint8)
    spec = payload_spec([3], [], lambda l: (k_new, v_new), None, 3, 0, gdn_wb=False)
    buf = EX.pack_payload({f"{PLS.WB_K}3": k_new, f"{PLS.WB_V}3": v_new}, spec)
    home = payload_spec([3], [], hp.kv_of, None, 3, 0, gdn_wb=False)
    PLS.apply_writeback(EX.unpack_payload(buf, home), [3], [], hp.kv_of, None, locs, None, False)
    assert ls.appends == [3] and torch.equal(ls.hk[locs], k_new.reshape(3, 16)) and torch.equal(ls.hv[locs], v_new.reshape(3, 16))
    assert hp.kv_of(3)[0].pair.pending is None


def test_a_cell_of_another_width_or_a_half_without_its_partner_is_named(monkeypatch):
    ls = _FakeStream()
    _EX, hp = _host_pools(monkeypatch, ls)
    k, v = hp.kv_of(3)
    with pytest.raises(ValueError) as ei:
        k.index_copy_(0, torch.tensor([1]), torch.zeros(1, 8, dtype=torch.uint8))
    assert "the pool's cell is 16 B" in str(ei.value)
    k.index_copy_(0, torch.tensor([1]), torch.zeros(1, 16, dtype=torch.uint8))
    with pytest.raises(ValueError) as ei:
        k.index_copy_(0, torch.tensor([1]), torch.zeros(1, 16, dtype=torch.uint8))
    assert "come as a pair" in str(ei.value) and ls.appends == []


def test_without_the_kv_stream_the_pools_own_buffers_are_used(monkeypatch):
    from flliper.srt import formhp_kvstream as KVS
    from flliper.srt import formhp_pf2b_exec as EX

    monkeypatch.setattr(KVS, "pool_streamed", lambda pool: False)
    kb, vb = torch.zeros(8, 2, 4), torch.ones(8, 2, 4)
    hp = EX.HostPools(SimpleNamespace(token_to_kv_pool=SimpleNamespace(get_key_buffer=lambda l: kb, get_value_buffer=lambda l: vb),
                                      req_to_token_pool=SimpleNamespace()))
    assert hp.kv_of(3)[0] is kb and hp.kv_of(3)[1] is vb


def test_a_stage_pass_allocates_in_the_stage_pool_and_keeps_the_forwards_pass_pool_out(monkeypatch):
    """(26) the stage pass thread enters the card's stage pool (spill: the lent tails first, an overflow is counted) and, on THAT thread only, the model
    forward's pass pool is not eligible; a card without a stage pool (a V100 seat, a CPU test) runs the pass on the normal allocator and says so once."""
    import contextlib
    import threading
    from types import SimpleNamespace as NS

    from flliper.srt import formhp_peer_rows as PR
    from flliper.srt import formhp_pf2b_stagesvc as SV
    from flliper.srt import formhp_pfpool as PFP

    seen = []

    passes = []

    @contextlib.contextmanager
    def pool(spill=False, stage_pass=False):
        seen.append(("enter", bool(spill)))
        passes.append(bool(stage_pass))
        try:
            yield
        finally:
            seen.append(("exit", bool(spill)))

    lines = []
    monkeypatch.setattr(PR, "stage_pool", pool)
    monkeypatch.setattr(PR, "pool_line", lambda why: lines.append(why) or why)
    svc = NS(card="3080b", episode=4, clock={})
    assert not PFP.stage_exempt_on()
    with SV.WorkerStageService._pass_pool(svc) as pooled:
        assert pooled is True and PFP.stage_exempt_on() and seen == [("enter", True)]
        other = []
        t = threading.Thread(target=lambda: other.append(PFP.stage_exempt_on()))
        t.start()
        t.join()
        assert other == [False], "the exemption is this thread's"
        with PFP.pass_scope(4096, True) as in_pass_pool:
            assert in_pass_pool is False, "the forward's pass pool stays out inside the stage pool"
    assert not PFP.stage_exempt_on() and seen == [("enter", True), ("exit", True)] and len(lines) == 1 and "3080b" in lines[0]
    assert passes == [True], "(45) the pass asks for the PASS pool: its small segments never lie in a lent row"

    def refused(spill=False, stage_pass=False):
        raise PR.StageRefused("no lent rows on this peer")

    monkeypatch.setattr(PR, "stage_pool", refused)
    with SV.WorkerStageService._pass_pool(svc) as pooled:
        assert pooled is False and not PFP.stage_exempt_on()
    assert svc._pass_pool_said is True and len(lines) == 1
    with pytest.raises(KeyError):                               # the scope ends the exemption when the pass raises
        monkeypatch.setattr(PR, "stage_pool", pool)
        with SV.WorkerStageService._pass_pool(svc):
            raise KeyError("pass")
    assert not PFP.stage_exempt_on()


# ---- (27) the MoE block's dense modules on a stage card -------------------------------------------------------------------------------------------
class _Block(torch.nn.Module):
    """A Form B peer's MoE block: no router, no shared expert, the shared gate module present (as models/qwen2_moe.py builds it), the builds kept."""

    def __init__(self, hidden=8, experts=6, inter=4, peer=True, shared=True):
        super().__init__()
        self.topk = torch.nn.Identity()
        self.shared_expert_gate = torch.nn.Linear(hidden, 1, bias=False)
        mk_gate = lambda: torch.nn.Linear(hidden, experts, bias=False)                      # noqa: E731
        mk_shared = lambda: torch.nn.Sequential(torch.nn.Linear(hidden, inter, bias=False), torch.nn.Linear(inter, hidden, bias=False))  # noqa: E731
        self.gate = None if peer else mk_gate()
        self.shared_expert = None if (peer or not shared) else mk_shared()
        builds = {}
        if peer:
            builds["gate"] = mk_gate
            if shared:
                builds["shared_expert"] = mk_shared
        object.__setattr__(self, "_pf2b_builds", builds)


class _Layer(torch.nn.Module):
    def __init__(self, **kw):
        super().__init__()
        self.mlp = _Block(**kw)


class _Tree(torch.nn.Module):
    def __init__(self, n=4, **kw):
        super().__init__()
        self.model = torch.nn.Module()
        self.model.layers = torch.nn.ModuleList([_Layer(**kw) for _ in range(n)])
        self.model.start_layer, self.model.end_layer = 0, n
        self.model.pp_group = None


def _raw_of(host, layers):
    from flliper.srt import formhp_pf2b_episode as EP
    from flliper.srt import formhp_pf2b_swapbuild as SB

    paths = SB.moe_dense_paths(host, layers)
    return paths, {p: dict(t) for p, t in EP.collect_stage_weights(host, paths).items()}


def test_the_host_names_the_moe_blocks_dense_modules_and_the_stage_builds_them_for_the_episode():
    """(27) device Z1B51: the stage pass reached a layer's MoE and found no router ('NoneType' object is not callable). The host's dense set names router,
    shared expert and shared gate of the stage layers; the stage builds the two missing modules with the block's own builds, loads the host's values, and
    takes them away again."""
    from flliper.srt import formhp_pf2b_stagesvc as SV

    torch.manual_seed(3)
    host, peer = _Tree(peer=False), _Tree(peer=True)
    paths, raw = _raw_of(host, [1, 2])
    assert paths == ["model.layers.1.mlp.gate", "model.layers.1.mlp.shared_expert", "model.layers.1.mlp.shared_expert_gate",
                     "model.layers.2.mlp.gate", "model.layers.2.mlp.shared_expert", "model.layers.2.mlp.shared_expert_gate"]
    undo = SV.materialize_moe_dense(peer, [1, 2], raw)
    assert len(undo) == 4
    for l in (1, 2):
        hb, pb = host.model.layers[l].mlp, peer.model.layers[l].mlp
        assert torch.equal(pb.gate.weight, hb.gate.weight) and torch.equal(pb.shared_expert_gate.weight, hb.shared_expert_gate.weight)
        h = torch.randn(5, 8)
        want = torch.sigmoid(hb.shared_expert_gate(h)) * hb.shared_expert(h)
        assert torch.allclose(SV.stage_shared(pb, h), want)
    assert peer.model.layers[0].mlp.gate is None and peer.model.layers[3].mlp.gate is None, "only the stage layers"
    for u in reversed(undo):
        u()
    for l in (1, 2):
        pb = peer.model.layers[l].mlp
        assert pb.gate is None and pb.shared_expert is None and SV.stage_shared(pb, torch.zeros(1, 8)) is None
    assert len(SV.materialize_moe_dense(peer, [1, 2], raw)) == 4, "the next episode builds them again"


def test_a_stage_layer_without_its_router_refuses_the_arm_and_leaves_nothing_built():
    from flliper.srt import formhp_pf2b_shells as SH
    from flliper.srt import formhp_pf2b_stagesvc as SV

    host, peer = _Tree(peer=False), _Tree(peer=True)
    _paths, raw = _raw_of(host, [1, 2])
    del raw["model.layers.2.mlp.gate"]
    with pytest.raises(SH.StageWeightMismatch, match="model.layers.2.mlp.gate"):
        SV.materialize_moe_dense(peer, [1, 2], raw)
    assert peer.model.layers[1].mlp.gate is None and peer.model.layers[1].mlp.shared_expert is None, "rolled back"
    raw2 = {k: dict(v) for k, v in _raw_of(host, [1])[1].items()}
    raw2["model.layers.1.mlp.gate"]["weight"] = torch.zeros(6 * 8 * 4, dtype=torch.uint8)[: 6 * 8 * 2]      # half the bytes of an fp32 [6, 8]
    with pytest.raises(ValueError, match="the host sent"):
        SV.materialize_moe_dense(peer, [1], raw2)
    blk = peer.model.layers[3].mlp
    object.__setattr__(blk, "_pf2b_builds", {})
    with pytest.raises(SH.StageWeightMismatch, match="no router and no build"):
        SV.materialize_moe_dense(peer, [3], raw)
    # a model without a separate shared expert: only the router
    host_ns, peer_ns = _Tree(peer=False, shared=False), _Tree(peer=True, shared=False)
    paths, raw = _raw_of(host_ns, [0])
    assert paths == ["model.layers.0.mlp.gate", "model.layers.0.mlp.shared_expert_gate"]
    assert len(SV.materialize_moe_dense(peer_ns, [0], raw)) == 1 and peer_ns.model.layers[0].mlp.shared_expert is None


def test_the_construction_site_keeps_the_builds_and_the_release_set_leaves_the_moe_dense_on_the_host():
    import inspect

    from flliper.srt import formhp_pf2b_densefree as DF
    from flliper.srt import formhp_pf2b_swapbuild as SB
    from flliper.srt.models import qwen2_moe

    src = inspect.getsource(qwen2_moe.Qwen2MoeSparseMoeBlock.__init__)
    assert '_pf2b_builds["gate"]' in src and '_pf2b_builds["shared_expert"]' in src and "tp_rank=0, tp_size=1" in src
    assert "moe_dense=False" in inspect.getsource(DF.sources_for_plan)
    assert inspect.signature(SB.dense_need).parameters["moe_dense"].default is True


def test_a_padded_tail_block_fits_the_stages_static_metadata():
    """(30) device Z1B54: the first pass that ran through all three cards died at its padded tail -- 'micro-batch of 2048 rows / 2 requests exceeds the static
    metadata (2048 / 1)'. A block narrower than the width carries one scratch segment (req -1) behind its real rows: one request more than the episode has."""
    from types import SimpleNamespace as NS

    from flliper.srt import formhp_pf2b_meta as MT
    from flliper.srt import formhp_pf2b_program as PG
    from flliper.srt import formhp_pf2b_stagesvc as SV

    order = NS(width=8, max_reqs=1)
    assert SV.stage_meta_reqs(order) == 2
    from flliper.srt import formhp_pf2b_passes as PS

    blocks = PG.micro_batch_blocks([[(0, 13, 4)]], 8, 0, 4, episode=1, grain=4, pad_slot=True)      # one request, 13 rows after a prefix of 4
    blocks = [PS._pad_block(b, 8) for b in blocks]                                                  # what EpisodePasses.pass_blocks does (part 4c)
    assert [int(b.rows) for b in blocks] == [8, 8] and [len(b.segs) for b in blocks] == [1, 2] and int(blocks[-1].segs[-1].req) < 0
    slot = {0: 1, -1: 2}
    spec = MT.batch_spec(blocks[-1], lambda o: slot[o], lambda o, p, n: list(range(100 * (o + 2) + p, 100 * (o + 2) + p + n)))
    assert spec.bs == 2 and spec.rows == 8
    with pytest.raises(ValueError, match="exceeds the static metadata"):
        MT.StageMeta(8, int(order.max_reqs)).fill(spec)                                             # the old size
    meta = MT.StageMeta(8, SV.stage_meta_reqs(order))
    meta.fill(spec)
    assert meta.req_pool_indices[:2].tolist() == [1, 2] and meta.extend_seq_lens[:2].tolist() == [5, 3]


def test_the_hosts_state_index_is_int64_for_the_state_out_scatter():
    """(31) device Z1B55: the first PF2b pass that reached its end aborted in the host's STATE_OUT landing -- 'index_copy_(): Expected a long tensor for
    index, but got Int'. The request pool's mamba mapping is int32; the gather takes it, the scatter does not."""
    from types import SimpleNamespace as NS

    from flliper.srt import formhp_pf2b_exec as EX
    from flliper.srt.pdflip import p_layer_split as PLS

    rtp = NS(req_index_to_mamba_index_mapping=torch.arange(8, dtype=torch.int32) + 3,
             get_mamba_indices=lambda i: (torch.arange(8, dtype=torch.int32) + 3)[i.long()])
    hp = EX.HostPools.__new__(EX.HostPools)
    hp.rtp = rtp
    idx = EX.HostPools.state_idx(hp, 2)
    assert idx.dtype == torch.int64 and idx.tolist() == [5]
    buf = torch.zeros(8, 4)
    PLS.scatter_rows(buf, idx, torch.ones(1, 4))                     # the call that raised on the device
    assert buf[5].tolist() == [1.0] * 4 and float(buf.sum()) == 4.0
    with pytest.raises(RuntimeError, match="long"):
        PLS.scatter_rows(torch.zeros(8, 4), idx.to(torch.int32), torch.ones(1, 4))


# ---- (32) no device read / no stream sync in the stage's teardown and round path; (33) the finite probe -------------------------------------------
def test_the_stage_allocator_knows_its_runs_without_reading_the_card():
    """(32) device Z1B55, rank 1: the END's close thread stood in ``int(locs.min())`` on the default stream (the round loop's flag waits have no
    deadline). The run is known on the host side; ``loc_of`` no longer reads the card per micro-batch either."""
    from types import SimpleNamespace as NS

    from flliper.srt import formhp_pf2b_meta as MT
    from flliper.srt import formhp_pf2b_stagesvc as SV

    al = SV.BumpTokenAllocator(64, 4)
    a, b = al.alloc(16), al.alloc(8)
    assert al.run_of(a) == (1, 17) and al.run_of(b) == (17, 25) and al.run_of(torch.arange(1, 17)) is None

    class NoRead(torch.Tensor):
        pass

    def boom(*_a, **_k):
        raise AssertionError("a device read in free")

    orig_min, orig_max = torch.Tensor.min, torch.Tensor.max
    torch.Tensor.min, torch.Tensor.max = boom, boom
    try:
        al.free(a)
        al.free(b)
    finally:
        torch.Tensor.min, torch.Tensor.max = orig_min, orig_max
    assert al.free_runs == [(1, 64)] and al.run_of(a) is None
    al.free(torch.arange(1, 5))                                   # a tensor of another origin: read, as before
    assert al.free_runs == [(1, 64)]

    rpool = SV.StageReqPool(4, 32, device="cpu")
    sl = MT.RunnerSlots(NS(req_to_token_pool=rpool, token_to_kv_pool_allocator=SV.BumpTokenAllocator(64, 1)), 16, scratch_rows=8)
    assert sl.loc_of(0, 3, 4) == [4, 5, 6, 7] and sl.start[0] == 1
    sl.base[0] = None                                             # the slots come from the run, not from the tensor
    assert sl.loc_of(0, 0, 2) == [1, 2]


def test_the_round_path_knows_when_a_stage_episodes_streams_are_open(monkeypatch):
    """(32) device Z1B55, rank 2: the round loop stood in empty_cache (it waits for every recorded stream event) while the stage's STATE_OUT waited for
    a credit the aborted host never wrote -- and the END is applied by that very loop. While a stage is built or its close runs, the trim is skipped."""
    import concurrent.futures as cf
    from types import SimpleNamespace as NS

    from flliper.srt import formhp_peer_vram as PV
    from flliper.srt import formhp_pf2b_stagesvc as SV

    monkeypatch.setitem(SV._SVC, "svc", None)
    assert SV.streams_open() is False
    svc = NS(built=object(), close_fut=None)
    monkeypatch.setitem(SV._SVC, "svc", svc)
    assert SV.streams_open() is True
    fut = cf.Future()
    svc.built, svc.close_fut = None, fut
    assert SV.streams_open() is True, "the close still runs"
    fut.set_result(None)
    assert SV.streams_open() is False
    monkeypatch.setitem(PV._PF2B_OPEN, "fn", None)
    monkeypatch.setitem(PV._PF2B_OPEN, "tried", False)
    svc.built = object()
    assert PV._pf2b_streams_open() is True
    svc.built = None
    assert PV._pf2b_streams_open() is False
    import inspect

    src = inspect.getsource(PV.round_start)
    assert src.index("_pf2b_streams_open()") < src.index("CF.trim_general_cache("), "asked before the trim"


def test_the_finite_probe_names_the_step_that_breaks_the_values():
    """(33) device Z1B54 / Z1B55: 'MoE INPUT already non-finite in 2048 rows' at the stage's first layer. The probe says which of stream / weights /
    state / layer step is not finite; the trace is taken away after the block."""
    from flliper.srt import formhp_pf2b_meta as MT

    ok, bad = torch.ones(3, 4), torch.tensor([[1.0, float("nan")], [1.0, 2.0], [float("inf"), 0.0]])
    assert MT.finite(ok) is True and MT.finite(bad) is False and MT.finite(torch.arange(3)) is None and MT.finite((ok, [bad])) is False
    assert MT.finite(object()) is None and MT.bad_rows(ok) == "ok" and MT.bad_rows(bad) == "BAD(2/3)"
    assert MT.bad_tensors([("a", ok), ("b", bad), ("c", torch.arange(2))]) == (2, ["b"])

    class Layer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear_attn = torch.nn.Identity()

        def _prepare_qwen4_exp_attn(self, h, r, fb, ple_batch=None):
            return h, r

        def _prepare_qwen4_exp_mlp(self, h, r, fb):
            return h / torch.zeros_like(h), r                       # the step that breaks them (x / 0)

        def _run_qwen4_exp_mlp(self, h, fb):
            return h

        def _postprocess_qwen4_exp_layer(self, h, r, fb):
            return h, r

        def forward(self, h):
            h, r = self._prepare_qwen4_exp_attn(h, None, None)
            h = self.linear_attn(h)
            h, r = self._prepare_qwen4_exp_mlp(h, r, None)
            h = self._run_qwen4_exp_mlp(h, None)
            return self._postprocess_qwen4_exp_layer(h, r, None)

    lay = Layer()
    with MT.layer_trace(lay) as tr:
        lay(torch.ones(2, 3))
    assert [(n, i, o) for n, i, o in tr] == [("_prepare_qwen4_exp_attn", True, True), ("linear_attn", True, True),
                                           ("_prepare_qwen4_exp_mlp", True, False), ("_run_qwen4_exp_mlp", False, False),
                                           ("_postprocess_qwen4_exp_layer", False, False)]
    assert "prepare_mlp:ok>BAD" in MT.trace_words(tr)
    assert "_prepare_qwen4_exp_mlp" not in lay.__dict__ and not lay.linear_attn._forward_hooks, "everything taken away again"
    with pytest.raises(KeyError):
        with MT.layer_trace(lay):
            raise KeyError("forward")
    assert "_run_qwen4_exp_mlp" not in lay.__dict__ and not lay.linear_attn._forward_hooks


# ---- (34) one layout of the write-back payload on both sides ---------------------------------------------------------------------------------------
def _host_pools_double(extra_state=True, conv_shape=(6, 4), temporal_dtype=torch.float32):
    from types import SimpleNamespace as NS

    from flliper.srt import formhp_pf2b_exec as EX

    slots = 5
    cache = NS(conv=[torch.zeros(slots, *conv_shape, dtype=torch.bfloat16)], temporal=torch.zeros(slots, 6, 2, 2, dtype=temporal_dtype),
               replayssm_d=torch.zeros(9, 3) if extra_state else None, intermediate_ssm=torch.zeros(7, 6, 2, 2) if extra_state else None)
    hp = EX.HostPools.__new__(EX.HostPools)
    hp.rtp = NS(mamba2_layer_cache=lambda l: cache)
    hp.kvp = NS(qsa_compressed_k_buffer_pool=[torch.zeros(8, 1, 8, dtype=torch.bfloat16)], qsa_key_state_buffer_pool=[torch.zeros(16, 1, 8, dtype=torch.bfloat16)],
                full_attention_layer_id_mapping={3: 0}, get_key_buffer=lambda l: torch.zeros(32, 1, 20, dtype=torch.uint8),
                get_value_buffer=lambda l: torch.zeros(32, 1, 20, dtype=torch.uint8))
    hp.ratio, hp._pairs = 4, {}
    return hp


def _stage_geo(conv=(6, 4), temporal_dtype=torch.float32):
    from flliper.srt import formhp_pf2b_pools as PO

    return PO.HostGeometry(kv_row=(1, 20), kv_dtype=torch.uint8, qsa_ck_row=(1, 8), qsa_ck_dtype=torch.bfloat16, qsa_ratio=4, qsa_ks_rows_per_req=4,
                           state_fields=(("conv", conv, torch.bfloat16), ("temporal", (6, 2, 2), temporal_dtype)))


def test_the_host_hands_the_gdn_state_a_stage_holds_and_the_layouts_are_compared_before_an_episode():
    """(34) device Z1B56, the finite probe: 'state_in=BAD[...]', 'linear_attn: ok>BAD'. The host handed every tensor of its layer cache (under a
    speculative drafter: conv, temporal, the spec replay ring, the spec intermediates); a stage holds conv + temporal -- two layouts of one payload."""
    from flliper.srt import formhp_pf2b_exec as EX
    from flliper.srt import formhp_pf2b_program as PG

    hp = _host_pools_double()
    st = hp.state_of(4)
    assert len(st) == 2 and tuple(st[0].shape[1:]) == (6, 4) and tuple(st[1].shape[1:]) == (6, 2, 2), "conv + temporal, nothing else"
    geo = _stage_geo()
    assert EX.layout_mismatch(hp, geo, [3], [4]) is None
    # the two sides now derive the SAME spec for the state part
    host_spec = PG.payload_spec([], [4], hp.kv_of, hp.state_of, 0, 1, gdn_wb=True)
    assert [(k, s, d) for k, s, d in host_spec] == [(host_spec[0][0], (1, 6, 4), torch.bfloat16), (host_spec[1][0], (1, 6, 2, 2), torch.float32)]
    # every difference is named
    assert "GDN state 'conv'" in EX.layout_mismatch(hp, _stage_geo(conv=(6, 3)), [3], [4])
    assert "GDN state 'temporal'" in EX.layout_mismatch(hp, _stage_geo(temporal_dtype=torch.bfloat16), [3], [4])
    bad_kv = _stage_geo()
    bad_kv = type(bad_kv)(**{**bad_kv.__dict__, "kv_row": (1, 24)}) if hasattr(bad_kv, "__dict__") else bad_kv
    assert "K row of layer 3" in (EX.layout_mismatch(hp, bad_kv, [3], [4]) or "")
    hp2 = _host_pools_double()
    hp2.rtp.mamba2_layer_cache = lambda l: (_ for _ in ()).throw(KeyError("no layer"))
    assert "layout unreadable" in EX.layout_mismatch(hp2, geo, [3], [4])


def test_59_the_wave_asks_the_store_to_read_the_next_layer_ahead(monkeypatch):
    """(59) after a layer's lanes are computed the store is asked to read the NEXT layer's absent experts ahead (the executor's layer order; after the last
    layer the first again); a store without ``read_ahead`` (the shared ring) is left alone."""
    r = _rig(monkeypatch, HOST, wave=4, cache=E)
    asked = []
    r.st.read_ahead = lambda keys: asked.append(list(keys)) or len(keys)
    r.fw.layers = [0, 1, 2]
    r.fw.next_fn = lambda layer: ((r.fw.layers[(r.fw.layers.index(layer) + 1) % 3]), [7, 8, 9])
    parts = LS.host_parts(r.rt, r.fw, TIER_HOST)
    parts(1, r.h, r.ids, r.w)
    assert asked == [[(2, 7), (2, 8), (2, 9)]] and r.fw.stats["ahead"] == 3
    parts(1, r.h[:2], r.ids[:2], r.w[:2])                                      # every block of the layer asks again (the store skips what it has)
    assert len(asked) == 2
    del r.st.read_ahead
    parts(0, r.h, r.ids, r.w)
    assert len(asked) == 2                                                     # no read_ahead on the store: nothing asked
    snd = LS.host_sender(r.rt, None, store=r.st, codec_fn=r.fw.codec_fn, device=torch.device("cpu"), hidden=H, host_tier=TIER_HOST, episode=7, wave=4)
    snd.form_wave.layers = [0, 1, 2]
    nxt, exps = snd.form_wave.next_fn(2)
    assert nxt == 0 and exps == sorted(set(range(E)) - set(HOST[0]))           # after the last layer the first; the experts the 5090 does not hold of it
    assert snd.form_wave.next_fn(0)[0] == 1 and snd.form_wave.next_fn(1)[0] == 2


def test_61_where_the_experts_of_a_stage_cards_layers_lie(monkeypatch):
    """(61) an instrument for the swap card <-> card (plan steps 4 / 5): per stage card the tier that holds each expert of its layers at the plan."""
    import numpy as np

    from flliper.srt.formhp_placement import TIER_CPU, TIER_PEER2

    T_ = np.full((4, 8), TIER_CPU, dtype=np.uint8)
    T_[2, :3] = TIER_PEER1          # card 1 (tier peer1) holds 3 experts of its layer 2 ...
    T_[2, 3:5] = TIER_HOST          # ... 2 lie on the 5090, 3 on the cpu tier
    T_[3, :] = TIER_PEER2           # card 1's layer 3 lies wholly on the other 3080
    assert LS.tier_counts(T_, [2]) == {"peer1": 3, "host": 2, "cpu": 3}
    line = LS.where_line(T_, {1: [2, 3]}, {1: TIER_PEER1})
    assert line == "card=1 layers=2 experts=16: own=3 peer2=8 cpu=3 host=2"


def test_231_the_test_switch_computes_the_layer_without_the_resident_experts(monkeypatch):
    """formhp-pf2b-hostresident-1125: Z1D33, episode 11 -- the one episode of the boot whose room did not grow ran with 'resident=221 (2 %)'
    from its READY to its end and answered '0.005 Sekunden' for '0.03 s'; the others dropped to 'resident=26' at the READY and answered right.
    FLLIPER_FORMHP_PF2B_LB_HOST_RESIDENT=0: no lane is taken from a resident row -- the same sum, every routed expert out of the stream; the census
    names every expert as missing. Default: as before."""
    r = _rig(monkeypatch, HOST, wave=4)
    routed = {int(e) for e in r.ids.reshape(-1).tolist()}
    monkeypatch.setenv(LS.HOST_RESIDENT_ENV, "0")
    own, rest = LS.host_parts(r.rt, r.fw, TIER_HOST)(0, r.h, r.ids, r.w)
    assert float(own.abs().sum()) == 0.0 and torch.allclose(rest + r.sh, _full(r, 0), atol=1e-3)
    assert sorted({e for _l, e in r.st.taken}) == sorted(routed), "every routed expert is streamed, the ones the card holds too"
    n, missing, _ = LS.host_census(r.rt, TIER_HOST)(0)
    assert n == 0 and len(missing) == E
    monkeypatch.delenv(LS.HOST_RESIDENT_ENV, raising=False)
    n, missing, _ = LS.host_census(r.rt, TIER_HOST)(0)
    assert n == len(HOST[0]) and len(missing) == E - len(HOST[0])
