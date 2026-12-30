"""formhp-hostslots-1026: no FIXED prefill-chunk post while the chunk room lends the chunk from the host expert slots.

formb66 (boot_..._1121607d80_1026_213135.D.log): ``rank 0 [host] budget 31.09 GiB = fixed 18.07 + expert space 13.02 -> 105
slots`` -- the fixed posts carried a 16384-row chunk's peak (allocator cache 3.042 GiB, PLE conv 0.626, HC mix 0.030) while
``FORMHP-CHUNK-ROOM host expert slots give 3366 MiB`` lent the same chunk again. formb69 (..._5ab17f6914_1026_215104.D.log):
the room was sized for the plan's 16384-row peak of an almost fully cached prompt and stayed 30 s after the prefill.
"""

import types

import pytest

from flliper.srt import formhp_chunk_fit as cf
from flliper.srt import formhp_kv_elastic as ke
from flliper.srt import formhp_plan as P

MIB = 1 << 20


def _formb66_posts():
    """The posts the formb66 plan printed (FORMHP-PLAN post ... lines), from the measured Form B posts at a 16384-row chunk."""
    posts = P.FormHPPosts.measured_formb(mtp_gib=4.856, context_tokens=65536, prefill_chunk_tokens=16384)
    posts = posts.with_post("dense_gib", 6.848, "geometry", "formb66").with_post("embed_head_gib", 2.368, "geometry", "formb66")
    posts = posts.with_post("gdn_spec_state_gib", 2.147, "geometry", "formb66")
    posts = posts.with_post("dense_fp8_savings_gib", 3.313, "geometry", "formb66")
    posts = posts.with_post("dflash2_gib", 1.25, "measured", "formb66")
    return posts.with_post("dflash2_draft_kv_gib", 1081.1 / 1024, "geometry", "formb66")


def _solve(posts, host_reserve_mib):
    cards = [P.FormHPCard(0, "rank0", 32607 - host_reserve_mib, "host"), P.FormHPCard(1, "rank1", 20480, "peer"),
             P.FormHPCard(2, "rank2", 20480, "peer")]
    return P.solve_form_hp(cards, posts, P.QWEN38_FLASH_NEXT_GEOMETRY, P.FormHPLevers(), drafter="dflash2",
                           dense_precision="fp8", head_precision="fp8", host_only_heads=True)


def test_repro_formb66_the_fixed_chunk_posts_cost_22_host_slots(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_WIDE_ROUND", "0")        # nemochonk-1223: that boot had no one-request round to book
    monkeypatch.setenv("FLLIPER_FORMHP_PENALTY", "0")           # (nor did it count penalties on the card)
    posts = _formb66_posts()
    assert posts.allocator_cache_gib == pytest.approx(3.042, abs=1e-3)
    # regr-1031: the formb66 boot printed 0.626 GiB (2 copies); 0d34c92a1 (formhp-hcpeak-1028, intended) books the PLE conv input x as
    # the 3rd copy = 0.939 GiB at this chunk. The slot numbers below follow the planner as it is now (formb66 itself: 105 / 127 / 107 / 129);
    # the chunk posts still cost ~25 host slots (the third copy is +3 of them)
    assert posts.ple_conv_transient_gib == pytest.approx(0.939, abs=1e-3)
    assert posts.hc_mix_transient_gib == pytest.approx(0.030, abs=1e-3)
    before = _solve(posts, 768)
    assert before.fixed_gib[0] == pytest.approx(19.73, abs=0.005) and before.slots[0] == 91  # formb66 printed 18.07 / 105
    after = _solve(P.chunk_room_posts(posts), 768)
    assert after.fixed_gib[0] == pytest.approx(16.74, abs=0.005)
    assert after.slots[0] == 116 and after.slots[1:] == before.slots[1:]  # the peers do not move (formb66: 15.39 / 127)
    # formb69 (reserve 512 MiB): 107 -> 129 then, 93 -> 118 now
    assert _solve(posts, 512).slots[0] == 93 and _solve(P.chunk_room_posts(posts), 512).slots[0] == 118


def test_no_fixed_chunk_post_under_the_chunk_room_only_the_decode_cache():
    posts = P.chunk_room_posts(_formb66_posts())
    assert posts.allocator_cache_gib == pytest.approx(P.DECODE_ALLOC_CACHE_MIB / 1024.0)
    assert P.DECODE_ALLOC_CACHE_MIB == 1044.0  # formb16 census reserved 29688 - allocated 28644
    assert posts.ple_conv_transient_gib == 0.0 and posts.hc_mix_transient_gib == 0.0
    kind, note = posts.source_of("allocator_cache_gib")
    assert kind == "measured" and "DECODE" in note and "FORMHP-CHUNK-ROOM" in note
    assert posts.source_of("hc_mix_transient_gib")[0] == "geometry"
    terms_line = P.post_source_lines(posts)
    assert any("allocator_cache_gib" in ln and "DECODE" in ln for ln in terms_line)
    # the decode cache never grows a post that was smaller; posts without a separate cache post come back unchanged
    small = posts.with_post("allocator_cache_gib", 0.5, "measured", "x")
    assert P.chunk_room_posts(small).allocator_cache_gib == 0.5
    spec = P.FormHPPosts.section_2_3(mtp_gib=2.51)
    assert P.chunk_room_posts(spec) is spec


def test_boot_plan_drops_the_chunk_posts_with_the_room_and_keeps_them_without():
    from flliper.srt import formhp_construct as C

    kw = dict(budgets_mib=(32607, 20480, 20480), card_names=("rank0", "rank1", "rank2"), user_reserve_mib=(768, 0, 0),
              context_tokens=65536, prefill_chunk_tokens=16384, drafter="dflash2", dense_precision="fp8",
              head_precision="fp8", layer_slots=False, host_only_heads=True)
    on = C.solve_boot_plan(C.BootInputs(chunk_room=True, **kw))
    off = C.solve_boot_plan(C.BootInputs(chunk_room=False, **kw))
    assert on.plan.posts.ple_conv_transient_gib == 0.0 and on.plan.posts.hc_mix_transient_gib == 0.0
    assert on.plan.posts.allocator_cache_gib == pytest.approx(1044.0 / 1024.0)
    assert off.plan.posts.allocator_cache_gib > 2.9 and off.plan.posts.ple_conv_transient_gib > 0.6
    gained = off.plan.fixed_gib[0] - on.plan.fixed_gib[0]
    assert gained == pytest.approx(off.plan.posts.allocator_cache_gib - 1044.0 / 1024.0
                                   + off.plan.posts.ple_conv_transient_gib + off.plan.posts.hc_mix_transient_gib)
    assert on.plan.slots[0] - off.plan.slots[0] >= 21
    assert any(n.startswith("chunk room ON (formhp-hostslots-1026)") for n in on.notes)
    assert not any("FORMHP-PLE-CONV booked" in n for n in on.notes)
    assert any("FORMHP-PLE-CONV booked" in n for n in off.notes)


# ------------------------------------------------------------------------------------------------------------------------------
# the room: the measured need of the real chunk, back at once
# ------------------------------------------------------------------------------------------------------------------------------
class _Arena:
    slots_boot = 132

    @staticmethod
    def mapped(k):
        return int(k) * 48 * int(2.6367 * MIB)


class _Ex:
    def __init__(self, transient=0):
        self.transient = transient
        self.k = 92
        self.arena = _Arena()
        self.calls = []

    def set_transient(self, n):
        self.calls.append(n)
        self.transient = n


_NEED = cf.need_bytes


def _plan(rows):  # the real plan's shape at formb69: 6173 MiB at 15872 rows
    return int((2600 + 0.225 * rows) * MIB)


def _fit(monkeypatch, ex, avail_mib, sample=None):
    import sys

    monkeypatch.setattr(ke, "installed", lambda: ex)
    monkeypatch.setattr(cf, "plan_need_bytes", _plan)
    monkeypatch.setattr(cf, "need_bytes", lambda rows, s, plan=_plan: _NEED(rows, s, plan))
    torch_stub = types.SimpleNamespace(cuda=types.SimpleNamespace(synchronize=lambda: None, empty_cache=lambda: None,
                                                         is_available=lambda: False))  # no card: the give-back is not driver-bound
    monkeypatch.setitem(sys.modules, "torch", torch_stub)
    f = cf.ChunkFit(16384, 64)
    f._avail = avail_mib * MIB
    f.sample = sample
    return f


def test_repro_formb69_a_measured_chunk_trims_the_held_room(monkeypatch):
    # formb69: room 3429 MiB for the plan's 16384-row need; with the room the card had 6578 MiB avail and the chunks
    # ran on ~1.7 GiB. Without a measurement the plan's need never trims the room ...
    ex = _Ex(transient=3429 * MIB)
    f = _fit(monkeypatch, ex, 6578)
    f.room(15872, 87126)
    assert ex.calls == []
    # ... a measured sample does: the room is the chunk's measured need less what the card has without it
    f.sample = (15872, 1700 * MIB)
    f.room(16384, 87126)
    assert len(ex.calls) == 1
    need = _NEED(16384, f.sample, _plan)
    assert ex.calls[0] == max(0, 3429 * MIB + need - (6578 - cf.NEAR_OOM_MIB) * MIB)
    # a trim smaller than one step is not worth a remap
    ex2 = _Ex(transient=3429 * MIB)
    f2 = _fit(monkeypatch, ex2, 6578, sample=(15872, int(6173 * MIB * 0.97)))
    f2.room(15872, 87126)
    assert ex2.calls == []


def test_the_room_goes_back_at_once_when_no_long_prefill_is_left(monkeypatch):
    ex = _Ex(transient=3429 * MIB)
    f = _fit(monkeypatch, ex, 6578)
    f.room(16384, 0)
    assert ex.calls == [0]


def test_the_elastic_gives_a_chunk_room_back_inside_the_kv_deadband(monkeypatch):
    # formb69 "give 0 MiB (was 3429) ... ElasticRefused: shrink held 5.1/30 s after the last grow (deadband)"
    ex = ke.HostKvElastic.__new__(ke.HostKvElastic)
    ex.transient = 3429 * MIB
    ex.tokens = 239296
    ex._last_grow_t = 100.0
    ex._last_stage_grow_t = 100.0  # formhp-kvback-1030: the deadband counts from KV stage grows (this one raised the KV)
    ex.clock = lambda: 105.1
    ex.counters = {}
    ex.arena = None  # set_transient reads the arena's floors on the give-back (formhp-lendrows-1102); None = no floors to set
    ex._ahead = None  # formhp-kvahead-1027 (4cc6bc2c5): __init__ state of the KV-AHEAD plan, the bare object carries none
    ex._room_win = ke.PeakWindow()  # the room-peak window of __init__ (kvback-1030)
    assert ex.shrink_held(30.0) is not None  # the KV stage stays held
    shrunk = []
    ex.shrink = lambda tokens: shrunk.append(tokens)
    ex.set_transient(0)
    assert shrunk == [239296] and ex.transient == 0


def test_repro_formb69_a_cached_prompt_takes_no_room():
    req = types.SimpleNamespace(origin_input_ids=[0] * 87126, prefix_indices=[0] * 0, host_hit_length=86848,
                                num_matched_prefix_tokens=86848)
    assert cf.uncached_rows(req) == 278
    loaded = types.SimpleNamespace(origin_input_ids=[0] * 87126, prefix_indices=[0] * 86848, host_hit_length=86848)
    assert cf.uncached_rows(loaded) == 278  # after the load-back the device prefix contains the host part: not counted twice
    bare = types.SimpleNamespace(origin_input_ids=[0] * 5000)
    assert cf.uncached_rows(bare) == 5000  # no match yet: the whole prompt (as before)
    assert cf.uncached_rows(types.SimpleNamespace(origin_input_ids=[0] * 10, host_hit_length=99)) == 0
    again = types.SimpleNamespace(origin_input_ids=[0] * 5000, output_ids=[1] * 40000, prefix_indices=[0] * 4000)
    assert cf.uncached_rows(again) == 41000  # retracted in its answer: that is read again as well, and booked


def test_the_room_goes_back_when_it_no_longer_saves_two_chunks(monkeypatch):
    # formhp-hostslots2-1027 (formb74: 2158 MiB held for a 1280-row chunk; formb75 1392 MiB for a 1792-row rest):
    # the room is kept only while it saves the >= 2 chunks it was taken for; the decided chunk keeps what it needs
    # formhp-roomhold-1027: with the linger the rest KEEPS the room (formb82: the next long prompt needs it again) -- the
    # band's own arithmetic is pinned here with the linger off (FLLIPER_FORMHP_CHUNK_ROOM_LINGER_S=0, the earlier behaviour)
    ex0 = _Ex(transient=2158 * MIB)
    f0 = _fit(monkeypatch, ex0, 2158 + 3000, sample=(4096, 3000 * MIB))
    f0.room(4480, 1280)
    assert ex0.calls == []
    monkeypatch.setattr(cf, "room_linger_s", lambda: 0.0)
    ex = _Ex(transient=2158 * MIB)
    f = _fit(monkeypatch, ex, 2158 + 3000, sample=(4096, 3000 * MIB))
    f.room(4480, 1280)  # a 1280-row rest: without the room it still runs in one or two chunks
    assert ex.calls and ex.calls[-1] < 2158 * MIB
    # a long rest keeps it (the band is symmetric: taken for >= 2 saved chunks, kept while it saves them)
    ex2 = _Ex(transient=2158 * MIB)
    f2 = _fit(monkeypatch, ex2, 2158 + 3000, sample=(4096, 3000 * MIB))
    assert f2._room_saves(2158 * MIB, 16384, 80000) >= 2


def test_repro_formb77b_a_70k_prompt_takes_the_room_despite_a_leftover(monkeypatch):
    # formhp-hostslots3-1027, formb77b (..._bbb5fddf5e_1026_234423.D.log): 56 MiB left from a partial give-back,
    # "FORMHP-CHUNK-FIT rows=2304 ... avail=2152 MiB ... measured 2640 MiB at 1893 rows small=1745 MiB" and every decision
    # "keep 56 MiB ... cause=saves-few" -> the 70k prompt ran in ~2.3k-row chunks (cold_h2d per chunk, 1300-1650 tok/s)
    import sys

    torch_stub = types.SimpleNamespace(cuda=types.SimpleNamespace(synchronize=lambda: None, empty_cache=lambda: None,
                                                                 is_available=lambda: False))
    monkeypatch.setitem(sys.modules, "torch", torch_stub)
    monkeypatch.setattr(ke, "installed", lambda: ex)
    ex = _Ex(transient=56 * MIB)
    f = cf.ChunkFit(16384, 64)
    f.sample, f.demand_mib_per_row = (1893, 2640 * MIB), None
    f._avail = 2152 * MIB
    rows_fit = cf.fit_rows(16384, f._avail, 64, f.sample)
    assert rows_fit < 4096  # the formb77b chunk without a room
    f.room(rows_fit, 69648)
    assert ex.calls and ex.transient > 56 * MIB  # the room grows for the 16384-row target
    # with the lent bytes free, the next chunk is a big one
    big = cf.fit_rows(16384, f._avail + ex.transient - 56 * MIB, 64, f.sample)
    assert big >= 12288, big
    # it stays while the rest still needs it, and goes back after the last big chunk (at runtime avail holds the lent bytes)
    f._avail = 2152 * MIB + ex.transient - 56 * MIB
    assert f._room_saves(ex.transient, 16384, 30000) >= 2
    assert f._room_saves(ex.transient, 3008, 3008) < 2
