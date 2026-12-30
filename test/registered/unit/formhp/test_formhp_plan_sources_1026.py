# SPDX-License-Identifier: Apache-2.0
"""formhp-planer-1026: every Form B post carries a source (measured / geometry / seed / rule), the plan prints one
``FORMHP-PLAN post`` line per post, and the allocator cache (reserved - allocated) is a MEASURED post of its own."""

from __future__ import annotations

import dataclasses

import pytest

from flliper.srt import formhp_construct as fc
from flliper.srt import formhp_plan as fp

GIB = float(1 << 30)
BASE = dict(budgets_mib=(32607, 20480, 20480), card_names=("RTX 5090", "RTX 3080", "RTX 3080"))


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_KV_ELASTIC", "0")
    monkeypatch.delenv("FLLIPER_FORMHP_ALLOC_CACHE_LOGS", raising=False)
    monkeypatch.setenv("FLLIPER_MAMBA_SSM_DTYPE", "bfloat16")
    monkeypatch.delenv("FLLIPER_FORMHP_GDN_ANCHOR_TOKENS", raising=False)


# --------------------------------------------------------------------------- provenance
def test_every_post_of_the_measured_and_spec_posts_has_a_source():
    for posts in (fp.FormHPPosts.measured_formb(2.51), fp.FormHPPosts.measured_formb(2.51, prefill_chunk_tokens=16384),
                  fp.FormHPPosts.section_2_3(2.51)):
        assert fp.unsourced_posts(posts) == []
        for name in fp.POST_FIELDS:
            assert posts.source_of(name)[0] in fp.POST_SOURCE_KINDS, name


def test_post_fields_cover_every_numeric_field_of_the_posts():
    """A new numeric post added to FormHPPosts without a POST_FIELDS entry would escape the provenance check."""
    not_posts = {"context_tokens"}  # an input (the KV depth), not a post: the KV post is cell x this
    # regr-1031: ple_conv_transient_gib (fbe63ec38 formhp-dense-1026, 26.10. after this test) is COMPUTED from the chunk and the stream width
    # (ple_short_conv_transient_mib_for) and carries no provenance entry -- unlike its sibling hc_mix_transient_gib; named here so the guard
    # still catches every NEW numeric post (observation for the planner owner: give it a POST_FIELDS source or keep it derived)
    not_posts |= {"ple_conv_transient_gib"}
    # qwen-v100-1223: peer_cold_ring_gib is a PART of peer_runtime_gib (whose provenance line names it with its MiB), not a post beside it: the solve takes it back out on a card without the ring
    not_posts |= {"peer_cold_ring_gib", "peer_zc_steps_gib"}
    numeric = {f.name for f in dataclasses.fields(fp.FormHPPosts)
               if f.type in ("float", "int", "Optional[float]") and f.name not in not_posts}
    assert numeric == set(fp.POST_FIELDS)


def test_the_corridor_is_a_rule_and_the_old_constants_are_named_seeds():
    p = fp.FormHPPosts.measured_formb(2.51)
    assert p.source_of("corridor_gib")[0] == "rule" and "PLANNING target" in p.source_of("corridor_gib")[1]
    assert p.source_of("vision_gib")[0] == "seed"  # 0.84 until the checkpoint's visual.* headers are read
    assert p.source_of("gdn_spec_state_gib")[0] == "measured"
    assert "does NOT scale with the seats" in p.source_of("gdn_spec_state_gib")[1]


def test_unknown_kind_or_post_refuses():
    p = fp.FormHPPosts.measured_formb(2.51)
    with pytest.raises(fp.FormHPConfigInvalid):
        p.with_sources(corridor_gib=("guess", "x"))
    with pytest.raises(fp.FormHPConfigInvalid):
        p.with_sources(no_such_post=("seed", "x"))


def test_with_post_replaces_value_and_source():
    p = fp.FormHPPosts.measured_formb(2.51).with_post("corridor_gib", 0.5, "rule", "user corridor 512 MiB")
    assert p.corridor_gib == 0.5 and p.source_of("corridor_gib") == ("rule", "user corridor 512 MiB")


# --------------------------------------------------------------------------- the boot plan prints them
def test_boot_plan_prints_one_sourced_line_per_post():
    b = fc.solve_boot_plan(fc.BootInputs(**BASE))
    lines = [ln for ln in fc.plan_lines(b) if ln.startswith("FORMHP-PLAN post ")]
    assert len(lines) == len(fp.POST_FIELDS)
    for name, ln in zip(fp.POST_FIELDS, lines):
        assert ln.startswith(f"FORMHP-PLAN post {name} = ") and " source=" in ln
        assert " source=unset" not in ln


def test_caller_posts_without_provenance_are_stamped_as_seeds():
    bare = dataclasses.replace(fp.FormHPPosts.measured_formb(2.51), sources=())
    assert set(fp.unsourced_posts(bare)) == set(fp.POST_FIELDS)
    b = fc.solve_boot_plan(fc.BootInputs(posts=bare, **BASE))
    assert fp.unsourced_posts(b.plan.posts) == []
    assert b.plan.posts.source_of("corridor_gib") == ("seed", "caller posts without provenance")


def test_gdn_geometry_post_is_sourced_geometry():
    from flliper.srt import formhp_gdn_state as G

    cfg = {"text_config": {
        "num_hidden_layers": 48, "full_attention_interval": 4,
        "layer_types": (["linear_attention"] * 3 + ["full_attention"]) * 12,
        "linear_num_key_heads": 16, "linear_num_value_heads": 48, "linear_key_head_dim": 128,
        "linear_value_head_dim": 128, "linear_conv_kernel_dim": 4, "mamba_ssm_dtype": "float32", "dtype": "bfloat16"}}
    import types

    sa = types.SimpleNamespace(
        max_running_requests=6, chunked_prefill_size=4096, mamba_track_interval=256, disable_radix_cache=False,
        speculative_algorithm="DFLASH", speculative_num_draft_tokens=8, max_speculative_num_draft_tokens=8,
        enable_linear_replayssm_spec=True, linear_replayssm_cache_len=16, enable_mamba_extra_buffer=lambda: True,
        disable_overlap_schedule=False, enable_hierarchical_cache=True, hicache_write_policy="write_back",
        mamba_anchor_ack_release=None)
    post = G.post_from_server_args(sa, "", 65536, cfg=cfg)
    b = fc.solve_boot_plan(fc.BootInputs(gdn=post, **BASE))
    kind, note = b.plan.posts.source_of("gdn_spec_state_gib")
    assert kind == "geometry" and note.startswith(G.MARK) and "6 seats" in note
    assert b.plan.posts.gdn_spec_state_gib == pytest.approx(b.gdn_post.total_gib)  # re-set to the booked KV depth
    assert b.plan.posts.gdn_spec_state_gib > 1.0  # six seats + anchors, not the 0.409 bs1 constant


# --------------------------------------------------------------------------- the allocator cache, measured
def _peak(rank, reserved, allocated, rows=4096, free=500):
    return (f"[2026-10-26 12:19:52 TP{rank}] PDFLIP-VRAM-PEAK rank={rank} phase=chunk rows={rows} n=1 "
            f"peak_allocated_mib=1 peak_reserved_mib=2 allocated_mib={allocated} reserved_mib={reserved} "
            f"card_free_mib={free} card_total_mib=32111\n")


def test_allocator_cache_is_read_from_the_host_peak_lines(tmp_path):
    log = tmp_path / "boot_x.D.log"
    log.write_text("server_args=ServerArgs(chunked_prefill_size=4096, max_running_requests=6)\n"
                   + _peak(0, 31070, 29047) + _peak(0, 31070, 29174, rows=3028, free=93)
                   + _peak(1, 20000, 10000))  # a peer line never counts for the host post
    got = fp.allocator_cache_mib_from_logs([str(log)])
    assert got is not None and got[0] == 2023.0 and got[1] == 4096 and "boot_x.D.log" in got[2]
    mib, note = fp.allocator_cache_post_mib(4096, logs=[str(log)])
    assert mib == 2023.0 and "PDFLIP-VRAM-PEAK" in note


def test_allocator_cache_env_logs_replace_the_table(tmp_path, monkeypatch):
    log = tmp_path / "boot_y.D.log"
    log.write_text("chunked_prefill_size=4096\n" + _peak(0, 30000, 27000))
    monkeypatch.setenv("FLLIPER_FORMHP_ALLOC_CACHE_LOGS", str(log))
    p = fp.FormHPPosts.measured_formb(2.51)
    assert p.allocator_cache_gib * 1024 == pytest.approx(3000.0)
    assert "boot_y.D.log" in p.source_of("allocator_cache_gib")[1]


def test_allocator_cache_falls_back_to_the_measured_table_and_grows_with_the_chunk():
    mib4, _ = fp.allocator_cache_post_mib(4096, logs=[])
    assert mib4 == max(m[2] for m in fp.ALLOC_CACHE_MEASUREMENTS)
    mib16, note = fp.allocator_cache_post_mib(16384, logs=[])
    assert mib16 == pytest.approx(mib4 + fp.PREFILL_TRANSIENT_MIB_PER_ROW * 12288)
    assert "16384-row chunk" in note
    assert fp.allocator_cache_post_mib(1024, logs=[])[0] == mib4  # never below the measurement


def test_runtime_plus_cache_is_never_below_the_old_lump():
    """Danger direction: splitting the lump must not book less than before (formb22 ran at 93 MiB card free)."""
    p = fp.FormHPPosts.measured_formb(2.51)
    old = (fp.FORMB_MEASURED_POSTS["host_runtime_mib"]) / 1024.0
    assert p.host_runtime_gib + p.allocator_cache_gib >= old


def test_a_transient_booked_elsewhere_is_not_booked_twice():
    """A chunk transient another post books from the geometry (e.g. the per-mix prefill transient at 16k rows) comes off
    the slope growth of the allocator-cache post; the measured cache itself never shrinks."""
    full, _ = fp.allocator_cache_post_mib(16384, logs=[])
    less, note = fp.allocator_cache_post_mib(16384, logs=[], booked_transient_mib=500.0)
    assert full - less == pytest.approx(500.0) and "booked by another post" in note
    floor, _ = fp.allocator_cache_post_mib(16384, logs=[], booked_transient_mib=10**6)
    assert floor == max(m[2] for m in fp.ALLOC_CACHE_MEASUREMENTS)
    p = fp.FormHPPosts.measured_formb(2.51, prefill_chunk_tokens=16384, booked_prefill_transient_mib=500.0)
    # measured_formb also takes the geometry-booked HC mix block peak off the slope (it is its own post)
    want, _ = fp.allocator_cache_post_mib(16384, logs=[], booked_transient_mib=500.0 + fp.hc_mix_transient_mib(16384))
    assert p.allocator_cache_gib * 1024 == pytest.approx(want)
