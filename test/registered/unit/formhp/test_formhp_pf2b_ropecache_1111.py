# SPDX-License-Identifier: Apache-2.0
"""pf2b-prefill-1111 part 2: derivable RoPE caches are not place-swapped; the stage fills its own lazy reserve at the ARM.

Boot int9 (d78f04f825, log 065038), episodes 23/36: "place swap refused: XferRefused: card 1: no layer can free 671094784 contiguous
bytes for 'model.layers.43.indexer/rotary_emb.cos_sin_cache' within the 5". The indexer carries its attention layer's rotary_emb, so the
640 MiB cache rode in the dense collection (named_buffers) and could never fit the expert arena. vLLM registers the same cache
persistent=False and never transfers it; the receiving stage recomputes it.

Pinned (CPU):
  * the predicate names every cos_sin_cache buffer and nothing else;
  * collect_stage_weights leaves the cache on the host (parameters still move); the switch off restores the old collection;
  * load_swapped skips the cache on BOTH sides (the built reserve has another shape than the host's filled cache); off = strict as before;
  * _ensure_stage_rope fills exactly the card's QSA layers to max_ctx (the indexer shares the layer's rotary_emb), never at max_ctx 0;
  * vram() carries the CUDA stage's rope cache per QSA layer over the VRAM-resident rows (rope_resident_rows; A2 review); the V100 is untouched
    (its rope table is priced in v100_qsa_items);
  * MUTANTS: predicate disabled -> the cache is collected again; rope constant 0 -> the ask shrinks by exactly the term.
"""

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

import types

import pytest
import torch
from torch import nn

from flliper.srt import formhp_pf2b_episode as EP
from flliper.srt import formhp_pf2b_shells as SH
from flliper.srt import formhp_pf2b_stages as S
from flliper.srt import formhp_pf2b_stagesvc as SV


class _Rope(nn.Module):
    def __init__(self, rows=8, cols=4):
        super().__init__()
        self.register_buffer("cos_sin_cache", torch.zeros(rows, cols))
        self.calls = []

    def _ensure_cos_sin_cache_length(self, n):
        self.calls.append(int(n))


def _indexer_like(rows=8):
    m = nn.Module()
    m.weight = nn.Parameter(torch.ones(3, 4), requires_grad=False)
    m.rotary_emb = _Rope(rows)
    return m


def test_predicate_names_the_rope_caches_only():
    assert SH.is_derivable_rope_buffer("rotary_emb.cos_sin_cache")
    assert SH.is_derivable_rope_buffer("indexer.rotary_emb.cos_sin_cache")
    assert SH.is_derivable_rope_buffer("cos_sin_cache")
    assert not SH.is_derivable_rope_buffer("weight")
    assert not SH.is_derivable_rope_buffer("rotary_emb.inv_freq")
    assert not SH.is_derivable_rope_buffer("cos_sin_cache_extra")


def test_collect_leaves_the_cache_on_the_host(monkeypatch):
    model = nn.Module()
    model.indexer = _indexer_like()
    got = EP.collect_stage_weights(model, ["indexer"])["indexer"]
    assert "weight" in got and "rotary_emb.cos_sin_cache" not in got
    monkeypatch.setenv(SH.ROPE_SKIP_ENV, "0")
    got = EP.collect_stage_weights(model, ["indexer"])["indexer"]
    assert "rotary_emb.cos_sin_cache" in got                      # the old strict collection


def test_load_swapped_skips_the_cache_on_both_sides(monkeypatch):
    m = _indexer_like(rows=8)
    n = SH.load_swapped(m, {"weight": torch.full((3, 4), 2.0)})
    assert n == 1 and float(m.weight.sum()) == 24.0
    assert float(m.rotary_emb.cos_sin_cache.sum()) == 0.0         # the reserve stays untouched
    # a source that still carries the cache (old host) is ignored, not shape-matched
    n = SH.load_swapped(m, {"weight": torch.full((3, 4), 3.0), "rotary_emb.cos_sin_cache": torch.zeros(1000, 4)})
    assert n == 1
    monkeypatch.setenv(SH.ROPE_SKIP_ENV, "0")
    with pytest.raises(SH.StageWeightMismatch):
        SH.load_swapped(m, {"weight": torch.full((3, 4), 2.0)})   # strict: the reserve has no source


def test_ensure_stage_rope_fills_the_qsa_layers_once():
    layers = [nn.Module() for _ in range(5)]
    layers[1].rotary_emb = _Rope()
    layers[3].rotary_emb = _Rope()
    layers[2].rotary_emb = _Rope()                                # a GDN layer's rope is not in attn -> untouched
    lm = nn.Module()
    lm.layers = nn.ModuleList(layers)
    assert SV._ensure_stage_rope(lm, [1, 3], 5000) == 2
    assert layers[1].rotary_emb.calls == [5000] and layers[3].rotary_emb.calls == [5000]
    assert layers[2].rotary_emb.calls == []
    assert SV._ensure_stage_rope(lm, [1, 3], 0) == 0              # no episode length -> no fill
    assert layers[1].rotary_emb.calls == [5000]
    assert SV._ensure_stage_rope(nn.Module(), [1], 5000) == 0     # no layer model -> named nothing, no raise


def _rates(name):
    return S.CardRates(name=name, gdn=((2048, 8.0),), qsa0=((2048, 27.0),), qsa_per_1k=0.1, moe_ms_per_row=0.05,
                       link_gbps=20.45, free_mib=30000.0, expert_mib=17000.0)


def _fam():
    fam = [False] * 48
    for l in (20, 24, 41, 47):
        fam[l] = True
    return fam


def test_vram_books_the_cuda_stage_rope_cache(monkeypatch):
    stages = [S.Stage("5090", 0, 20, 2), S.Stage("3080a", 20, 28, 2)]
    rs = {"5090": _rates("5090"), "3080a": _rates("3080a")}
    need, _lim, _sw, _ok = S.vram(stages, 2048, 60000, 1, _fam(), rs, 2)
    monkeypatch.setattr(S, "STAGE_ROPE_BYTES_PER_TOKEN", 0)
    need0, _l0, _s0, _o0 = S.vram(stages, 2048, 60000, 1, _fam(), rs, 2)
    want = 2 * S.rope_resident_rows(60000) * 512 / (1 << 20)       # 2 QSA layers over the VRAM-resident rows (A2 review)
    assert need["3080a"] - need0["3080a"] == pytest.approx(want)
    assert need["5090"] == need0["5090"]                          # the host holds no stage rope cache


def test_vram_v100_rope_is_not_the_cuda_term(monkeypatch):
    stages = [S.Stage("5090", 0, 41, 4), S.Stage("v100a", 41, 48, 2)]
    rs = {"5090": _rates("5090"), "v100a": _rates("v100a")}
    need, _lim, _sw, _ok = S.vram(stages, 2048, 60000, 1, _fam(), rs, 2)
    monkeypatch.setattr(S, "STAGE_ROPE_BYTES_PER_TOKEN", 0)
    need0, _l0, _s0, _o0 = S.vram(stages, 2048, 60000, 1, _fam(), rs, 2)
    assert need["v100a"] == need0["v100a"]                        # the V100's rope table lives in v100_qsa_items


def test_mutant_predicate_disabled_collects_the_cache_again(monkeypatch):
    """MUTANT: the predicate never fires -> the 640 MiB cache rides in the collection (the boot's defect)."""
    monkeypatch.setattr(SH, "is_derivable_rope_buffer", lambda name: False)
    model = nn.Module()
    model.indexer = _indexer_like()
    got = EP.collect_stage_weights(model, ["indexer"])["indexer"]
    assert "rotary_emb.cos_sin_cache" in got


# -- part 2 review A2 (review 11.11., superseded): NO release-to-CPU at END; the ask books only the VRAM-resident rows -----------------------

def test_a2_release_is_gone():
    """The A2 'advise to CPU at END' is taken back: under ropeuvm2 the deep tail is host RAM from the start (prefer_cpu_from_row), so there is
    nothing to give back at END and the shared rotary_emb must not be advised behind the host's back."""
    from flliper.srt.layers.rotary_embedding import lazy_cos_sin_cache as LC
    assert not hasattr(LC, "release_to_cpu")
    assert not hasattr(SV, "_release_stage_rope")


def _deep():
    from flliper.srt.layers.rotary_embedding import lazy_cos_sin_cache as LC
    return LC.lazy_chunk_rows(), LC.lazy_chunk_rows() * 3          # a prefix end deeper than the resident chunk


@pytest.fixture
def lazy_on(monkeypatch):
    """The NF Form B profile runs the lazy cache ON (nf-nvfp4-b.env FLLIPER_ROPE_LAZY_CACHE=1); the code default is off."""
    monkeypatch.setenv("FLLIPER_ROPE_LAZY_CACHE", "1")


def test_rope_resident_rows_is_the_lazy_chunk(monkeypatch, lazy_on):
    chunk, deep = _deep()
    assert S.rope_resident_rows(deep) == float(chunk)             # deep prefix: only the first chunk is VRAM-resident
    assert S.rope_resident_rows(chunk // 2) == float(chunk // 2)  # shallow prefix: all of it, never more than it
    monkeypatch.setenv("FLLIPER_ROPE_LAZY_UNFILLED_CPU", "0")     # advice off: the whole fill populates in VRAM
    assert S.rope_resident_rows(deep) == float(deep)
    monkeypatch.setenv("FLLIPER_ROPE_LAZY_UNFILLED_CPU", "1")
    monkeypatch.setenv("FLLIPER_ROPE_LAZY_CACHE", "0")            # a plain (non-lazy) cache grows in VRAM over the whole length
    assert S.rope_resident_rows(deep) == float(deep)


def test_vram_books_only_the_resident_rope_rows(lazy_on):
    """The ask books the resident rows, NOT the whole prefix end (ropeuvm2: the deep tail is host RAM). Review A2 follow-up (11.11.): the
    3080 stage is priced from its OWN published note, so the honest precondition is note_rope_unfilled_cpu("3080a", True)."""
    chunk, deep = _deep()
    stages = [S.Stage("5090", 0, 20, 2), S.Stage("3080a", 20, 28, 2)]
    rs = {"5090": _rates("5090"), "3080a": _rates("3080a")}
    S.note_rope_unfilled_cpu("3080a", True)
    try:
        need, _lim, _sw, _ok = S.vram(stages, 2048, deep, 1, _fam(), rs, 2)
        saved = S.STAGE_ROPE_BYTES_PER_TOKEN
        S.STAGE_ROPE_BYTES_PER_TOKEN = 0
        try:
            need0, _l0, _s0, _o0 = S.vram(stages, 2048, deep, 1, _fam(), rs, 2)
        finally:
            S.STAGE_ROPE_BYTES_PER_TOKEN = saved
    finally:
        S.note_rope_unfilled_cpu("3080a", None)                   # tidy: no note leaks into the next test
    got = need["3080a"] - need0["3080a"]
    assert got == pytest.approx(2 * chunk * 512 / (1 << 20))
    assert got < 2 * deep * 512 / (1 << 20)                       # strictly less than booking the full prefix end


def test_rope_booking_per_card_follows_the_cards_own_note(lazy_on):
    """Review A2 follow-up (11.11.): a foreign card is priced from its own note, never from the host's local publication. No note -> full
    booking (OOM-safe); True -> the chunk; False -> full again; the HOST card keeps its local reading and ignores the register."""
    chunk, deep = _deep()
    try:
        S.note_rope_unfilled_cpu("3080a", None)                   # nothing published yet for that card
        assert S.rope_unfilled_cpu_of("3080a") is None
        assert S.rope_resident_rows(deep, card="3080a") == float(deep)         # no note: book the whole prefix end
        S.note_rope_unfilled_cpu("3080a", True)
        assert S.rope_unfilled_cpu_of("3080a") is True
        assert S.rope_resident_rows(deep, card="3080a") == float(chunk)        # the card's own tail really is host RAM
        assert S.rope_resident_rows(chunk // 2, card="3080a") == float(chunk // 2)   # never more than the prefix end
        S.note_rope_unfilled_cpu("3080a", False)
        assert S.rope_resident_rows(deep, card="3080a") == float(deep)         # refused on THAT card: full again
        # the host keeps its local reading (nothing published in a CPU test -> the configured expectation), register untouched
        S.note_rope_unfilled_cpu("5090", False)
        assert S.rope_resident_rows(deep) == float(chunk)
        assert S.rope_resident_rows(deep, card="5090") == float(chunk)
    finally:
        S.note_rope_unfilled_cpu("3080a", None)
        S.note_rope_unfilled_cpu("5090", None)
    assert S.rope_unfilled_cpu_of("3080a") is None and S.rope_unfilled_cpu_of("5090") is None


def test_mutant_full_prefix_end_booked_is_red(monkeypatch, lazy_on):
    """MUTANT: the ask books the whole prefix end again (the pre-A2-revert pricing) -> the resident-rows pin must go red."""
    monkeypatch.setattr(S, "rope_resident_rows", lambda prefix_end, card=None: float(prefix_end))
    with pytest.raises(AssertionError):
        test_vram_books_only_the_resident_rope_rows(None)


# -- R7 (11.11.): the booking follows what the BOOT's reservation really got (unfilled_cpu), not only what was asked ------------------------------

def _boot_published(monkeypatch, *takes):
    """The boot's lazy caches as ``reserve`` leaves them: one managed backing per entry of ``takes`` (the driver's answer to prefer_cpu_from_row)."""
    import types
    import weakref

    from flliper.srt.layers.rotary_embedding import lazy_cos_sin_cache as LC

    class _Mod:
        pass

    mods = []
    for taken in takes:
        m = _Mod()
        b = LC.ManagedRowBuffer.__new__(LC.ManagedRowBuffer)
        b.unfilled_cpu = bool(taken)
        m._lazy_cos_sin = types.SimpleNamespace(backing=b)
        mods.append(m)
    ws = weakref.WeakSet()
    for m in mods:
        ws.add(m)
    monkeypatch.setattr(LC, "_LAZY_MODULES", ws)
    return LC, mods                                  # the caller keeps ``mods`` alive (a WeakSet)


def test_rope_resident_rows_full_prefix_end_when_the_driver_refused_the_advice(monkeypatch, lazy_on):
    chunk, deep = _deep()
    LC, _keep = _boot_published(monkeypatch)
    assert LC.unfilled_cpu_published() is None and S.rope_resident_rows(deep) == float(chunk)    # nothing published: the configured expectation
    LC, _keep = _boot_published(monkeypatch, True, True)
    assert LC.unfilled_cpu_published() is True and S.rope_resident_rows(deep) == float(chunk)    # the advice took everywhere: only the first chunk
    LC, _keep = _boot_published(monkeypatch, True, False)
    assert LC.unfilled_cpu_published() is False
    assert S.rope_resident_rows(deep) == float(deep)                                              # advice REFUSED on one cache: its tail is in VRAM
    assert S.rope_resident_rows(chunk // 2) == float(chunk // 2)                                  # never more than the prefix end


def test_mutant_published_state_ignored_is_red(monkeypatch, lazy_on):
    """MUTANT: the booking ignores what the boot published (the pre-R7 code: env only, always the chunk) -> the refused-advice pin must go RED.
    Form as in test_formhp_pf2b_paddry_1111.test_mutant_width_check_removed_lets_the_full_table_through: the ORIGINAL pin first runs green on
    the real code, then the SAME real pin runs inside pytest.raises under the mutant -- so the red comes from the pinned line
    (S.rope_resident_rows(deep) == float(deep) with the advice refused), not from a stub of the publication itself."""
    chunk, deep = _deep()
    test_rope_resident_rows_full_prefix_end_when_the_driver_refused_the_advice(monkeypatch, None)      # green on the real code
    monkeypatch.setattr(S, "rope_resident_rows", lambda prefix_end, card=None: min(float(prefix_end), float(chunk)))
    with pytest.raises(AssertionError):
        test_rope_resident_rows_full_prefix_end_when_the_driver_refused_the_advice(monkeypatch, None)
