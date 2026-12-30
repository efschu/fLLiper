"""nemochonk-422b-1222: a pass pool made of distinct cold experts saturates -- it is not priced per row."""
import pytest

from flliper.srt import formhp_pfpool as PP
from flliper.srt import formhp_plan as FP


@pytest.fixture
def pts(monkeypatch):
    monkeypatch.setattr(PP, "_PTS", [(1024, 3350.0), (1138, 1112.0)])
    monkeypatch.setattr(PP, "_SAT_TOP", {})
    monkeypatch.setattr(FP, "model_profile", lambda: {"pass_saturates": True})


def test_the_price_holds_for_any_content(pts, monkeypatch):
    f, g, up = PP.saturating_pool_mib, PP.SATURATED_MARGIN, PP.SATURATED_MIB_PER_ROW
    assert f(256) == pytest.approx(g * 1675.0) and f(1138) == pytest.approx(g * 3350.0)      # random tokens decide, not the cheap text pass
    assert f(4096) == pytest.approx(3350.0 + up * (4096 - 1138))
    monkeypatch.setattr(PP, "_PTS", [(1024, 1330.0), (4096, 2338.0), (2276, 2138.0)])       # nacht9
    assert f(2276) == pytest.approx(g * 2138.0) and f(3414) == pytest.approx(g * (2138 + 200 * 1138 / 1820))
    v = [f(r) for r in range(64, 8192, 32)]
    assert v == sorted(v)


def test_only_with_the_profile_and_a_measured_pass(pts, monkeypatch):
    monkeypatch.setattr(PP, "_PTS", [])
    assert PP.saturating_pool_mib(1024) is None
    monkeypatch.setattr(PP, "_PTS", [(1024, 3350.0)])
    monkeypatch.setattr(FP, "model_profile", lambda: {})
    assert PP.saturating_pool_mib(1024) is None


def test_the_price_only_falls(pts, monkeypatch):
    monkeypatch.setattr(PP, "on", lambda: True)
    monkeypatch.setattr(PP, "_eligible_rows", lambda r: True)
    monkeypatch.setattr(PP, "_RATIO", [3350.0 / 1024])
    new = {r: PP.price_parts(r)["need"] for r in (256, 734, 1138, 2048, 4096)}
    monkeypatch.setattr(PP, "saturating_pool_mib", lambda r: None)
    old = {r: PP.price_parts(r)["need"] for r in new}
    assert all(new[r] <= old[r] for r in new) and new[4096] < old[4096] // 2


def test_the_chunk_price_ends_at_the_saturated_price(pts, monkeypatch):
    from flliper.srt import formhp_chunk_fit as CF

    M = CF.MIB
    sample, plan = (1024, 3942 * M), (lambda r: int((400 + 0.55 * r) * M))
    new = {r: CF._effective_raw(r, sample, plan) for r in (512, 1024, 2048, 4096)}
    assert all(new[r] <= CF._saturated_need(r) for r in new) and list(new.values()) == sorted(new.values())
    monkeypatch.setattr(FP, "model_profile", lambda: {})
    assert CF._saturated_need(512) is None and CF._effective_raw(8192, sample, plan) == CF.need_bytes(8192, sample, plan)   # another model: as before


def test_cheap_text_does_not_make_the_dear_pass_forgotten(pts, monkeypatch):
    PP._note_sat(1024, 1330.0)
    PP._note_sat(4096, 2338.0)
    PP._note_sat(4096, 900.0)
    monkeypatch.setattr(PP, "_PTS", [(1500, 700.0)] * 8)
    assert PP.saturating_pool_mib(4096) == pytest.approx(PP.SATURATED_MARGIN * 2338.0)


def test_the_fast_exl3_kernel_takes_prefill_work_the_others_do_not(monkeypatch):
    from flliper.srt.expfmt.kernel_impl import exl3_cpu as XC
    from flliper.srt.layers.moe import formhp_cpu_nvfp4_avx2 as K

    monkeypatch.setattr(K, "tier_kernel", lambda: K.KERNEL_EXT)
    monkeypatch.setattr(K, "_cpu_word", lambda *_a: "exl3-trellis")
    monkeypatch.setattr(XC, "active_kernel", lambda: "x3")
    assert K.tier_can_prefill()
    monkeypatch.setenv("FLLIPER_FORMHP_EXL3_CPU_PREFILL", "0")
    assert not K.tier_can_prefill()
    monkeypatch.delenv("FLLIPER_FORMHP_EXL3_CPU_PREFILL")
    monkeypatch.setattr(XC, "active_kernel", lambda: "scalar")
    assert not K.tier_can_prefill()
