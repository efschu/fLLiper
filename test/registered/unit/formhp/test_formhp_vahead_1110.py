# SPDX-License-Identifier: Apache-2.0
"""formhp-vahead-1110 (CPU only): the host arena's VA headroom exists on the NF checkpoints (MIXED_PRECISION) and covers the card's whole growable area.

7xc5 (boot_weg2_dkrnfnvfp4bbar1sw311100817_9165f2a639_1110_081732.D.log): ``FORMHP-VRAMHAUS card=0 ev=surplus_to_experts ... nicht gewachsen grund=keine virtuellen Zeilen ueber der
Decke (VA-Kopfraum fehlt oder ausgeschoepft)`` at every event while the same Hauptverteiler reported frei=8533 MiB; not one ``gewachsen`` in any boot log. Cause:
``formhp_va_head.quant_supported`` accepted only the class name ``ModelOptFp4Config`` -- the NF checkpoints are MIXED_PRECISION (``ModelOptMixedPrecisionConfig``), so ``rows_for`` gave H = 0 for
every layer silently (no log line at all) and ``k_max == slots_boot``. Second limit (``DEFAULT_EXTRA_MIB`` 2048 / ``DEFAULT_MAX_ROWS`` 48): ~4.4 GiB of virtual rows, below the 8-11 GiB the
card shows free in prefill (the room's lend cap 11.7 GiB).
"""

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

import logging
import types

import pytest

from flliper.srt import formhp_kv_elastic as ke
from flliper.srt import formhp_va_head as VAH
from flliper.srt import formhp_vram_haus as VH

MIB = 1 << 20
LAYERS = 48
ROW_MIB = 1.93                      # one row of one layer (7xc5: arena 13790.5 MiB / 149 rows / 48 layers ~ 1.93 MiB)
LEVEL_MIB = LAYERS * ROW_MIB        # one level = one row of every layer ~ 92.6 MiB


def _mixed_config(algo="NVFP4", excluded=()):
    """The REAL class (no import-time side effects), built without its checkpoint: the experts of layer 3 carry ``algo``, layer 4's carry FP8."""
    from flliper.srt.layers.quantization.modelopt_quant import ModelOptMixedPrecisionConfig

    cfg = object.__new__(ModelOptMixedPrecisionConfig)
    cfg.kv_cache_quant_algo = None
    cfg.exclude_modules = list(excluded)
    cfg.packed_modules_mapping = {}
    cfg.quantized_layers = {
        "model.language_model.layers.3.mlp.experts.0.up_proj": {"quant_algo": algo},
        "model.language_model.layers.3.mlp.experts.0.down_proj": {"quant_algo": algo},
        "model.language_model.layers.4.mlp.experts.0.up_proj": {"quant_algo": "FP8"},
    }
    return cfg


def _boot(slots=149, experts=512, kv_top_mib=768):
    posts = types.SimpleNamespace(kv_top_booked_bytes=int(kv_top_mib * MIB))
    geo = types.SimpleNamespace(bytes_of=lambda l: int(ROW_MIB * MIB))
    return types.SimpleNamespace(plan=types.SimpleNamespace(posts=posts), inputs=types.SimpleNamespace(geometry=geo), num_layers=LAYERS, num_experts=experts,
                                 slots_of=lambda role, layer=None: slots)


@pytest.fixture
def armed_host(monkeypatch):
    """The host process of an armed Form B boot with a span map: the gates of ``rows_for`` other than the quant config."""
    import flliper.srt.formhp_construct as fc
    from flliper.srt.pdflip import d_seat_vram as V

    boot = _boot()
    monkeypatch.setattr(fc, "get_process_boot", lambda: (boot, "host"))
    monkeypatch.setattr(ke, "armed", lambda env=None: True)
    monkeypatch.setattr(ke, "host_process", lambda: True)
    monkeypatch.setattr(V, "tms", lambda: types.SimpleNamespace(available=True))
    monkeypatch.setattr(VAH, "_ROWS_CACHE", {})
    monkeypatch.setattr(VAH, "_OFF_SAID", {})
    monkeypatch.setitem(VAH._DISARMED, "why", None)
    monkeypatch.delenv("FLLIPER_FORMHP_VA_HEADROOM", raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_VA_HEADROOM_MIB", raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_VA_HEADROOM_MAX_ROWS", raising=False)
    return boot


def test_vahead_a_mixed_precision_checkpoint_gets_headroom_rows_when_its_experts_are_nvfp4(armed_host):
    """7xc5: ModelOptMixedPrecisionConfig (the NF checkpoints) -> H was 0 for every layer. Its NVFP4 experts use ``ModelOptNvFp4FusedMoEMethod`` (the one that unmaps its tail): headroom."""
    cfg = _mixed_config()
    assert VAH.quant_supported(cfg, "model.layers.3.mlp.experts") is True        # the prefix of qwen2_moe (language_model_only): mapped onto the checkpoint's key space
    assert VAH.rows_for(3, cfg, prefix="model.layers.3.mlp.experts") >= 1


def test_vahead_a_a_mixed_config_without_nvfp4_experts_or_without_a_prefix_gets_none(armed_host):
    cfg = _mixed_config()
    assert VAH.rows_for(4, cfg, prefix="model.layers.4.mlp.experts") == 0       # FP8 experts: their method does not unmap the tail -- a mapped headroom would be the OOM direction
    assert VAH.rows_for(3, cfg) == 0                                            # no prefix: not decidable
    assert VAH.rows_for(3, _mixed_config(excluded=("model.layers.3.mlp.experts",)), prefix="model.layers.3.mlp.experts") == 0
    assert VAH.rows_for(3, types.SimpleNamespace(), prefix="model.layers.3.mlp.experts") == 0   # any other quant config


def test_vahead_a_the_plain_nvfp4_config_stays_supported(armed_host):
    class ModelOptFp4Config:     # by NAME, as before (no import in the gate)
        pass

    assert VAH.quant_supported(ModelOptFp4Config()) is True and VAH.rows_for(3, ModelOptFp4Config()) >= 1


def test_vahead_a_a_module_without_headroom_is_named_once_per_reason(armed_host, caplog):
    """7xc5 had no line at all: the headroom was off for the whole boot and nobody could see why."""
    with caplog.at_level(logging.INFO, logger=VAH.logger.name):
        for _ in range(3):
            assert VAH.rows_for(4, _mixed_config(), prefix="model.layers.4.mlp.experts") == 0
    lines = [r.getMessage() for r in caplog.records if "FORMHP-VA-HEAD OFF" in r.getMessage()]
    assert len(lines) == 1 and "ModelOptMixedPrecisionConfig" in lines[0] and "layer 4" in lines[0]


def test_vahead_a_the_arena_is_born_with_virtual_rows_for_the_whole_growable_area(armed_host):
    """The lend cap of the room in 7xc5 was 11721 MiB, the card showed up to 11.5 GiB free over the plan: the virtual rows must cover that (VA costs nothing), not 48 rows ~ 4.4 GiB."""
    h = VAH._plan_rows(armed_host, 3)
    assert h * LEVEL_MIB >= 11722 + 768, f"{h} rows = {h * LEVEL_MIB:.0f} MiB of virtual rows: less than the room's lend cap + the top KV"
    assert h == VAH.rows_for(3, _mixed_config(), prefix="model.layers.3.mlp.experts")
    armed_host.slots_of = lambda role, layer=None: 500
    assert VAH._plan_rows(armed_host, 3) == 12                                  # still bounded by the experts a layer has (512 - 500)


def test_vahead_a_every_free_mib_over_the_line_becomes_rows_once_the_headroom_exists(armed_host, monkeypatch):
    """The surplus event of 7xc5 (frei=8533): with the headroom covering the area, the ceiling takes the whole surplus in whole levels -- no 'VA-Kopfraum fehlt'. The surplus is what is free over the HARD line
    (0 here, the probe says so) less the margin a map-up leaves: the plan line of 1024 MiB is a planning target and bounds no growth since formhp-hotfix-1111 (FLLIPER_FORMHP_REFILL_HARD_LINE)."""
    monkeypatch.delenv("FLLIPER_FORMHP_SURPLUS_EXPERTS", raising=False)
    h = VAH.rows_for(3, _mixed_config(), prefix="model.layers.3.mlp.experts")
    VH.reset_for_tests()
    VH._LOG.keep_lines = 300
    VH._LOG.lines.clear()
    boss = VH.BOSS
    boss.surplus_probe = lambda: {"avail_mib": 8533.0, "line_mib": 0.0, "prefill_waits": False, "note": "test"}
    a = VH.arm(0, 32607.0)
    a.measure(free_mib=900.0, src={"frei": "test"})

    class Ceil:
        def __init__(self):
            self.arena = types.SimpleNamespace(k_cap=149, k_max=149 + h, slots_boot=149)
            self.transient = 0
            self.grown = []

        def ceiling_room_mib(self):
            return (self.arena.k_max - self.arena.k_cap) * LEVEL_MIB

        def level_mib(self):
            return LEVEL_MIB

        def mapup_busy(self):
            return None

        def kv_top_unmapped_bytes(self):
            return 0

        def grow_ceiling(self, mib):
            n = min(int(mib // LEVEL_MIB), self.arena.k_max - self.arena.k_cap)
            self.arena.k_cap += n
            self.grown.append(n)
            return n * LEVEL_MIB, f"ceiling +{n}"

    ex = boss.surplus_exec = Ceil()
    try:
        out = boss.surplus_event("pass_end", why="vahead")
        want = int((8533 - 0 - 64) // LEVEL_MIB)                                 # 8 469 MiB in levels of 92.64: 91 (81 over the plan line, as it was until 11.11.)
        assert out["grown"] == pytest.approx(want * LEVEL_MIB) and ex.grown == [want]
        text = "\n".join(VH._LOG.lines)
        assert "entscheidung=gewachsen" in text and "VA-Kopfraum" not in text
    finally:
        VH.reset_for_tests()
