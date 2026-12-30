# SPDX-License-Identifier: Apache-2.0
"""§49: FORMHP-COLDISSUE splits the grouped layers' "wave" host time into gather / convert / note / slot / tier / book (230dx: coldgroup-nvfp4
66-231 us per cold expert against 30 -- the line only had the total)."""

import inspect

from flliper.srt.layers.moe import formhp_cold_stream as cst


def _cs():
    cs = cst.GpuStreamColdWave.__new__(cst.GpuStreamColdWave)
    cs.stats = {"experts": 100, "calls": 2}
    cs.grouped_scales = False
    return cs


def test_the_line_names_the_split_and_keeps_the_total():
    cs = _cs()
    cs._iss_put("wave.gather", 1.0)
    cs._iss_put("wave.convert", 2.0)
    cs._iss_put("wave.tier", 3.5)
    cs._iss_put("wave.tier", 0.5)
    cs.__dict__["_iss"]["wave"] = 8.0
    cs.__dict__["_iss"]["plan"] = 2.0
    ln = cs.issue_line(0)
    assert "host_ms=10.0 " in ln and "wave_ms=8.0" in ln                     # the split is no extra time
    assert "wave_split=wait:0.0,gather:1.0,convert:2.0,fused:0.0,note:0.0,slot:0.0,tier:4.0,book:0.0" in ln
    assert "wave_split=-" in _cs().issue_line(0)


def test_the_grouped_layer_puts_every_part():
    src = inspect.getsource(cst.GpuStreamColdWave._grouped_layer)
    for part in ("wave.gather", "wave.convert", "wave.note", "wave.slot", "wave.tier", "wave.book"):
        assert f'self._iss_put("{part}"' in src


def test_the_per_wave_path_puts_its_parts_too():
    """§49b (230dy 09:38: grouped_calls=0, waves=48 miss_waves=48 -> wave_split=-): the per-wave path (__call__) splits its wave time as well."""
    src = inspect.getsource(cst.GpuStreamColdWave.__call__)
    for part in ("wave.wait", "wave.fused", "wave.convert", "wave.slot", "wave.tier", "wave.book"):
        assert f'self._iss_put("{part}"' in src
