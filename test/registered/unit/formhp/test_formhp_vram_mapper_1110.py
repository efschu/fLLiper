# SPDX-License-Identifier: Apache-2.0
"""formhp-vram-mapper-1110 (Image C, CPU only): ``frei(card)`` is the one reading place; ``abgleich`` is FORMHP-VRAM-ABGLEICH (book against card per event, never a gate)."""
from __future__ import annotations

import inspect
import sys
import types

import pytest

from flliper.srt import formhp_peer_vram as pv
from flliper.srt import formhp_vram_haus as vh
from flliper.srt import formhp_vram_ledger as vl
from flliper.srt import formhp_vram_mapper as vm
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

MIB = 1 << 20


@pytest.fixture(autouse=True)
def _clean():
    vm.reset_for_tests()
    yield
    vm.reset_for_tests()


def _fake_torch(monkeypatch, free_mib):
    cuda = types.SimpleNamespace(is_available=lambda: True, mem_get_info=lambda: (int(free_mib * MIB), 32607 * MIB))
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(cuda=cuda))


class _Led:
    card, nvml_total_mib = 0, 32607

    def __init__(self, booked):
        self._b = booked

    def booked_mib(self, phase="serve", with_scopes=True):
        return self._b


def test_frei_reads_the_host_card_through_mem_get_info_and_counts_by_why(monkeypatch):
    _fake_torch(monkeypatch, 1234.0)
    assert vm.frei(0, "a") == 1234.0 and vm.frei(0, "a") == 1234.0 and vm.frei(0, "b") == 1234.0
    assert vm.READS == {"a": 2, "b": 1} and vm.LAST[0]["free_mib"] == 1234.0


def test_frei_reads_a_partner_through_nvml_and_none_is_never_a_guess(monkeypatch):
    monkeypatch.setattr(pv, "nvml_free_mib", lambda card: 700.0 if card == 1 else None)
    assert vm.frei(1, "peer") == 700.0 and vm.frei(2, "peer") is None and 2 not in vm.LAST
    monkeypatch.delitem(sys.modules, "torch", raising=False)
    assert vm.frei(0, "x") is None


def test_abgleich_names_an_unbooked_gap_over_the_tolerance_and_says_it_once(monkeypatch):
    monkeypatch.setattr(vl, "current", lambda: _Led(booked=30000.0))
    r = vm.abgleich(0, "ev", free_mib=1000.0, now=100.0)       # card used 31607 vs booked 30000 -> +1607 unbooked
    assert r["diff"] == pytest.approx(1607.0) and r["unbekannt"] == pytest.approx(1607.0)
    assert len(vm.LINES) == 1 and "FORMHP-VRAM-ABGLEICH card=0" in vm.LINES[0] and "ABWEICHUNG: ungebucht" in vm.LINES[0]
    assert vm.abgleich(0, "ev", free_mib=1000.0, now=100.5) is None          # rate-limited
    vm.abgleich(0, "ev", free_mib=1000.0, now=103.0)                          # same diff: not said again
    assert len(vm.LINES) == 1
    vm.abgleich(0, "ev", free_mib=2500.0, now=106.0)                          # the diff moved by 1500: said
    assert len(vm.LINES) == 2


def test_abgleich_inside_the_tolerance_is_ok_and_books_no_unknown(monkeypatch):
    monkeypatch.setattr(vl, "current", lambda: _Led(booked=31500.0))
    r = vm.abgleich(0, "ev", free_mib=1000.0, now=1.0)                        # 31607 vs 31500: +107
    assert r["unbekannt"] == 0.0 and "ok" in vm.LINES[0]


def test_overbooked_is_named_too(monkeypatch):
    monkeypatch.setattr(vl, "current", lambda: _Led(booked=32500.0))
    r = vm.abgleich(0, "ev", free_mib=5000.0, now=1.0)                        # used 27607 vs 32500 booked: -4893
    assert r["diff"] < -256 and "ueberbucht" in vm.LINES[0] and r["unbekannt"] == 0.0


def test_no_ledger_or_a_foreign_card_is_none(monkeypatch):
    monkeypatch.setattr(vl, "current", lambda: None)
    assert vm.abgleich(0, "ev", free_mib=1000.0) is None
    monkeypatch.setattr(vl, "current", lambda: _Led(1.0))
    assert vm.abgleich(1, "ev", free_mib=1000.0) is None


def test_the_chunk_room_ask_and_the_live_cap_read_through_the_mapper_not_mem_get_info():
    from flliper.srt import formhp_chunk_fit as cf

    import ast

    def code_only(fn):
        t = ast.parse(inspect.getsource(fn).lstrip() if False else __import__("textwrap").dedent(inspect.getsource(fn)))
        for n in ast.walk(t):   # drop docstrings
            if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.body and isinstance(n.body[0], ast.Expr) and isinstance(getattr(n.body[0], "value", None), ast.Constant):
                n.body = n.body[1:] or [ast.Pass()]
        return ast.unparse(t)

    ask, cap = code_only(cf.ChunkFit._haus_ask), code_only(vh.Hauptverteiler.live_cap_mib)
    assert "formhp_vram_mapper" in ask and "mem_get_info" not in ask
    assert "formhp_vram_mapper" in cap and "mem_get_info" not in cap


def test_mutant_a_private_reading_would_bypass_the_count(monkeypatch):
    """MUTANT: a caller reads mem_get_info itself -- the mapper's counter stays at 0 (the assertion the first test makes is red against it)."""
    _fake_torch(monkeypatch, 500.0)
    private = sys.modules["torch"].cuda.mem_get_info()[0] / MIB
    assert private == 500.0
    with pytest.raises(AssertionError):
        assert vm.READS.get("a", 0) == 1


class _AdPause:
    def __init__(self):
        self.seen = []

    def pause(self, tag):
        self.seen.append(tag)


class _AdRc:
    def __init__(self, rc=2):
        self.rc, self.seen = rc, []

    def pause(self, tag):
        self.seen.append(tag)

    def resume(self, tag):
        self.seen.append(tag)

    def resume_rc(self, tag):
        self.seen.append(tag)
        return self.rc


class _AdBoom:
    def __init__(self):
        self.seen = []

    def resume(self, tag):
        raise RuntimeError("boom")


def test_the_mapper_pauses_a_tag_and_counts_it_under_its_post():
    ad = _AdPause()
    ms = vm.pause(ad, "t", "graph rung 16")
    assert isinstance(ms, float) and ms >= 0.0 and ad.seen == ["t"]
    assert vm.CALLS["pause:graph rung 16"]["n"] == 1 and vm.CALLS["pause:graph rung 16"]["fail"] == 0


def test_a_resume_code_comes_back_without_a_raise_and_counts_as_a_failure():
    ad = _AdRc(rc=2)
    assert vm.resume(ad, "t", "graph rung 16") == 2                # the CALLER decides what rc 2 means; the door only counts and reports
    st = vm.CALLS["resume:graph rung 16"]
    assert st["n"] == 1 and st["fail"] == 1 and ad.seen == ["t"]


def test_a_resume_without_resume_rc_counts_its_exception_and_lets_it_through():
    ad = _AdBoom()
    with pytest.raises(RuntimeError, match="boom"):
        vm.resume(ad, "t", "graph rung 8")
    assert vm.CALLS["resume:graph rung 8"]["n"] == 1 and vm.CALLS["resume:graph rung 8"]["fail"] == 1


def test_the_trim_runs_empty_cache_once_and_no_torch_trims_nothing(monkeypatch):
    calls = []
    fake = types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: True, empty_cache=lambda: calls.append(1)))
    assert vm.trim("test", torch=fake) >= 0.0 and calls == [1]
    monkeypatch.delitem(sys.modules, "torch", raising=False)
    assert vm.trim("test") == 0.0                                  # no torch in the process: nothing trimmed, no second count
    assert vm.CALLS["trim:test"]["n"] == 1


def test_the_rung_executor_reaches_the_saver_only_through_the_mapper():
    import ast
    import textwrap

    from flliper.srt import formhp_seats as FS

    t = ast.parse(textwrap.dedent(inspect.getsource(FS.BigPool)))
    direct = [n.func.attr for n in ast.walk(t)
              if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and isinstance(n.func.value, ast.Attribute)
              and n.func.value.attr == "adapter" and n.func.attr in ("pause", "resume", "resume_rc")]
    assert direct == []                                            # every saver call of a rung runs the mapper's door
    src = inspect.getsource(FS.BigPool)
    assert "_mapper().pause(self.adapter" in src and "_mapper().resume(self.adapter" in src


class _Fn:
    """One driver function of the fake lib: ``argtypes`` is settable (the driver's __init__ writes it), the call answers 0."""

    def __init__(self):
        self.argtypes = None

    def __call__(self, *a, **kw):
        return 0


def _fake_lib():
    names = ("cuInit", "cuCtxGetDevice", "cuDeviceGet", "cuDeviceGetAttribute", "cuMemAddressReserve", "cuMemCreate",
             "cuMemMap", "cuMemSetAccess", "cuMemGetAllocationGranularity", "cuMemRelease", "cuMemUnmap",
             "cuMemAddressFree", "cuGetErrorName")
    return types.SimpleNamespace(**{n: _Fn() for n in names})


def test_the_vmm_driver_counts_a_good_call_under_its_own_name():
    drv = vm.VmmDriver(lib=_fake_lib())
    drv._ok(0, "cuMemMap")
    st = vm.CALLS["vmm:cuMemMap"]
    assert st["n"] == 1 and st["fail"] == 0


def test_a_failed_vmm_call_is_counted_and_named_with_the_mapper_s_mark():
    drv = vm.VmmDriver(lib=_fake_lib())
    with pytest.raises(RuntimeError) as got:
        drv._ok(2, "cuMemCreate(device 6 MiB)")
    assert "FORMHP-VRAM-MAPPER" in str(got.value) and "CUresult 2" in str(got.value)
    st = vm.CALLS["vmm:cuMemCreate"]
    assert st["n"] == 1 and st["fail"] == 1


def test_a_component_narrows_the_error_and_the_mark_on_the_subclass():
    class E(Exception):
        pass

    class D(vm.VmmDriver):
        error = E
        mark = "X"

    drv = D(lib=_fake_lib())
    with pytest.raises(E):
        drv._ok(2, "cuMemUnmap")
    assert vm.CALLS["vmm:cuMemUnmap"]["fail"] == 1


def test_the_statecache_keeps_only_a_thin_driver_subclass_of_the_mapper():
    import textwrap

    from flliper.srt import formhp_statecache as sc

    src = textwrap.dedent(inspect.getsource(sc))
    assert "L.cuMemMap.argtypes" not in src                       # the ctypes layer sits at ONE place: the mapper
    assert "ctypes.CDLL(" not in src
    assert "class _Driver(_vm.VmmDriver)" in src                  # the component keeps only its error and its mark
    assert sc._Driver(lib=_fake_lib()).lib is not None            # __init__ comes from the parent
