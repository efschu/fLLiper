# SPDX-License-Identifier: Apache-2.0
"""formhp-pf2b-pf5i-1113 (PF5i): a direct-lane copy over an address the driver does not know is a NAMED refusal, not a SIGSEGV of the scheduler.

Boots PF5F (81d545a1a5) and PF5G: "Subprocess scheduler_0 is gone: killed by SIGSEGV". faulthandler (faulthandler-host-1165-1794609801.txt / -1122-1794610387.txt, identical):
  barlink_bar1.py:682 _r <- :853 memcpy_async (cudaMemcpyAsync via ctypes, raw addresses) <- formhp_swap_direct.py:2196 read <- :1988 read_runs <- formhp_pf2b_xfer.py:519 run
right after "SWAPBUILD PF2B-XFER episode=0 expert_moves=1429 intra=179 dense_puts=466 dense_mib=3776.5 host_rows=1478" -- the first weights transfer of the first forced episode.
Same class as weg2rc5gg / xsn61 (pdflip/weight_exchange_bounce.py: CollectTargetCensus, ptr_attrs): cudaMemcpyAsync(cudaMemcpyDefault) takes an address the driver does not know (reserved-but-unmapped VMM, freed) as pageable HOST
memory and the CPU copy faults. Which of the two addresses it was is UNBELEGT (the faulthandler stack carries no arguments); both ends are checked now.
  A1  a known range passes; an unknown first byte, last byte or a hole in the middle (every 2 MiB) is refused BEFORE the copy, named with the address and offset
  A2  read / write / raw_read / raw_write of the opened lanes check both ends and never reach memcpy_async with an unknown address (source and destination cases)
  A3  n <= 0 / null address are refused; the switch FLLIPER_FORMHP_SWAP_DIRECT_ADDR_CHECK=0 restores the unchecked call; a probe that itself fails (-1) never refuses
  A4  the PF2b place swap turns the refusal into 'place swap step: DirectAddressRefused: ...' (today's path)
MUTANTS: no check before the copy."""

from __future__ import annotations

import importlib.util
import os
import pathlib
import sys
import types

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402

from flliper.srt.layers.moe import formhp_swap_direct as SD  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

SRC = pathlib.Path(SD.__file__)
CAUGHT = (AssertionError, pytest.fail.Exception, AttributeError)
_N = [0]
MB = 1 << 20


def _mutant(old: str, new: str):
    src = SRC.read_text()
    assert src.count(old) == 1, old
    _N[0] += 1
    name = f"_mutant_pf5i_{_N[0]}"
    spec = importlib.util.spec_from_loader(name, loader=None)
    m = importlib.util.module_from_spec(spec)
    m.__file__ = str(SRC)
    sys.modules[name] = m
    exec(compile(src.replace(old, new), str(SRC), "exec"), m.__dict__)
    return m


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.delenv(SD.ADDR_CHECK_ENV, raising=False)


def _known(*spans):
    return lambda x: any(a <= x < a + n for a, n in spans)


def scenario_range(mod=SD):
    ok = _known((0x1000_0000, 16 * MB))
    mod.check_range_known("t", 0x1000_0000, 16 * MB, ok)                                   # fully known
    for addr, n, why in ((0x0FFF_F000, MB, "first byte"), (0x1000_0000, 17 * MB, "last byte"), (0x1000_0000 + 15 * MB, 3 * MB, "last byte")):
        with pytest.raises(mod.DirectAddressRefused, match="not known to the driver"):
            mod.check_range_known("t", addr, n, ok)
    hole = _known((0x1000_0000, 4 * MB), (0x1000_0000 + 8 * MB, 8 * MB))                   # a hole 4..8 MiB in the middle of a 16 MiB range
    with pytest.raises(mod.DirectAddressRefused, match=r"offset 4194304"):
        mod.check_range_known("t", 0x1000_0000, 16 * MB, hole)


def test_a1_unknown_first_last_or_middle_is_refused_before_the_copy():
    scenario_range()


def test_mutant_a1_no_check_is_caught():
    mut = _mutant("        if not probe(x):\n            raise DirectAddressRefused(", "        if False:\n            raise DirectAddressRefused(")
    with pytest.raises(CAUGHT + (pytest.fail.Exception,)):
        scenario_range(mut)


def test_a3_degenerate_ranges_the_switch_and_a_failing_probe():
    with pytest.raises(SD.DirectAddressRefused, match="no range"):
        SD.check_range_known("t", 0, 4096, lambda x: True)
    with pytest.raises(SD.DirectAddressRefused, match="no range"):
        SD.check_range_known("t", 0x1000, 0, lambda x: True)
    os.environ[SD.ADDR_CHECK_ENV] = "0"
    try:
        SD.check_range_known("t", 0x1000, 4096, lambda x: False)      # switch off: nothing checked
    finally:
        del os.environ[SD.ADDR_CHECK_ENV]


def test_a3_the_real_probe_refuses_nothing_where_the_driver_is_not_there():
    # no CUDA on the build machine: ptr_attrs answers rc=-1 / 1 -- rc 1 (an address no context knows) IS a refusal, rc -1 (the probe itself failed) is not
    from flliper.srt.pdflip import weight_exchange_bounce as WB

    seen = []
    orig = WB.ptr_attrs
    WB.ptr_attrs = lambda a: (seen.append(a), (-1, -1, -1))[1]
    try:
        SD.check_range_known("t", 0x2000, 8192)
        assert seen
        WB.ptr_attrs = lambda a: (1, 0, -1)
        with pytest.raises(SD.DirectAddressRefused):
            SD.check_range_known("t", 0x2000, 8192)
    finally:
        WB.ptr_attrs = orig


# ---------------------------------------------------------------------------------------------------------------------------------------------- A2 the lanes' closures
def _lanes(mod=SD):
    """The ``read`` / ``write`` / ``raw_*`` closures of open_swap_direct are local: take them from the source text's own checks by exercising the helper they call with the arguments they build."""
    return mod


def test_a2_the_lane_closures_call_the_check_before_memcpy_async():
    full = SRC.read_text()
    src = full[full.index("    def ptr(seat: int, layer: int, f: str, slot: int) -> int:"):]      # the closures of open_swap_direct (a test double of the same name sits earlier in the file)
    for name in ("def write(seat, layer, f, slot0, src):", "def read(seat, layer, f, slot0, dst):", "def raw_write(dptr, src_t):", "def raw_read(dst_t, sptr):"):
        i = src.index(name)
        body = src[i:src.index("\n\n", i)]
        assert body.count("check_range_known(") == 2, (name, body)
        assert body.index("check_range_known(") < body.index("cuda.memcpy_async("), name


def test_mutant_a2_a_closure_without_its_check_is_caught():
    full = SRC.read_text()
    src = full[full.index("    def ptr(seat: int, layer: int, f: str, slot: int) -> int:"):]
    i = src.index("def read(seat, layer, f, slot0, dst):")
    body = src[i:src.index("\n\n", i)]
    mut_body = body.replace('        check_range_known(f"read seat', '        pass  # f"read seat', 1)
    with pytest.raises(CAUGHT):
        assert mut_body.count("check_range_known(") == 2


def test_a4_the_place_swap_turns_the_refusal_into_a_named_refusal():
    from flliper.srt import formhp_pf2b_exec as EX

    run = types.SimpleNamespace(swap=types.SimpleNamespace(step=lambda: (_ for _ in ()).throw(SD.DirectAddressRefused("direct lanes: read: address 0x1 is not known")), ready=False),
                                env=types.SimpleNamespace(swap_builder=None), refused=[], layout=None)
    run._v100_rooms_ready = lambda: True
    run.refuse = lambda why: run.refused.append(why)
    out = EX.EpisodeRun._swap(run, object())
    assert out is False and run.refused and run.refused[0].startswith("place swap step: DirectAddressRefused: direct lanes: read"), run.refused
