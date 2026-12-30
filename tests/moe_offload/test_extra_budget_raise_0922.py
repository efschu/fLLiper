"""W100: ``--extra-*`` may lower a card budget, never raise it.

THE OCCASION (fnFL2w51, 22.09.): in the argv of D, ``--rank-gpu-memory-mib``
appeared TWICE -- 28240,16672,16672 from the launcher (corridor) and 29900,18500,18500
from ``--extra-d``. argparse takes the last one, so the hand number won, and
D-TP0 had only 1,30 GB free after the target model. The SOLO draft, which is
loaded afterward, died with ``cu_mem_create CUresult 2``.

The tests bind the AUFRUF-KANTE (argv_d/argv_p), not just the helper:
a test that only calls the function never proves that the argv builders
call it (indicator law (b)).
"""
import inspect
import re

import pytest

from flliper.srt.pdflip import launcher as lx


def test_raise_is_refused_by_name():
    with pytest.raises(RuntimeError) as ei:
        lx._refuse_if_extra_raises_budget(
            [28240, 16672, 16672],
            ["--rank-gpu-memory-mib", "29900,18500,18500"],
            "D",
        )
    t = str(ei.value)
    assert "W100" in t
    assert "28240" in t and "29900" in t and "+1660" in t


def test_lowering_is_allowed():
    lx._refuse_if_extra_raises_budget(
        [28240, 16672, 16672], ["--rank-gpu-memory-mib", "27000,16000,16000"], "D"
    )


def test_equal_is_allowed():
    lx._refuse_if_extra_raises_budget(
        [28240, 16672], ["--rank-gpu-memory-mib", "28240,16672"], "D"
    )


def test_equals_sign_form_is_seen_too():
    with pytest.raises(RuntimeError, match="W100"):
        lx._refuse_if_extra_raises_budget(
            [100, 100], ["--rank-gpu-memory-mib=200,100"], "P"
        )


def test_without_flag_nothing_happens():
    lx._refuse_if_extra_raises_budget([1, 2], ["--anything", "5"], "D")
    lx._refuse_if_extra_raises_budget([1, 2], [], "D")


def test_unreadable_value_is_no_free_pass():
    # It overwrites anyway -- silence would be the most dangerous thing here.
    with pytest.raises(RuntimeError, match="W100"):
        lx._refuse_if_extra_raises_budget([1, 2], ["--rank-gpu-memory-mib", "auto"], "D")


def test_other_length_is_refused():
    with pytest.raises(RuntimeError, match="W100"):
        lx._refuse_if_extra_raises_budget(
            [1, 2, 3], ["--rank-gpu-memory-mib", "1,2"], "D"
        )


@pytest.mark.parametrize("fn", ["argv_d", "argv_p"])
def test_argv_builders_call_the_guard(fn):
    src = inspect.getsource(getattr(lx, fn))
    assert "_refuse_if_extra_raises_budget(budgets" in src, (
        f"{fn} builds argv without calling the guard -- then the "
        f"extra-Flag wieder still."
    )
    # And specifically BEFORE the return, otherwise it is unreachable.
    i_guard = src.index("_refuse_if_extra_raises_budget")
    i_return = src.index("return ", src.index("List[str]:"))
    assert i_guard < i_return
