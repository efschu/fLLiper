# SPDX-License-Identifier: Apache-2.0
"""formhp-pinalign-1110 (einecode S2 C11): the 64 KiB BAR1 pin granule has ONE definition, ``formhp_pf2b_epreg.PIN_ALIGN``.
``formhp_pf2b_compute_1cat.WINDOW_PIN_ALIGN`` was a second, restated number ("this module never imports the peer; a test compares"). It is the epreg's now, and the
module that loads in the V100 process pulls in nothing new: epreg imports only the stdlib at module level (everything heavy is imported inside its functions), and
``formhp_v100_peer`` already imports ``PIN_ALIGN`` / ``pin_size`` from it. CPU only, plain pytest, never -n."""

from __future__ import annotations

import ast
import pathlib

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

from flliper.srt import formhp_pf2b_compute_1cat as C1  # noqa: E402
from flliper.srt import formhp_pf2b_epreg as EPR  # noqa: E402

SRT = pathlib.Path(EPR.__file__).parent


def test_the_window_pin_granule_is_the_epregs_one_number():
    assert C1.WINDOW_PIN_ALIGN is EPR.PIN_ALIGN and C1.WINDOW_PIN_ALIGN == 64 << 10    # RED before: a restated literal (equal value, no link)


def test_the_value_is_still_the_peers_pin_granule():
    from flliper.srt.layers.moe import formhp_v100_peer as vp

    assert vp.PIN_ALIGN == EPR.PIN_ALIGN == C1.WINDOW_PIN_ALIGN


def test_the_modules_source_takes_it_from_the_epreg_not_from_a_literal():
    src = (SRT / "formhp_pf2b_compute_1cat.py").read_text()
    tree = ast.parse(src)
    assigns = [n for n in tree.body if isinstance(n, ast.Assign) and any(getattr(t, "id", "") == "WINDOW_PIN_ALIGN" for t in n.targets)]
    assert len(assigns) == 1 and ast.unparse(assigns[0].value) == "_EPR.PIN_ALIGN"
    imports = [n for n in tree.body if isinstance(n, ast.ImportFrom) and n.module == "flliper.srt" and any(a.name == "formhp_pf2b_epreg" for a in n.names)]
    assert imports and imports[0].lineno < assigns[0].lineno


def test_the_epreg_imports_only_the_stdlib_at_module_level():
    """The V100 process loads the compute module: the one new import must not drag torch / the stage / the executor in at import time (no cycle either)."""
    tree = ast.parse((SRT / "formhp_pf2b_epreg.py").read_text())
    top = []
    for n in tree.body:
        if isinstance(n, ast.Import):
            top += [a.name.split(".")[0] for a in n.names]
        elif isinstance(n, ast.ImportFrom) and n.level == 0:
            top.append((n.module or "").split(".")[0])
    assert set(top) <= {"__future__", "dataclasses", "logging", "struct", "time", "zlib", "typing"}, sorted(set(top))


def test_the_pinned_window_size_rounds_to_the_one_granule():
    n = C1.pinned_size(123457) if hasattr(C1, "pinned_size") else None
    if n is not None:
        assert n % EPR.PIN_ALIGN == 0 and n >= 123457 + C1.WINDOW_PAD
