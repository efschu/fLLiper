# SPDX-License-Identifier: Apache-2.0
"""formhp-leasecut-1109: the per-card lease (``formhp_card_lease``) is gone.

It was a second lend path beside the main distributor (the 5090's ``HostKvElastic.set_transient`` written directly, linger holds, a tick per
round on the scheduler thread). 7xa lent 0 times through it (one FORMHP-LEASE line per boot: the install). Bewertung lendband/copier/growmap
09.11. R1. What stays: ``formhp_card_lend`` (the peers' ``AvailLender``), the chunk room's own give-back line, the stream-only sync discipline
of the remaining sites (test_formhp_pdconc_tsafe_1029) and the near-OOM line (``formhp_vram_ledger.NEAR_OOM_MIB``, now the one source).
"""

from __future__ import annotations

import ast
import importlib
import inspect
import os
import sys
import textwrap

import pytest

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from flliper.srt import formhp_scheduler_hooks as H  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def _names_in(fn) -> set:
    tree = ast.parse(textwrap.dedent(inspect.getsource(fn)))
    out = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Name):
            out.add(n.id)
        elif isinstance(n, ast.Attribute):
            out.add(n.attr)
        elif isinstance(n, ast.ImportFrom):
            out.add(n.module or "")
            out.update(a.name for a in n.names)
        elif isinstance(n, ast.Import):
            out.update(a.name for a in n.names)
        elif isinstance(n, ast.Constant) and isinstance(n.value, str):
            out.add(n.value)
    return out


def test_a_no_lease_in_the_round_tick():
    """The scheduler thread between two RUNs does O(1) only: no lease tick in ``round_tick``, ``_round_tick_bound`` or the bound modules."""
    for fn in (H.round_tick, H._round_tick_bound, H._bind_tick_mods):
        names = _names_in(fn)
        bad = {n for n in names if "card_lease" in n or n in ("_fcl", "_LEASES", "FORMHP-LEASE tick failed: %s: %s")}
        assert not bad, (fn.__name__, bad)
    assert "_LEASES" not in inspect.getsource(H) and "formhp_card_lease" not in inspect.getsource(H)


def test_a_the_bound_module_tuple_has_no_lease_slot():
    """``_TICK_MODS`` is (kv_elastic, pin_cache, hostmem, zc, swap_cascade): five modules, none of them the lease."""
    H._TICK_MODS = None
    H._TICK_BIND.clear()
    try:
        os.environ["FLLIPER_SREST_ROUND_TICK_BIND"] = "1"
        mods = H._bind_tick_mods()
        assert mods is not None and len(mods) == 5
        assert all("card_lease" not in getattr(m, "__name__", "") for m in mods)
        assert [m.__name__.rsplit(".", 1)[-1] for m in mods] == ["formhp_kv_elastic", "formhp_pin_cache", "formhp_hostmem", "formhp_zc",
                                                                 "formhp_swap_cascade"]
    finally:
        os.environ.pop("FLLIPER_SREST_ROUND_TICK_BIND", None)
        H._TICK_MODS = None
        H._TICK_BIND.clear()


def test_b_the_module_and_its_switch_are_gone():
    sys.modules.pop("flliper.srt.formhp_card_lease", None)
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("flliper.srt.formhp_card_lease")
    from flliper.srt.environ import envs

    assert not hasattr(envs, "FLLIPER_FORMHP_LEASE_LINGER_DECODE_S")


def test_c_dflash_worker_reads_the_near_oom_line_from_the_ledger():
    from flliper.srt import formhp_vram_ledger as L

    src = inspect.getsource(importlib.import_module("flliper.srt.speculative.dflash_worker_v2"))
    assert "from flliper.srt.formhp_vram_ledger import NEAR_OOM_MIB" in src
    assert "formhp_card_lease" not in src
    assert L.NEAR_OOM_MIB == 400  # the value the lease module carried: the draft-graph gate does not move


def test_d_installing_the_executor_leaves_no_lender_and_the_peer_keeps_its_avail_lender(monkeypatch):
    from flliper.srt import formhp_card_lend as CLD
    from flliper.srt import formhp_kv_elastic as KE
    from flliper.srt.layers.moe import formhp_peer_cold as PC

    monkeypatch.setattr(CLD, "_installed", None)
    prev = KE.installed()
    try:
        KE.install(object())  # a fake executor: install is just the registry write now
        assert KE.installed() is not None
        assert CLD.installed() is None  # nothing installed a card lender on the host any more
        ring = object.__new__(PC.PeerColdExecutor)
        ring._stand_in = None
        ring.share = None
        ring.wave = 32
        got = ring._lender()
        assert isinstance(got, CLD.AvailLender)  # the peers' lender: the only one, a consumer of the ledger line
    finally:
        KE.install(prev)


def test_e_nothing_names_the_removed_lease_in_the_tree():
    """No reference left in python/flliper and test/ (a comment would hide a revived path; a stale 6-tuple in a test is a dead caller)."""
    here = os.path.dirname(os.path.abspath(__file__))
    base = os.path.abspath(os.path.join(here, "..", "..", "..", ".."))
    me = os.path.abspath(__file__)
    skip_files = {me, os.path.join(here, "test_formhp_vramfill_1027.py")}  # this file names the removed things; vramfill's docstring records the removal
    needles = ("formhp_card_lease", "FLLIPER_FORMHP_LEASE_LINGER_DECODE_S", "_fcl", "_LEASES", "install_card_lender", "CardLease")
    hits = []
    for sub in ("python/flliper", "test"):
        for d, _dirs, files in os.walk(os.path.join(base, sub)):
            for f in files:
                p = os.path.join(d, f)
                if not f.endswith(".py") or os.path.abspath(p) in skip_files:
                    continue
                with open(p, encoding="utf-8", errors="replace") as fh:
                    for i, line in enumerate(fh, 1):
                        if any(n in line for n in needles):
                            hits.append(f"{p}:{i}")
    assert not hits, hits
