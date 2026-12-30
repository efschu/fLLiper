# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1221 (k48, CPU only): the exchange body reads the heat when the scan skipped it.

20c16fc6a9, 9f22f5027f, a8a55e3a10: at every lend GROW "FORMHP-BUFSWAP after_launch raised (TypeError: 'NoneType' object is
not subscriptable)", traceback formhp_bufswap_exec.exchange_now ``hl = np.where(low, H[l], -np.inf)`` <- after_launch. The scan reads the heat only when
the rule's estimate says a card acts by it (``_scan_heat`` -> (None, None, "skip")); the 5090's rule (``_promo_host``) handing a layer to the body
(None) with free places the estimate had not seen reached the body without it.
"""

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

import numpy as np
import pytest

from flliper.srt.layers.moe import formhp_bufswap_exec as BX
from flliper.srt.layers.moe import formhp_promo as PM


def _rig(monkeypatch):
    import test_formhp_bufswap_integration_1120 as BI

    BI.ke.set_boot_tokens(None)
    BI.ke.install(None)
    monkeypatch.setenv("FLLIPER_FORMHP_BUFSWAP_AFTER_LAUNCH", "0")
    monkeypatch.setenv(PM.ENV_ON, "1")
    rig = BI.Rig(monkeypatch, plan_thread=False, xchg=True)
    rig.settle()
    rig.bx.promo = PM.on()
    return BI, rig


def test_the_body_reads_the_heat_the_scan_skipped(monkeypatch):
    BI, rig = _rig(monkeypatch)
    try:
        bx = rig.bx
        reads = []
        real = bx._xchg_heat
        monkeypatch.setattr(bx, "_scan_heat", lambda *a, **k: (None, None, "skip"))        # the scan: no card acts by the heat
        bx.xchg_lazy = False                                                              # every cell goes to the body (main-1224: under the rule it asks the rule again instead)
        monkeypatch.setattr(bx, "_xchg_heat", lambda *a, **k: reads.append(1) or real(*a, **k))
        BX.STATS["xchg_heat_late_reads"] = 0
        bx._xchg_sig, bx._xchg_more = None, True                                           # a fresh scan (the signature gate)
        bx.exchange_now()                     # MUTANT (the body without the late read, run): "TypeError: 'NoneType' object is not subscriptable"
        assert reads and BX.STATS["xchg_heat_late_reads"] >= 1
    finally:
        BI.ke.install(None)
