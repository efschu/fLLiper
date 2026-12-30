# SPDX-License-Identifier: Apache-2.0
"""formhp-z4e-1114: a driver ENOMEM (-12) from the arena-tail unmap of a KV grow is a REFUSAL (the stage waits for the next event), never BROKEN for the rest of the boot.

METAL (Z4D boot ..._22524352e3_1114_205853.D.log Z.43963): FORMHP-KVELASTIC KVPLATZ verdict=grow kv 72064->131072 slots_per_layer 131->130 experts=0 (queued=99291 tokens), then
``FORMHP-KVELASTIC BROKEN (RuntimeError: ... unmapping the arena tail to 131 rows failed (tms_set_spans rc=-12) ...)``: KV pinned at 72064 tokens for the boot, PDFLIP D-ADMIT-REFUSED NO_TOKEN 6332 times.
The Z4D diff (835753537e..22524352e3) touches no KV-elastic / arena / tms / map-thread file; the failing call is ``arena.set_rows`` (formhp_kv_elastic.py ``_grow``) -- a shortage of driver room at a moment of ~600 MiB
free VRAM, the same class as the formhp-hotfix-1111 KV-map refusal, which was made a named refusal while this site stayed a RuntimeError. FAKE (CPU). Each test names its MUTANT.
"""
from __future__ import annotations

import inspect
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from flliper.srt import formhp_kv_elastic as ke  # noqa: E402


def test_1_enomem_is_a_named_refusal():
    """rc=-12 -> ElasticRefused (the machine rolls back and retries at the next event); the text keeps rc and the row count. MUTANT: a plain RuntimeError for -12 (the old raise) -> red."""
    exc = ke.arena_unmap_failure(-12, 131)
    assert isinstance(exc, ke.ElasticRefused) and "rc=-12" in str(exc) and "131 rows" in str(exc)
    # the stage machine's handlers must pass it on as a plain refusal (not the unpayable fallback, not the KV-AHEAD must-grow path)
    assert not ke.is_unpayable_refusal(exc) and not ke.is_ahead_refusal(exc)


def test_2_every_other_rc_is_still_a_defect():
    """Any other rc stays the RuntimeError (BROKEN, named) -- only the shortage is a refusal. MUTANT: every rc is a refusal -> red."""
    for rc in (-1, -22, -2, 1):
        exc = ke.arena_unmap_failure(rc, 130)
        assert type(exc) is RuntimeError and not isinstance(exc, ke.ElasticRefused), rc


def test_3_the_grow_raises_through_the_helper():
    """``_grow`` raises ``arena_unmap_failure(rc, k_to)`` at the tail unmap. MUTANT: the old inline RuntimeError back in -> red."""
    src = inspect.getsource(ke.HostKvElastic._grow)
    assert "raise arena_unmap_failure(rc, k_to)" in src and "unmapping the arena tail" not in src
