# SPDX-License-Identifier: Apache-2.0
"""v100lend-peer-1110 MUTANTS (contract 6, one per named danger direction): each scenario of ``v100lend_scenarios`` passes on the real modules and must FAIL on a copy of the
module with ONE deliberate defect. A mutant that survives means the test net has a hole in that direction.

  stray access (Streuzugriff)        no replacement page under an un-mapped chunk
  address change under a graph       the un-map frees address space
  leak after an episode              RETURN leaves a chunk out / the carrier parks handles instead of releasing them
  write into LENT                    ``free_slots`` offers a LENT slot / the ingest takes a write into one
  ban from episode codes             an episode's code is a boot code
  guard                              no guard / a live expert is not named / a failed un-map keeps the slots
  yield                              the yield rounds outward (the host would plan bytes the card cannot give)
  flliper import                     an absolute import in a module the peer loads by path
  arena never pinned                 the new modules know no BAR1 pin
"""

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

import os
import pathlib
import sys
import types

import pytest

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import flliper.srt.mem_cache.kv_vmm_backing as KV  # noqa: E402
from flliper.srt import formhp_peer_rows as PR  # noqa: E402
from flliper.srt.layers.moe import formhp_arena_1cat as ING  # noqa: E402
from flliper.srt.layers.moe import formhp_arena_vmm as VM  # noqa: E402

import v100lend_scenarios as S  # noqa: E402

PATHS = {"KV": pathlib.Path(KV.__file__), "PR": pathlib.Path(PR.__file__), "ING": pathlib.Path(ING.__file__), "VM": pathlib.Path(VM.__file__)}
REAL = {"KV": KV, "PR": PR, "ING": ING, "VM": VM}


def _source_mutant(which, old, new, tag):
    src = PATHS[which].read_text()
    assert src.count(old) >= 1, f"mutation anchor not found in {PATHS[which].name}: {old[:60]!r}"
    return src.replace(old, new, 1)


def _load(which, src, tag):
    mod = types.ModuleType(f"{PATHS[which].stem}_mut_{tag}")
    mod.__file__ = str(PATHS[which])
    sys.modules[mod.__name__] = mod
    exec(compile(src, str(PATHS[which]), "exec"), mod.__dict__)
    return mod


def _run(scn, mods):
    if scn is S.scn_vmmfields_release_physical:
        return scn(mods["VM"], mods["KV"])
    return scn(mods["KV"], mods["PR"], mods["ING"])


MUTANTS = [
    ("stray-no-replacement-page", "KV", "        if self._sink_handle is not None:\n            try:\n                self._sink_map(offset, rel, size)",
     "        if False:\n            try:\n                self._sink_map(offset, rel, size)", S.scn_sink_covers_every_chunk),
    ("address-change-unmap-frees-the-va", "KV", '        _check(drv.cuMemUnmap(va, size), "cuMemUnmap")\n',
     '        _check(drv.cuMemUnmap(va, size), "cuMemUnmap")\n        drv.cuMemAddressFree(va, size)\n', S.scn_no_address_free),
    ("leak-return-skips-a-chunk", "PR", "                for _l, va, nb in self._spans({l: back[l]}):\n                    backed += be.back_range(va, nb)",
     "                for _l, va, nb in self._spans({l: back[l]})[:-1]:\n                    backed += be.back_range(va, nb)", S.scn_return_is_complete),
    ("leak-carrier-parks-handles", "VM", "retain_handles=False", "retain_handles=True", S.scn_vmmfields_release_physical),
    ("write-into-lent-free-slots-offers-lent", "ING", "        return [int(l) for l in np.nonzero(self.state[L] == FREE)[0]]\n\n    # -- v100lend",
     "        return [int(l) for l in np.nonzero((self.state[L] == FREE) | (self.state[L] == LENT))[0]]\n\n    # -- v100lend", S.scn_lent_slots_take_no_land_and_hold_no_expert),
    ("write-into-lent-ingest-takes-the-write", "ING", "        if 0 <= slot < self.cap[L] and self.state[L][slot] == LENT:", "        if False:",
     S.scn_lent_slots_take_no_land_and_hold_no_expert),
    ("ban-from-an-episode-code", "PR", "PERMANENT_NACK_CODES = (NACK_NO_GEOMETRY, NACK_NO_BACKEND, NACK_LAYER_UNKNOWN)",
     "PERMANENT_NACK_CODES = (NACK_NO_GEOMETRY, NACK_NO_BACKEND, NACK_LAYER_UNKNOWN, NACK_DECOMMIT_FAILED)", S.scn_boot_ban_only_for_the_boot_codes),
    ("guard-removed", "PR", "for slot, st, e in self.ing.tail_occupancy(l, kept, cap):", "for slot, st, e in []:", S.scn_live_expert_in_tail_is_a_nack),
    ("guard-does-not-name-the-expert", "PR", "                    if st == 2:                                # LIVE", "                    if st == 99:                               # LIVE", S.scn_live_expert_in_tail_is_a_nack),
    ("guard-landed-slot-passes", "PR", "                    return None, self._nack(op, f\"layer {l}: local slot {slot} >= {kept} rows kept is in state {st} (landed / in work)\", (l, NACK_SLOT_STATE, slot, st), t0, n)",
     "                    continue", S.scn_landed_slot_in_tail_is_slot_state),
    ("failed-unmap-keeps-the-slots-lent", "PR", "                if stuck:                                      # a FREE slot", "                if True:                                       # a FREE slot",
     S.scn_decommit_failure_rolls_back),
    ("reback-oom-frees-the-slots-early", "PR", "                self.state = \"lent\" if self.lent else \"idle\"\n                return self._nack(op, f\"re-map failed in layer",
     "                for _x, _k in rest.items():\n                    self.ing.return_tail(_x, _k, self.layers[_x][1])\n                    self.lent.pop(_x, None)\n                self.state = \"lent\" if self.lent else \"idle\"\n                return self._nack(op, f\"re-map failed in layer",
     S.scn_reback_oom_keeps_the_rest_lent),
    ("yield-rounds-outward", "PR", "return yield_bytes(int(granule), int(nsh), tuple((str(f), int(p)) for f, p in per_sub_vmm.items()), int(off_sub), int(cap), int(cap) - int(kept))",
     "return sum(max(0, (-(-((int(off_sub) + int(cap) * int(nsh)) * int(p)) // int(granule))) * int(granule) - (((int(off_sub) + int(kept) * int(nsh)) * int(p)) // int(granule)) * int(granule)) for p in per_sub_vmm.values())",
     S.scn_roundtrip_and_prediction),     # S5b: peer_rows DELEGATES the yield to formhp_peer_release; the mutant is a private, wrongly rounded formula coming back
]


@pytest.mark.parametrize("name,which,old,new,scn", MUTANTS, ids=[m[0] for m in MUTANTS])
def test_the_scenario_passes_on_the_real_modules_and_fails_on_the_mutant(name, which, old, new, scn, monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_VMM_BACK_RUNS", "0")            # the faults are built into the way page by page; pages side by side: test_formhp_vmm_back_runs_1229
    _run(scn, dict(REAL))                                              # baseline: the real code satisfies the scenario
    src = _source_mutant(which, old, new, name)
    mods = dict(REAL)
    mods[which] = _load(which, src, name.replace("-", "_"))
    with pytest.raises(Exception):
        _run(scn, mods)


@pytest.mark.parametrize("which,old,new", [("KV", "_CORRIDOR_OFF_SAID = False\n", "_CORRIDOR_OFF_SAID = False\n\n\ndef _x():\n    from flliper.srt.environ import envs\n"),
                                           ("VM", "import torch\n\nMARK", "import torch\nfrom flliper.srt import environ\n\nMARK")],
                         ids=["kv_vmm_backing-absolute", "v100_vmm"])
def test_an_absolute_flliper_import_in_a_peer_module_is_caught(which, old, new):
    S.scn_no_flliper_import(PATHS[which].read_text())                    # the real file is clean
    with pytest.raises(AssertionError, match="flliper import"):
        S.scn_no_flliper_import(_source_mutant(which, old, new, "imp"))


def test_the_new_peer_modules_know_no_bar1_pin():
    """Boot-Pin / the arena is never pinned: the pin belongs to the stage's window (the lazy branch); none of the modules this strand adds mentions it."""
    for which in ("KV", "PR", "VM"):
        txt = PATHS[which].read_text()
        assert "NV_ESC_NVV_BAR1_PIN" not in txt and "PeerWindow" not in txt and "BAR1_PIN" not in txt, PATHS[which].name
