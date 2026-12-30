# SPDX-License-Identifier: Apache-2.0
"""formhp-einecode world members behind the second driver (13.11.2026, main's points 2 and 3): what the rank world's ordinal consumers do with a virtual ordinal 1000 + tp_rank.

Point 2 (does ModelRunner / Scheduler resolve ``gpu_id`` 0 against ``rank_gpu_id`` again?): the foreign scheduler gets ``gpu_id`` 0 (the one card its CUDA_VISIBLE_DEVICES names). The readers of
``server_args.rank_gpu_id`` inside a rank use the entry as a LABEL / KEY / co-location count of the SAME pickled server_args the host built (the per-card tables are keyed by it at parse time),
never as a device to open; every PHYSICAL reading inside the rank goes through the process's own driver (``current_device_uuid``, ``torch.cuda.*`` on device 0). Pinned as a census
so a new reader that would open ``cuda:<rank_gpu_id entry>`` shows up here by name.

Point 3: ``placement_overrides`` resolves through the identity map: a virtual ordinal names its V100 by uuid; the foreign cards never turn the lenient
"no CUDA context yet" state of the host's map into a strict one.
"""
from __future__ import annotations

import os
import sys
import types

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from flliper.srt.entrypoints import foreign_rank as fr  # noqa: E402
from flliper.srt.entrypoints import foreign_rank_cards as fc  # noqa: E402
from flliper.srt.planner import placement_overrides as po  # noqa: E402
from flliper.srt.registry import nvml as rn  # noqa: E402

ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
SRT = os.path.join(ROOT, "python", "flliper", "srt")
MIB = 1024 * 1024
SMI = ("0, GPU-1a000002-0000-4000-8000-000000000002, 00000000:11:00.0, 16384, 12, Tesla V100-SXM2-16GB\n"
       "1, GPU-fa000009-0000-4000-8000-000000000009, 00000000:14:00.0, 16384, 0, Tesla V100-SXM2-16GB\n")
SPECS = '[{"tp_rank": 3, "bdf": "0000:14:00.0", "wrapper": "/w"}, {"tp_rank": 4, "bdf": "0000:11:00.0", "wrapper": "/w"}]'
V100_14 = "GPU-fa000009-0000-4000-8000-000000000009"


def _real(uuid, nvml_index, ordinal, name="NVIDIA GeForce RTX 3080"):
    return rn.CardIdentity(uuid=uuid, nvml_index=nvml_index, pci_bus_id=f"0000:0{nvml_index}:00.0", name=name, total_bytes=20480 * MIB, reserved_bytes=0, cuda_ordinal=ordinal)


def _foreign(monkeypatch):
    table = fc.foreign_card_table({fr.ENV_SPECS: SPECS}, lambda a: SMI)
    monkeypatch.setattr(fc, "foreign_card_table", lambda environ=None, runner=None: table)
    return rn._foreign_cards()


# ---------------------------------------------------------------------------------------------------------------- point 3: placement_overrides
def test_gpu_target_without_a_host_cuda_context_stays_lenient_with_foreign_cards_in_the_map(monkeypatch):
    cards = [_real("GPU-a", 0, None), _real("GPU-b", 1, None)] + _foreign(monkeypatch)   # no CUDA context: the host's ordinals are unknown
    out = po.parse_placement_overrides(["experts=gpu:0", "head=gpu:1003"], identity=rn.IdentityMap(cards))
    assert out[0].target.cuda_ordinal == 0 and out[0].target.uuid is None, "gpu:0 must not be refused just because the V100 ordinals are known"
    assert out[1].target.cuda_ordinal == 1003 and out[1].target.uuid == V100_14, "a virtual ordinal names its V100 by uuid"


def test_gpu_target_with_a_host_cuda_context_is_strict_for_host_ordinals_and_resolves_the_v100(monkeypatch):
    cards = [_real("GPU-a", 0, 0), _real("GPU-b", 1, 1)] + _foreign(monkeypatch)
    imap = rn.IdentityMap(cards)
    assert po.parse_placement_overrides(["x=gpu:1"], identity=imap)[0].target.uuid == "GPU-b"
    assert po.parse_placement_overrides(["x=gpu:1004"], identity=imap)[0].target.uuid.startswith("GPU-1a000002")
    with pytest.raises(po.PlacementOverrideError, match=r"visible cuda ordinals: \[0, 1\]"):
        po.parse_placement_overrides(["x=gpu:2"], identity=imap)
    with pytest.raises(po.PlacementOverrideError):
        po.parse_placement_overrides(["x=gpu:1009"], identity=imap)


def test_mutant_foreign_ordinals_counted_as_host_ordinals_make_gpu0_strict(monkeypatch):
    cards = [_real("GPU-a", 0, None)] + _foreign(monkeypatch)
    known = [c.cuda_ordinal for c in cards if c.cuda_ordinal is not None]   # the pre-fix rule
    assert known == [1003, 1004], "that rule would have switched gpu:0 to refused; _cuda_ordinals filters nvml_index < 0"
    assert po._cuda_ordinals(cards) == []


# ---------------------------------------------------------------------------------------------------------------- point 2: nothing re-resolves gpu_id 0 against rank_gpu_id
def _py(rel):
    return os.path.join(SRT, rel)


def test_the_foreign_scheduler_gets_gpu_id_zero_and_the_runner_uses_it_as_the_local_device():
    eng = open(_py("entrypoints/engine.py")).read()
    a = eng.index("def _launch_foreign(")
    seg = eng[a:eng.index("for pp_rank in pp_rank_range:", a)]
    assert "server_args, port_args, 0, _tp_rank" in seg, "gpu_id 0 = cuda:0 of the one visible card"
    mr = open(_py("model_executor/model_runner.py")).read()
    assert mr.count("local_rank=self.gpu_id") >= 2, "the process group / device are built from gpu_id, not from rank_gpu_id"


def test_the_rank_memory_budget_is_a_precomputed_fraction_not_a_new_nvml_query_by_ordinal():
    sa = open(_py("server_args.py")).read()
    a = sa.index("def apply_rank_memory_budget(")
    body = sa[a:sa.index("return fraction", a) + len("return fraction")]
    code = body[body.index('"""', body.index('"""') + 3) + 3:]   # after the docstring
    assert "_rank_mem_fraction_static" in code and "nvml" not in code.lower() and "query" not in code.lower()
    # the fraction table is built at parse time from the virtual-ordinal aware card resolution
    assert "_query_rank_gpu_memory_mib(self.rank_gpu_id)" in sa and "return {\n        ordinal: (card.total_mib, card.free_mib)" in sa


def test_the_physical_device_probe_of_the_kv_mixin_survives_a_uuid_cuda_visible_devices(monkeypatch):
    from flliper.srt.utils.common import get_physical_device_id

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", V100_14)   # a foreign rank's pin (foreign_rank_cards.bind): a uuid, not an index
    with pytest.raises(ValueError):
        get_physical_device_id(0)
    mix = open(_py("model_executor/model_runner_kv_cache_mixin.py")).read()
    a = mix.index("physical_gpu = get_physical_device_id(self.gpu_id)")
    assert "except (IndexError, TypeError, ValueError):" in mix[a:a + 200], "the one caller catches it (a log line must not kill a boot)"


#: Every module of the rank-side trees (managers, model_executor, layers, distributed, speculative) that reads ``rank_gpu_id`` / ``gpu_id_for_rank`` today, checked 13.11. one by one: as a
#: key / label / count of the host-built tables, or as a launch-side computation. A NEW name here must be read for "opens cuda:<entry>" before it is added.
RANK_SIDE_READERS = {
    "managers/kv_ladder_auto.py",                       # --kv-pressure-ladder auto only: uuid vector -> nvml.device_by_uuid (see the test below)
    "managers/regime_runtime.py",                       # key_solver payload (planning data, no device)
    "managers/scheduler.py",                            # l15 shadow card_map labels; apply_rank_memory_budget(world_rank); the budget log line
    "managers/scheduler_components/weight_updater.py",  # l15 caps_from_env card labels
    "model_executor/model_runner_kv_cache_mixin.py",    # co-location counts, corridor card key (parse-time tables), error text
    "distributed/dual_group.py",                        # dual-group lane only (not Form B)
    "speculative/draft_worker_common.py",               # comments only
}


def test_census_of_the_rank_side_readers_of_rank_gpu_id():
    found = set()
    for sub in ("managers", "model_executor", "layers", "distributed", "speculative"):
        for dp, _dn, fn in os.walk(os.path.join(SRT, sub)):
            if "formhp_v100_container" in dp or "__pycache__" in dp:
                continue
            for f in fn:
                if f.endswith(".py"):
                    p = os.path.join(dp, f)
                    t = open(p, errors="replace").read()
                    if "rank_gpu_id" in t or "gpu_id_for_rank" in t:
                        found.add(os.path.relpath(p, SRT))
    assert found == RANK_SIDE_READERS, f"new/removed readers: {sorted(found ^ RANK_SIDE_READERS)}: read each for 'opens a device by this ordinal' (virtual ordinals 1000+ exist on a boot with V100 world members)"


def test_kv_ladder_auto_needs_the_uuid_to_be_visible_to_the_process_driver_named_limit(monkeypatch):
    """Known limit (named, not fixed): ``--kv-pressure-ladder auto`` resolves the launcher's uuid vector with ``nvml.device_by_uuid`` -- the host's driver does not know the V100 uuids, a V100 rank's
    driver does not know the host cards. A boot with V100 world members must not use that flag until the lookup learns the foreign table."""
    from flliper.srt.managers import kv_ladder_auto as kla

    monkeypatch.setattr(rn, "list_devices", lambda: [])
    with pytest.raises(Exception):
        kla._cards_from_uuid_vector(types.SimpleNamespace(rank_gpu_memory_mib=None), [V100_14], (1003,))
