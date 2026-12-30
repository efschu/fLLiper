"""#96: the global residency set stands, requires the slot count NO vectors.

fnFL2w26 died like w24 -- D wanted 512 slots, although
FLLIPER_MOE_EXPERT_STORE_RESIDENT_IDS was set and arrived in --env-d.
The cause stands one line above the #95 fix:

    if _ratios and _fracs:          # <- the WHOLE slot block hangs on this
        ...
        _global_res = _es.shared_resident_ids()

If either of the two vectors is missing, the global set is also unreachable
-- the correct value behind a condition that makes it itself superfluous.
Tenth instance of the class in one day, and this time I put the
guard with #95 MYSELF in front of it.

The slot count follows from the global set alone:
    slots = num_global - |global_res|
"""

import json
import os

import pytest

from flliper.srt.layers.moe import expert_offload as eo
from flliper.srt.layers.moe import expert_store as es


class _Layer:
    num_experts = 512
    layer_id = 0
    _flliper_prefix = "model.layers.0.mlp"

    def __init__(self, rank, lo, n, moe_ratio=None):
        self.moe_tp_rank = rank
        self._expert_shard_generic = True
        self._gguf_expert_range = (lo, lo + n)
        self.num_local_experts = n + 1
        if moe_ratio is not None:
            self.moe_ratio = moe_ratio


class _Plan:
    def __init__(self, spill):
        self.spill_ids = list(spill)


@pytest.fixture
def _welt(tmp_path, monkeypatch):
    res = sorted(set(range(0, 92)) | set(range(183, 229)) | set(range(320, 370)))
    p = tmp_path / "global.json"
    p.write_text(json.dumps(res))
    monkeypatch.setenv(es.RESIDENT_IDS_ENV, str(p))
    monkeypatch.setenv("FLLIPER_MOE_EXPERT_STORE_DIR", str(tmp_path))
    monkeypatch.setenv("FLLIPER_MOE_EXPERT_STORE_SLOT_FRACTION", "0.82")
    monkeypatch.delenv("FLLIPER_MOE_HOTSET_FILE", raising=False)
    return res


def _slots(layer, res):
    spill = [e for e in range(1, layer.num_local_experts)
             if (layer._gguf_expert_range[0] + e - 1) not in set(res)]
    r = eo._expert_store_rows_for(layer, _Plan(spill))
    return None if r is None else r[3]


def test_without_moe_ratio_still_324(_welt, monkeypatch):
    """THE CASE THAT w27 MEASURED -- the #96 row verbatim:

        ratios=None fracs=None global_res=188 | SLOTS=None

    My first test here was green WITHOUT fix, because `_rank_moe_ratio_vector`
    runs into the tp1 fallback `[num_experts]` without active TP and thereby
    still sets `_ratios`. On bare metal `_TP.world_size == 3`, the fallback
    does not kick in, `moe_ratio` is missing on the layer -> None.
    The fallback is DISABLED here, so the test reflects the boot.
    """
    import flliper.srt.layers.moe.expert_offload as _eo
    monkeypatch.setattr(_eo, "_rank_moe_ratio_vector", lambda layer: None)
    lay = _Layer(1, 192, 137)          # lo=192, as w27 printed it
    assert _slots(lay, _welt) == 324


def test_with_vector_same_count(_welt):
    lay = _Layer(1, 183, 137, moe_ratio=[183, 137, 168])
    assert _slots(lay, _welt) == 324


def test_all_ranks_agree(_welt):
    z = {_slots(_Layer(r, lo, n), _welt)
         for r, (lo, n) in enumerate([(0, 183), (183, 137), (320, 168)])}
    assert z == {324}, f"the ranks disagree: {z}"


def test_without_env_old_path_stays(_welt, monkeypatch):
    monkeypatch.delenv(es.RESIDENT_IDS_ENV)
    lay = _Layer(1, 183, 137)
    assert _slots(lay, _welt) != 324, "without a global set nothing may be guessed"
