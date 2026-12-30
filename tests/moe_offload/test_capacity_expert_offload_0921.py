"""(21.09.): the capacity model must know that the experts are in the
host store.

fnFL2v80 refused W64 with weights=89398 MiB on the 5090 against a budget
of 28240 -- the whole routed-expert mountain priced as card-resident,
while the run serves it from /mnt/nf-experts. Without residency spec stays
the model byte-identical to before; with residency spec it subtracts exactly the
part that the card does not hold.
"""

import math
import types

import pytest

from flliper.srt.pdflip.launcher import d_moe_residency


class _Fam:
    def __init__(self, shard, byts):
        self.shard, self.bytes, self.params = shard, byts, 1
        self.bytes_per_param = 0.5


def _model(tp=3, experts=512, offloadable=(90.0, 40.0, 40.0)):
    """A PerfCostModel proxy with exactly the seams the new
    term touches -- no checkpoint needed."""
    from flliper.srt.uneven_perf import PerfCostModel

    m = PerfCostModel.__new__(PerfCostModel)
    m.tp_size = tp
    m.num_experts = experts
    m.families = {"mlp": _Fam("mlp", 1.0)}
    m._shard_fractions = lambda shard, vec: [
        v / sum(vec) for v in vec
    ]
    m.per_rank_offloadable_weight_bytes = lambda vec: list(offloadable)
    m.moe_resident_fraction = None
    m.moe_scratch_slots = None
    return m


def test_without_a_residency_nothing_is_subtracted():
    m = _model()
    assert m.per_rank_offloaded_weight_bytes([1, 1, 1]) == [0.0, 0.0, 0.0]


def test_the_fraction_leaves_the_rest_in_the_host_store():
    m = _model(experts=300, offloadable=(90.0, 90.0, 90.0))
    m.moe_resident_fraction = [0.5, 0.0, 1.0]
    out = m.per_rank_offloaded_weight_bytes([1, 1, 1])
    # 100 experts per rank: 50 resident -> half in the store; 0 -> all;
    # 1.0 -> nothing
    assert out[0] == pytest.approx(45.0)
    assert out[1] == pytest.approx(90.0)
    assert out[2] == pytest.approx(0.0)


def test_scratch_rows_count_as_resident_experts():
    m = _model(experts=300, offloadable=(90.0, 90.0, 90.0))
    m.moe_resident_fraction = [0.0, 0.0, 0.0]
    m.moe_scratch_slots = [60, 0, 100]
    out = m.per_rank_offloaded_weight_bytes([1, 1, 1])
    assert out[0] == pytest.approx(90.0 * (1 - 60 / 100))
    assert out[1] == pytest.approx(90.0)
    assert out[2] == pytest.approx(0.0)   # 100 rows cover all 100 experts


def test_a_dense_checkpoint_offloads_nothing():
    m = _model(experts=0)
    m.moe_resident_fraction = [0.0, 0.0, 0.0]
    assert m.per_rank_offloaded_weight_bytes([1, 1, 1]) == [0.0, 0.0, 0.0]


def test_predict_capacity_reads_the_same_term():
    import inspect

    from flliper.srt.uneven_perf import PerfCostModel

    src = inspect.getsource(PerfCostModel.predict_capacity)
    assert "offloaded = self.per_rank_offloaded_weight_bytes(mlp_vector)" in src


# -- die Quelle der Zahlen: die --env-d-Zeichenkette des Arms, nie os.environ --

def test_the_residency_is_read_from_the_arms_env_d_string():
    frac, scratch = d_moe_residency(
        "FLLIPER_MOE_RESIDENT_EXPERT_FRACTION=0.006,0.12,0.12;"
        "FLLIPER_MOE_SCRATCH_SLOTS=60,48,48;FLLIPER_UNEVEN_MOE_EXPERT_SHARD=1",
        3,
    )
    assert frac == [0.006, 0.12, 0.12]
    assert scratch == [60, 48, 48]


def test_one_entry_is_broadcast_and_a_missing_key_is_none():
    frac, scratch = d_moe_residency("FLLIPER_MOE_RESIDENT_EXPERT_FRACTION=0.25", 3)
    assert frac == [0.25, 0.25, 0.25]
    assert scratch is None
    assert d_moe_residency("", 3) == (None, None)


def test_a_mis_sized_vector_is_ignored_not_guessed():
    frac, _ = d_moe_residency("FLLIPER_MOE_RESIDENT_EXPERT_FRACTION=0.1,0.2", 3)
    assert frac is None
    frac, _ = d_moe_residency("FLLIPER_MOE_RESIDENT_EXPERT_FRACTION=nonsense", 3)
    assert frac is None


def test_the_decision_hands_env_d_to_the_rows():
    import inspect

    from flliper.srt.pdflip import launcher

    src = inspect.getsource(launcher.d_tp_ratio_decision)
    assert "_moe_frac, _moe_scratch = d_moe_residency(env_d, len(budgets))" in src
    assert "moe_resident_fraction=_moe_frac" in src
    # and both call sites in main really pass the string through
    main_src = inspect.getsource(launcher)
    assert main_src.count('d_bs, getattr(ns, "env_d", "") or "",') == 2


# -- the asymmetry: the deduction opens the gate, but chooses no vector ---

def test_the_offload_opens_the_gate_but_leaves_p_and_the_vector_alone():
    """fnFL2v84 paid the price: the freed-up slot shifted the
    DCP token vector onto attn [10,7,7], the KV cell of the 5090 grew from 0,13
    to 1,12 GB, the pool FELL from 262144 to 196224 tokens, and the card went
    OOM during graph capture with 0,01 GiB free. The direction of the deduction is
    proven, its SIZE is not (~2x against the census) -- so it may
    let it refuse, but not choose."""
    import inspect

    from flliper.srt.uneven_perf import PerfCostModel

    src = inspect.getsource(PerfCostModel.predict_capacity)
    # p is NOT shortened
    assert "weights = [w - o for w, o in zip(weights, offloaded)]" not in src
    # the gate already
    assert "gate_free = [f + o for f, o in zip(free_bytes, offloaded)]" in src
    assert "feasible = all(x >= _PREDICT_MIN_RANK_TOKENS for x in gate_p)" in src
    # and without offload gate_p is literally p
    assert "gate_p = p" in src


def test_the_shipped_vector_is_only_read_back_from_an_anchored_model():
    """#62 follow-up fix: fnFL2v84 AND v85 died because the repaired
    `feasible` passed through for the first time a vector that the unanchored model
    had computed -- KV cell of the 5090 from 0,5 to 5,7 KB per token, pool from
    262144 to 195008 tokens, card full at graph capture."""
    import inspect

    from flliper.srt.pdflip import launcher

    src = inspect.getsource(launcher.d_operating_point_rows)
    assert 'getattr(pcm, "measured", None) is not None' in src
    # and the re-reader REALLY depends on this condition
    i = src.index('token_units = tuple(int(v) for v in cap["token_vector"])')
    guard = src[:i]
    assert guard.rindex('getattr(pcm, "measured", None) is not None') > guard.rindex(
        'position == "maxkv"'
    )
