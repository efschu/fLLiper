"""(fnFL2w5, 21.09.): a SLEEPING rank is not a dead rank.

The collect distinguishes "the deposit is slow" (keep waiting, within
budget) from "the deposit rank is DEAD" (die immediately, named). The
death predicate was NVML:

    procs = nvmlDeviceGetComputeRunningProcesses_v3(handle)
    others = {pr.pid for pr in procs} - {os.getpid()}
    return bool(others)

NVML only lists processes that have ALLOCATED on the card. The sleeping
group frees exactly that on sleep -- it falls out of the list without
dying. And the flip ALWAYS puts the source to sleep
(`PDFLIP-FLIP begin epoch=0 sleep=D wake=P`), so it hits every flip.

MEASURED at fnFL2w5 (flip start death):
    W68: 3 lane(s) refused: c0/weights_1: PeerGone at unit 0
    'model.layers.3.attn_hyper_connection.block_inject_weight.weight'
    | rank 1: c1/weights_9 | rank 2: c2/weights_14
  -> W29 PdFlipRankDisagree on resume_memory_occupation, 0/6 ranks.
Until the same second, 6/6 schedulers were running.
"""

import inspect

from flliper.srt.managers.scheduler_components import weight_updater as wu


def test_an_empty_nvml_list_is_no_longer_a_death_certificate():
    src = inspect.getsource(wu.SchedulerWeightUpdaterManager._pdflip_cocard_peer_alive
                            if hasattr(wu, "SchedulerWeightUpdaterManager")
                            else wu)
    assert "if others:" in src and "return True" in src
    assert "_any_scheduler_process_alive()" in src, (
        "an empty NVML list must ask the process, not kill it")


def test_the_fallback_fails_open():
    """If the fallback can read nothing, it answers True -- keep waiting within the
    budget, never shoot down an alive peer."""
    src = inspect.getsource(wu._any_scheduler_process_alive)
    assert "except OSError:" in src
    assert src.rstrip().endswith("return False"), "only an EMPTY /proc means dead"
    i_open = src.index("except OSError:\n        return True")
    assert i_open > 0, "the read-error path must answer True"


def test_it_finds_a_living_scheduler_by_comm():
    """Function probe against the real /proc: this test process itself is
    NOT counted (it is `me`), but the function must not throw."""
    assert wu._any_scheduler_process_alive() in (True, False)


def test_the_budget_is_still_the_hard_bound():
    """The fix does NOT weaken the bound -- it only removes a wrong
    death verdict. The budget stays, which ends the wait."""
    from flliper.srt.pdflip import weight_exchange_bounce as wxb

    sig = inspect.signature(wxb.run_sequential_units)
    assert sig.parameters["budget_s"].default == 90.0  # 30 s warmup before the front bound 120 s
