"""First-boot adoption: the two guards, without which it would be dangerous.

D is to take P's layer bytes on first load
instead of pulling the checkpoint again from disk -- faster,
and above all every error of the flip path then shows up in the first
minute instead of after the fifth.
"""

import pytest

from flliper.srt.pdflip import adopt


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    """Each test starts without adoption and without placeholder."""
    monkeypatch.delenv(adopt.ADOPT_ENV, raising=False)
    adopt._PLACEHOLDER["pending"] = False
    adopt._PLACEHOLDER["reason"] = ""
    yield
    adopt._PLACEHOLDER["pending"] = False
    adopt._PLACEHOLDER["reason"] = ""


def test_without_flag_no_adoption():
    assert adopt.adopt_armed() is False
    assert adopt.store_writes_denied() is False, (
        "without Adoption, the normal disk path may write as always")


def test_launcher_reads_argv_rank_reads_env(monkeypatch):
    """Two readers, one answer -- the separation that S6 Fix E enforced."""
    assert adopt.adopt_armed(explicit="on") is True
    assert adopt.adopt_armed(explicit="off") is False
    monkeypatch.setenv(adopt.ADOPT_ENV, "on")
    assert adopt.adopt_armed() is True, "a rank has no argv"


# --- Guard 1: no dummy spill into the SHARED store -------------------

def test_under_adoption_d_does_not_write_shared_store(monkeypatch):
    """THE MOST DANGEROUS CASE, and it is silent.

    The host store is ONE file per layer/attribute for both groups
    . If D spills its dummy presplit into it, it overwrites P's
    real expert bytes with randomness -- size and structure remain
    correct, only the content is destroyed.
    """
    monkeypatch.setenv(adopt.ADOPT_ENV, "on")
    adopt.arm_placeholder()
    assert adopt.store_writes_denied() is True


def test_after_first_flip_d_may_write_again(monkeypatch):
    monkeypatch.setenv(adopt.ADOPT_ENV, "on")
    adopt.arm_placeholder()
    adopt.mark_adopted(filled=34, expected=34)
    assert adopt.store_writes_denied() is False, (
        "with real bytes, D is a normal writer")


# --- Guard 2: no answer on placeholders ---------------------------

def test_placeholders_refuse_generation():
    adopt.arm_placeholder("dummy-load")
    with pytest.raises(adopt.PdFlipAdoptWeightsArePlaceholder) as exc:
        adopt.refuse_if_placeholder()
    assert adopt.REFUSAL_MARKER in str(exc.value)


def test_half_filled_inject_does_not_release_guard():
    """A half-filled model is more dangerous than an empty one --
    it computes. The holder card says how many tensors are expected."""
    adopt.arm_placeholder()
    adopt.mark_adopted(filled=33, expected=34)
    assert adopt.weights_are_placeholder() is True
    assert "33 von 34" in adopt.placeholder_reason()
    with pytest.raises(adopt.PdFlipAdoptWeightsArePlaceholder):
        adopt.refuse_if_placeholder()


def test_zero_expected_tensors_is_not_success():
    """Otherwise an inject that found NOTHING AT ALL would release the guard --
    same class as NULL-NUR-BEI-ERREICHTEM-EMITTER."""
    adopt.arm_placeholder()
    adopt.mark_adopted(filled=0, expected=0)
    assert adopt.weights_are_placeholder() is True


def test_complete_inject_releases_the_guard():
    adopt.arm_placeholder()
    adopt.mark_adopted(filled=34, expected=34)
    assert adopt.weights_are_placeholder() is False
    adopt.refuse_if_placeholder()  # no longer throws


def test_without_adoption_nothing_is_placeholder():
    """The normal disk boot must not notice any of this."""
    assert adopt.weights_are_placeholder() is False
    adopt.refuse_if_placeholder()


# --- The guard ON THE WRITE PATH, not only as a function ------------------

def test_write_rows_under_adoption_writes_nothing(monkeypatch):
    """Die Naht: der Riegel muss IM Schreibpfad sitzen, nicht daneben.

    Genau diese Unterscheidung hat am 22.09. drei Boots gekostet (#106:
    Leser ohne Schreiber) und einen weiteren (#107/2: Vorspann statt
    Zweig). Der Test faehrt deshalb `write_rows` selbst und prueft die
    BYTES, nicht die Absicht.
    """
    import torch

    from flliper.srt.layers.moe import expert_store as es

    store = torch.zeros((8, 4), dtype=torch.int8)
    src = torch.full((3, 4), 7, dtype=torch.int8)

    monkeypatch.setenv(adopt.ADOPT_ENV, "on")
    adopt.arm_placeholder()
    written = es.write_rows(store, src, local_ids=[0, 1, 2], lo=0, pad=False)
    assert store.sum().item() == 0, (
        "under Adoption, NO byte may go into the shared store -- otherwise "
        "overwrites D's dummy presplit P's real experts")
    assert written == {}

    adopt.mark_adopted(filled=3, expected=3)
    es.write_rows(store, src, local_ids=[0, 1, 2], lo=0, pad=False)
    assert store.sum().item() > 0, (
        "after the first flip, D is a normal writer")


def test_without_adoption_write_rows_writes_as_before():
    """The normal disk boot must notice nothing of this."""
    import torch

    from flliper.srt.layers.moe import expert_store as es

    store = torch.zeros((8, 4), dtype=torch.int8)
    src = torch.full((3, 4), 5, dtype=torch.int8)
    es.write_rows(store, src, local_ids=[0, 1, 2], lo=0, pad=False)
    assert store.sum().item() > 0


def test_argv_d_gets_dummy_only_under_adoption():
    """REPLACES the w52 version, which WAS GREEN AND PROVED NOTHING.

    It set the env and called ``_adopt_load_format_flag()`` without
    an argument -- exactly the call that in the launcher process always
    returns ``[]``. The test green, the argv empty, D read from disk. Now
    the value goes in as a PARAMETER, and the test checks the return value.
    """
    from flliper.srt.pdflip import launcher as lx

    assert lx._adopt_load_format_flag(True) == ["--load-format", "dummy"]
    assert lx._adopt_load_format_flag(False) == []


# --- The TRIGGER: the flip pair before the first request ------------------

def test_front_runs_a_flip_pair_not_one():
    """P->D gets the bytes, D->P restores the roles.

    Without the second half-step, serving would start with swapped
    roles: D would be awake and P would be asleep, even though P prefills.
    """
    import inspect

    from flliper.srt.pdflip import front

    src = inspect.getsource(front.Front._adopt_first_flip)
    assert src.index('self.flip("P", "D")') < src.index('self.flip("D", "P")'), (
        "first P->D (fetch bytes), then D->P (roll back)")


def test_trigger_runs_before_serving_loop():
    """Otherwise the first request would arrive on placeholder weights."""
    import inspect

    from flliper.srt.pdflip import front

    src = inspect.getsource(front.Front.controller)
    assert "_adopt_first_flip" in src
    assert src.index("_adopt_first_flip") < src.index("while True"), (
        "the first flip belongs before the serving loop")


def test_trigger_without_flag_is_a_no_op():
    """The normal boot may not run an additional flip pair."""
    import inspect

    from flliper.srt.pdflip import front

    src = inspect.getsource(front.Front._adopt_first_flip)
    i_guard = src.index("adopt_armed()")
    i_flip = src.index('self.flip("P", "D")')
    assert i_guard < i_flip, "check first, then flip"
    assert "return" in src[i_guard:i_flip], "without flag, return immediately"


def test_no_try_except_around_flip_pair():
    """If adoption fails, the boot MUST stop.

    A swallowed failure would result in a boot that runs and throws the
    forward guard on every request -- it would look healthy and
    answer nothing.
    """
    import inspect

    from flliper.srt.pdflip import front

    src = inspect.getsource(front.Front._adopt_first_flip)
    body = src[src.index('self.flip("P", "D")'):]
    assert "except" not in body


# --- The chain Inject -> Coverage -> Guard ------------------------------

def test_coverage_is_recorded_where_it_is_known():
    """#106 und #107/2 sind daran gescheitert, dass eine Zahl zweimal
    abgeleitet wurde. Die Deckung wird deshalb im Inject GEMERKT und im
    Router nur GELESEN."""
    import inspect

    from flliper.srt.managers.scheduler_components import weight_updater as wu

    # `_pdflip_xchg_inject_from_peer` is the method that `plan.descs` and
    # that holds BOTH of the carried `_cdescs` in hand -- not
    # `_pdflip_xchg_inject_weights`, which is only the entry point. The first run
    # this test uncovered exactly this confusion.
    inject = inspect.getsource(wu.SchedulerWeightUpdaterManager._pdflip_xchg_inject_from_peer)
    assert "_pdflip_last_inject_cover" in inject, (
        "the coverage must be recorded where plan.descs and the "
        "the carried descriptors are both known")
    cover = inspect.getsource(wu.SchedulerWeightUpdaterManager._pdflip_adopt_cover)
    assert "_pdflip_last_inject_cover" in cover and "plan" not in cover, (
        "the reader may NICHT re-derive them")


def test_undeterminable_coverage_keeps_the_guard():
    """`(0, 0)` is no success -- otherwise an inject that found
    nothing at all would model random numbers."""
    adopt.arm_placeholder()
    adopt.mark_adopted(0, 0)
    assert adopt.weights_are_placeholder() is True


# --- THE TEST THAT WAS MISSING IN w52 -------------------------------------
#
# 18 tests were green, and in the boot's argv was `--load-format dummy`
# NULL time: they bound the HELFER and the LOG-ZEILE, never the argv. The
# Launcher wrote "D starts with --load-format dummy", while D with
# `load_format='auto'` 288 presplit layers read from disk. These three tests
# bind the RESULT: what argv_d returns, and that the production-
# The call site supplies the decision instead of letting it be guessed.


def _argv_d_minimal(**kw):
    from flliper.srt.pdflip import launcher as lx

    return lx.argv_d(
        "py", "/m", [1, 1, 1], 1, 1, lx.RING_FORM_SENTINEL_STORE_CFG, [], **kw
    )


def test_argv_d_has_dummy_when_adoption_armed():
    argv = _argv_d_minimal(d_adopt=True)
    assert "--load-format" in argv
    assert argv[argv.index("--load-format") + 1] == "dummy"


def test_argv_d_has_no_dummy_without_adoption():
    assert "dummy" not in _argv_d_minimal(d_adopt=False)


def test_argv_d_reads_no_env(monkeypatch):
    # w52s root in one sentence: the env of the LAUNCHER process is not
    # that of the children. A helper that reads them always gives [] in the launcher.
    monkeypatch.setenv("FLLIPER_PDFLIP_D_ADOPT", "on")
    assert "dummy" not in _argv_d_minimal(d_adopt=False)
    monkeypatch.delenv("FLLIPER_PDFLIP_D_ADOPT", raising=False)
    assert "dummy" in _argv_d_minimal(d_adopt=True)


def test_production_call_site_passes_the_decision():
    import inspect

    from flliper.srt.pdflip import launcher as lx

    src = inspect.getsource(lx)
    bauer = [z for z in src.split("\n") if "argv_d(py, ns.model" in z]
    assert bauer, "no production call site of argv_d found"
    for z in bauer:
        assert "d_adopt=" in z, (
            "an argv_d call-site does NICHT pass d_adopt with -- then falls "
            "to the default False and the flag silently disappears: "
            + z.strip()[:120]
        )
