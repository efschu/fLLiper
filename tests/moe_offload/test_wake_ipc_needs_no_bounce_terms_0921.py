"""#73 (21.09.): the ipc arm pins no host buffer, so there is no
bounce geometry to demand.

fnFL2v97 reached both groups READY, the front and the FIRST FLIP -- and
then died at Wake: `W4 PdFlipWakeRefused ... FLLIPER_PDFLIP_XCHG_BOUNCE_TERMS was
not published`, on all three P ranks, followed by W29 (rank disagree) and
a `cudaErrorInvalidValue` from `MemPool::~MemPool()` under
`_PyModule_Clear` -- the latter the shutdown aftermath, not the root.

The root were TWO PREDICATES FOR ONE QUESTION:

  Launcher:  xchg_bounce_arm_pins_host(weight_source, oncard_mode)  -- BOTH
  Wake:      "is exchange the source?"                              -- ONE

With `--pdflip-xchg-oncard ipc` the arm exports a VRAM bounce that dies with
its own leg: no bounce FILE, no pinned host byte. The launcher rightly
publishes nothing there -- and the wake refused anyway.
"""

import inspect

from flliper.srt.managers.scheduler_components import weight_updater as wu
from flliper.srt.pdflip import weight_exchange_transport as wt


def _src():
    return inspect.getsource(wu)


def test_the_arm_decides_not_the_source_alone():
    src = _src()
    assert "_wt.ENV_ONCARD_MODE" in src
    assert "_oncard == _wt.ONCARD_MODE_IPC" in src


def test_only_an_explicit_ipc_passes():
    """A MISSING variable is called 'unknown arm' and stays a
    refusal -- otherwise every boot without a published arm env would silently
    inject without terms."""
    src = _src()
    i_cmp = src.index("_oncard == _wt.ONCARD_MODE_IPC")
    # the comparison is on EQUALITY with the ipc value, not on
    # "!= host" -- that is the difference between "knows it" and "guesses"
    assert "_oncard != " not in src[i_cmp - 200:i_cmp + 200]
    # and the else branch continues to refuse
    assert "raise PdFlipWakeRefused(" in src[i_cmp:i_cmp + 2000]


def test_the_refusal_names_the_arm_it_saw():
    """A refusal that does not name the arm leaves the reader exactly the
    question open that it answered."""
    src = _src()
    assert "Arm here: oncard=" in src
    assert "{_oncard!r}" in src


def test_the_priced_line_survives_terms_none():
    """`priced` read `terms.total_bytes` unconditionally -- on the ipc arm this
    would be an AttributeError at the exact point where the refusal had
    just been lifted."""
    src = _src()
    assert 'priced = ("(no host bounce priced: oncard=ipc)" if terms is None' in src


def test_the_leg_is_built_for_terms_none():
    """The reason this is permissible at all: the Leg CARRIES
    `terms=None` in its signature and checks it at every reading site.
    If this ever stops being true, this test fails -- and the fix above with it."""
    leg = inspect.getsource(wu.SchedulerWeightUpdaterManager._pdflip_xchg_bounce_leg)
    assert "terms=None" in leg.split("\n")[0] or "terms=None" in leg[:600]
    assert "terms is not None" in leg


def test_the_two_oncard_modes_are_the_ones_we_branch_on():
    """No third word that the branch does not know."""
    assert wt.ONCARD_MODE_IPC == "ipc"
    assert wt.ONCARD_MODE_HOST == "host"
    assert wt.ENV_ONCARD_MODE == "FLLIPER_PDFLIP_XCHG_ONCARD"
