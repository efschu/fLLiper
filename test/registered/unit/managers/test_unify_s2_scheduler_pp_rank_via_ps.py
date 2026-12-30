"""UNIFY S2 (draft census self.ps): ONE form for a fix built twice.

Both lines fixed the same finding independently, each at its own row:

* 27B 0ab2687668 (xsn416): the DFLASH-PRODUCE-ON-P-off row in
  ``_maybe_init_draft_kv_producer`` read ``self.pp_rank`` -> AttributeError, PP2 dead before READY.
* NF cc660d8786: the #161 census ``pp{..}-draft-vs-target`` after the draft load read
  ``self.pp_rank`` -> AttributeError, swallowed by the surrounding except, the row never logged on P.

The intent of both sides is the same invariant: the scheduler carries its PP rank as
``self.ps.pp_rank``, a ``self.pp_rank`` does not exist on it. Instead of two row pins (27B pins
only the producer function, NF had no pin) this test pins the invariant for the whole
scheduler class including its flliper mixins. This also covers the 27B row as soon as
``--dflash-produce-on-p`` comes into the integration branch in step 6.
"""

import ast
import inspect
import textwrap


def _self_pp_rank_reads(cls):
    src = textwrap.dedent(inspect.getsource(cls))
    tree = ast.parse(src)
    return [
        n.lineno
        for n in ast.walk(tree)
        if isinstance(n, ast.Attribute)
        and n.attr == "pp_rank"
        and isinstance(n.value, ast.Name)
        and n.value.id == "self"
    ]


def test_scheduler_and_its_mixins_never_read_self_pp_rank():
    from flliper.srt.managers.scheduler import Scheduler

    checked = []
    bad = {}
    for cls in Scheduler.__mro__:
        if not cls.__module__.startswith("flliper."):
            continue
        checked.append(f"{cls.__module__}.{cls.__qualname__}")
        hits = _self_pp_rank_reads(cls)
        if hits:
            bad[f"{cls.__module__}.{cls.__qualname__}"] = hits
    assert "flliper.srt.managers.scheduler.Scheduler" in checked
    assert not bad, (
        f"self.pp_rank read in {bad} (relative lines); the Scheduler carries it as "
        "self.ps.pp_rank (27B xsn416 / NF #161-Zensus)"
    )


def test_scheduler_has_no_pp_rank_attribute_to_fall_back_on():
    """The invariant only holds as long as no one retrofits ``self.pp_rank`` afterwards: otherwise
    the pin above would be a naming question and no longer a crash question."""
    from flliper.srt.managers.scheduler import Scheduler

    for cls in Scheduler.__mro__:
        if not cls.__module__.startswith("flliper."):
            continue
        assert "pp_rank" not in vars(cls), f"{cls.__qualname__} defines pp_rank"
        tree = ast.parse(textwrap.dedent(inspect.getsource(cls)))
        writes = [
            n.lineno
            for n in ast.walk(tree)
            if isinstance(n, (ast.Assign, ast.AnnAssign, ast.AugAssign))
            for t in (n.targets if isinstance(n, ast.Assign) else [n.target])
            if isinstance(t, ast.Attribute)
            and t.attr == "pp_rank"
            and isinstance(t.value, ast.Name)
            and t.value.id == "self"
        ]
        assert not writes, f"{cls.__qualname__} writes self.pp_rank at {writes}"
