"""07.11. boot 230v5j died at host construction: ``place_reserve_and_copies`` returned the prefill copy rows into ``_rows``, the name of the
decode window's row count, and ``door_rows=_rows`` handed the dict to the door (TypeError '>' dict/int in DoorRuntime, max_rows).
The source of ``construct_for_model_runner`` must assign ``_rows`` exactly once (the int from ``max_decode_rows``) and pass it as
``door_rows``. CPU only, no GPU."""

import ast
import inspect

from flliper.srt import formhp_construct as fc


def _fn():
    src = inspect.getsource(fc.construct_for_model_runner)
    return ast.parse(src.lstrip() if not src.startswith("def") else src)


def _assigned(tree, name):
    out = []
    for n in ast.walk(tree):
        if isinstance(n, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            targets = n.targets if isinstance(n, ast.Assign) else [n.target]
            for tg in targets:
                for x in ast.walk(tg):
                    if isinstance(x, ast.Name) and x.id == name:
                        out.append(n)
    return out


def test_rows_is_assigned_once_from_max_decode_rows():
    tree = _fn()
    a = _assigned(tree, "_rows")
    assert len(a) == 1, f"_rows assigned {len(a)} times in construct_for_model_runner (the door's row count must not be shadowed)"
    assert "max_decode_rows" in ast.unparse(a[0].value)


def test_door_rows_is_passed_the_decode_row_count():
    tree = _fn()
    kws = [k for n in ast.walk(tree) if isinstance(n, ast.Call) for k in n.keywords if k.arg == "door_rows"]
    assert kws, "door_rows is no longer passed in construct_for_model_runner"
    for k in kws:
        assert isinstance(k.value, ast.Name) and k.value.id == "_rows", ast.unparse(k.value)


def test_the_copy_rows_have_their_own_name():
    tree = _fn()
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Assign) and isinstance(n.value, ast.Call)
             and getattr(n.value.func, "id", "") == "place_reserve_and_copies"]
    assert calls, "place_reserve_and_copies is no longer called here"
    names = [x.id for x in ast.walk(calls[0].targets[0]) if isinstance(x, ast.Name)]
    assert "_rows" not in names, names
