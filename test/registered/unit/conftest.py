# SPDX-License-Identifier: Apache-2.0
"""Unit tests of every folder. nemochonk-1224: an event loop needs a pair of connected sockets, and the test box's containers may not make unix sockets.

``asyncio.run`` and uvloop ask ``socket.socketpair()`` for the pair they wake themselves with. There that was ``PermissionError`` before the first line
of the test, on both sides of every comparison -- 24.12.: 21 tests that stood in the lists as "red before, too". Where unix sockets are refused the pair
is made of two stream sockets over 127.0.0.1 (the way of ``_LoopbackForUnix`` in formhp/conftest.py, pd-v100). Where they are allowed nothing changes.
It stands at import time: uvloop keeps the function it finds when it is imported.

And a switch that a file sets while it is IMPORTED holds for that file's tests only (``_pins``, below)."""
import ast
import os
import socket
import sys
from pathlib import Path
from typing import Dict, Optional

import pytest


def _refused() -> bool:
    try:
        a, b = socket.socketpair()
    except PermissionError:
        return True
    a.close()
    b.close()
    return False


def _loopback_pair(family=None, type=socket.SOCK_STREAM, proto=0):  # noqa: A002 -- the signature of the standard library
    if type != socket.SOCK_STREAM:
        raise PermissionError(13, "no pair of this kind over the loopback")
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as door:
        door.bind(("127.0.0.1", 0))
        door.listen(1)
        a = socket.create_connection(door.getsockname())
        b, _ = door.accept()
    for s in (a, b):
        s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    return a, b


if _refused():
    socket.socketpair = _loopback_pair


# ---------------------------------------------------------------------------------------------------------------------------------------------------------------
# Switches a test file sets at its import.
#
# pytest imports every file of a run before the first test. Nine files of the decode folder say ``os.environ.setdefault("FLLIPER_FORMHP_CENTRAL_PLACE", "0")`` at the
# top -- they pin the planner of before 18.11. --, and with one of them in the run EVERY test of the process ran without the one distributor the server plans with
# (24.12.: ``test_formhp_central_1118::test_switch`` "assert central_place_on()" red in the long list, green alone; the seats, the rooms and the V100 files the same way).
# Two dozen more switches were set like that. So: what a file's import sets is taken back when it is collected, stands again while the file's own tests run, and goes
# with them. A file alone and the same file in a run of 200 see the same switches. A file that imports a sibling (or loads it by name) has the sibling's switches too, as
# it has alone. Only names beginning with FLLIPER_; a value given to the whole run from outside is never replaced by a ``setdefault``.
# ---------------------------------------------------------------------------------------------------------------------------------------------------------------
_HERE = Path(__file__).resolve().parent
_PKG = Path(*_HERE.parts[:-3]) / "python"        # main-1224: the harness of the package (flliper.test.*) sets switches at its import, too
_FILES: Dict[str, Path] = {}
_READ: Dict[Path, tuple] = {}        # file -> (its own switches, the sibling files it loads)
_HELD: Dict[str, object] = {"path": None, "before": {}}


def _harness(module: str) -> set:
    """The file of ``flliper.test.<..>``. ``flliper.test.test_utils`` arms the strict guard of the server's arguments (FLLIPER_STRICT_CONFIG_MUTATION) when it is imported, once a process: taken back behind the
    first file that brings it in, it never came again, and 1 217 files ran without the guard (24.12., found by test_runtime_context alone)."""
    p = _PKG.joinpath(*module.split(".")).with_suffix(".py")
    return {p} if module.startswith("flliper.test.") and p.is_file() else set()


def _read(path: Path) -> tuple:
    """({switch: (value, only when unset)} of the statements at the file's top level, the sibling test files it imports or loads by name and the files of the harness it imports)."""
    if path in _READ:
        return _READ[path]
    if not _FILES:
        _FILES.update({p.stem: p for p in _HERE.rglob("test_*.py")})
    own: Dict[str, tuple] = {}
    names, harness = set(), set()
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except (OSError, SyntaxError, ValueError):
        tree = ast.Module(body=[], type_ignores=[])
    for node in tree.body:
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call) and ast.unparse(node.value.func) == "os.environ.setdefault":
            args, soft = node.value.args, True
        elif isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Subscript) and ast.unparse(node.targets[0].value) == "os.environ":
            args, soft = [node.targets[0].slice, node.value], False
        else:
            continue
        if len(args) == 2 and all(isinstance(a, ast.Constant) and isinstance(a.value, str) for a in args) and args[0].value.startswith("FLLIPER_"):
            own[args[0].value] = (args[1].value, soft)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(a.name.rpartition(".")[2] for a in node.names)
            harness = harness.union(*(_harness(a.name) for a in node.names))
        elif isinstance(node, ast.ImportFrom):
            names.add((node.module or "").rpartition(".")[2])
            names.update(a.name for a in node.names)
            harness = harness.union(_harness(node.module or ""), *(_harness(f"{node.module}.{a.name}") for a in node.names))
        elif isinstance(node, ast.Call):
            names.update(a.value[:-3] if a.value.endswith(".py") else a.value for a in node.args if isinstance(a, ast.Constant) and isinstance(a.value, str))
    inside = _HERE in path.parents                # (a file of the harness has no siblings here: ``test_utils`` is a name in both places)
    _READ[path] = own, [_FILES[n] for n in sorted(names) if inside and n in _FILES and _FILES[n] != path] + sorted(harness - {path})
    return _READ[path]


def _pins(path: Path) -> Dict[str, tuple]:
    """The switches that stand after ``path`` alone was imported: those of every sibling it loads, its own last."""
    seen, todo = [], [path]
    while todo:
        p = todo.pop()
        if p not in seen:
            seen.append(p)
            todo.extend(_read(p)[1])
    out: Dict[str, tuple] = {}
    for p in reversed(seen):
        out.update(_read(p)[0])
    return out


def _switches() -> Dict[str, str]:
    return {k: v for k, v in os.environ.items() if k.startswith("FLLIPER_")}


def _put_back(before: Dict[str, Optional[str]]) -> None:
    for k, v in before.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v


@pytest.hookimpl(hookwrapper=True)
def pytest_make_collect_report(collector):
    if not isinstance(collector, pytest.Module):
        yield
        return
    before = _switches()
    yield
    after = _switches()
    _put_back({k: before.get(k) for k in set(before) | set(after) if before.get(k) != after.get(k)})


@pytest.hookimpl(hookwrapper=True, tryfirst=True)
def pytest_runtest_protocol(item, nextitem):
    path = Path(str(item.fspath)).resolve()
    if _HELD["path"] != path:
        _put_back(_HELD["before"])
        pins = _pins(path)
        _HELD.update(path=path, before={k: os.environ.get(k) for k in pins})
        for k, (v, soft) in pins.items():
            if not soft or k not in os.environ:
                os.environ[k] = v
    yield
    if nextitem is None or Path(str(nextitem.fspath)).resolve() != path:
        _put_back(_HELD["before"])
        _HELD.update(path=None, before={})


@pytest.fixture(autouse=True)
def _tables_agree_again():
    """A test in which the cards' tables come to disagree leaves the mark that ends a server (formhp_control.TORN): it holds for its process, and the next test is another server's."""
    yield
    ctl = sys.modules.get("flliper.srt.layers.moe.formhp_control")
    if ctl is not None:
        ctl.TORN.clear()
