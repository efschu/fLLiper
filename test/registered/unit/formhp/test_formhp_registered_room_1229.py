# SPDX-License-Identifier: Apache-2.0
"""FORMHP-REGISTERED: the experts in host RAM leave the driver room for what still grows, and a copy buffer it refuses is made in pageable memory: no pass and no server ends for it."""
from __future__ import annotations

import ast
import os
import types
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt import formhp_hostkv as HK  # noqa: E402
from flliper.srt import formhp_pin_fallback as PF  # noqa: E402
from flliper.srt import formhp_registered as R  # noqa: E402
from flliper.srt import formhp_statecache as SC  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")
GIB, MIB = 1 << 30, 1 << 20


@pytest.fixture(autouse=True)
def fresh(monkeypatch):
    R.forget()
    monkeypatch.setattr(PF, "PIN_FALLBACK", {"n": 0, "last": ""})
    yield
    R.forget()


def _reckon(monkeypatch, have, come, most=125.7):
    monkeypatch.setattr(R, "look", lambda: {"all of it": int(have * GIB)})
    monkeypatch.setattr(R, "limit", lambda: int(most * GIB))
    monkeypatch.setattr(R, "to_come", lambda: {k: int(n * GIB) for k, n in come.items()})


def test_what_still_grows_finds_its_place(monkeypatch):
    """118.6 GiB with all the experts, 4.8 of K/V and 3.3 of states to come: with 1 GiB left out the driver refused both, and then a buffer of a few MiB."""
    _reckon(monkeypatch, 118.6, {"the K/V in host RAM": 4.8, "the states in host RAM": 3.3})
    out = R.leave(GIB) / GIB
    assert 118.6 - out + 4.8 + 3.3 + 1.0 == pytest.approx(125.7 * (1 - R.UNSURE), abs=0.01) and 125.7 * (1 - R.UNSURE) < 122.4, "all of it fits below the least sum a driver refused at, and no more is left out"
    monkeypatch.setenv(R.ENV_LIMIT, "125.7")
    assert R.leave(GIB) / GIB == pytest.approx(118.6 + 8.1 + 1.0 - 125.7, abs=0.01), "(whoever says the limit is taken at his word)"


def test_who_has_room_or_nothing_that_grows_leaves_out_what_he_did_before(monkeypatch):
    _reckon(monkeypatch, 74.5, {"the K/V in host RAM": 4.8})
    assert R.leave(GIB) == GIB
    _reckon(monkeypatch, 112.9, {}, most=88.0)                                    # (a V100: its driver takes more than the rule says, nothing of it grows)
    assert R.leave(GIB) == GIB
    monkeypatch.setattr(R, "to_come", lambda: 1 // 0)
    assert R.leave(GIB) == GIB, "a reckoning that fails stops no start"


def test_what_is_still_to_come_is_asked_of_those_that_grow(monkeypatch):
    monkeypatch.setattr(HK, "_STAGE", types.SimpleNamespace(va_bytes=lambda: 24 * 274 * MIB, mapped_bytes=lambda: 24 * 70 * MIB))
    monkeypatch.setitem(SC._STATE, "anchor", {"plan": types.SimpleNamespace(groups=63), "group_bytes": 58 * MIB})
    monkeypatch.setattr(SC, "anchor_mapped_groups", lambda: 4)
    assert R.to_come() == {"the K/V in host RAM": 24 * 204 * MIB, "the states in host RAM": 59 * 58 * MIB}
    monkeypatch.setattr(HK, "_STAGE", None)
    monkeypatch.setitem(SC._STATE, "anchor", None)
    assert R.to_come() == {}


def _refusing(monkeypatch):
    def no(self, *a, **k):
        raise RuntimeError("CUDA error: out of memory\nSearch for `cudaErrorMemoryAllocation'")

    monkeypatch.setattr(torch.Tensor, "pin_memory", no)


def test_a_refused_copy_buffer_is_pageable_counted_and_an_error_of_the_drivers_limit(monkeypatch, caplog):
    _refusing(monkeypatch)
    monkeypatch.setattr(R, "look", lambda: {"the experts in RAM": 124 * GIB})
    t = torch.arange(1000)
    with caplog.at_level("WARNING"):
        got = [PF.pin_or_pageable(t, "pfhyb.upload") for _ in range(65)]
    assert all(g is t for g in got) and PF.PIN_FALLBACK["n"] == 65 and PF.PIN_FALLBACK["by"] == {"pfhyb.upload": 65}
    said = [r.getMessage() for r in caplog.records]
    assert sum("FORMHP-PIN-FALLBACK" in s for s in said) == 2 and sum("FORMHP-REGISTERED ERROR" in s and "124.0 GiB registered" in s for s in said) == 2, said


def test_what_grows_says_once_at_which_sum_it_was_refused(monkeypatch, caplog):
    monkeypatch.setattr(R, "look", lambda: {"the experts in RAM": 123 * GIB})
    for n in range(1, 300):
        R.refused_growth("the K/V in host RAM", 48 * MIB, n, "cuMemCreate(host NUMA 2 MiB) failed: CUresult 2 CUDA_ERROR_OUT_OF_MEMORY")
    R.refused_growth("the K/V in host RAM", 48 * MIB, 1, "cuMemMap failed: CUresult 1 CUDA_ERROR_INVALID_VALUE")
    said = [r.getMessage() for r in caplog.records]
    assert len(said) == 2 and all("the K/V in host RAM: 0.05 GiB refused (CUDA error 2) with 123.0 GiB registered" in s for s in said), said


def test_every_other_error_ends_it_as_before(monkeypatch):
    def broken(self, *a, **k):
        raise RuntimeError("cannot pin 'torch.sparse' tensors")

    monkeypatch.setattr(torch.Tensor, "pin_memory", broken)
    with pytest.raises(RuntimeError, match="sparse"):
        PF.pin_or_pageable(torch.arange(3), "x")


class _Tensor:
    """Host memory that says how it was copied. ``locks``: does the driver page-lock it?"""

    is_cuda = False

    def __init__(self, locks, locked=False):
        self.locks, self.locked, self.sent = locks, locked, []

    def is_pinned(self):
        return self.locked

    def numel(self):
        return 1000

    def element_size(self):
        return 4

    def pin_memory(self):
        if self.locked:
            return self
        if not self.locks:
            raise RuntimeError("CUDA error: out of memory")
        return _Tensor(True, locked=True)

    def to(self, device, non_blocking=False):
        self.sent.append(non_blocking)
        return (self, non_blocking)


def test_a_copy_out_of_the_callers_own_memory_is_waited_for(monkeypatch):
    """The next pass gets the same memory: a copy that still read it then would bring other bytes, and nothing would say so."""
    monkeypatch.setattr(R, "look", lambda: {})
    t = _Tensor(locks=True)
    got, behind = PF.to_card(t, "cuda:0", "x")
    assert got is not t and got.locked and behind and not t.sent, "page-locked: torch keeps the block, nobody waits"
    t = _Tensor(locks=False)
    assert PF.to_card(t, "cuda:0", "x") == (t, False) and PF.pinned(t, "x") == (t, False), "refused: the caller's own memory, and he waits"
    t = _Tensor(locks=True, locked=True)
    assert PF.to_card(t, "cuda:0", "x") == (t, True), "(it was page-locked already)"


def test_a_pageable_stand_in_lives_on_while_a_copy_may_read_it(monkeypatch):
    import gc
    import weakref

    monkeypatch.setattr(PF, "_KEPT", type(PF._KEPT)()), monkeypatch.setattr(PF, "KEEP_N", 3), monkeypatch.setattr(R, "look", lambda: {})

    def ctor(n, pin_memory=False):
        if pin_memory:
            raise RuntimeError("CUDA error: out of memory")
        return torch.zeros(n)

    refs = [weakref.ref(PF.alloc_pinned_or_pageable(ctor, (8,), {}, "x")) for _ in range(5)]
    gc.collect()
    assert [r() is not None for r in refs] == [False, False, True, True, True], "the last ones, nobody else holds them"
    monkeypatch.setattr(PF, "KEEP_BYTES", 40)
    last = weakref.ref(PF.alloc_pinned_or_pageable(ctor, (1000,), {}, "x"))
    gc.collect()
    assert last() is not None and len(PF._KEPT) == 1, "a large one stands alone, and it is kept, too"


def test_nobody_sends_what_may_be_the_callers_own_memory_without_waiting():
    """``pin_or_pageable(...)`` in a copy with ``non_blocking=True``: :func:`to_card` or :func:`pinned` say whether it may."""
    root, bad = Path(PF.__file__).parent, []
    for p in sorted(root.rglob("*.py")):
        text = p.read_text(encoding="utf-8")
        if "pin_or_pageable" not in text or p.name == "formhp_pin_fallback.py":
            continue
        for n in ast.walk(ast.parse(text)):
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "to" and any(k.arg == "non_blocking" for k in n.keywords):
                if any(isinstance(m, ast.Call) and getattr(m.func, "id", getattr(m.func, "attr", "")) == "pin_or_pageable" for m in ast.walk(n.func.value)):
                    bad.append(f"{p.name}:{n.lineno}")
    assert bad == []


#: file: places that ask for page-locked memory with no way out. All of them make something that stays: a word or a ring a card reads or writes in place (pageable memory there is an Xid), or a boot's own
#: buffer. (``formhp_blocking_sync`` and ``formhp_pf2b_meta`` stand in a ``try`` with a way out of their own.) A copy's buffer goes through ``formhp_pin_fallback`` instead and is not listed here.
STAYS = {"formhp_blocking_sync.py": 1, "formhp_graphclock.py": 1, "formhp_kvstream.py": 1, "formhp_pdv100_proc.py": 1, "formhp_pdv100_worker.py": 2, "formhp_peer_graph.py": 1, "formhp_pf2b_compute_1cat.py": 3,
         "formhp_pf2b_meta.py": 1, "formhp_card_station.py": 1, "formhp_exchange.py": 2, "formhp_graph_ops.py": 1, "formhp_seat_put.py": 3, "formhp_transport.py": 2, "formhp_v100_peer.py": 5}


def _asks(path):
    """The lines of code (no comment, no docstring) that ask for it."""
    out = set()
    for n in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(n, ast.Call):
            named = isinstance(n.func, ast.Attribute) and n.func.attr == "pin_memory"
            if named or any(k.arg == "pin_memory" and isinstance(k.value, ast.Constant) and k.value.value is True for k in n.keywords):
                out.add(n.lineno)
    return len(out)


def test_no_copy_asks_for_page_locked_memory_without_a_way_out():
    root = Path(PF.__file__).parent
    files = [*root.glob("formhp_*.py"), *(root / "layers" / "moe").glob("formhp_*.py"), *(root / "models").glob("m*5*.py")]
    found = {p.name: n for p in files if p.name != "formhp_pin_fallback.py" and (n := _asks(p))}
    assert found == STAYS, "a new place: a copy's buffer goes through formhp_pin_fallback.pin_or_pageable, what a card reads in place is added to STAYS"


def test_one_that_cannot_say_what_is_to_come_leaves_the_others_in_the_sum(monkeypatch, caplog):
    """A module of another model without the function. MUTANT (the first that fails ends the sum): nothing is to come, no expert stays out, and the driver refuses 3 000 times in five minutes."""
    import sys

    monkeypatch.setattr(HK, "bytes_to_come", lambda: 4 * GIB), monkeypatch.setattr(SC, "anchor_bytes_to_come", lambda: 3 * GIB)
    for mod in ("models.deepseek_v41_keep", "models.deepseek_v41_server", "layers.moe.formhp_peer_cold"):
        monkeypatch.setitem(sys.modules, f"flliper.srt.{mod}", types.ModuleType(mod))
    with caplog.at_level("ERROR"):
        come = R.to_come()
    assert sorted(come.values()) == [3 * GIB, 4 * GIB]
    assert caplog.text.count("cannot say what is still to come") == 3 and "bytes_to_come" in caplog.text
    monkeypatch.setattr(R, "look", lambda: {"all of it": int(118.6 * GIB)}), monkeypatch.setattr(R, "limit", lambda: int(125.7 * GIB))
    assert R.leave(0) > 0
