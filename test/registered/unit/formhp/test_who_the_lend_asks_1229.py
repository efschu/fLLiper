# SPDX-License-Identifier: Apache-2.0
"""The lend of the 5090's idle room asks whoever holds memory for conversations there, and what stands there differs from model to model:

  Mistral Large 5 (NemoChonk 95B, 422B)   the index keys' reservation (formhp_kv_index_vmm.IndexArena) and the pages of single seats (formhp_seat_pages)
  Qwen3.8-Flash-Next                        no index keys; its seats are FORMHP-SEATS' (formhp_seats)
  Qwen3.8-27B                               nothing of either, six seats that stand
  DeepSeek-V4.1-Flash                       the tables of its conversations (formhp_talks.Talks), registered with formhp_kv_index_vmm.install

A field that one of them has and the lend begins to read ends the server of another at its first prompt, without a conflict when the two lines are merged. So every one of them is asked here, by the lend's own rounds and prompts,
and by every word formhp_kv_index_vmm and formhp_seat_pages have for others. What is held is the answer, not how it is kept. CPU only."""
from __future__ import annotations

import inspect
import os
import pathlib
import re
import sys
import types

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import pytest  # noqa: E402

import test_formhp_k48_lend_height_1222 as LH  # noqa: E402
from flliper.srt import formhp_kv_index_vmm as KI  # noqa: E402
from flliper.srt import formhp_lend_rows as LR  # noqa: E402
from flliper.srt import formhp_seat_pages as SP  # noqa: E402
from flliper.srt import formhp_statecache as S  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=30, suite="base-a-test-cpu")
SRT = pathlib.Path(KI.__file__).parent


def _sched(**kw):
    return types.SimpleNamespace(**{**dict(max_running_requests=4, running_batch=types.SimpleNamespace(reqs=[]), last_batch=None, chunked_req=None, waiting_queue=[]), **kw})


def mistral(monkeypatch):
    import test_formhp_keys_rest_1228 as KT
    import test_ml5_pool_in_one_piece_1228 as PT

    drv, _pool, _vf, _a, now = PT.engaged(monkeypatch)
    monkeypatch.setattr(SP.Mapper, "executor", lambda self: now)
    monkeypatch.setattr(PT.FS, "_zero_range", drv.zero)
    rig = KT.Rig(monkeypatch)
    assert type(KI.arena()) is KI.IndexArena and KI.arena() is rig.arena
    return rig.sched


def flash_next(monkeypatch):
    if not hasattr(S, "by_id"):
        pytest.skip("its seats are not on this line yet")
    import test_qwen_seats_one_by_one_1228 as QT

    return QT.World(monkeypatch).sched


def the_27b(monkeypatch):
    return _sched(max_running_requests=6)


def deepseek(monkeypatch):
    if not hasattr(KI, "install"):
        pytest.skip("its conversations' tables are not on this line yet")
    import test_formhp_talks_1228 as TT

    t = TT.counted(talks=4)
    t.open(0, 10_000)
    KI.install(t)
    assert KI.arena() is t and t.idle_bytes() > 0
    return _sched()


#: model -> (what stands there, does every VRAM id of the recurrent states have a zone of its own (``formhp_statecache.by_id``), which is what makes FORMHP-SEAT-PAGES begin?)
MODELS = {
    # yes: its seats have no other keeper, FORMHP-SEATS wants the Qwen's group of processes and counts the Qwen's lists
    "Mistral Large 5": (mistral, True),
    # no, though its slots lie in one piece as well: FORMHP-SEATS maps them, one id a seat. Both at once would take the pages of a seat from under one another
    "Qwen3.8-Flash-Next": (flash_next, False),
    # no: its pool lies layer by layer and all its seats stand
    "Qwen3.8-27B": (the_27b, False),
    # no: it has no recurrent states and no such pool. A seat of it is a region of formhp_talks, which books and gives back its own memory; FORMHP-SEAT-PAGES beside it would lend the same room a second time
    "DeepSeek-V4.1-Flash": (deepseek, False),
}


@pytest.fixture(params=list(MODELS))
def model(request, monkeypatch):
    KI.reset_for_tests(), SP.reset_for_tests(), S._STATE.clear()
    born, by_id = MODELS[request.param]
    try:
        yield request.param, born(monkeypatch), by_id
    finally:
        KI.reset_for_tests(), SP.reset_for_tests(), S._STATE.clear()
        LR._INSTALLED["lend"] = None


def test_the_lend_runs_beside_every_model(model, monkeypatch, caplog):
    """Rounds and prompts, small and large, with the lend's own code from its look to the levels it gives back; and where nobody waits it may lend all that is idle. MUTANT (a field read as if everybody had it): the DeepSeek's
    first prompt ends in an AttributeError."""
    idle = LR._kv_index_idle_mib
    w = LH._World(monkeypatch)
    monkeypatch.setattr(LR, "_kv_index_idle_mib", idle)          # (its world leaves the others out; here they are what is asked)
    monkeypatch.setattr(LR, "driver_free_mib", lambda: 4000.0)
    with caplog.at_level("WARNING"):
        w.decode(0.05)
        w.extend(LH.SMALL)
        w.decode(0.05)
        w.extend(LH.LARGE)
        w.decode(0.05)
        LR.returnable_bytes()
    z = w.z
    assert z.levels_lendable() == min(z.k_max - z.k_boot, z.levels_for(z.pass_post_mib + idle())) > 0
    assert z.lent_levels() > 0 and w.log and not z.disabled
    assert not [x.getMessage() for x in caplog.records if "Error" in x.getMessage() or x.exc_info]


def test_who_waits_for_a_seat_gets_it_from_the_lend_and_the_owners_part_stays(model, monkeypatch):
    """The owner keeps 2 000 MiB of the card for a game, experts have all the rest, and a second request comes. What the seats ask for reaches the real lend, levels go back, as many as are missing and not all of them, and the
    seat opens; at no moment has anybody taken of the owner's part. Where FORMHP-SEAT-PAGES keeps no seats nobody asks, and the lend keeps what it has. MUTANTS (the lend does not hear of it: the request waits its five seconds
    and takes it from the owner; everything goes back for one seat)."""
    import time

    from flliper.srt import formhp_detach, formhp_vram_rest

    name, sched, by_id = model
    w = LH._World(monkeypatch)
    others, fill = [0.0], w._fill
    w._fill = lambda: None if w.z.draining else fill()           # (nobody is sent into a row that is about to go)
    free = lambda: 2300.0 - others[0] - w.z.lent_levels() * w.z.level_bytes / (1 << 20) - (0.0 if SP.runtime() is None else SP.runtime().bytes_of(max(0, len(SP.runtime().ids) - 1), max(0, SP.runtime().rows - 1)) / (1 << 20))  # noqa: E731
    monkeypatch.setattr(LR, "driver_free_mib", free)
    monkeypatch.setattr(formhp_vram_rest, "user_reserve_mib", lambda: 2000.0)
    monkeypatch.setattr(formhp_detach, "host_is_detached", lambda: True)
    sched.running_batch, sched.waiting_queue = types.SimpleNamespace(reqs=[object()]), []
    for _ in range(5 * by_id):
        SP.scheduler_tick(sched)                                 # (what the start has laid for all the seats goes)
    w.decode(3.0)                                                # (until the lend has measured what has to stay free)
    others[0] = free() - 2000.05                                  # (somebody else has taken what stood free beside the owner's part)
    w.decode(0.5)
    lent = w.z.lent_levels()
    assert lent > 2 and free() == pytest.approx(2000.05), "the lend by itself stays where it is"
    sched.waiting_queue = [types.SimpleNamespace(rid="second", origin_input_ids=[1] * 5)]
    t0, low = time.monotonic(), lent
    while time.monotonic() - t0 < 3.0:
        if by_id:
            SP.scheduler_tick(sched)
        w.tick(waits=False)
        low = min(low, w.z.lent_levels())
        assert free() >= 2000.0 - 1e-6, "somebody has taken of the owner's part"
        if by_id and SP.runtime().open == 2 or not by_id and time.monotonic() - t0 > 0.3:
            break
        time.sleep(0.005)
    assert (SP.runtime().open == 2 and low == lent - 1) if by_id else low == lent, (name, low, lent)


def test_on_an_idle_server_the_experts_go_for_who_comes_back(monkeypatch):
    """Nobody is served, the owner keeps 2 000 MiB, experts have all the rest, and a conversation comes back whose keys rest. It fits when they have gone, so they go and he is served: a refusal is for what does not fit at all.
    The lend is the real one. (Only a model whose keys rest has this case: Mistral Large 5.)"""
    import time

    import test_formhp_keys_rest_1228 as KT
    from flliper.srt import formhp_kv_elastic as KE
    from flliper.srt import formhp_vram_rest

    KI.reset_for_tests(), SP.reset_for_tests(), KT.KR.reset_for_tests(), S._STATE.clear()
    try:
        refused = []
        monkeypatch.setattr(KE, "_abort_waiting", lambda sched, req, status, message: refused.append(message) or sched.waiting_queue.remove(req))
        rig = KT.Rig(monkeypatch)
        a = rig.talk("a", KT.words(1, 400))
        rig.talk("b", KT.words(2, 100))
        assert rig.rt.units
        w = LH._World(monkeypatch)
        fill = w._fill
        w._fill = lambda: None if w.z.draining else fill()
        level, scale = w.z.level_bytes / (1 << 20), 12.0 * w.z.level_bytes / rig.rt.unit_bytes([1])
        one = scale * rig.rt.unit_bytes([1]) / (1 << 20)      # (a unit of keys is as much as 12 levels: many have to go)
        off0, others = len(rig.arena.off), [0.0]
        free = lambda: 2000.0 + 60.0 * level - others[0] - w.z.lent_levels() * level - (off0 - len(rig.arena.off)) * one  # noqa: E731
        monkeypatch.setattr(LR, "driver_free_mib", free)
        monkeypatch.setattr(formhp_vram_rest, "user_reserve_mib", lambda: 2000.0)
        monkeypatch.setattr(rig.rt, "unit_bytes", lambda units, real=rig.rt.unit_bytes: int(real(units) * scale))
        rt = rig.rt
        rt.owner.reserve, rt.owner.level_mib, rt.owner.giving, rt.owner.others = (lambda: 2000.0), SP._level_mib, SP._giving_back, lambda: bool(rig.sched.running_batch.reqs)
        rt.free_mib, rt.lent, rt.clock = free, SP._lent_levels, time.monotonic
        w.decode(3.0)
        others[0] = max(0.0, free() - 2000.05)
        had = w.z.lent_levels()
        assert had > 2 and free() < 2000.1
        rig.tree.evict(KT.EvictParams(num_tokens=0))
        r = rig.arrive("a2", a[:200] + [9])
        units = len(rt.prefix_units(r) & set(rig.arena.off))
        fits = units * 12 <= had
        t0 = time.monotonic()
        while time.monotonic() - t0 < 12.0 and r in rig.sched.waiting_queue:
            KT.KR.scheduler_tick(rig.sched)
            if r in rig.sched.waiting_queue and r.rid not in KT.KR.admission(rig.sched):
                break
            w.tick(waits=False)
            assert free() >= 2000.0 - 1e-6, "somebody has taken of the owner's part"
            time.sleep(0.003)
        assert units > 0 and fits, (units, had)
        assert not refused and not rt.units & rt.paths.get("a2", set()) if isinstance(rt.units, set) else not refused and not set(rt.units) & rt.paths["a2"]
        assert w.z.lent_levels() < had and time.monotonic() - t0 < 4.0, "at once, not at the end of a clock"
    finally:
        KI.reset_for_tests(), SP.reset_for_tests(), KT.KR.reset_for_tests(), S._STATE.clear()
        LR._INSTALLED["lend"] = None


def _words(module, state):
    """The module's functions for others that read what stands there and need no argument."""
    for name, f in vars(module).items():
        if inspect.isfunction(f) and f.__module__ == module.__name__ and not name.startswith("_") and name != "reset_for_tests" and state in inspect.getsource(f):
            if all(p.default is not p.empty or p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD) for p in inspect.signature(f).parameters.values()):
                yield name, f


def test_every_word_for_others_has_an_answer(model):
    said = {name: f() for module, state in ((KI, '_STATE["arena"]'), (SP, '_RT["rt"]')) for name, f in _words(module, state)}
    assert {"idle_mib_for_lend", "device_bytes", "pending_mib"} <= set(said), sorted(said)
    figures = {k: v for k, v in said.items() if "_mib" in k or "_bytes" in k}
    assert len(figures) >= 3 and all(isinstance(v, (int, float)) and v >= 0 for v in figures.values()), figures


def test_whose_seats_have_pages_of_their_own(model, monkeypatch):
    """The reasons stand at :data:`MODELS`."""
    from flliper.srt import formhp_detach

    name, sched, by_id = model
    assert (S.by_id() if hasattr(S, "by_id") else S.one_piece() is not None) is by_id
    monkeypatch.setattr(formhp_detach, "host_is_detached", lambda: True)
    SP.scheduler_tick(sched)
    assert (SP.runtime() is not None) is by_id, name


def test_nobody_else_stands_there():
    """Who registers memory for conversations has a model above. A new one is asked there as well."""
    found = {}
    for p in sorted(SRT.rglob("*.py")):
        text = p.read_text(encoding="utf-8")
        if "formhp_kv_index_vmm" not in text and p.name != "formhp_kv_index_vmm.py":
            continue
        names = set(re.findall(r"formhp_kv_index_vmm as (\w+)", text)) | {"formhp_kv_index_vmm"}
        n = len(re.findall(rf"\b(?:{'|'.join(names)})\.install\(", text)) + len(re.findall(r'_STATE\["arena"\] = |_STATE\.update\(arena=(?!None)', text))
        if n:
            found[p.relative_to(SRT).as_posix()] = n
    known = {"formhp_kv_index_vmm.py": 2, "models/deepseek_v41_server.py": 1, "models/deepseek_v41_tables.py": 1} if hasattr(KI, "install") else {"formhp_kv_index_vmm.py": 1}
    assert found == known, "somebody new stands where the lend asks: give it a model above"
