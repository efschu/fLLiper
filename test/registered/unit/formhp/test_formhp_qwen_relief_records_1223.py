# SPDX-License-Identifier: Apache-2.0
"""qwen-uebertrag-1223 (q5): the prefill relief asks the host's ONE Marlin ring for the records it needs.

The V100 behind the x2 link computes no expert of a wide prefill window whose Marlin record lies in the host's ring; the 3080s take them (formhp_pf_relief). Since the relief shares
the main ring (29.11.) it only LOOKED there: on 7.-19.12. 43 % of that card's experts had no record, stayed with it, and it came last in all 2330 prefill passes. The ring was full of
them only after a PF2b request.

  * ``FormStore.want`` on a real form file: the missing records are read in the background into slots nobody announced -- a kept record, one a PF2b episode remembered and a wanted one
    stay, also when nothing else is left (then fewer reads start); MUTANT ``prefetch`` without ``spare`` takes the remembered ones;
  * the relief over that ring: every expert of the seat is relieved once the reads are in; an expert the exchange moves onto the seat while the server decodes has its record before
    the next prompt; MUTANT FLLIPER_FORMHP_PF_RELIEF_WANT=0 = the look of before;
  * the decode side: a consumed round of the C++ RUN and a round launched from Python ask, at most once a second, and a failure ends the asking by name, never the round."""
from __future__ import annotations

import os
import sys
import time
from types import SimpleNamespace as NS

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

import formhp_wp11_kit as kit  # noqa: E402
from flliper.srt import formhp_placement as fp  # noqa: E402
from flliper.srt.layers.moe import formhp_formstore as FS  # noqa: E402
from flliper.srt.layers.moe import formhp_pf_relief as pr  # noqa: E402
from test_formhp_pf_relief_1121 import CODE, X4, _tier_map4  # noqa: E402

try:
    from flliper.test.ci.ci_register import register_cpu_ci

    register_cpu_ci(est_time=30, suite="base-a-test-cpu")
except Exception:  # noqa: BLE001
    pass


def _file(tmp_path, L, E, nbytes=4096):
    """A complete form file: record (l, e) = its two numbers, repeated."""
    fields, rb, stride = FS.record_layout({"w": ((nbytes,), torch.uint8)})
    hdr = FS.make_header(FS.FORM_MARLIN, {"payload_bytes": nbytes}, fields, rb, stride, L, E, "fp-test")
    path = str(tmp_path / "f.bin")
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o644)
    os.ftruncate(fd, int(hdr["data_off"]) + L * E * stride)
    hdr["complete"] = True
    FS.write_header(fd, hdr)
    for l in range(L):
        for e in range(E):
            os.pwrite(fd, bytes([l, e % 256]) * (rb // 2), int(hdr["data_off"]) + (l * E + e) * stride)
    os.close(fd)
    return path, fields, nbytes


def _store(tmp_path, monkeypatch, L=8, E=64):
    monkeypatch.setenv(FS.ENV_VERIFY, "off")
    path, fields, nb = _file(tmp_path, L, E)
    st = FS.FormStore(path, 1, form=FS.FORM_MARLIN, geometry={"payload_bytes": nb}, fields=fields, fingerprint="fp-test", readers=4, log=lambda s: None)
    assert st.n_slots == 256 < L * E
    return st


def _landed(st, limit_s=20.0):
    t0 = time.monotonic()
    while True:
        with st.lock:
            if not st.inflight:
                return
        assert time.monotonic() - t0 < limit_s, "a background read did not end"
        time.sleep(0.002)


def _fill(st, keys):
    for i in range(0, len(keys), 32):
        ks = keys[i:i + 32]
        assert all(x is not None for x in st.get_many(ks))
        for k in ks:
            st.release_now(*k)


def _layer(l, n=64):
    return [(l, e) for e in range(n)]


# -- the ring ------------------------------------------------------------------------------------------------------------------------------------------------------
def test_wanted_records_come_in_the_background_and_take_no_slot_somebody_announced(tmp_path, monkeypatch):
    st = _store(tmp_path, monkeypatch)
    _fill(st, _layer(1) + _layer(0) + _layer(2) + _layer(3))                                  # the ring is full: 4 x 64
    st.set_keep(_layer(0))
    assert st.remember("stream", _layer(1)) == 64                                            # what the next PF2b episode asks for: the ring's OLDEST here
    want = _layer(2, 10) + _layer(4) + _layer(5, 36)
    assert st.want(want) == 100
    _landed(st)
    assert st.in_ring(want) and st.in_ring(_layer(0)) and st.in_ring(_layer(1))
    rec = st.get_many([(5, 7)])[0]
    assert rec[:2].tolist() == [5, 7]
    st.release_now(5, 7)
    assert st.want(want) == 0                                                                # everything is there: nothing is read, the wanted ones are the newest
    assert list(st.lru)[-len(want):] == [k for k in want]
    more = want + _layer(6, 60)                                                              # 256 - 64 kept - 64 remembered - 110 wanted = 18 slots are nobody's
    assert st.want(more) == 18
    _landed(st)
    assert st.in_ring(_layer(0)) and st.in_ring(_layer(1)) and st.in_ring(want)
    st.set_keep(())
    st.remember("stream", ())                                                                # the episode's notes are gone: the rest comes
    assert st.want(more) == 42
    _landed(st)
    assert st.in_ring(more)


def test_mutant_a_prefetch_that_spares_nothing_takes_what_the_episode_remembered(tmp_path, monkeypatch):
    st = _store(tmp_path, monkeypatch)
    _fill(st, _layer(1) + _layer(0) + _layer(2) + _layer(3))
    st.set_keep(_layer(0))
    st.remember("stream", _layer(1))
    assert st.prefetch(_layer(4), limit=64) == 64
    _landed(st)
    assert not any(st.ring_has(_layer(1))) and all(st.ring_has(_layer(0)))


def test_a_pf2b_episode_still_takes_the_reliefs_records_first_when_it_needs_the_ring(tmp_path, monkeypatch):
    st = _store(tmp_path, monkeypatch)
    _fill(st, _layer(0) + _layer(1) + _layer(2) + _layer(3))
    st.want(_layer(0))
    st.set_keep(_layer(1) + _layer(2) + _layer(3) + _layer(4))                               # the episode's keep: more than the rest of the ring
    assert st.prefetch(_layer(4), limit=64) == 64                                            # its read finds slots: the wish is no keep
    _landed(st)
    assert st.in_ring(_layer(4)) and not any(st.ring_has(_layer(0)))


# -- the relief ----------------------------------------------------------------------------------------------------------------------------------------------------
def _relief(tmap, store):
    table = pr.ReliefTable.create(None, kit.L, 8, stride=2, rec_bytes=2, ring_bytes=0, peer_slots_=8, main_bytes=1 << 20)
    rl = pr.PfRelief(tmap, {X4: (CODE[X4], 0)}, store, lambda l: None, "cpu", wave=8, min_chunks_=2, sub_chunk_rows=3, tier_fn=lambda *a: None, lander=NS(),
                     host_tier=fp.TIER_HOST, cpu_tier=fp.TIER_CPU, table=table, owner_cards=[1, 2], layers_per_round=kit.L, store_ring=pr.RING_MAIN, own_store=False)
    rl.ready_cards = lambda: (1, 2)
    return rl


def _on_seat(tmap, L):
    return {int(e) for e in np.flatnonzero(tmap.host_tables()[0].numpy()[L] == CODE[X4])}


def _swap(tmap, L):
    """The exchange's flip: one expert of the seat against one of a 3080. -> the newcomer on the seat."""
    t, s, c = (x.numpy() for x in tmap.host_tables())
    a, b = int(np.flatnonzero(t[L] == CODE[X4])[0]), int(np.flatnonzero(t[L] == 1)[0])
    tmap.note_cells(np.array([[L, a, t[L, b], s[L, b], -1], [L, b, t[L, a], s[L, a], -1]], np.int64))
    return b


@pytest.mark.parametrize("want", ["1", "0"])
def test_every_expert_of_the_seat_is_relieved_and_a_newcomer_has_its_record_before_the_next_prompt(tmp_path, monkeypatch, want):
    monkeypatch.setenv(pr.ENV_WANT, want)
    tmap = _tier_map4()
    st = _store(tmp_path, monkeypatch)
    _fill(st, [(l, e) for l in range(4, 8) for e in range(64)])                               # full of other users' records
    rl = _relief(tmap, st)
    n = rl.refresh_ring(force=True)
    _landed(st)
    seat = sum(len(_on_seat(tmap, L)) for L in range(kit.L))
    if want == "0":                                                                          # MUTANT = before: a look only
        assert n == 0 and all(rl._plan(L).missing == len(_on_seat(tmap, L)) and not rl._plan(L).experts for L in range(kit.L))
        return
    assert n == seat and rl.stats["wanted_reads"] == seat
    for L in range(kit.L):
        p = rl._plan(L)
        assert p.missing == 0 and set(p.experts) == _on_seat(tmap, L)
    new = _swap(tmap, 2)
    rl.tick()                                                                                # within the second: not asked yet
    assert not st.ring_has([(2, new)])[0]
    rl._ring_t -= pr.WANT_EVERY_S
    rl.tick()
    _landed(st)
    assert st.ring_has([(2, new)])[0]
    p = rl._plan(2)
    assert p.missing == 0 and new in p.experts
    assert not st.keep                                                                       # no keep set of its own in the shared ring


def test_a_tick_costs_nothing_between_two_looks_and_little_when_it_looks(tmp_path, monkeypatch):
    tmap = _tier_map4()
    asked = []
    st = NS(n_slots=4096, want=lambda ks: asked.append(len(ks)) or 0, ring_has=lambda ks: [True] * len(ks))
    rl = _relief(tmap, st)
    rl.refresh_ring(force=True)
    for _ in range(100):
        tmap.version += 1
        rl.tick()
    assert len(asked) == 1
    for _ in range(3):
        rl._ring_t -= pr.WANT_EVERY_S
        rl.tick()                                                                            # an unchanged placement with every record there is not asked about again
    assert len(asked) == 2


# -- the decode side -----------------------------------------------------------------------------------------------------------------------------------------------
def test_a_round_of_the_run_and_a_python_round_ask_and_a_failure_ends_the_asking_by_name(caplog):
    from flliper.srt.layers.moe import formhp_swap_cascade as SC

    D = SC.CascadeSwapDriver
    d = D.__new__(D)
    n = []
    d.pf_relief, d._bufswap, d.tick, d.skips = NS(tick=lambda: n.append(1)), None, lambda grant=False: None, {}
    d.tick_run()
    assert n == [1]
    d.after_launch()
    assert n == [1, 1]
    d.pf_relief = NS(tick=lambda: 1 / 0)
    with caplog.at_level("WARNING"):
        d.tick_run()
    assert d.pf_relief is None and "FORMHP-PFRELIEF tick failed (ZeroDivisionError" in caplog.text
    d.tick_run()                                                                             # a driver without a relief (the 95B has no such seat): nothing


def test_the_switch_is_on_by_default_and_the_driver_gets_the_relief():
    import inspect

    from flliper.srt import formhp_construct as fc

    assert pr.want_on({}) and all(not pr.want_on({pr.ENV_WANT: v}) for v in ("0", "off", "no", "false"))
    assert "rt.pf_relief = driver.pf_relief = rl" in inspect.getsource(fc._attach_pf_relief)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
