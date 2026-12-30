"""nemochonk-422b-1223: a prompt's next chunk chooses by what its chunks before routed; the rescued experts start while the host waits."""
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import pytest
import torch

from flliper.srt.layers.moe import formhp_pfhyb as HY

E = 200


def _hyb(monkeypatch, now):
    monkeypatch.setattr(HY, "_now", lambda: now[0])
    heat = np.ones((1, E))
    heat[0, :50] = 60.0                                               # earlier requests: experts 0..49, never 120..179
    heat[0, 120:180] = 0.01
    h = HY.HybridColdSet(heat_fn=lambda: heat, rows_fn=lambda: np.arange(E)[None].astype(np.int32), cpu_costs_fn=lambda: (210.0, 93.0, 1.0),
                         expert_bytes=8_292_352, emit=lambda s: None)
    h.card_cap_on = False
    return h


def _slots(hot, T, seed=0):
    g = np.random.default_rng(seed)
    s = np.stack([g.permutation(hot)[:10] for _ in range(T)]).astype(np.int32)
    s[:, 0] = -1                                                      # a lookup of another tier
    return torch.from_numpy(s)


def test_the_second_chunk_streams_what_the_first_one_routed(monkeypatch):
    now = [100.0]
    h = _hyb(monkeypatch, now)
    hot = np.arange(120, 180)                                         # this prompt: other experts than the heat says
    h.freeze(2000, budget_ms=1.0, cards_rows=1)
    keep0, drop0, _ = h.select(0, range(E), 2000)
    assert set(hot) & set(drop0)                                      # the heat drops them (the late streams of nacht16)
    h.note_routed(0, _slots(hot, 2000))
    assert h.select(0, range(E), 2000)[1] == drop0                    # the running round's choice does not move
    now[0] += 0.25
    h.freeze(2000, budget_ms=1.0, cards_rows=1)
    keep1, drop1, _ = h.select(0, range(E), 2000)
    assert set(hot) <= set(keep1) and sorted(keep1 + drop1) == list(range(E)) and len(keep1) < len(keep0) + len(set(hot) & set(drop0))
    h.note_routed(0, _slots(hot, 2000, 1))
    assert h._seen[0][0] == 4000 and h._seen[0][1][hot].sum() == 2 * 2000 * 9
    now[0] += 5.0                                                     # another request
    h.freeze(2000, budget_ms=1.0, cards_rows=1)
    assert h.select(0, range(E), 2000)[1] == drop0 and not h._obs


def test_an_unreadable_count_leaves_the_heat(monkeypatch):
    h = _hyb(monkeypatch, [1.0])
    h.rows_fn = lambda: (_ for _ in ()).throw(RuntimeError("no map"))
    h.note_routed(0, _slots(np.arange(20, 60), 64))
    assert not h._seen


class _Fut:
    def __init__(self):
        self.v = None

    def result(self):
        return self.v


def test_the_early_part_runs_once_and_never_after_the_join():
    calls, ready = [], [False]
    p = HY.PendingCpuPart(_Fut(), lambda res, ms: "joined", lambda exc: "failed")
    p.early = lambda: ready[0] and (calls.append(1) or True)
    p.poll()
    assert not calls
    ready[0] = True
    p.poll()
    p.poll()
    assert calls == [1] and p.resolve() == "joined"
    q = HY.PendingCpuPart(_Fut(), lambda res, ms: "joined", lambda exc: "failed")
    q.early = lambda: calls.append(2) or True
    assert q.resolve() == "joined"
    q.poll()
    assert calls == [1]
    r = HY.PendingCpuPart(_Fut(), lambda res, ms: "joined", lambda exc: "failed")
    r.early = lambda: 1 / 0
    r.poll()                                                          # a refused early stream: the join does it
    assert r.early is None and r.resolve() == "joined"


def test_a_new_prompt_loads_ahead_what_the_cards_can_hold(monkeypatch):
    """ds41-1227: the heat is that of other texts. Until this one has shown its experts only the coldest beyond the rings stay out; its next piece goes by its own count."""
    now, rows, T = [0.0], list(range(E)), 4096
    h = _hyb(monkeypatch, now)
    price = dict(budget_ms=20.0, cards_rows=60)
    h.freeze(T, 0.32, **price)
    plain = h.select(0, rows, T)
    assert plain[1] and h.first_layers == 0
    for least in (len(plain[0]) + 20, len(plain[0]) - 20, E + 50):
        h.freeze(T, 0.32, first_rows=least, **price)
        keep, drop, _ms = h.select(0, rows, T)
        assert sorted(keep + drop) == rows and len(keep) == min(E, max(least, len(plain[0]))) and set(drop) <= set(plain[1]) and h.first_layers == 1
        assert not drop or max(h._share[0][drop]) <= min(h._share[0][keep])                            # the coldest
        h.note_window(len(rows), len(keep), len(drop), 0.0)
        assert f" first={least}@1" in h.end_round(1, T)
    h.note_routed(0, _slots(np.arange(120, 180), 2048))                                                # the prompt's own experts, those the heat calls cold
    now[0] += 0.3
    h.freeze(T, 0.32, **price)
    own = h.select(0, rows, T)
    h.freeze(T, 0.32, first_rows=E, **price)
    assert h.select(0, rows, T) == own and h.first_layers == 0 and own[1] and not set(own[1]) & set(range(120, 180))


def test_how_many_a_new_prompt_loads_ahead(monkeypatch):
    import types

    from flliper.srt import formhp_chunk_fit as CF
    from flliper.srt.layers.moe import formhp_peer_cold as PC
    from flliper.srt.layers.moe import formhp_stream_learn as SL

    monkeypatch.setenv("FLLIPER_FORMHP_COLD_STREAM_RING", "96")
    monkeypatch.setattr(CF, "saturating_model", lambda: True)

    def ask(size, T, ms, ranges=True, **kw):
        sh = PC.create_local({"layers": 2, "rows": 300, "gu_shape": (1,), "down_shape": (1,), "size": 4 << 20, "expert_bytes": size, "n_cards": 5})
        for c, cap in ((1, 36), (2, 36), (3, 16), (4, 16)):
            sh.stats[c, PC.ST_CAP] = cap
        pc = PC.HostPeerCold(sh, layers=2, stream_all_min=2048)
        pc.no_cold_cards, pc._tab = frozenset(kw.get("none", ())), pc.rates.table()
        w = SL.Windows()
        if ms:
            w.note(0, SL.WAVE if ranges else SL.STREAMED, T, ms, 18)
        pc.policy = types.SimpleNamespace(windows=w, waves=lambda r: r >= 2816, _cur=None)
        return pc._first_rows(T)

    assert ask(11_106_816, 7768, 160.0) == 200 and ask(11_106_816, 7768, 160.0, none=(4,)) == 184      # what the rings hold
    assert ask(8_297_472, 5000, 57.0) == 142                                                            # what the link brings: the 422B's windows are short
    assert ask(11_106_816, 7768, None) is None and ask(11_106_816, 2600, 160.0) is None                 # nobody has measured such a window
    monkeypatch.setenv(HY.FIRST_ENV, "0")
    assert ask(11_106_816, 7768, 160.0) is None
    monkeypatch.delenv(HY.FIRST_ENV)
    monkeypatch.setattr(CF, "saturating_model", lambda: False)
    assert ask(11_106_816, 7768, 160.0) is None


def test_the_exl3_cpu_price_does_not_come_from_the_wandering_fit(monkeypatch):
    from flliper.srt import formhp_plan as PL
    from flliper.srt import formhp_tier_cost as TC
    from flliper.srt.expfmt.kernel_impl import exl3_cpu as XC
    from flliper.srt.layers.moe import formhp_cpu_nvfp4_avx2 as K
    from flliper.srt.layers.moe import formhp_prefill_cpu_split as CS

    class Fit:
        n = 2359

        def solve(self):
            return (2471.0, 0.0)

    monkeypatch.setattr(TC, "active", lambda: type("R", (), {"fits": {"cpu": Fit()}, "previous": {}})())
    monkeypatch.setattr(K, "_cpu_word", lambda *_a: "exl3-trellis")
    monkeypatch.setattr(CS, "native_cpu_kernel", lambda: False)
    monkeypatch.setattr(XC, "active_kernel", lambda: "scalar")
    assert CS.cpu_costs_from_store()[0] == CS.UNMEASURED_US                       # nacht17: the CPU out of the prefill
    monkeypatch.setattr(XC, "active_kernel", lambda: "x3")
    monkeypatch.setattr(PL, "expert_layer_bytes", lambda *a: CS.EXL3_X3_EXPERT_BYTES)      # the 422B
    pe, src = CS.cpu_costs_from_store()
    sp = CS.PrefillCpuSplit(lambda *a: None, cpu_per_expert_us=pe, cpu_source=src)
    first = (sp.pe, sp.pr)
    sp.set_cpu_costs(pe, src)
    assert first == (sp.pe, sp.pr) and pe == CS.EXL3_X3_PER_EXPERT_US
    for n, us in ((1, 292.0), (2, 381.0), (4, 618.0)):                            # the bank, as PFHYB prices a routed expert
        assert abs(sp.pe + n * sp.pr - us) < 0.25 * us


def test_a_larger_expert_has_its_own_price(monkeypatch):
    """The DeepSeek-V4.1's: 0.55 ms an expert beside the cards' copies (start 47). At the 422B's price the wall's factor stood at its bound and the plan was 10 % short."""
    from flliper.srt import formhp_plan as PL
    from flliper.srt.layers.moe import formhp_prefill_cpu_split as CS

    monkeypatch.setattr(CS, "_exl3_x3", lambda: True)
    for size, short in ((11_106_816, False), (CS.EXL3_X3_EXPERT_BYTES, True)):
        monkeypatch.setattr(PL, "expert_layer_bytes", lambda *a, size=size: size)
        pe, _src = CS.cpu_costs_from_store()
        assert pe == pytest.approx(240.0 * size / 8_297_472)
        t = [0.0]
        monkeypatch.setattr(CS.time, "perf_counter", lambda: t[0])

        def engine(*a):
            t[0] += 47 * 0.55e-3

        sp = CS.PrefillCpuSplit(engine, cpu_per_expert_us=pe, cpu_source="x")
        for _ in range(40):
            pred = 47 * sp.cpu_us(1) / 1000.0
            sp.run(0, None, None, None, 47, 47, pred)
        assert (47 * sp.cpu_us(1) / 1000.0 < 0.95 * 47 * 0.55) == short and (sp.scale == CS.EXL3_X3_SCALE_MAX) == short
    monkeypatch.setattr(PL, "expert_layer_bytes", lambda *a: 1 / 0)
    assert CS.cpu_costs_from_store()[0] == 240.0


def test_small_windows_do_not_price_the_exl3_cpu_out(monkeypatch):
    import time

    from flliper.srt.layers.moe import formhp_prefill_cpu_split as CS

    def run(x3):
        monkeypatch.setattr(CS, "_exl3_x3", lambda: x3)
        sp = CS.PrefillCpuSplit(lambda *a: time.sleep(0.004), cpu_per_expert_us=240.0)
        for _ in range(8):
            sp.run(0, None, None, None, 2, 2, 0.6)                                 # two experts, 4 ms of waiting
        return sp.scale

    assert run(True) == CS.EXL3_X3_SCALE_MAX and run(False) > 4.0
    h = _hyb(monkeypatch, [1.0])
    h.cpu_costs_fn, h._t_s = (lambda: (240.0, 106.6, CS.EXL3_X3_SCALE_MAX)), 0.3191
    h._costs = (0.24, 0.1066, 1.0)
    assert h.rescue_rows({1: 1, 2: 2, 3: 9})[0] == [3]
