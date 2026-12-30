# SPDX-License-Identifier: Apache-2.0
"""formhp-cost-store-1107: the learned-cost stores must survive the container, SEAT-HITS must sample at the drain's real rate, and a FULL
prefill seat gets a measured price. CPU only.

Pinned (each with the mutant it kills):
* store path: explicit file > $FLLIPER_PDFLIP_EVIDENCE_DIR > evidence mount > temp dir (origin named); the class seed follows the EVIDENCE directory,
  not FLLIPER_FORMHP_TIER_COST_FILE (230do..230v7b put the tier-cost file in /tmp and the seed went with it);
* announce_store: a store on a container-volatile path -> WARNING ``FORMHP-COST-STORE EPHEMERAL path=...`` + FEATURE-EFFECT ``cost-store``; a store on
  a bind mount -> no warning; GUARD=0 -> silence;
* SeatHits: the drain arrives every ``rounds_per_call`` rounds -- 230v7b: 4600 rounds gave 0 windows and a 13x decode round period;
* PrefillClock: a FULL seat's spin+pull+dense rows are fitted (class apart from the compact fit), stored as ``per_class_full`` and priced by
  ``prefill_price_for`` as a constant per chunk.
"""

from __future__ import annotations

import logging
import os
import re

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from flliper.srt import feature_effect as fe  # noqa: E402
from flliper.srt import formhp_class_cost as cc  # noqa: E402
from flliper.srt import formhp_pfpy as pp  # noqa: E402
from flliper.srt import formhp_tier_cost as tc  # noqa: E402
from flliper.srt import formhp_topology as topo  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

H, K = 2560, 10
BYTES_ROW = 2 * H + 8 * K + 4 * H
V16, V4 = "sm70_nvfp4_fp16/fp16", "sm70_nvfp4_fp16/fp16/slowlink"
CARDS = ("name=3080a,link=20.45,prefill=1;name=3080b,link=20.45,prefill=1;"
         "name=v100a,kernel=sm70_nvfp4_fp16,dtype=fp16,link=11.1,prefill=1,pull=0,lane_d=0,swaps=0,vram=14500,bdf=0000:14:00.0;"
         "name=v100b,kernel=sm70_nvfp4_fp16,dtype=fp16,link=3.3,prefill=1,rows=compact,pull=0,lane_d=0,swaps=0,vram=14500,bdf=0000:11:00.0")


@pytest.fixture(autouse=True)
def _env(monkeypatch, tmp_path):
    for k in ("FLLIPER_FORMHP_TIER_COST_FILE", "FLLIPER_PDFLIP_EVIDENCE_DIR", cc.ENV_SEED_FILE, "FLLIPER_FORMHP_COST_STORE_GUARD", cc.ENV_HITS,
              cc.ENV_PF_SHARE):
        monkeypatch.delenv(k, raising=False)
    del pp.ROUND_LISTENERS[:]
    fe.reset_for_tests()
    yield
    del pp.ROUND_LISTENERS[:]
    fe.reset_for_tests()


# --- store path -------------------------------------------------------------------------------------------------------------------
def test_path_precedence_names_its_origin(tmp_path, monkeypatch):
    ev = str(tmp_path / "ev")
    assert tc.store_path_info({"FLLIPER_FORMHP_TIER_COST_FILE": "/x/t.json", "FLLIPER_PDFLIP_EVIDENCE_DIR": ev}) == ("/x/t.json", tc.ORIGIN_FILE)
    assert tc.store_path_info({"FLLIPER_PDFLIP_EVIDENCE_DIR": ev}) == (os.path.join(ev, "formhp-tier-cost.json"), tc.ORIGIN_EVIDENCE_ENV)
    monkeypatch.setattr(os.path, "isdir", lambda p: p == tc.EVIDENCE_MOUNT)
    assert tc.store_path_info({}) == (os.path.join(tc.EVIDENCE_MOUNT, "formhp-tier-cost.json"), tc.ORIGIN_EVIDENCE_MOUNT)
    monkeypatch.setattr(os.path, "isdir", lambda p: False)
    p, origin = tc.store_path_info({})
    assert origin == tc.ORIGIN_TEMP and p.endswith("formhp-tier-cost.json")
    assert tc.store_path({}) == p


def test_the_seed_follows_the_evidence_dir_not_the_tier_cost_file(tmp_path):
    """230v7b: FLLIPER_FORMHP_TIER_COST_FILE=/tmp/tiercost-fresh-1106.json dragged formhp-class-seed.json into the container's /tmp."""
    env = {"FLLIPER_FORMHP_TIER_COST_FILE": "/tmp/tiercost-fresh-1106.json", "FLLIPER_PDFLIP_EVIDENCE_DIR": str(tmp_path)}
    assert cc.seed_path(env) == str(tmp_path / "formhp-class-seed.json") and cc.seed_origin(env) == tc.ORIGIN_EVIDENCE_ENV
    assert cc.seed_path({**env, cc.ENV_SEED_FILE: "/y/s.json"}) == "/y/s.json" and cc.seed_origin({**env, cc.ENV_SEED_FILE: "/y/s.json"}) == tc.ORIGIN_FILE


def test_mount_table_decides_what_is_volatile(tmp_path):
    mi = tmp_path / "mountinfo"
    mi.write_text("1 0 0:1 / / rw - overlay overlay rw\n"
                  "2 1 0:2 / /var/lib/htsglang/evidence rw - zfs tank/ev rw\n"
                  "3 1 0:3 / /dev/shm rw - tmpfs tmpfs rw\n")
    assert tc._mount_of("/var/lib/htsglang/evidence/formhp-x.json", str(mi)) == ("/var/lib/htsglang/evidence", "zfs")
    assert tc._mount_of("/tmp/x.json", str(mi)) == ("/", "overlay")
    assert tc._mount_of("/dev/shm/a", str(mi)) == ("/dev/shm", "tmpfs")
    assert tc.volatile_reason("/tmp/tiercost-fresh-1106.json", tc.ORIGIN_FILE, str(mi))       # the container's own layer
    assert tc.volatile_reason("/dev/shm/a.json", tc.ORIGIN_FILE, str(mi))                    # tmpfs
    assert tc.volatile_reason("/var/lib/htsglang/evidence/formhp-tier-cost.json", tc.ORIGIN_EVIDENCE_MOUNT, str(mi)) == ""
    assert tc.volatile_reason("/anything", tc.ORIGIN_TEMP, str(mi))                         # the silent tempdir fallback is the defect
    assert tc.volatile_reason("/tmp/x.json", tc.ORIGIN_FILE, str(tmp_path / "nonexistent")) == ""   # unreadable table: nothing claimed


def _announce(monkeypatch, caplog, env, mount):
    monkeypatch.setattr(tc, "_mount_of", lambda path, mountinfo="": mount(path))
    monkeypatch.setattr(os.path, "exists", lambda p: True if p == "/.dockerenv" else os.path.lexists(p))
    out = []
    with caplog.at_level(logging.WARNING, logger=tc.logger.name):
        res = tc.announce_store(out.append, env)
    return res, out


def test_ephemeral_store_is_a_named_warning_and_a_fe_observation(monkeypatch, caplog, tmp_path):
    seen = []
    monkeypatch.setattr(fe, "observe", lambda name, v, key="metric": seen.append((name, key, float(v))))
    env = {"FLLIPER_FORMHP_TIER_COST_FILE": "/tmp/tiercost-fresh-1106.json", "FLLIPER_PDFLIP_EVIDENCE_DIR": str(tmp_path)}
    res, out = _announce(monkeypatch, caplog, env, lambda p: (str(tmp_path), "zfs") if p.startswith(str(tmp_path)) else ("/", "overlay"))   # pytest's own folder lies under /tmp too
    assert res["ephemeral"] == ["tier-cost"] and res["stores"]["class-seed"]["volatile"] == ""
    w = [r.getMessage() for r in caplog.records if "EPHEMERAL" in r.getMessage()]
    assert len(w) == 1 and w[0].startswith("FORMHP-COST-STORE EPHEMERAL path=/tmp/tiercost-fresh-1106.json ") and "fits are lost at the next boot" in w[0]
    assert out and out[0].startswith("FORMHP-COST-STORE ON: tier-cost=/tmp/tiercost-fresh-1106.json [explicit-file, EPHEMERAL]; class-seed=")
    assert ("cost-store", "metric", 1.0) in seen


def test_persistent_stores_say_so_and_stay_quiet(monkeypatch, caplog, tmp_path):
    seen = []
    monkeypatch.setattr(fe, "observe", lambda name, v, key="metric": seen.append((name, key, float(v))))
    env = {"FLLIPER_PDFLIP_EVIDENCE_DIR": str(tmp_path)}
    res, out = _announce(monkeypatch, caplog, env, lambda p: (str(tmp_path), "zfs"))
    assert res["ephemeral"] == [] and not [r for r in caplog.records if "EPHEMERAL" in r.getMessage()]
    assert "persistent" in out[0] and "EPHEMERAL" not in out[0] and ("cost-store", "metric", 0.0) in seen


def test_the_tempdir_fallback_is_never_silent(monkeypatch, caplog):
    monkeypatch.setattr(os.path, "isdir", lambda p: False)
    res, out = _announce(monkeypatch, caplog, {}, lambda p: ("/", "overlay"))
    assert res["ephemeral"] == ["tier-cost", "class-seed"] and all(res["stores"][k]["origin"] == tc.ORIGIN_TEMP for k in res["stores"])
    assert len([r for r in caplog.records if "FORMHP-COST-STORE EPHEMERAL" in r.getMessage()]) == 2


def test_the_emergency_brake_silences_the_guard(monkeypatch, caplog):
    res, out = _announce(monkeypatch, caplog, {"FLLIPER_FORMHP_COST_STORE_GUARD": "0", "FLLIPER_FORMHP_TIER_COST_FILE": "/tmp/x"}, lambda p: ("/", "overlay"))
    assert out == [] and res["ephemeral"] == [] and not caplog.records


# --- SEAT-HITS stride in real round numbers --------------------------------------------------------------------------------------
def _feed(rec, rounds, step):
    """The drain hands over (heat, tier, rnd) at the given rounds -- not every round."""
    heat = np.ones((4, 8))
    tier = np.zeros((4, 8), dtype=np.int64)
    for r in rounds:
        rec.on_rows(heat, tier, r)


def test_230v7b_4600_rounds_give_windows_and_the_true_decode_round_period(monkeypatch):
    """The drain came every ~13 rounds and the recorder sampled every 16th CALL: 4600 rounds = 0 windows of 64, and the decode round period
    was counted as 16 rounds per call that spanned ~208 (311.9 ms against DSTEP 24 ms)."""
    t = [1.0]
    monkeypatch.setattr(cc.time, "perf_counter", lambda: t[0])
    cbs = []
    rec = cc.SeatHits((1, 2), layers=4, every=16, per_line=64, emit=lambda s: None)
    rec.side = False
    rec.decode_cbs.append(lambda busy, n: cbs.append((busy, n)))
    r = 0
    for _ in range(4600 // 13):                      # a drain every 13 rounds, 24 ms a round
        r += 13
        t[0] += 13 * 0.024
        _feed(rec, [r], 13)
    assert rec.lines == 2, rec.lines                 # a sample every 26 rounds (the first drain at/after +16), 177 samples = 2 windows; the old wiring gave 0
    busy, n = sum(b for b, _ in cbs), sum(k for _, k in cbs)
    assert busy / n * 1e3 == pytest.approx(24.0, rel=0.02)
    # the rnd-less call keeps the call-counting behaviour (tests, observers without a round number)
    old = cc.SeatHits((1, 2), layers=4, every=2, per_line=64, emit=lambda s: None)
    old.side = False
    heat, tier = np.ones((4, 8)), np.zeros((4, 8), dtype=np.int64)
    assert [old.on_rows(heat, tier) for _ in range(4)] == [None] * 4 and len(old._rows) == 2


def test_a_gap_in_which_a_prefill_round_ended_is_not_decode_busy_time(monkeypatch):
    t = [1.0]
    monkeypatch.setattr(cc.time, "perf_counter", lambda: t[0])
    cbs = []
    pf_events = [0]
    rec = cc.SeatHits((1, 2), layers=4, every=16, per_line=64, emit=lambda s: None)
    rec.side = False
    rec.pf_counter = lambda: pf_events[0]
    rec.decode_cbs.append(lambda busy, n: cbs.append((busy, n)))
    heat, tier = np.ones((4, 8)), np.zeros((4, 8), dtype=np.int64)
    rec.on_rows(heat, tier, 100)
    t[0] += 0.5
    rec.on_rows(heat, tier, 120)                     # 20 rounds in 0.5 s: decode
    pf_events[0] += 1                                # a prefill round ends ...
    t[0] += 3.0
    rec.on_rows(heat, tier, 140)                     # ... inside this gap: dropped
    t[0] += 0.5
    rec.on_rows(heat, tier, 160)
    assert [n for _, n in cbs] == [20, 20] and [round(b, 1) for b, _ in cbs] == [0.5, 0.5]
    t[0] += 0.1
    rec.on_rows(heat, tier, 50)                      # a restart (round number went back): no callback, no crash
    assert len(cbs) == 2


def test_prefill_clock_counts_ended_rounds_for_the_hits_recorder():
    cards = topo.parse_peer_cards(CARDS, 4)
    c = cc.PrefillClock(cards, 2, "k", bytes_row=BYTES_ROW, emit=lambda s: None, persist=False)
    c.side = False
    rec = cc.SeatHits((1, 2), layers=4, every=16, emit=lambda s: None)
    c.attach(rec)
    assert rec.pf_counter() == 0
    c.on_round({"round": 1, "tokens": 64, "chunks": 48, "wall_ms": 5.0, "seat_ms": {}})
    assert rec.pf_counter() == 1
    c.detach()


def test_the_drain_hands_the_round_over_source_pin():
    import inspect

    from flliper.srt import formhp_construct as fc
    from flliper.srt import formhp_graph_window as gw

    assert 'counts_all(snap["heat"], rnd)' in inspect.getsource(gw.FormhpGraphRuntime._consume)
    assert re.search(r"\bsh\.on_rows\([^\n]*, tables\.tier_of, rnd\)", inspect.getsource(fc.ExecutorObserver.counts_all))
    assert "hits_stride" not in inspect.getsource(fc.attach_seat_hits)


# --- FULL seat prefill fit -------------------------------------------------------------------------------------------------------
def _cards():
    return topo.parse_peer_cards(CARDS, 4)


def _round(rno, tokens, a16=300.0, b16=0.35, noise=0.0, rng=None):
    chunks = 48 * (-(-tokens // 4096))
    rows = float(tokens * 48)
    ms = (a16 * chunks + b16 * rows) / 1e3 * (1.0 + (rng.normal(0, noise) if rng is not None else 0.0))
    return {"round": rno, "tokens": tokens, "windows": 48, "chunks": chunks, "wall_ms": tokens / 6.0,
            "seat_ms": {2: {"spin_ms": ms * 0.3, "pull_ms": ms * 0.7, "full_rows": rows}}}


def test_a_full_seat_is_fitted_priced_and_stored(tmp_path):
    out = []
    c = cc.PrefillClock(_cards(), 2, "k", bytes_row=BYTES_ROW, emit=out.append, persist=True)
    c.side = False
    rng = np.random.default_rng(3)
    for i, tok in enumerate([64, 167, 1024, 4096, 8192, 16384] * 6):
        c.on_round(_round(i, tok, noise=0.02, rng=rng))
    line = [o for o in out if o.startswith(cc.MARK_PF + " ")][0]
    assert f"seat2[{V16}]=full:3072/3072" in line and "us_per_row:" in line
    fit = [o for o in out if o.startswith(cc.MARK_PF_FIT)][-1]
    assert f"{V16} [full seat]" in fit and "PASS" in fit and "us/dense row" in fit
    m = c.measured()
    assert V16 not in m.get("per_class", {}) and m["per_class_full"][V16]["us_per_row"] == pytest.approx(0.35, rel=0.1)
    st = cc.read_prefill("k")
    assert st["per_class_full"][V16]["us_per_row"] == pytest.approx(m["per_class_full"][V16]["us_per_row"], rel=0.02)
    cards = _cards()
    pp_ = cc.prefill_price_for(cards, 2, hidden=H, top_k=K, chunk_tokens=4096, key="k")
    i16, i4 = 0, 1                                                              # the external seats' own index (seats 2, 3)
    assert pp_ is not None and pp_.full[i16] and not pp_.full[i4] and pp_.us_per_row[i16] == pytest.approx(st["per_class_full"][V16]["us_per_row"])
    # a constant per chunk at every layer: independent of the hit layers the block would have
    assert pp_.seat_us(i16, 3.0, 48.0) == pytest.approx(pp_.seat_us(i16, 40.0, 48.0)) and pp_.seat_us(i16, 3.0, 48.0) > 0
    # nemochonk-1220 v11: the compact seat has no price per hit row any more (its measured round surcharge, if any, is a constant)
    assert pp_.us_per_row[i4] is None and pp_.seat_us(i4, 3.0, 48.0) == pp_.seat_us(i4, 40.0, 48.0)
    assert "full seats (external index [0])" in pp_.describe() and "not weighed in the minimax" in pp_.describe()


def test_a_full_seat_with_no_measurement_stays_unpriced_and_the_compact_fit_is_untouched(tmp_path):
    cards = _cards()
    # nemochonk-1220 v11: the x4's link seed is no price any more (compact seats: the measured round surcharge only) -- nothing stored, no price at all
    assert cc.prefill_price_for(cards, 2, hidden=H, top_k=K, chunk_tokens=4096, key="nothing-stored") is None
    c = cc.PrefillClock(cards, 2, "k", bytes_row=BYTES_ROW, emit=lambda s: None, persist=False)
    c.side = False
    c.on_round({"round": 1, "tokens": 64, "windows": 48, "chunks": 48, "wall_ms": 50.0, "seat_ms": {2: {"spin_ms": 1.0, "pull_ms": 1.0}}})   # no rows: no point
    assert c.fits_full[V16].n == 0 and c.fits[V16].n == 0


def test_the_pfpy_line_names_full_rows():
    ck = pp.PfPyClock(0, "host", pp.HOST_SECTIONS, emit=lambda s: None)
    ck.begin(7, 4096)
    ck.seat_note(2, spin_ms=1.0, pull_ms=2.0, full_rows=3072.0)
    ck.seat_note(3, spin_ms=4.0, pull_ms=6.0, hit_rows=655.0, dense_rows=4096.0)
    line = ck.end()
    assert "seat2=spin:1.0,pull:2.0 " in line + " " and " full_rows=2:3072" in line and "seat3=spin:4.0,pull:6.0,rows:655/4096" in line


def _arrival_round(compact_peers=()):
    """_collect_chunk_arrival (pull + arrival order, a prefill window) RUN against a live PfPyClock: the in-process fabric of the pfp2p harness."""
    import sys

    sys.path.insert(0, os.path.dirname(__file__))
    import torch

    import test_formhp_pfp2p_1026 as p2p
    from flliper.srt.layers.moe.formhp_exchange import plan_chunks

    geo, exs = p2p._three()
    host = exs[0]
    host.arrival_order = True
    host._compact = {p: 5 for p in compact_peers}
    lines = []
    pf = pp.PfPyClock(0, "host", pp.HOST_SECTIONS, emit=lines.append)
    pf.begin(0, 16)
    host.pfpy = pf
    plan = plan_chunks(16, geo.prefill_sub_chunk_rows)
    for r in (1, 2):
        exs[r].send_partial(torch.ones(8, p2p.H), 0, 2, 0, plan.n_chunks)
    called = []
    orig = host._collect_chunk_arrival
    host._collect_chunk_arrival = lambda *a, **k: (called.append(1), orig(*a, **k))[1]
    host.collect_chunk(0, 2, 0, plan, torch.zeros(16, p2p.H), deadline_s=5.0)
    assert called, "the arrival path did not run"
    return pf, lines


def test_the_arrival_collect_notes_full_rows_for_full_seats_and_none_for_compact_ones_executed():
    pf, lines = _arrival_round()
    assert pf.seat_ms[0]["full_rows"] == 8.0 and pf.seat_ms[1]["full_rows"] == 8.0      # two chunks of 8 rows: each window chunk is its own call
    pf2, _ = _arrival_round(compact_peers=(2,))
    assert pf2.seat_ms[0]["full_rows"] == 8.0 and pf2.seat_ms[1]["full_rows"] == 0.0     # a compact seat never gets full: AND rows: at once
    pf.end()
    assert any("seat0=spin:" in l and "full_rows=0:8,1:8" in l for l in lines)


def test_the_serial_collect_notes_full_seats_executed():
    import sys

    sys.path.insert(0, os.path.dirname(__file__))
    import torch

    import test_formhp_pfp2p_1026 as p2p
    from flliper.srt.layers.moe.formhp_exchange import plan_chunks

    for pull in (True, False):                                                         # the pulled branch and the plain branch
        geo, exs = p2p._three()
        host = exs[0]
        host.arrival_order = False
        host.pull = pull
        pf = pp.PfPyClock(0, "host", pp.HOST_SECTIONS, emit=lambda s: None)
        pf.begin(0, 16)
        host.pfpy = pf
        plan = plan_chunks(16, geo.prefill_sub_chunk_rows)
        for r in (1, 2):
            exs[r].pull = pull
            exs[r].send_partial(torch.ones(8, p2p.H), 0, 2, 0, plan.n_chunks)
        host.collect_chunk(0, 2, 0, plan, torch.zeros(16, p2p.H), deadline_s=5.0)
        assert pf.seat_ms[0]["full_rows"] == 8.0 and pf.seat_ms[1]["full_rows"] == 8.0, (pull, pf.seat_ms)
        assert pf.seat_ms[0]["spin_ms"] >= 0.0 and pf.seat_ms[0]["pull_ms"] >= 0.0


# --- the A1 verdict next to the fit ----------------------------------------------------------------------------------------------
def test_the_tier_cost_line_shows_the_a1_verdict_of_every_class(tmp_path):
    f = tc.Fit2()
    rng = np.random.default_rng(1)
    for _ in range(80):
        p, d = 1.0, float(rng.integers(1, 30))
        f.add(p, d, 100.0 + 8.0 * d + rng.normal(0, 3))
    flat = tc.Fit2()
    for _ in range(80):
        flat.add(1.0, float(rng.integers(1, 30)), 250.0 + rng.normal(0, 30))
    ent = {"peer_ref_class": "marlin/bf16", "peer": {"sums": f.to_list()}, "peer_classes": {V16: {"sums": f.to_list()}, V4: {"sums": flat.to_list()}}}
    txt = tc.TierCostRecorder._a1_text(ent)
    assert txt.startswith(" A1[") and "marlin/bf16=PASS" in txt and f"{V16}=PASS" in txt and f"{V4}=REJECT: per-expert slope not shown" in txt
    assert tc.TierCostRecorder._a1_text({"peer": {}}) == ""


# --- the ledger's arm ignores where a cost store lives ---------------------------------------------------------------------------
def test_moving_the_cost_store_does_not_make_a_new_ledger_arm(monkeypatch):
    from flliper.srt import formhp_vram_ledger as vl

    monkeypatch.delenv("FLLIPER_FORMHP_VRAMLEDGER_ARM_NORM", raising=False)
    old = "CUDA_COREDUMP_FILE=/x/%p;FLLIPER_FORMHP_CACHE_PINS=0;FLLIPER_FORMHP_TIER_COST_FILE=/tmp/tiercost-fresh-1106.json;NF_FORMB_DRAFTER=dflash2"
    new = "CUDA_COREDUMP_FILE=/x/%p;FLLIPER_FORMHP_CACHE_PINS=0;NF_FORMB_DRAFTER=dflash2"
    assert vl.norm_arm(old) == vl.norm_arm(new) and "TIER_COST_FILE" not in vl.norm_arm(old)
    assert "FLLIPER_FORMHP_CLASS_COST_SEED_FILE" not in vl.norm_arm(new + ";FLLIPER_FORMHP_CLASS_COST_SEED_FILE=/y")
    assert "NF_FORMB_DRAFTER=dflash2" in vl.norm_arm(old)                      # a real arm item stays


# --- review small items: octal escapes, podman, the orphan seed --------------------------------------------------------------------
def test_mountinfo_octal_escapes_are_all_decoded_and_podman_counts_as_a_container(tmp_path, monkeypatch):
    mi = tmp_path / "mountinfo"
    mi.write_text("1 0 0:1 / / rw - overlay overlay rw\n2 1 0:2 / /mnt/my\\040evidence\\011dir rw - zfs tank/ev rw\n")
    assert tc._unescape_mount("/a\\040b\\011c\\134d") == "/a b\tc\\d"
    assert tc._mount_of("/mnt/my evidence\tdir/x.json", str(mi)) == ("/mnt/my evidence\tdir", "zfs")
    monkeypatch.setattr(os.path, "exists", lambda p: p == "/run/.containerenv")
    assert tc._in_container()
    assert "zfs-snapshot" not in tc._VOLATILE_FS


def test_a_seed_left_beside_a_persistent_tier_cost_file_is_migrated_once_and_named(tmp_path):
    old_dir, ev = tmp_path / "old", tmp_path / "ev"
    old_dir.mkdir()
    ev.mkdir()
    (old_dir / "formhp-class-seed.json").write_text('{"k": {"classes": {}}}')
    env = {"FLLIPER_FORMHP_TIER_COST_FILE": str(old_dir / "tier.json"), "FLLIPER_PDFLIP_EVIDENCE_DIR": str(ev)}
    out = []
    assert tc._migrate_orphan_seed(env, str(ev / "formhp-class-seed.json"), out.append) == str(old_dir / "formhp-class-seed.json")
    assert (ev / "formhp-class-seed.json").read_text() == '{"k": {"classes": {}}}' and out[0].startswith("FORMHP-COST-STORE MIGRATED class seed ")
    (ev / "formhp-class-seed.json").write_text("{}")
    assert tc._migrate_orphan_seed(env, str(ev / "formhp-class-seed.json"), out.append) == "" and (ev / "formhp-class-seed.json").read_text() == "{}"   # never overwritten
    assert tc._migrate_orphan_seed({"FLLIPER_PDFLIP_EVIDENCE_DIR": str(ev)}, str(ev / "x.json"), out.append) == ""                                    # no tier-cost file: nothing beside it


# --- re-review conditions ---------------------------------------------------------------------------------------------------------
def test_the_plan_migrates_the_orphan_seed_before_it_reads_it_source_pin_and_atomic_copy(tmp_path):
    import inspect

    from flliper.srt import formhp_construct as fc

    src = inspect.getsource(fc._external_balance)
    assert src.index("_migrate_orphan_seed(") < src.index("class_costs_for(")
    old_dir, ev = tmp_path / "old", tmp_path / "ev"
    old_dir.mkdir()
    ev.mkdir()
    (old_dir / "formhp-class-seed.json").write_text('{"k": 1}')
    env = {"FLLIPER_FORMHP_TIER_COST_FILE": str(old_dir / "tier.json")}
    out = []
    assert tc._migrate_orphan_seed(env, str(ev / "formhp-class-seed.json"), out.append)
    assert tc._migrate_orphan_seed(env, str(ev / "formhp-class-seed.json"), out.append) == ""            # idempotent
    assert sorted(p.name for p in ev.iterdir()) == ["formhp-class-seed.json"]                           # no temp file left behind


def test_a_stored_round_us_or_share_from_before_the_real_round_numbers_is_not_taken_as_measured(tmp_path, caplog):
    sp = str(tmp_path / "formhp-class-seed.json")
    tc.write_entry("k", {"classes": {}, "schema": "formhp.class-seed/1",
                         "prefill": {"share": 0.558, "round_us": 311900.0, "tok_s": 2122.0, "per_class": {V4: {"us_per_row": 0.56, "fixed_us": 198.0, "n": 196.0, "t": 4.8}},
                                     # v11: the compact x4's price is its round surcharge (what makes the price exist here)
                                     "round_surcharge": {V4: {"marg_ms": 100.0, "rounds": 16, "tokens": 3459.0, "hit_rows": 152.0}}}}, sp)
    with caplog.at_level(logging.INFO, logger=cc.logger.name):
        pf = cc.read_prefill("k", sp)
        cc.read_prefill("k", sp)
    assert "round_us" not in pf and "share" not in pf and pf["tok_s"] == 2122.0 and pf["per_class"][V4]["us_per_row"] == 0.56
    assert len([r for r in caplog.records if "ignores ['round_us', 'share']" in r.getMessage()]) == 1          # named once
    price = cc.prefill_price_for(topo.parse_peer_cards(CARDS, 4), 2, hidden=H, top_k=K, chunk_tokens=4096, key="k", path=sp)
    assert price.round_us == cc.DECODE_ROUND_US_INITIAL and price.share == cc.PREFILL_SHARE_INITIAL
    # a write from now on is marked, and what it carries is taken
    assert cc.write_prefill("k", {"share": 0.3, "round_us": 24000.0, "tok_s": 2000.0}, sp)
    pf2 = cc.read_prefill("k", sp)
    assert pf2["rounds"] == "real" and pf2["round_us"] == 24000.0 and pf2["share"] == 0.3
    assert cc.write_seed("k", {}, sp) and cc.read_prefill("k", sp)["round_us"] == 24000.0                       # a seed write keeps it
