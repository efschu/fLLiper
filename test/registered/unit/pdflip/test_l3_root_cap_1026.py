"""L3-ROOT-CAP: the L3 cap (150 GB then, 280 since 2026-12-24) is a TOTAL over the store root,
not a per-key-directory cap.

Tmp dir trees only; sizes are real files (allocated bytes), caps are passed in
bytes, so nothing here needs a big disk. Run this single file, never the suite.
"""

import json
import os
import time
from unittest import mock

import pytest

from flliper.srt.pdflip import l3_root_cap as cap
from flliper.srt.pdflip import launcher

KB = 1024
NOW = time.time()
OLD = NOW - 86400 * 30


def _key(root, name, kb, age_s, proven=True):
    """A key dir holding `kb` KB of pages, last touched `age_s` ago. ``l3-..``: with the identity file of the launcher and the name it makes from it."""
    ident = {"model_path": "/m/" + name[3:], "profile": ""} if proven and name.startswith("l3-") and not name.endswith(".revoked") else None
    d = os.path.join(root, launcher.l3_persist_dir_name(ident) if ident else name)
    sub = os.path.join(d, "0a")
    os.makedirs(sub, exist_ok=True)
    with open(os.path.join(sub, "p.bin"), "wb") as f:
        f.write(os.urandom(kb * KB))
    if ident:
        with open(os.path.join(d, launcher.L3_IDENTITY_FILE), "w") as f:
            json.dump(ident, f, sort_keys=True, indent=1)
    t = NOW - age_s
    for p in (sub, d):
        os.utime(p, (t, t))
    return d


def _run(root, active, budget, cap_bytes, **kw):
    lines = []
    res = cap.enforce_root_cap(root, active, budget, lines.append, cap_bytes=cap_bytes,
                               min_age=kw.pop("min_age", 900), now=NOW, **kw)
    return res, lines


def _exists(*paths):
    return [os.path.lexists(p) for p in paths]


def test_noop_under_cap(tmp_path):
    root = str(tmp_path)
    a = _key(root, "l3-active-1", 100, 10)
    b = _key(root, "l3-old-2", 100, 86400)
    res, lines = _run(root, a, 100 * KB, 1000 * KB)
    assert res.evicted == [] and res.satisfied
    assert all(_exists(a, b))
    assert not any(ln.startswith("L3-ROOT-CAP evicted") for ln in lines)


def test_eviction_is_oldest_first_and_stops_when_it_fits(tmp_path):
    root = str(tmp_path)
    act = _key(root, "l3-active-1", 100, 10)
    oldest = _key(root, "l3-a-oldest", 200, 86400 * 9)
    mid = _key(root, "l3-b-mid", 200, 86400 * 5)
    newest = _key(root, "l3-c-newest", 200, 86400 * 1)
    # others = 600 KB (+ the directories and the identity files); active budget 100 KB; cap 540 KB
    # -> must free ~200 KB: the oldest alone is enough, the rest stay.
    res, lines = _run(root, act, 100 * KB, 540 * KB)
    assert [p for p, _ in res.evicted] == [oldest]
    assert _exists(act, oldest, mid, newest) == [True, False, True, True]
    ev = [ln for ln in lines if ln.startswith("L3-ROOT-CAP evicted ")]
    assert len(ev) == 1 and oldest in ev[0] and " GB (total " in ev[0] and " of cap " in ev[0]
    assert res.satisfied and res.total_after < res.total_before


def test_eviction_continues_in_age_order_until_fit(tmp_path):
    root = str(tmp_path)
    act = _key(root, "l3-active-1", 100, 10)
    k = [_key(root, f"l3-k{i}", 200, 86400 * (9 - i)) for i in range(3)]  # k0 oldest
    res, _ = _run(root, act, 100 * KB, 350 * KB)
    assert [p for p, _ in res.evicted] == k[:2]
    assert _exists(act, *k) == [True, False, False, True]


def test_active_key_dir_is_never_touched_even_when_over_cap_alone(tmp_path):
    root = str(tmp_path)
    act = _key(root, "l3-active-1", 400, 86400 * 99)  # OLDEST of all
    other = _key(root, "l3-other", 100, 86400)
    res, lines = _run(root, act, 400 * KB, 200 * KB)   # active alone exceeds the cap
    assert os.path.isdir(act) and os.path.exists(os.path.join(act, "0a", "p.bin"))
    assert not os.path.exists(other)                   # others go, active stays
    assert not res.satisfied
    assert any("WARN still over cap" in ln for ln in lines)
    assert all(os.path.realpath(p) != os.path.realpath(act) for p, _ in res.evicted)


def test_active_budget_larger_than_its_current_bytes_counts(tmp_path):
    root = str(tmp_path)
    act = _key(root, "l3-active-1", 10, 10)
    other = _key(root, "l3-other", 200, 86400)
    # active holds 10 KB but may GROW to 400 KB: 400 + 200 > 500 -> other must go
    _run(root, act, 400 * KB, 500 * KB)
    assert not os.path.exists(other)


def test_containment_symlinked_key_dir_is_not_followed_or_removed(tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "precious.bin").write_bytes(os.urandom(500 * KB))
    root = tmp_path / "root"
    root.mkdir()
    act = _key(str(root), "l3-active-1", 10, 10)
    os.symlink(str(outside), str(root / "l3-evil"))
    os.utime(str(root / "l3-evil"), (OLD, OLD), follow_symlinks=False)
    res, _ = _run(str(root), act, 10 * KB, 50 * KB)
    assert (outside / "precious.bin").exists()
    assert os.path.islink(str(root / "l3-evil"))        # not a candidate: left as is


def test_containment_symlink_inside_a_key_dir_does_not_reach_outside(tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "precious.bin").write_bytes(os.urandom(300 * KB))
    root = tmp_path / "root"
    root.mkdir()
    act = _key(str(root), "l3-active-1", 10, 10)
    victim = _key(str(root), "l3-victim", 100, 86400 * 5)
    os.symlink(str(outside), os.path.join(victim, "link-out"))
    os.utime(victim, (OLD, OLD))
    res, _ = _run(str(root), act, 10 * KB, 50 * KB)
    assert not os.path.exists(victim)
    assert (outside / "precious.bin").exists()          # rmtree did not follow it
    # and the outside bytes were never counted into the total
    assert res.total_before < 300 * KB


def test_active_dir_outside_the_cap_root_is_not_enforced(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    other = _key(str(root), "l3-other", 300, 86400 * 5)
    stray = _key(str(tmp_path), "l3-stray-active", 10, 10)
    res, lines = _run(str(root), stray, 10 * KB, 50 * KB)
    assert os.path.exists(other) and res.evicted == []
    assert any("outside cap root" in ln for ln in lines)


def test_only_l3_key_dirs_are_candidates(tmp_path):
    root = str(tmp_path)
    act = _key(root, "l3-active-1", 10, 10)
    tag = _key(root, "bootTag123", 300, 86400 * 9)               # per-boot tag dir
    revoked = _key(root, "l3-x-abc.revoked", 300, 86400 * 9)      # held aside
    loose = os.path.join(root, "notes.txt")
    with open(loose, "wb") as f:
        f.write(os.urandom(50 * KB))
    os.utime(loose, (OLD, OLD))
    res, lines = _run(root, act, 10 * KB, 50 * KB)
    assert all(_exists(tag, revoked, loose, act))
    assert res.evicted == [] and not res.satisfied
    assert any("WARN still over cap" in ln for ln in lines)


@pytest.mark.parametrize("why", ["no identity file", "torn", "no model", "another name", "moved aside"])
def test_a_name_and_an_old_date_prove_nothing(tmp_path, why):
    """MUTANT (as it was: whatever is called ``l3-..`` and has not been touched for a while goes, whole)."""
    root = str(tmp_path)
    act = _key(root, "l3-active-1", 10, 10)
    d = _key(root, "l3-somebodys", 300, 86400 * 9, proven=why != "no identity file")
    paper = os.path.join(d, launcher.L3_IDENTITY_FILE)
    if why == "torn":
        with open(paper, "w") as f:
            f.write("{torn")
    elif why == "no model":
        ident = {"made": "by hand"}
        os.rename(d, d := os.path.join(root, launcher.l3_persist_dir_name(ident)))
        with open(os.path.join(d, launcher.L3_IDENTITY_FILE), "w") as f:
            json.dump(ident, f)
    elif why in ("another name", "moved aside"):
        os.rename(d, d := os.path.join(root, "l3-my-backup") if why == "another name" else d + ".replaced-1767000000")
    os.utime(d, (OLD, OLD))
    res, lines = _run(root, act, 10 * KB, 50 * KB)
    assert os.path.exists(os.path.join(d, "0a", "p.bin")) and res.evicted == [] and not res.satisfied
    assert any(f"{d}: " in ln and "decide by hand" in ln for ln in lines)


def test_of_two_with_the_same_name_neither_goes(tmp_path):
    """The cap root lies above the stores, and somebody keeps a copy of one below it, whole and under its name: its identity proves both."""
    act = _key(str(tmp_path / "27b"), "l3-active-1", 10, 10)
    first = _key(str(tmp_path / "27b"), "l3-old", 300, 86400 * 9)
    copy = _key(str(tmp_path / "backup"), "l3-old", 300, 86400 * 9)
    alone = _key(str(tmp_path / "nf"), "l3-other", 300, 86400 * 9)
    assert os.path.basename(first) == os.path.basename(copy)
    lines = []
    res = cap.enforce_root_cap(str(tmp_path), act, 10 * KB, lines.append, cap_bytes=50 * KB, min_age=0.0, store_root=str(tmp_path / "27b"))
    assert _exists(first, copy, alone, act) == [True, True, False, True] and [p for p, _ in res.evicted] == [alone]
    assert any("there twice" in ln for ln in lines)


def test_the_launchers_own_name_is_the_proof(tmp_path):
    """The two sides agree: what ``l3_persist_check_identity`` writes into a directory of ``l3_persist_dir_name`` proves it."""
    ident = {"model_path": "/m/A", "profile": "p", "kv": "fp8", "generation": 1, "vision": ""}
    d = str(tmp_path / launcher.l3_persist_dir_name(ident))
    assert launcher.l3_persist_check_identity(d, ident, dry=False) == "new" and cap.unproven(d) == "" and cap.IDENTITY_FILE == launcher.L3_IDENTITY_FILE


def test_a_live_sibling_is_skipped_and_the_shortfall_is_named(tmp_path):
    root = str(tmp_path)
    act = _key(root, "l3-active-1", 10, 10)
    live = _key(root, "l3-live", 300, 30)                         # touched 30 s ago
    old = _key(root, "l3-old", 100, 86400 * 5)
    # old alone (100 KB) is not enough: others 400 -> 300 > 200 allowed, so the
    # live one would be next -- and is skipped
    res, lines = _run(root, act, 10 * KB, 210 * KB)
    assert os.path.exists(live) and not os.path.exists(old)
    assert res.skipped_live == [live]
    assert any("skip" in ln and "live" in ln for ln in lines)


def test_dry_run_removes_nothing_and_says_so(tmp_path):
    root = str(tmp_path)
    act = _key(root, "l3-active-1", 10, 10)
    old = _key(root, "l3-old", 300, 86400 * 5)
    res, lines = _run(root, act, 10 * KB, 100 * KB, dry=True)
    assert os.path.exists(old)
    assert any(ln.startswith("L3-ROOT-CAP DRY-RUN would evict") for ln in lines)
    assert res.evicted and res.evicted[0][0] == old


def test_ab_switch_disables(tmp_path, monkeypatch):
    root = str(tmp_path)
    act = _key(root, "l3-active-1", 10, 10)
    old = _key(root, "l3-old", 300, 86400 * 5)
    monkeypatch.setenv(cap.ENV_SWITCH, "0")
    res, _ = _run(root, act, 10 * KB, 100 * KB)
    assert not res.enabled and os.path.exists(old)
    monkeypatch.delenv(cap.ENV_SWITCH)
    assert cap.enabled()                                 # default ON


def test_with_one_pot_for_all_models_no_store_goes_as_a_whole(tmp_path, monkeypatch):
    from flliper.srt import formhp_l3d_pot as pot

    root = str(tmp_path)
    act = _key(root, "l3-active-1", 10, 10)
    old = _key(root, "l3-old", 300, 86400 * 5)
    assert cap.ENV_POT_GB == pot.ENV_GB
    monkeypatch.setenv(cap.ENV_POT_GB, "280")
    res, said = _run(root, act, 10 * KB, 100 * KB)
    assert not res.enabled and os.path.exists(old) and "the oldest conversation goes, not a whole store" in res.note and any("L3-ROOT-CAP off" in x for x in said)
    monkeypatch.setenv(cap.ENV_POT_GB, "0")
    _run(root, act, 10 * KB, 100 * KB)
    assert not os.path.exists(old)


def test_default_cap_is_the_sum_over_the_models(monkeypatch):
    monkeypatch.delenv(cap.ENV_CAP_GB, raising=False)
    assert cap.cap_gb() == 280.0                                # (150 + 100 + 30, since 2026-12-24)


def test_cap_root_above_the_form_roots_counts_across_forms(tmp_path):
    allroot = str(tmp_path)
    nf = os.path.join(allroot, "nf")
    b27 = os.path.join(allroot, "27b")
    act = _key(nf, "l3-nf-active", 10, 10)
    stale27 = _key(b27, "l3-27b-old", 300, 86400 * 9)
    stale_nf = _key(nf, "l3-nf-old", 100, 86400 * 2)
    res, _ = _run(allroot, act, 10 * KB, 150 * KB, store_root=nf)
    assert not os.path.exists(stale27)                   # other form's dir went first (older)
    assert os.path.exists(stale_nf) and os.path.exists(act)


def test_store_root_and_cap_root_are_two_mounts_of_the_same_tree(tmp_path, monkeypatch):
    # Container layout: store root and cap root are separate bind mounts, so the
    # active dir is not textually under the cap root. Emulate the bind with a
    # samefile that treats the store path and "allroot/27b" as one directory.
    allroot = str(tmp_path / "host")
    b27 = os.path.join(allroot, "27b")
    act_host = _key(b27, "l3-27b-active", 10, 10)
    stale_nf = _key(os.path.join(allroot, "nf"), "l3-nf-old", 300, 86400 * 9)
    stale27 = _key(b27, "l3-27b-old", 100, 86400 * 2)
    store = str(tmp_path / "elsewhere" / "hicache-weg2")        # the other mount path
    active_via_store = os.path.join(store, os.path.basename(act_host))
    real_samefile = os.path.samefile

    def fake_samefile(a, b):
        norm = {os.path.realpath(store): b27}
        return real_samefile(norm.get(os.path.realpath(a), a), norm.get(os.path.realpath(b), b))
    monkeypatch.setattr(os.path, "samefile", fake_samefile)
    assert cap.map_active_into_cap_root(allroot, store, active_via_store) == act_host
    res, lines = _run(allroot, active_via_store, 10 * KB, 150 * KB, store_root=store)
    assert not any("NOT enforced" in ln for ln in lines)
    assert not os.path.exists(stale_nf)                      # other form went first
    assert os.path.exists(stale27) and os.path.isdir(act_host)


# ---- wiring into plan_store ------------------------------------------------

def test_plan_store_evicts_at_launch_but_not_for_a_sizing_question(tmp_path, monkeypatch):
    root = str(tmp_path)
    name = "l3-p-m-0000000000"
    act = _key(root, name, 10, 10, proven=False)
    stale = _key(root, "l3-p-old", 300, 86400 * 9)
    monkeypatch.setenv(cap.ENV_CAP_GB, str(100 * KB / 1e9))
    monkeypatch.setenv(cap.ENV_MIN_AGE, "900")
    monkeypatch.setenv("FLLIPER_PDFLIP_STORE_REFUSE_FS", "")
    kw = dict(root=root, min_free_gib=0.0, directory_name=name)
    launcher.plan_store("t", 1, (1,), 1e-6, **kw)                 # dry=None: sizing only
    assert os.path.exists(stale)
    lines = []
    launcher.plan_store("t", 1, (1,), 1e-6, dry=True, log=lines.append, **kw)
    assert os.path.exists(stale)                                  # dry-run: named, not done
    assert any("DRY-RUN would evict" in ln for ln in lines)
    lines.clear()
    plan = launcher.plan_store("t", 1, (1,), 1e-6, dry=False, log=lines.append, **kw)
    assert os.path.exists(stale) and plan.cap_frees >= 300 * KB    # a start says it and removes nothing yet: it may still be refused
    assert any(ln.startswith("L3-ROOT-CAP when this server answers it evicts ") for ln in lines) and "the root cap frees" in plan.disk_line("ok")
    launcher.stores_give_way(lines.append, plan, True, "/m")
    assert os.path.exists(stale)
    launcher.stores_give_way(lines.append, plan, False, "/m")
    assert not os.path.exists(stale) and os.path.isdir(act)
    assert any(ln.startswith("L3-ROOT-CAP evicted ") for ln in lines)


def test_a_disk_full_of_other_keys_stores_is_no_refusal(tmp_path, monkeypatch):
    """They go when the server answers, so the plan counts their room -- on the same disk, and no more than goes."""
    root, name = str(tmp_path), "l3-p-m-0000000000"
    _key(root, name, 10, 10, proven=False)
    _key(root, "l3-p-old", 300, 86400 * 9)
    monkeypatch.setenv(cap.ENV_CAP_GB, str(100 * KB / 1e9))
    monkeypatch.setenv(cap.ENV_MIN_AGE, "900")
    monkeypatch.setenv("FLLIPER_PDFLIP_STORE_REFUSE_FS", "")
    real = os.statvfs
    for free, fits in ((250 * KB, True), (0, False)):
        monkeypatch.setattr(launcher.os, "statvfs", lambda p, free=free: mock.Mock(f_frsize=1, f_bavail=free, f_blocks=10 ** 9))
        # (a store of 512 KiB: with what is there it grows by some 500)
        kw = dict(root=root, min_free_gib=0.0, directory_name=name, sidecar_factor=1.0, dry=False, log=lambda _l: None)
        if fits:
            assert launcher.plan_store("t", 512 * KB, (1,), 1 / 2 ** 20, **kw).cap_frees > 0
        else:
            with pytest.raises(launcher.PdFlipStoreDiskRefused):
                launcher.plan_store("t", 512 * KB, (1,), 1 / 2 ** 20, **kw)
    monkeypatch.setattr(launcher.os, "statvfs", real)


GIB = 1 << 30


@pytest.mark.parametrize("free_gib, starts", [(10, False), (32.5, False), (40, True)])
def test_a_start_that_would_have_to_take_its_own_conversations_first_is_refused(tmp_path, monkeypatch, free_gib, starts):
    """The others' stores go when the server answers, and its evictor keeps min_free from the moment it opens the store: with less than that on the disk the oldest conversations of its own would go, whatever becomes of the start.

    MUTANT: the plan counts on the room and lets it start."""
    root, name = str(tmp_path), "l3-p-m-0000000000"
    own, other = _key(root, name, 10, 10, proven=False), _key(root, "l3-p-old", 300, 86400 * 9)
    monkeypatch.setenv(cap.ENV_CAP_GB, "0.0001"), monkeypatch.setenv(cap.ENV_MIN_AGE, "900"), monkeypatch.setenv("FLLIPER_PDFLIP_STORE_REFUSE_FS", "")
    real = cap.enforce_root_cap

    def big(*a, **k):
        r = real(*a, **k)
        r.evicted = [(p, 100 * 10 ** 9) for p, _n in r.evicted]                     # (100 GB lie in it)
        return r

    monkeypatch.setattr(cap, "enforce_root_cap", big)
    monkeypatch.setattr(launcher.os, "statvfs", lambda p: mock.Mock(f_frsize=1, f_bavail=int(free_gib * GIB), f_blocks=10 ** 13))
    kw = dict(root=root, min_free_gib=32.0, directory_name=name, sidecar_factor=1.0, dry=False, log=lambda _l: None)
    if starts:
        plan = launcher.plan_store("t", 50 * 2 ** 20, (1,), 1 / 2 ** 10, **kw)      # (a store of 50 GiB: it needs 82)
        assert plan.cap_frees == 100 * 10 ** 9 and plan.cap_goes == 1
    else:
        with pytest.raises(launcher.PdFlipStoreDiskRefused) as no:
            launcher.plan_store("t", 50 * 2 ** 20, (1,), 1 / 2 ** 10, **kw)
        assert other in str(no.value) and "Nothing has been removed" in str(no.value) and "100.0 GB" in str(no.value)
    assert os.path.exists(other) and os.path.exists(own)


def test_what_goes_goes_from_another_disk_too(tmp_path, monkeypatch):
    """MUTANT: it hangs on the bytes of this disk. The log said a store goes when the server answers, and it never did."""
    import dataclasses

    root, name = str(tmp_path), "l3-p-m-0000000000"
    _key(root, name, 10, 10, proven=False)
    stale = _key(root, "l3-p-old", 300, 86400 * 9)
    monkeypatch.setenv(cap.ENV_CAP_GB, str(100 * KB / 1e9)), monkeypatch.setenv(cap.ENV_MIN_AGE, "900"), monkeypatch.setenv("FLLIPER_PDFLIP_STORE_REFUSE_FS", "")
    plan = launcher.plan_store("t", 1, (1,), 1e-6, root=root, min_free_gib=0.0, directory_name=name, dry=False, log=lambda _l: None)
    launcher.stores_give_way(lambda _l: None, dataclasses.replace(plan, cap_frees=0), False, "/m")
    assert plan.cap_goes == 1 and not os.path.exists(stale)


def test_the_launcher_hands_its_log_to_plan_store():
    src = open(launcher.__file__).read()
    k = src.index("store_plan = plan_store(")
    assert "log=log," in src[k:src.index("store_cfg = store_plan.extra_config()", k)]
