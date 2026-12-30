#!/usr/bin/env python3
"""formhp-decodeown-1107 (Decode-Besitzer 2): the DEVICE check of S-E1 steps 1 + 3 and the checklist of the composer -- prepared, NOT run by the seat that wrote it.

ONE short serial run (<= 5 min), ONE card (the RTX 5090, resolved BY NAME, never by index). Needs a RUNNING gpuq booking that covers the card (--gpuq-booking <id>): the window is
checked BEFORE the first CUDA call. The old arbitration holds too: /tmp/gpu-card-<nvml>.lock is taken with mkdir (refused if it exists) and removed with rmdir at the end; nvidia-smi
must show no compute process on the card. Nothing here touches port 30099, the V100s, a running server or any other card. Output: pytest lines + FORMHP-DECODEOWN-GPU lines + a JSON.

What it runs: test/registered/unit/formhp/test_formhp_decodeown_gpu_1107.py on the real C++ engine + a real CUDA stream (the s2b2 calibrated card):
  g1  ring 64 absorbs a consumer pause of ~12 rounds (10 ms rounds): engine back-pressure ~0, ring 8 > 40 ms; every slot carries E / generation; tokens == reference
  g2  a SWITCH command at a round head (REDO, no pause): byte-identical across it, E + 1, new generation, no pause used
  g3  the commit op's stream work: map snapshot H2D onto device tables, cuStreamWaitEvent on a copier's chunk event holds the CARD >= 60 ms, not the host
  g4  the LENT landing wait of the put kernels (formhp_lent_wait, s-e3 C.15 variant B): a system-scope acquire spin on host-mapped words, a late landing releases it, a bound = counted give-up
Run:  python tools/formhp/decodeown_device_check.py --gpuq-booking <id> [--out /tmp/decodeown_device.json]
      python tools/formhp/decodeown_device_check.py --plan        # prints this text + the composer checklist and exits (no gpuq, no CUDA)

COMPOSER CHECKLIST (formhp_df_switch / cxxrun_switch, default ON, not GPU-checked): the real keys exist only in a LOADED boot -- read these lines after the first agent load,
FLLIPER_FORMHP_CXXRUN_SWITCH=0 switches the composer off (today's RUN end per finished row) when a boot shows a defect:
  FORMHP-CXXRUN stage=run switch composed n=..          one per switch (rows, key, pid, delta, ops, lead ops, statics); n grows with finished requests
  FORMHP-DECODEOWN ... switch=.. leave=.. join=.. slot_gen_mismatch=0 slot_gen_unknown=0   (counters; mismatch / unknown must stay 0)
  FORMHP-CXXRUN LEAVE refused by=switch_*                the named refusals (first of each): switch_keys / switch_mapper / switch_grant / switch_selacc_capture / switch_ple /
                                                         switch_adaptk / switch_no_slot ... -- each costs today's RUN end, none may be a defect in the output
  FORMHP-CXXRUN DEFECT not_in_run / ERROR / commit_*     must not appear because of a switch
  Coherence: the agents' answers across a leave / join are the check (no determinism criterion): the same request's text before and after the switch reads as one answer.
  Merge gate: HOSTIDLE switch/rungap s/min (target <= 0.3), bp_ms_per_min <= 100, effective round per bs vs formb-bestwerte.md (tools/ merge_tor.py).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import urllib.request

GPUQ = os.environ.get("GPUQ_URL", "http://127.0.0.1:8770/api/v1")
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))


def nvml_index_by_name(name_part: str) -> int:
    out = subprocess.run(["nvidia-smi", "--query-gpu=index,name", "--format=csv,noheader"], capture_output=True, text=True, timeout=20).stdout
    for line in out.splitlines():
        idx, _, name = line.partition(",")
        if name_part.lower() in name.lower():
            return int(idx.strip())
    raise SystemExit(f"REFUSED: no card named like {name_part!r} in nvidia-smi")


def require_window(card: int, booking: str) -> dict:
    try:
        with urllib.request.urlopen(f"{GPUQ}/bookings/{booking}", timeout=5) as r:
            row = json.loads(r.read())
    except Exception as exc:  # noqa: BLE001
        raise SystemExit(f"REFUSED: the gpuq plan did not answer ({exc!r}); book a window and retry")
    if str(row.get("state", "")).lower() != "running" or int(card) not in [int(c) for c in (row.get("cards") or [])]:
        raise SystemExit(f"REFUSED: booking {booking} is not RUNNING on card {card} (state {row.get('state')!r} cards {row.get('cards')})")
    return row


def card_busy(card: int) -> str:
    out = subprocess.run(["nvidia-smi", "-i", str(card), "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"], capture_output=True, text=True,
                         timeout=20).stdout.strip()
    return out


def counts(text: str, word: str) -> int:
    """The number before ``word`` in pytest's summary line ('4 passed, 1 skipped in 12s'); 0 if absent."""
    import re

    m = re.findall(r"(\d+) " + word, text.splitlines()[-1] if text.strip() else "")
    for line in reversed(text.splitlines()):
        mm = re.findall(r"(\d+) " + word, line)
        if mm and (" in " in line):
            return int(mm[-1])
    return int(m[-1]) if m else 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpuq-booking", default="")
    ap.add_argument("--card-name", default="5090")
    ap.add_argument("--out", default="/tmp/decodeown_device.json")
    ap.add_argument("--plan", action="store_true")
    a = ap.parse_args(argv)
    if a.plan:
        print(__doc__)
        return 0
    if not a.gpuq_booking:
        raise SystemExit("REFUSED: --gpuq-booking is required (the window is checked before any CUDA call)")
    card = nvml_index_by_name(a.card_name)
    win = require_window(card, a.gpuq_booking)
    busy = card_busy(card)
    if busy:
        raise SystemExit(f"REFUSED: compute processes on card {card}: {busy!r} (the gpuq plan plans, it does not lock: nvidia-smi decides)")
    lock = f"/tmp/gpu-card-{card}.lock"
    try:
        os.mkdir(lock)
    except FileExistsError:
        raise SystemExit(f"REFUSED: {lock} exists (another holder, see /srv/flliper/gpu-arb/README.md)")
    try:
        # TRITON_INTERPRET=0: the formhp conftest defaults it to 1 and the GPU tests' skipif then SKIPS every test -- a run of skipped tests proved nothing (08.11., window ew6954)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(card), PYTHONPATH=os.path.join(ROOT, "python"), FLLIPER_FORMHP_CXXLOOP="1", FLLIPER_FORMHP_CXXLOOP_RUN="1", TRITON_INTERPRET="0")
        print(f"# gpuq window {win.get('id')} owner {win.get('owner')!r} card {card} ({a.card_name}) running; lock {lock}", flush=True)
        test = os.path.join(ROOT, "test", "registered", "unit", "formhp", "test_formhp_decodeown_gpu_1107.py")
        p = subprocess.run([sys.executable, "-m", "pytest", test, "-v", "-s", "-p", "no:cacheprovider", "--tb=short", "-rs", "--maxfail=100"], env=env, cwd=ROOT, timeout=300, capture_output=True, text=True)
        sys.stdout.write(p.stdout)
        sys.stderr.write(p.stderr)
        passed, skipped, failed = (counts(p.stdout, k) for k in ("passed", "skipped", "failed"))
        # a run with ANY skipped test is a named failure, never a pass; the four tests g1..g4 must all have PASSED
        ok = p.returncode == 0 and skipped == 0 and failed == 0 and passed >= 4
        res = {"card": card, "window": win.get("id"), "pytest_returncode": p.returncode, "passed": passed, "skipped": skipped, "failed": failed, "pass": ok}
        if not ok and p.returncode == 0:
            res["why"] = f"NOT PASS: {skipped} skipped / {passed} passed (g1..g4 must all pass; skipped means the GPU tests did not run)"

        json.dump(res, open(a.out, "w"), indent=1)
        print(json.dumps(res))
        return 0 if res["pass"] else 1
    finally:
        try:
            os.rmdir(lock)
        except OSError:
            pass
        print("# lock released; release the gpuq window now: gpu_release(id, token)", flush=True)


if __name__ == "__main__":
    sys.exit(main())
