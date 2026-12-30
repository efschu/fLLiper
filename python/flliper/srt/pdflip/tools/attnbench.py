#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""attnbench -- how long a layer of Qwen3.8-Flash-Next takes on each of the cards that are here, for the plan of its long prompts (PF2b, srt/formhp_pf2b_stages.py).

PF2b gives every card a range of layers, by the time a layer takes there. The server has these times for the RTX 5090, the RTX 3080 (20 GB) and the Tesla V100. Another card gets the row of one of these to
begin with, and the log says so ("have NO measured layer times"). This measures it. No server may run on the cards meanwhile. In the image:

    docker run --rm --gpus all -v <checkpoint>:/m:ro -v <folder>:/out --entrypoint python flliper:0.1 \\
      -m flliper.srt.pdflip.tools.attnbench --model /m --out /out/layer_times.json

It takes the cards one after the other, a few minutes each: every kernel is compiled first. Then the server is started with FLLIPER_FORMHP_PF2B_RATES_JSON=<the file, where the container sees it>.

A card is called by its model ("4090"), several of one model with a letter ("3090a", "3090b"). The server looks into the file by the names of its start command (FLLIPER_FORMHP_HOST_CARD,
FLLIPER_FORMHP_PEER_CARDS); --names 4090=hostx,3090a=cudaa gives the cards those. A Tesla V100 runs under a driver of its own and is not measured here: the server's times are of that very card."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time

WORKER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "attnbench_worker.py")
SMI = ["nvidia-smi", "--query-gpu=index,name,uuid,memory.used,memory.total", "--format=csv,noheader,nounits"]
BUSY_MIB = 500        # a card with more in use has another program on it: its times would be of both
#: a layer = its parts, each as often as the layer runs it. The keys are the ones formhp_pf2b_stages.attnbench_rows reads: "std" with the server's own settings for the rows kernel, "ovr" with the one that
#: spills no register (the faster of the two counts), "qsa0" the first piece of a prompt, which has no prefix
QSA = [("gemm.qkv", 1), ("gemm.idx_proj", 1), ("gemm.o_proj", 1)]
LAYERS = {
    "qsa_std": QSA + [("idx.select", 1), ("qsa.rows.std", 1)],
    "qsa_ovr": QSA + [("idx.select", 1), ("qsa.rows.ovr", 1)],
    "qsa0_std": QSA + [("idx.select0", 1), ("qsa.prefill.std", 1)],
    "gdn": [("gemm.gdn_qkvz", 1), ("gemm.gdn_ba", 1), ("gdn.conv", 1), ("gdn.gating", 1), ("gdn.chunk", 1), ("gdn.norm", 1), ("gemm.gdn_out", 1)],
    "dense": [("dense.hc_attn", 1), ("dense.hc_mlp", 1), ("dense.shared", 1), ("dense.router", 1)],
}
TOTALS = {"tot_qsa_std": "qsa_std", "tot_qsa_ovr": "qsa_ovr", "tot_gdn": "gdn"}      # a whole layer = the attention half and the dense half


class Refused(Exception):
    """Nothing was started, the text says why."""


def say(msg: str) -> None:
    print(f"ATTNBENCH {time.strftime('%H:%M:%SZ', time.gmtime())} {msg}", flush=True)


def model_word(name: str) -> str:
    """'NVIDIA GeForce RTX 4090' -> '4090', 'NVIDIA RTX A6000' -> 'a6000'; a name without one is 'card'."""
    for word in reversed(re.split(r"[^A-Za-z0-9]+", name)):
        if any(c.isdigit() for c in word) and (any(c.isalpha() for c in word) or len(word) >= 3):
            return word.lower()
    return "card"


def cards(text: str, spec: str = "all", names: str = "") -> list:
    """The cards of nvidia-smi's answer that ``spec`` asks for ('all', or models and names: '4090,3090a'), under the names ``names`` gives them."""
    found = []
    for row in text.splitlines():
        f = [x.strip() for x in row.split(",")]
        if len(f) == 5 and f[0].isdigit():
            found.append({"index": int(f[0]), "name": f[1], "uuid": f[2], "used_mib": int(float(f[3])), "total_mib": int(float(f[4])), "kind": model_word(f[1])})
    for c in found:
        same = [o["index"] for o in found if o["kind"] == c["kind"]]
        c["label"] = c["kind"] + ("abcdefgh"[same.index(c["index"])] if len(same) > 1 or c["kind"] == "3080" else "")      # the start commands call a 3080 "3080a" even if it is the only one
    want = {w.strip().lower() for w in spec.split(",") if w.strip()}
    take = [c for c in found if want & {"all", c["kind"], c["label"]}]
    if not take:
        raise Refused(f"--cards {spec}: none of them is here, there are {', '.join(c['label'] for c in found) or 'none'}")
    new = dict(p.split("=", 1) for p in names.replace(" ", "").split(",") if "=" in p)
    after = [new.get(c["label"], c["label"]) for c in take]
    if set(new) - {c["label"] for c in take} or len(set(after)) < len(after) or not all(after):
        raise Refused(f"--names {names}: a card that is not measured, an empty name or one name twice (the cards are {', '.join(c['label'] for c in take)})")
    for c, label in zip(take, after):
        c["label"] = label
    return take


def compose(worker: dict) -> dict:
    """{layer: {width: ms}} out of the parts of one card; None where a part has no time."""
    ms = {(r["part"], int(r["width"])): float(r["ms_med"]) for r in worker.get("results", [])}
    widths = [int(w) for w in worker.get("params", {}).get("widths", [])]
    total = lambda parts, t: None if any((p, t) not in ms for p, _n in parts) else sum(ms[p, t] * n for p, n in parts)      # noqa: E731
    out = {key: {t: total(parts, t) for t in widths} for key, parts in LAYERS.items()}
    out.update({key: {t: None if None in (out[half][t], out["dense"][t]) else out[half][t] + out["dense"][t] for t in widths} for key, half in TOTALS.items()})
    return out


def measure(card: dict, a, folder: str) -> dict:
    """One card, in a process of its own that sees no other."""
    raw = os.path.join(folder, card["label"] + ".json")
    cmd = [sys.executable, WORKER, "--label", card["label"], "--out", raw, "--widths", a.widths, "--prefix", str(a.prefix), "--budget-s", str(a.budget_s), "--model", a.model]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=card["uuid"], PYTHONUNBUFFERED="1")
    try:
        rc = subprocess.run(cmd, env=env, timeout=a.budget_s + 180).returncode
    except subprocess.TimeoutExpired:
        rc = f"none, it was ended after {a.budget_s + 180:.0f} s"
    try:
        with open(raw) as fh:
            got = json.load(fh)
    except (OSError, ValueError):
        got = {"results": [], "params": {}, "errors": {"the measurement": f"left no result, exit code {rc}: its last lines above say why"}}
    return dict(got, label=card["label"], card={k: card[k] for k in ("name", "uuid", "total_mib")})


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m flliper.srt.pdflip.tools.attnbench", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="the file for the server (JSON)")
    ap.add_argument("--model", default="", help="the checkpoint of Qwen3.8-Flash-Next; without it weights of the same shapes are made up, the times are the same")
    ap.add_argument("--cards", default="all", help="which cards: models or names, separated by commas (default: %(default)s)")
    ap.add_argument("--names", default="", help="the names of the start command, 4090=hostx,3090a=cudaa")
    ap.add_argument("--widths", default="2048,4096,8192,16384", help="tokens of a pass (default: %(default)s)")
    ap.add_argument("--prefix", type=int, default=32768, help="tokens in front of the pass (default: %(default)s)")
    ap.add_argument("--budget-s", type=float, default=420.0, help="seconds a card; what is left then is named and skipped (default: %(default)s)")
    ap.add_argument("--dry-run", action="store_true", help="say which cards would be measured, start nothing")
    a = ap.parse_args(argv)
    try:
        try:
            take = cards(subprocess.run(SMI, capture_output=True, text=True, check=True, timeout=60).stdout, a.cards, a.names)
        except (OSError, subprocess.SubprocessError) as exc:
            raise Refused(f"nvidia-smi does not answer: {exc}") from exc
        busy = [f"{c['label']} has {c['used_mib']} MiB in use" for c in take if c["used_mib"] > BUSY_MIB]
        if busy:
            raise Refused("; ".join(busy) + ": end the program there first, the times would be of both")
        if a.model and not os.path.isfile(os.path.join(a.model, "config.json")):
            raise Refused(f"--model {a.model}: there is no config.json in it")
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    except Refused as exc:
        say(f"nothing measured: {exc}")
        return 3
    say(", ".join(f"{c['label']} = {c['name']}, {c['total_mib']} MiB" for c in take))
    if a.dry_run:
        return 0
    with tempfile.TemporaryDirectory(prefix="attnbench_") as folder:
        workers = [measure(c, a, folder) for c in take]                    # one after the other: two cards going to full load together have dropped off the bus
    doc = {"meta": {"date": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "prefix": a.prefix, "widths": a.widths}, "workers": workers, "layers": {w["label"]: compose(w) for w in workers}}
    with open(a.out + ".tmp", "w") as fh:
        json.dump(doc, fh, indent=1, sort_keys=True)
    os.replace(a.out + ".tmp", a.out)

    from flliper.srt.formhp_pf2b_stages import RATES_ENV, attnbench_rows

    rows = attnbench_rows(doc)                                             # what the server will read out of it
    fmt = lambda pairs: "  ".join(f"{w}: {v:.1f}" for w, v in pairs)       # noqa: E731
    for w in workers:
        r = rows.get(w["label"])
        if r:
            say(f"{w['label']}: ms a layer by tokens of a pass, linear attention {fmt(r['gdn'])} | full attention {fmt(r['qsa0'])}, and {r['qsa_per_1k']:.2f} more for every 1000 tokens in front")
        else:
            why = {**w.get("errors", {}), **w.get("skipped", {})}
            say(f"{w['label']}: NOT ENOUGH for the server. " + ("; ".join(f"{k}: {v}" for k, v in sorted(why.items())[:6]) or "a part is missing"))
    say(f"{a.out} is written. The server reads it with {RATES_ENV}=<this file, where its container sees it>")
    return 0 if len(rows) == len(workers) else 4


if __name__ == "__main__":
    sys.exit(main())
