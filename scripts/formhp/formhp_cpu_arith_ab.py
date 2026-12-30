#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""formhp_cpu_arith_ab.py -- CPU-Stufe W4A16 gegen int8 (Q8_0) MESSEN, als Env-A/B ueber zwei Boots.

Die Arithmetik der CPU-Stufe (Tuer, Standby, Kaltwellen-Rueckfall, Prefill-CPU-Anteil) waehlt ``FLLIPER_FORMHP_CPU_ARITH``
(w4a16 | q8, Vorgabe w4a16). Je Arm EIN Boot mit derselben Image-Version, nur die Env unterscheidet sich:

  Arm A:  FORMB_EXTRA_ENV="FLLIPER_FORMHP_CPU_ARITH=w4a16"  boot_formb.sh ...
  Arm B:  FORMB_EXTRA_ENV="FLLIPER_FORMHP_CPU_ARITH=q8"     boot_formb.sh ...

Je Arm, nach dem Kohaerenz-Gate und auf einem Server OHNE Fremdlast:

  python3 scripts/formhp/formhp_cpu_arith_ab.py run --arm w4a16 --out
  python3 scripts/formhp/formhp_cpu_arith_ab.py run --arm q8    --out
  python3 scripts/formhp/formhp_cpu_arith_ab.py compare

``run`` misst:
  1. Arithmetik-Nachweis: die letzte ``FORMHP-CPU-W4A16``-Zeile im neuesten boot_*.D.log muss zum Arm passen (sonst Exit 3, nichts
     gemessen) -- ein Boot ohne die Env oder ein FAILED-Selbsttest wird nie als Arm gezaehlt.
  2. Zeit: dec1 (bs1) und dec6 (bs6) aus formb_bench.py (dieselben Prompts, 512 Token, ignore_eos); im Probenfenster der Median von
     FORMHP-GRAPHCLOCK rank=0 ``door_wait_ms`` (CPU-Tuer-Wartezeit je Runde), dazu span/host_tier/peer_wait/cpu_rtt und HOSTCLOCK
     wall_ms, Client-Decode tok/s und #running-req (Fremdlast-Anzeige). ``--reps`` Wiederholungen je Probe.
  3. KLD-Rohdaten, temperature 0, sequentiell (bs1):
     * decode: /v1/chat/completions mit logprobs, top_logprobs=20, max_tokens 192 ueber feste Prompts -- je Position die Top-20
       des ZIELMODELLS in der Decode-Runde (dort rechnet die CPU-Stufe die kalten Experten);
     * prefill: /generate teacher-forced (logprob_start_len=0, top_logprobs_num=20, max_new_tokens=1) ueber dieselben Texte --
       Prefill-Pfad; ACHTUNG: unter q8 laeuft der Prefill-CPU-Anteil nicht, die Prefill-KLD misst also
        mit, nicht nur die Arithmetik. Getrennt ausgewiesen.
     ``--reps 2`` nimmt jede KLD-Probe zweimal -> Rauschboden innerhalb eines Arms (Lauf gegen Lauf, selbe Arithmetik).

``compare REF OTHER [...]`` (REF = erster Arm, ueblich w4a16 = die gewaehlte, hoehere Praezision; eine BF16-Referenz gibt es auf
dem Server nicht, daher Arm gegen Arm plus Rauschboden):
  * door_wait / span / host_tier / Client tok/s je bs mit Delta-%;
  * decode-KLD: je Prompt nur die Positionen mit GLEICHEM Kontext (bis einschliesslich der ersten abweichenden Position;
    greedy-Folgen laufen danach auseinander), KL(REF||OTHER) und KL(OTHER||REF) mean/p50/p99/max, Top-1-Gleichheit,
    mittlere gemeinsame Praefixlaenge der Greedy-Folgen;
  * prefill-KLD (teacher-forced, alle Positionen), gleiche Kennzahlen;
  * Rauschboden je Arm (rep0 gegen rep1), wenn aufgenommen.

KLD aus Top-20 (Naeherung, benannt): je Position die Token, die in BEIDEN Top-20 stehen, einzeln, alles Uebrige (auch Token, die nur
in einer der beiden Listen stehen) in EINEM Rest-Eimer (1 - Summe der gemeinsamen). Diese Vergroeberung kann KL nur senken
(Datenverarbeitungsungleichung): die Zahl ist eine UNTERE Schranke der echten KL, ohne erfundene Masse fuer fehlende Token, und fuer
beide Arme gleich gebaut.

Keine GPU, kein docker, kein Neustart: nur HTTP an den laufenden Server und Lesen des Boot-Logs. Der Boot je Arm ist Sache des
Fensterhalters (FORMB_EXTRA_ENV).
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import re
import statistics as st
import sys
import time
import urllib.request

BENCH_DIR = "/srv/flliper/gpu-arb/devtools"
EV = "/srv/flliper/docker-acceptance/nf-formb/evidence"
MARK = "FORMHP-CPU-W4A16"
TOPK = 20
ARMS = ("w4a16", "q8")
ENV_OF_ARM = {"w4a16": "FLLIPER_FORMHP_CPU_ARITH=w4a16", "q8": "FLLIPER_FORMHP_CPU_ARITH=q8"}
GC_KEYS = ("door_wait_ms", "span_ms", "host_tier_ms", "peer_wait_ms", "cpu_rtt_ms", "dense_ms")

# Feste Prompts (Code, Mathe, Fliesstext DE/EN, Fakten, Liste): nie aendern, sonst sind Laeufe verschiedener Tage nicht vergleichbar.
PROMPTS = [
    "Schreibe eine Python-Funktion, die die n-te Fibonacci-Zahl iterativ berechnet, mit Docstring und drei Tests.",
    "Erklaere in einem Absatz, warum der Himmel blau ist.",
    "What is 17 * 23? Show the steps of the multiplication.",
    "Translate into English: Der schnelle braune Fuchs springt ueber den faulen Hund, waehrend es draussen regnet.",
    "List the first ten prime numbers and explain how you checked each one.",
    "Write a short story (about 150 words) about a lighthouse keeper who finds a message in a bottle.",
    "Gegeben ist die Gleichung 3x + 7 = 22. Loese sie Schritt fuer Schritt.",
    "Implement binary search in C. Handle the empty array and return -1 when the value is missing.",
    "Summarize the causes of the French Revolution in five bullet points.",
    "Was ist der Unterschied zwischen TCP und UDP? Antworte praezise und mit einem Beispiel je Protokoll.",
    "Write a SQL query that returns the three customers with the highest total order value from tables customers and orders.",
    "Beschreibe den Wasserkreislauf der Erde fuer ein zehnjaehriges Kind.",
    "Prove that the square root of 2 is irrational.",
    "Write a haiku about autumn, then explain its syllable structure.",
    "Erstelle eine Bash-Zeile, die alle .log-Dateien in einem Verzeichnis zaehlt, die das Wort ERROR enthalten.",
    "Explain what a hash map is and give the average and worst-case lookup complexity.",
]


# ------------------------------------------------------------------------------------------------------------- Arithmetik-Nachweis
def arith_from_line(line: str):
    """Die Arithmetik, die eine FORMHP-CPU-W4A16-Zeile belegt: 'w4a16', 'q8' oder None (FAILED / unbekannt)."""
    if MARK not in line:
        return None
    if "BY EXPLICIT CHOICE" in line or re.search(re.escape(MARK) + r" off \(FLLIPER_FORMHP_CPU_W4A16=0", line):
        return "q8"
    if "selftest=PASSED" in line:
        return "w4a16"
    return None  # selftest=FAILED (alte Images: stiller Q8-Rueckfall, neue: Stopp) -- nie als Arm zaehlen


def arith_from_log(path: str):
    """(arith, line) aus der LETZTEN Marker-Zeile des Logs (TP0 bevorzugt)."""
    last = last_tp0 = None
    with open(path, "rb") as fh:
        for raw in fh:
            if MARK.encode() not in raw:
                continue
            line = raw.decode("utf-8", "ignore").rstrip("\n")
            last = line
            if "TP0]" in line:
                last_tp0 = line
    line = last_tp0 or last
    return (arith_from_line(line) if line else None), line


def newest_log():
    c = glob.glob(EV + "/boot_*.D.log")
    return max(c, key=os.path.getmtime) if c else None


# ------------------------------------------------------------------------------------------------------------------------ KLD
def _lse(vals):
    m = max(vals)
    return m + math.log(sum(math.exp(v - m) for v in vals))


def topk_dict(pairs):
    """[(key, logprob), ...] -> {key: logprob}; doppelte Schluessel (gleicher Token-Text) per logsumexp zusammengelegt."""
    d = {}
    for k, lp in pairs:
        if lp is None:
            continue
        lp = float(lp)
        d[k] = _lse([d[k], lp]) if k in d else lp
    return d


def kl_topk(p: dict, q: dict) -> float:
    """KL(P||Q) in nats aus Top-K-Woerterbuechern {token: logprob}, vergroebert (siehe Kopf): jedes Token aus BEIDEN Top-K einzeln,
    alles Uebrige in einem Eimer (1 - Summe der gemeinsamen). Vergroeberung kann KL nur senken (Datenverarbeitungsungleichung):
    eine untere Schranke, ohne erfundene Masse fuer fehlende Token."""
    if not p or not q:
        return float("nan")
    eps = 1e-12
    kl = p_in = q_in = 0.0
    for k, lp in p.items():
        if k not in q:
            continue
        pi = math.exp(lp)
        p_in += pi
        q_in += math.exp(q[k])
        kl += pi * (lp - q[k])
    p_rest = max(0.0, 1.0 - p_in)
    q_rest = max(eps, 1.0 - q_in)
    if p_rest > eps:
        kl += p_rest * (math.log(p_rest) - math.log(q_rest))
    return max(0.0, kl)


def top1(d: dict):
    return max(d.items(), key=lambda kv: kv[1])[0] if d else None


def common_prefix(a, b) -> int:
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def stats(vals):
    v = sorted(x for x in vals if x == x)
    if not v:
        return dict(n=0)
    q = lambda f: v[min(len(v) - 1, int(round(f * (len(v) - 1))))]  # noqa: E731
    return dict(n=len(v), mean=sum(v) / len(v), p50=q(0.5), p99=q(0.99), max=v[-1])


def compare_decode(ref: list, oth: list):
    """Je Prompt: Positionen gleichen Kontexts = 0..d (d = erste abweichende Greedy-Position, einschliesslich; ohne Abweichung
    alle gemeinsamen). Liefert KL in beide Richtungen, Top-1-Gleichheit, gemeinsame Praefixlaengen."""
    fw, bw, t1, pref, npos = [], [], [], [], 0
    for r, o in zip(ref, oth):
        if r.get("err") or o.get("err"):
            continue
        rt, ot = r["tokens"], o["tokens"]
        d = common_prefix(rt, ot)
        pref.append(d)
        last = min(len(r["top"]), len(o["top"]), d + 1)
        for i in range(last):
            p, q = r["top"][i], o["top"][i]
            if not p or not q:
                continue
            fw.append(kl_topk(p, q))
            bw.append(kl_topk(q, p))
            t1.append(1.0 if top1(p) == top1(q) else 0.0)
            npos += 1
    return dict(kl_ref_oth=stats(fw), kl_oth_ref=stats(bw), top1_agree=(sum(t1) / len(t1)) if t1 else None, positions=npos,
                greedy_prefix_mean=(sum(pref) / len(pref)) if pref else None,
                greedy_identical=sum(1 for r, o in zip(ref, oth) if not r.get("err") and not o.get("err") and r["tokens"] == o["tokens"]),
                prompts=len(pref))


def compare_prefill(ref: list, oth: list):
    fw, bw, t1 = [], [], []
    for r, o in zip(ref, oth):
        if r.get("err") or o.get("err") or r.get("ids") != o.get("ids"):
            continue
        for p, q in zip(r["top"], o["top"]):
            if not p or not q:
                continue
            fw.append(kl_topk(p, q))
            bw.append(kl_topk(q, p))
            t1.append(1.0 if top1(p) == top1(q) else 0.0)
    return dict(kl_ref_oth=stats(fw), kl_oth_ref=stats(bw), top1_agree=(sum(t1) / len(t1)) if t1 else None, positions=len(fw))


# ------------------------------------------------------------------------------------------------------------------------ HTTP
def post(base, path, body, timeout=900):
    r = urllib.request.Request(base + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(r, timeout=timeout) as resp:
        return json.loads(resp.read())


def get(base, path, timeout=10):
    with urllib.request.urlopen(base + path, timeout=timeout) as resp:
        return json.loads(resp.read())


def capture_decode(base, model, prompt, max_tokens):
    """Greedy-Folge + je Position Top-20 (Token-Text als Schluessel) aus /v1/chat/completions."""
    try:
        d = post(base, "/v1/chat/completions", {
            "model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens, "temperature": 0,
            "logprobs": True, "top_logprobs": TOPK, "stream": False})
        content = (d["choices"][0].get("logprobs") or {}).get("content") or []
        if not content:
            return dict(err="server returned no decode logprobs (DFLASH/Form-B return_logprob path off?)")
        toks = [c["token"] for c in content]
        top = [topk_dict([(t["token"], t["logprob"]) for t in (c.get("top_logprobs") or [])]) for c in content]
        return dict(tokens=toks, top=top)
    except Exception as e:  # noqa: BLE001 -- benannt in der Ausgabe
        return dict(err=repr(e))


def capture_prefill(base, text):
    """Teacher-forced Top-20 je Eingabeposition aus /generate (Token-Id als Schluessel)."""
    try:
        d = post(base, "/generate", {"text": text, "sampling_params": {"max_new_tokens": 1, "temperature": 0},
                                     "return_logprob": True, "logprob_start_len": 0, "top_logprobs_num": TOPK,
                                     "return_text_in_logprobs": False})
        d = d[0] if isinstance(d, list) else d
        mi = d["meta_info"]
        ids = [int(x[1]) for x in (mi.get("input_token_logprobs") or [])]
        top = [topk_dict([(str(int(t[1])), t[0]) for t in (row or [])]) for row in (mi.get("input_top_logprobs") or [])]
        if not top:
            return dict(err="server returned no input_top_logprobs")
        return dict(ids=ids, top=top)
    except Exception as e:  # noqa: BLE001
        return dict(err=repr(e))


def timing_probe(fb, base, model, logp, kind, tokens, bs, lag):
    res = {}
    t0 = time.time()
    if kind == "dec1":
        fb.stream_req(base, model, fb.DEC_PROMPT.format(nonce=fb.nonce()), tokens, res, "r0")
    else:
        import threading
        ths = [threading.Thread(target=fb.stream_req, args=(base, model, fb.DEC_PROMPT.format(nonce=fb.nonce()) + f" (Variante {i})",
                                                             tokens, res, f"r{i}")) for i in range(bs)]
        [t.start() for t in ths]
        [t.join() for t in ths]
    t1 = time.time()
    time.sleep(lag)
    w = fb.read_window(logp, t0 - 2, t1 + lag + 2)
    gc = {k: fb.med([g.get(k) for g in w["gc"]]) for k in GC_KEYS}
    hc = [h for pw, h in w["hc"] if pw == 0] or [h for pw, h in w["hc"]]
    rs = [r for r in res.values() if not r.get("err")]
    run = [d[0] for d in w["dec"]]
    tot = None
    if rs:
        tf = min(r["tfirst"] for r in rs if r.get("tfirst"))
        tl = max(r["t1"] for r in rs)
        tot = sum(r["completion"] - 1 for r in rs) / (tl - tf) if tl > tf else None
    return dict(gc=gc, gc_n=len(w["gc"]), hc_wall_ms=fb.med([h.get("wall_ms") for h in hc]), hc_n=len(hc),
                accept_len=fb.med([d[1] for d in w["dec"]]), running_med=fb.med(run), running_max=max(run) if run else None,
                client_tok_s=tot, errors=[r["err"] for r in res.values() if r.get("err")], t0=t0, t1=t1)


def cmd_run(a):
    base = a.url.rstrip("/")
    logp = a.log or newest_log()
    if not logp or not os.path.exists(logp):
        print("FEHLER: kein boot_*.D.log gefunden", file=sys.stderr)
        return 2
    arith, line = arith_from_log(logp)
    print(f"log={logp}\n{MARK}: {line}")
    if arith != a.arm and not a.force:
        print(f"FEHLER: Server rechnet laut Log {arith!r}, Arm ist {a.arm!r} -- Boot mit FORMB_EXTRA_ENV=\"{ENV_OF_ARM[a.arm]}\" "
              f"wiederholen (FAILED-Selbsttest oder fehlende Env zaehlt nie als Arm). Nichts gemessen.", file=sys.stderr)
        return 3
    sys.path.insert(0, BENCH_DIR)
    import formb_bench as fb  # noqa: E402 -- Proben und Log-Fenster wie im Standard-Bench
    if not fb.health_ok(base):
        print(f"FEHLER: {base}/health nicht 200", file=sys.stderr)
        return 2
    model = get(base, "/v1/models")["data"][0]["id"]
    out = dict(arm=a.arm, arith_log=arith, arith_line=line, log=logp, url=base, model=model, ts=time.time(),
               tokens=a.tokens, bs=a.bs, reps=a.reps, timing={}, decode=[], prefill=[])
    for kind in ("dec1", "dec6"):
        out["timing"][kind] = []
        for rep in range(a.reps):
            r = timing_probe(fb, base, model, logp, kind, a.tokens, a.bs, a.log_lag)
            out["timing"][kind].append(r)
            print(f"[{kind} rep{rep}] door_wait={r['gc']['door_wait_ms']} span={r['gc']['span_ms']} host_tier={r['gc']['host_tier_ms']} "
                  f"(GRAPHCLOCK n={r['gc_n']}) tok/s={r['client_tok_s']} running med/max={r['running_med']}/{r['running_max']}"
                  + (f" FEHLER {r['errors'][0]}" if r["errors"] else ""), flush=True)
    if not a.no_kld:
        for rep in range(a.reps):
            dec = [capture_decode(base, model, p, a.kld_tokens) for p in PROMPTS]
            pre = [capture_prefill(base, p) for p in PROMPTS]
            out["decode"].append(dec)
            out["prefill"].append(pre)
            de = [x["err"] for x in dec if x.get("err")]
            pe = [x["err"] for x in pre if x.get("err")]
            print(f"[kld rep{rep}] decode {len(dec) - len(de)}/{len(dec)} ok, prefill {len(pre) - len(pe)}/{len(pre)} ok"
                  + (f"; decode-Fehler: {de[0]}" if de else "") + (f"; prefill-Fehler: {pe[0]}" if pe else ""), flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as fh:
        json.dump(out, fh)
    print(f"geschrieben: {a.out}")
    return 0


# ------------------------------------------------------------------------------------------------------------------------ compare
def _f(x, nd=2):
    return "-" if x is None or x != x else f"{x:.{nd}f}"


def _med_rep(reps, key):
    v = [r["gc"].get(key) if key in GC_KEYS else r.get(key) for r in reps]
    v = [x for x in v if x is not None]
    return st.median(v) if v else None


def _pct(a, b):
    return None if (a in (None, 0) or b is None) else (b - a) / a * 100.0


def _kl_line(name, c):
    f, b = c["kl_ref_oth"], c["kl_oth_ref"]
    if not f.get("n"):
        return f"| {name} | 0 | - | - | - | - | - | - |"
    return (f"| {name} | {c['positions']} | {f['mean']:.2e} | {f['p50']:.2e} | {f['p99']:.2e} | {f['max']:.2e} | "
            f"{b['mean']:.2e} | {_f(c['top1_agree'] * 100 if c['top1_agree'] is not None else None, 2)} % |")


def compare_runs(runs):
    """Textbericht (Liste von Zeilen) fuer runs[0] = REF gegen jeden weiteren Lauf."""
    ref = runs[0]
    L = [f"REF = {ref['arm']} (Log: {ref.get('arith_log')}, {os.path.basename(ref.get('log') or '')})"]
    for o in runs[1:]:
        L.append(f"\n== {ref['arm']} (REF) gegen {o['arm']} ({os.path.basename(o.get('log') or '')}) ==")
        L.append("| bs | Groesse | REF | OTHER | Delta % |")
        L.append("|---|---|---|---|---|")
        for kind in ("dec1", "dec6"):
            for key in ("door_wait_ms", "span_ms", "host_tier_ms", "peer_wait_ms", "hc_wall_ms", "client_tok_s", "running_max"):
                x = _med_rep(ref["timing"].get(kind, []), key)
                y = _med_rep(o["timing"].get(kind, []), key)
                L.append(f"| {kind} | {key} | {_f(x)} | {_f(y)} | {_f(_pct(x, y), 1)} |")
        fremd = [k for r in (ref, o) for k in ("dec1",) for t in r["timing"].get(k, []) if (t.get("running_max") or 1) > 1]
        if fremd:
            L.append("WARNUNG: dec1 sah #running-req > 1 (Fremdlast) -- Zeitwerte nicht rein bs1")
        L.append("\nKLD in nats aus Top-20 (gemeinsame Token + Rest-Eimer = untere Schranke), Spalten KL(REF||OTHER) ausser 'KL rueck' = KL(OTHER||REF):")
        L.append("| Pfad | Positionen | KL mean | KL p50 | KL p99 | KL max | KL rueck mean | Top-1 gleich |")
        L.append("|---|---|---|---|---|---|---|---|")
        if ref["decode"] and o["decode"]:
            c = compare_decode(ref["decode"][0], o["decode"][0])
            L.append(_kl_line("decode (gleicher Kontext)", c))
            dec_info = (f"decode: Greedy-Folgen identisch {c['greedy_identical']}/{c['prompts']}, gemeinsamer Praefix mean "
                        f"{_f(c['greedy_prefix_mean'], 1)} Token")
        else:
            dec_info = "decode: keine Daten"
        if ref["prefill"] and o["prefill"]:
            L.append(_kl_line("prefill teacher-forced (*)", compare_prefill(ref["prefill"][0], o["prefill"][0])))
        for r in (ref, o):
            if len(r["decode"]) > 1:
                L.append(_kl_line(f"Rauschboden decode {r['arm']} rep0/rep1", compare_decode(r["decode"][0], r["decode"][1])))
            if len(r["prefill"]) > 1:
                L.append(_kl_line(f"Rauschboden prefill {r['arm']} rep0/rep1", compare_prefill(r["prefill"][0], r["prefill"][1])))
        L.append(dec_info)
        L.append("(*) prefill: unter q8 laeuft der Prefill-CPU-Anteil nicht -- die Prefill-KLD misst PFHYB an/aus mit.")
    return L


def cmd_compare(a):
    runs = [json.load(open(p)) for p in a.files]
    if len(runs) < 2:
        print("compare braucht mindestens zwei Lauf-Dateien", file=sys.stderr)
        return 2
    print("\n".join(compare_runs(runs)))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("run", help="einen Arm am laufenden Server messen")
    r.add_argument("--arm", required=True, choices=ARMS)
    r.add_argument("--out", required=True)
    r.add_argument("--url", default="http://127.0.0.1:30030")
    r.add_argument("--log", default=None, help="boot_*.D.log (Vorgabe: neuestes)")
    r.add_argument("--tokens", type=int, default=512)
    r.add_argument("--bs", type=int, default=6)
    r.add_argument("--reps", type=int, default=2, help="Wiederholungen je Probe (2 = Rauschboden je Arm)")
    r.add_argument("--kld-tokens", type=int, default=192)
    r.add_argument("--log-lag", type=float, default=8.0)
    r.add_argument("--no-kld", action="store_true")
    r.add_argument("--force", action="store_true", help="Arithmetik-Nachweis uebergehen (nur zum Testen des Skripts)")
    c = sp.add_parser("compare", help="REF gegen weitere Arme")
    c.add_argument("files", nargs="+")
    a = ap.parse_args(argv)
    return cmd_run(a) if a.cmd == "run" else cmd_compare(a)


if __name__ == "__main__":
    sys.exit(main())
