#!/usr/bin/env python3
"""kld_a8_capture.py -- teacher-forced capture of the fixed A8i text set against ONE running NF D (D-only boot).

  kld_a8_capture.py --port P --textset kld_a8_textset_1008.json --out DIR/LABEL [--window 256] [--topk 64]
                    [--repeat 16] [--max-minutes 200]

Standard library only (runs on the hypervisor host as POST_PROBES of acc_nf_m1_donly.sh).

Per document (exactly L tokens) the windows of logprob_probe.py: request input_ids[:e] with logprob_start_len s,
return_logprob, top_logprobs_num K, temperature 0, max_new_tokens 1; window (s, e) scores tokens s+1..e-1 (the
prefix [0, s) comes from this arm's own radix cache), consecutive windows share one token, so tokens 1..L-1 are
scored exactly once. One request at a time (bs 1). Every returned token id is checked against the text set.

Binary output (array module, little endian), per scored position in (doc, pos) order:
  LABEL.lp.f32   logprob of the actual token (exact, full vocabulary)
  LABEL.tlp.f32  K top logprobs (sorted as returned)            LABEL.tid.i32  K top token ids
  LABEL.meta.jsonl  one line per window: doc, s, e, n, cached_tokens, prompt_tokens, wall_ms
  LABEL.done.json   summary (docs done, positions, errors, timing)
--repeat N: afterwards the first N documents again into LABEL_rep.* (A/A floor inside the boot).
A canary ramps the window on document 0 (8, 64, 128, W) before the set, written to LABEL_canary.meta.jsonl only.
"""
import argparse
import array
import json
import os
import sys
import time
import urllib.error
import urllib.request


def post(url, body, timeout):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def windows(n, w):
    out, s = [], 0
    while s < n - 1:
        e = min(s + w, n)
        out.append((s, e))
        s = e - 1
    return out


def request(base, ids, s, e, k, timeout):
    body = {"input_ids": [int(i) for i in ids[:e]], "sampling_params": {"temperature": 0, "max_new_tokens": 1},
            "return_logprob": True, "logprob_start_len": int(s), "top_logprobs_num": int(k)}
    t0 = time.time()
    out = post(base + "/generate", body, timeout)
    wall = (time.time() - t0) * 1000.0
    meta = out.get("meta_info") or {}
    itl = meta.get("input_token_logprobs") or []
    itp = meta.get("input_top_logprobs") or []
    if len(itl) != e - s or len(itp) != e - s:
        raise ValueError(f"window {s}..{e}: {len(itl)} token / {len(itp)} top entries, expected {e - s}")
    lp, tlp, tid = [], [], []
    for j in range(1, e - s):
        ent = itl[j]
        if ent is None or ent[0] is None or int(ent[1]) != int(ids[s + j]):
            raise ValueError(f"window {s}..{e}: position {s + j} entry {ent} vs id {ids[s + j]}")
        lp.append(float(ent[0]))
        row = [x for x in (itp[j] or []) if x is not None and x[0] is not None]
        if len(row) < k:
            raise ValueError(f"window {s}..{e}: position {s + j} has {len(row)} top entries < {k}")
        for x in row[:k]:
            tlp.append(float(x[0]))
            tid.append(int(x[1]))
    return lp, tlp, tid, {"cached_tokens": meta.get("cached_tokens"), "prompt_tokens": meta.get("prompt_tokens"),
                          "wall_ms": round(wall, 1)}


def run_set(base, docs, label, w, k, timeout, deadline, log):
    f_lp = open(label + ".lp.f32", "ab")
    f_tlp = open(label + ".tlp.f32", "ab")
    f_tid = open(label + ".tid.i32", "ab")
    f_meta = open(label + ".meta.jsonl", "a")
    done, npos, errors = 0, 0, []
    t_start = time.time()
    for d in docs:
        if time.time() > deadline:
            log(f"DEADLINE reached after {done} docs")
            break
        ids = d["ids"]
        buf_lp, buf_tlp, buf_tid, metas = array.array("f"), array.array("f"), array.array("i"), []
        try:
            for (s, e) in windows(len(ids), w):
                lp, tlp, tid, m = request(base, ids, s, e, k, timeout)
                buf_lp.extend(lp)
                buf_tlp.extend(tlp)
                buf_tid.extend(tid)
                m.update({"doc": d["doc"], "s": s, "e": e, "n": len(lp)})
                metas.append(m)
        except Exception as ex:  # one document lost, named, never folded in partially
            errors.append({"doc": d["doc"], "error": f"{type(ex).__name__}: {ex}"[:300]})
            log(f"doc {d['doc']} FAILED: {errors[-1]['error']}")
            if len(errors) >= 3 and done == 0:
                log("3 failures before any document -> abort")
                break
            continue
        assert len(buf_lp) == len(ids) - 1
        buf_lp.tofile(f_lp)
        buf_tlp.tofile(f_tlp)
        buf_tid.tofile(f_tid)
        for m in metas:
            f_meta.write(json.dumps(m) + "\n")
        for f in (f_lp, f_tlp, f_tid, f_meta):
            f.flush()
        done += 1
        npos += len(buf_lp)
        if done % 5 == 0 or done == 1:
            el = time.time() - t_start
            c0 = metas[0]["cached_tokens"]
            cl = metas[-1]["cached_tokens"]
            log(f"{label}: {done}/{len(docs)} docs, {npos} positions, {el/60:.1f} min, {el/done:.1f} s/doc, "
                f"cached first/last window {c0}/{cl}, wall last {metas[-1]['wall_ms']} ms")
    for f in (f_lp, f_tlp, f_tid, f_meta):
        f.close()
    return {"docs_done": done, "positions": npos, "errors": errors, "minutes": round((time.time() - t_start) / 60, 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--textset", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--window", type=int, default=256)
    ap.add_argument("--topk", type=int, default=64)
    ap.add_argument("--repeat", type=int, default=16)
    ap.add_argument("--docs", type=int, default=0, help="0 = all")
    ap.add_argument("--timeout", type=float, default=900)
    ap.add_argument("--max-minutes", type=float, default=200)
    a = ap.parse_args()
    base = f"http://{a.host}:{a.port}"
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    logf = open(a.out + ".log", "a")

    def log(msg):
        line = f"KLDA8 {time.strftime('%H:%M:%SZ', time.gmtime())} {msg}"
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    ts = json.load(open(a.textset))
    docs = ts["docs"][: a.docs] if a.docs else ts["docs"]
    log(f"start: {base}, textset {a.textset} set_sha256 {ts['set_sha256'][:16]} tokenizer {ts['tokenizer_sha256'][:12]}, "
        f"{len(docs)} docs x {ts['L']}, window {a.window}, topk {a.topk}, repeat {a.repeat}")
    try:
        log(f"models: {json.dumps(json.loads(urllib.request.urlopen(base + '/v1/models', timeout=30).read()))[:300]}")
    except Exception as ex:
        log(f"/v1/models failed: {ex}")
    # canary on document 0: growing windows, nothing kept but the meta line
    ids0 = ts["docs"][0]["ids"]
    with open(a.out + "_canary.meta.jsonl", "a") as fc:
        for w in sorted(v for v in {8, 64, 128, a.window} if v <= len(ids0)):
            try:
                lp, _, _, m = request(base, ids0, 0, w, a.topk, a.timeout)
                m.update({"window": w, "n": len(lp), "first_lp": lp[:3]})
                fc.write(json.dumps(m) + "\n")
                log(f"canary window {w}: ok, {m}")
            except Exception as ex:
                log(f"canary window {w} FAILED: {type(ex).__name__}: {ex}"[:400])
                print("KLDA8 ABORT canary", flush=True)
                sys.exit(3)
    deadline = time.time() + a.max_minutes * 60
    summ = {"textset_sha256": ts["set_sha256"], "window": a.window, "topk": a.topk, "L": ts["L"]}
    summ["main"] = run_set(base, docs, a.out, a.window, a.topk, a.timeout, deadline, log)
    if a.repeat > 0 and time.time() < deadline:
        summ["repeat"] = run_set(base, docs[: a.repeat], a.out + "_rep", a.window, a.topk, a.timeout, deadline, log)
    with open(a.out + ".done.json", "w") as f:
        json.dump(summ, f, indent=1)
    log(f"done: {json.dumps(summ)[:500]}")


if __name__ == "__main__":
    main()
