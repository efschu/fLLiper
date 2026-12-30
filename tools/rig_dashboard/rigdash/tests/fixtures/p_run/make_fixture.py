"""Builds the ring of this fixture: a P run of three chunks between two flips (D->P, P->D).

The tokens and the GPU times of the chunks are a server's, from its P log's lines "Prefill rank batch" (PP0..PP2); the instants are made up, and so are the ids and times in events.jsonl and state.json beside it.
The log has whole seconds only, so the flush instants are inferred: PP2's from the front's pp_last_start_ts (T0 + 6.759) and its gpu-ms 668.4 = T0 + 7.43, the others from the bubble_ms chain.
Run:  python3 make_fixture.py
"""
import gzip, io, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
T0 = 1694946310.0
# (stage, flush instant, new, cached, gpu_ms, bubble_ms) per chunk, from the P log (gpu-ms/bubble exact, flush inferred)
CHUNKS = {
    0: [(T0 + 7.45, 7903, 99328, 2642.1, 25023.2), (T0 + 11.30, 2294, 78848, 2021.4, 3082.7), (T0 + 13.42, 185, 49536, 1196.4, 1740.1)],
    1: [(T0 + 7.45, 7903, 99328, 1660.1, 25701.7), (T0 + 11.30, 2294, 78848, 935.5, 3464.8), (T0 + 13.42, 185, 49536, 514.1, 1897.9)],
    2: [(T0 + 7.43, 7903, 99328, 668.4, 26395.0), (T0 + 11.28, 2294, 78848, 222.1, 3633.8), (T0 + 13.42, 185, 49536, 44.6, 2098.2)],
}


def rec(stage, ts):
    done = [c for c in CHUNKS[stage] if c[0] <= ts]
    last = done[-1] if done else None
    return {"schema": "pdflip.rankstats/1", "ts": round(ts, 3), "group": "P", "tp_rank": 0, "pp_rank": stage,
            "prefill": {"chunks": 400 + len(done), "new_tokens": 1000000 + sum(c[1] for c in done),
                        "cached_tokens": 20000000 + sum(c[2] for c in done),
                        "gpu_ms": 800000.0 + sum(c[3] for c in done), "compute_ms": 800000.0 + sum(c[3] for c in done),
                        "bubble_ms": 20000000.0 + sum(c[4] for c in done),
                        "own_ms": 800000.0 + sum(c[3] for c in done), "own_n": 400 + len(done),
                        "last": ({"t": round(last[0], 3), "new": last[1], "gpu_ms": last[3], "own_ms": last[3]} if last else
                                 {"t": T0 - 40.0, "new": 3, "gpu_ms": 100.0, "own_ms": 100.0})},
            "decode": {"rounds": 0, "gpu_ms": 0.0, "tokens": 0, "running": None},
            "sched": {"full_token_usage": 0.2}}


def build():
    sys.path.insert(0, os.path.join(HERE, "..", "..", "..", ".."))
    from rigdash import ipcboot

    ring, t = [], T0 - 25.0 + 0.3
    while t <= T0 + 50.0:
        r = {"P.tp0pp%d" % st: ipcboot.compact(rec(st, t - 0.1)) for st in range(3)}
        r["D.tp0pp0"] = ipcboot.compact({"schema": "pdflip.rankstats/1", "ts": t - 0.1, "group": "D",
                                         "prefill": {"chunks": 900, "new_tokens": 400000, "cached_tokens": 9e7, "gpu_ms": 5e5,
                                                     "compute_ms": 5e5, "last": {"t": T0 - 30, "new": 1, "gpu_ms": 50.0}},
                                         "decode": {"rounds": 0, "gpu_ms": 0.0, "tokens": 0, "running": 0}})
        ring.append({"t": round(t, 4), "r": r, "front": {"awake": "D" if t < T0 + 1.6 else ("P" if t < T0 + 16.5 else "D")}})
        t += 1.0
    buf = io.BytesIO()
    with gzip.GzipFile(fileobj=buf, mode="wb", mtime=0, filename="") as fh:
        fh.write("".join(json.dumps(row) + "\n" for row in ring).encode())
    with open(os.path.join(HERE, "ring.jsonl.gz"), "wb") as fh:
        fh.write(buf.getvalue())


if __name__ == "__main__":
    build()
