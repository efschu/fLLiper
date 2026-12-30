#!/usr/bin/env python3
"""kld_a8_textset.py -- build the FIXED teacher-forcing text set of the A8i perplexity/KLD measurement.

ONE mixed set (no split by text kind in design or report): documents of exactly L tokens,
cut from the token ids of the INT4-abl-wxp tokenizer.json (the tokenizer the NF server runs; sha256 recorded), so
both arms receive identical input_ids and no text is re-tokenised at probe time.

Sources: text that did not exist before the model was trained and is private to this rig, hence not derivable
from the model's training or prompt data:
  * fork-authored Python of the Weg-2 runtime (python/flliper/srt/pdflip/*.py at the base commit, Sep/Oct 2026),
  * German/English operator prose (docs/*.md under $FLLIPER_RIG_ROOT/gpu-arb, Sep/Oct 2026).
Per file at most --per-file documents (diversity), the remainder below L tokens is dropped. Documents are drawn per
source pool with a fixed seed, the pools are mixed and the final order is shuffled with the same seed. The kind is
kept only as provenance metadata.

Output JSON: schema kld-a8-textset/1, tokenizer sha256, L, and per document: id, source path, token offset, sha256 of
the ids, ids.
"""
import argparse
import glob
import hashlib
import json
import os
import random

from tokenizers import Tokenizer


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--code-glob", required=True)
    ap.add_argument("--prose-glob", nargs="+", required=True)
    ap.add_argument("--exclude", nargs="*", default=[])
    ap.add_argument("--L", type=int, default=2048)
    ap.add_argument("--n-code", type=int, default=80)
    ap.add_argument("--n-prose", type=int, default=80)
    ap.add_argument("--per-file", type=int, default=3)
    ap.add_argument("--seed", type=int, default=1008)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    tok = Tokenizer.from_file(a.tokenizer)
    tsha = sha(open(a.tokenizer, "rb").read())
    rng = random.Random(a.seed)

    def pool(paths, kind):
        docs = []
        for p in sorted(paths):
            if any(x in p for x in a.exclude):
                continue
            try:
                text = open(p, encoding="utf-8").read()
            except (UnicodeDecodeError, OSError):
                continue
            ids = tok.encode(text, add_special_tokens=False).ids
            n = min(len(ids) // a.L, a.per_file)
            for j in range(n):
                docs.append({"kind": kind, "source": p, "offset": j * a.L, "ids": ids[j * a.L:(j + 1) * a.L]})
        return docs

    code = pool(glob.glob(a.code_glob), "code")
    prose = pool([p for g in a.prose_glob for p in glob.glob(g)], "prose")
    print(f"pool: code {len(code)} docs, prose {len(prose)} docs")
    rng.shuffle(code)
    rng.shuffle(prose)
    docs = code[: a.n_code] + prose[: a.n_prose]
    rng.shuffle(docs)
    out = []
    for i, d in enumerate(docs):
        assert len(d["ids"]) == a.L
        out.append({"doc": i, "kind": d["kind"], "source": d["source"], "offset": d["offset"],
                    "ids_sha256": sha(json.dumps(d["ids"]).encode()), "ids": d["ids"]})
    blob = {"schema": "kld-a8-textset/1", "tokenizer": a.tokenizer, "tokenizer_sha256": tsha, "L": a.L, "seed": a.seed,
            "n_docs": len(out), "n_tokens": len(out) * a.L, "n_scored": len(out) * (a.L - 1), "docs": out}
    blob["set_sha256"] = sha(json.dumps([d["ids_sha256"] for d in out]).encode())
    with open(a.out, "w") as f:
        json.dump(blob, f)
    print(f"wrote {a.out}: {len(out)} docs x {a.L} = {len(out) * a.L} tokens, set sha256 {blob['set_sha256'][:16]}")


if __name__ == "__main__":
    main()
