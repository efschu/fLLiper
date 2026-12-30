# SPDX-License-Identifier: Apache-2.0
"""FORMHP-MTP-DVOCAB builder (nemochonk-1219 d1): the draft vocabulary of an MTP drafter whose model ships no Basalt section.

WHY. ``formhp_mtp_draft_vocab`` lets the drafter's head read only a token subset; the list it knew was Basalt's ``draft_vocab.bin`` of
Qwen3.8-Flash-Next (106 299 of 248 320 ids, shipped as a file -- Basalt has no generator for it, tools/convert/model_sections.py
``draft_vocab_bytes`` only validates one). A model with another tokenizer (Mistral's Tekken, 262 144 ids) had no list: ``FORMHP-MTP-DVOCAB
OFF: ... draft_vocab.bin is missing`` and four full head reads a round (262 144 x 3072 BF16 = 1.5 GiB each).

HOW (the method of sglang's FR-Spec ``--speculative-token-map``, thunlp/FR-Spec: the frequency ranks of a corpus). Token counts of text
like the server's users write and read, taken with the MODEL'S OWN tokenizer; the list = the control ids + the byte ids + every id counted at
least ``min_count`` times. A token outside the list can never be DRAFTED -- the target still verifies every token with its full head, so
the output is exact and a miss costs the accepted length of that one round. The price / gain pair is therefore measurable before a boot:
``coverage`` = the share of HELD-OUT generated tokens inside the list (files that were not counted), ``size`` = the head rows read.

Counts come as an ``.npz`` with int64 arrays ``train_out`` / ``train_in`` / ``held_out`` / ``held_in`` of vocabulary length (out = text a
model generated, in = text it read; a corpus reader writes it) or are taken here from plain text files (``--text``; every 10th file by
name is held out). The file written is Basalt's format (little-endian int32 ids, ascending) + a JSON beside it that names the tokenizer
(file sha256), the rule and the measured coverage -- ``formhp_mtp_draft_vocab`` refuses a list whose tokenizer is not the model's.

BOTH LISTS THAT SHIP are counted from the same PUBLIC texts and this repository's sources. Mistral's (tekken_v15_262144.bin):

  python -m flliper.srt.speculative.formhp_mtp_draft_vocab_build --tekken <tekken.json> --count counts.npz --sources sources.json
  python -m flliper.srt.speculative.formhp_mtp_draft_vocab_build --tekken <tekken.json> --counts counts.npz --sources counts.npz.json --min-count <n> --pad 64 --out tekken_v15_262144.bin

THE QWEN'S LIST (v100-1224, qwen38_next_248320.bin). Basalt's list of that model holds 39 thousand of its 128 thousand ASCII tokens and 66 thousand of other scripts: 27 % of the tokens of a German story it
wrote and 4 % of our code are not in it. Ours is counted from PUBLIC texts and this repository's sources, with the model's own tokenizer (a Hugging Face byte-level BPE file, :class:`HfBpe`); which texts, under
which licence, with which sha256 stands in the list's json (``sources``), the texts themselves are nowhere kept. Tokens of other scripts (Chinese, Cyrillic, Arabic ..) are left out on purpose: whoever writes
in one gets the whole head (formhp_draft_vocab). Two calls make it:

  python -m flliper.srt.speculative.formhp_mtp_draft_vocab_build --hf <tokenizer.json> --vocab 248320 --count counts.npz --sources sources.json     (reads the files the sources name, writes the counts)
  python -m flliper.srt.speculative.formhp_mtp_draft_vocab_build --hf <tokenizer.json> --vocab 248320 --counts counts.npz --sources sources.json --min-count 10 --pad 64 --out qwen38_next_248320.bin

``sources.json``: [{"name", "url", "licence", "files": [paths], "field": a parquet column (default "text"), "where": {column: value}, "max_chars": n}, ..]; a json / jsonl file counts every string in a record, a
folder every source file below it. Every tenth document (by the hash of its beginning; of a folder's file: of its name) is held out.
Fremdprojekte: FR-Spec (the method), mistral_common (the Tekken construction :class:`Tekken` repeats with tiktoken alone: token_bytes ->
rank under the file's split pattern, id = rank + control ids), Basalt (the file format).
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np

DEFAULT_MIN_COUNT = 3


class Tekken:
    """Mistral's Tekken tokenizer file as mistral_common builds it (tokens/tokenizers/tekken.py): one tiktoken encoding over
    ``token_bytes -> rank`` with the file's pattern; a text token's id is its rank + the number of control ids."""

    def __init__(self, path: str):
        import tiktoken

        with open(path, encoding="utf-8") as f:
            t = json.load(f)
        cfg = t["config"]
        self.path = path
        self.version = str(cfg.get("version", "?"))
        self.n_control = int(cfg["default_num_special_tokens"])
        self.n_vocab = int(cfg["default_vocab_size"])
        vocab = t["vocab"][: self.n_vocab - self.n_control]
        ranks = {base64.b64decode(x["token_bytes"]): int(x["rank"]) for x in vocab}
        self.n_bytes = sum(1 for b in ranks if len(b) == 1)
        self.enc = tiktoken.Encoding(name="tekken", pat_str=cfg["pattern"], mergeable_ranks=ranks, special_tokens={})

    def encode(self, text: str) -> List[int]:
        return [i + self.n_control for i in self.enc.encode(text, allowed_special=set(), disallowed_special=())]

    def always(self) -> int:
        """The ids every list holds whatever the corpus says: the control ids (end of sequence, tool calls, think marks, ...) and the
        single-byte ids (any text can be drafted byte by byte)."""
        return self.n_control + self.n_bytes


    def always_ids(self) -> np.ndarray:
        return np.arange(self.always(), dtype=np.int64)

    def foreign(self) -> np.ndarray:
        return np.zeros(self.n_vocab, dtype=bool)


#: letters a list "without other scripts" keeps: by the beginning of their Unicode names
_OWN_LETTERS = ("LATIN", "GREEK", "MICRO", "MODIFIER", "DOUBLE-STRUCK", "SCRIPT", "MATHEMATICAL")


class HfBpe:
    """A Hugging Face ``tokenizer.json`` with a byte-level BPE (the Qwen's). ``n_vocab`` = rows of the model's head (more than the file has tokens: the rest is padding, nobody's)."""

    def __init__(self, path: str, n_vocab: int):
        import unicodedata

        from tokenizers import Tokenizer

        self.path, self.n_vocab = path, int(n_vocab)
        self.enc = Tokenizer.from_file(path)
        with open(path, encoding="utf-8") as f:
            self.version = str(json.load(f).get("version", "?"))
        shown = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))                 # GPT-2's alphabet of bytes: these stand for themselves, the others behind 255
        back = {chr(b): b for b in shown}
        back.update({chr(256 + i): b for i, b in enumerate(b for b in range(256) if b not in back.values())})
        self._always, self._foreign = set(self.enc.get_added_tokens_decoder()), np.zeros(self.n_vocab, dtype=bool)
        for t, i in self.enc.get_vocab(with_added_tokens=False).items():
            raw = bytes(back[c] for c in t)
            try:
                s = raw.decode("utf-8")
            except UnicodeDecodeError:                                                               # a piece of a character: any text can be drafted with them
                self._always.add(i)
                continue
            if len(raw) == 1:
                self._always.add(i)
            self._foreign[i] = any(ord(c) >= 128 and unicodedata.category(c)[0] == "L" and not unicodedata.name(c, "").startswith(_OWN_LETTERS) for c in s)

    def encode(self, text: str) -> List[int]:
        return self.enc.encode(text, add_special_tokens=False).ids

    def encode_many(self, texts: List[str]) -> List[List[int]]:
        return [e.ids for e in self.enc.encode_batch(texts, add_special_tokens=False)]

    def always_ids(self) -> np.ndarray:
        return np.array(sorted(self._always), dtype=np.int64)

    def foreign(self) -> np.ndarray:
        """[n_vocab] bool: the token holds a letter of another script (Chinese, Cyrillic, Arabic ..)."""
        return self._foreign


def sha256_of(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def build_ids(count: np.ndarray, always: Any, min_count: int = DEFAULT_MIN_COUNT, leave: Optional[np.ndarray] = None, pad: int = 1) -> np.ndarray:
    """ids ascending (int64): ``always`` (a number: ``0 .. always-1``, or ids) + every id with ``count >= min_count``, none of ``leave`` ([vocabulary] bool); filled up to a multiple of ``pad`` with the most
    counted of the others (a kernel that reads whole tiles of rows)."""
    c = np.asarray(count)
    keep = c >= max(1, int(min_count))
    if leave is not None:
        keep &= ~np.asarray(leave, dtype=bool)
    keep[np.arange(int(always)) if np.isscalar(always) else np.asarray(always, dtype=np.int64)] = True
    more = -int(keep.sum()) % max(1, int(pad))
    if more:
        rest = np.where(keep | (np.asarray(leave, dtype=bool) if leave is not None else False), -1.0, c.astype(np.float64))
        keep[np.argsort(-rest, kind="stable")[:more]] = True
    return np.nonzero(keep)[0].astype(np.int64)


def coverage(ids: np.ndarray, held: np.ndarray) -> float:
    """Share of the held-out token mass inside ``ids`` (1.0 for an empty held-out count)."""
    h = np.asarray(held, dtype=np.int64)
    tot = int(h.sum())
    if tot == 0:
        return 1.0
    return float(int(h[np.asarray(ids, dtype=np.int64)].sum()) / tot)


def count_text(tek: Tekken, files: Iterable[str]) -> Dict[str, np.ndarray]:
    """Plain text files as a corpus of generated text: ``train_out`` / ``held_out`` (every file whose name hashes into the first tenth
    is held out), the read side empty."""
    out = {k: np.zeros(tek.n_vocab, np.int64) for k in ("train_out", "train_in", "held_out", "held_in")}
    for p in files:
        held = hashlib.sha1(os.path.basename(p).encode()).digest()[0] < 26
        with open(p, encoding="utf-8", errors="replace") as f:
            ids = tek.encode(f.read())
        np.add.at(out["held_out" if held else "train_out"], np.asarray(ids, dtype=np.int64), 1)
    return out


SOURCE_SUFFIXES = ("py", "cu", "cuh", "cpp", "h", "hpp", "c", "sh", "js", "ts", "tsx", "html", "css", "rs", "go", "yml", "yaml", "toml", "json", "md", "sql")


def _strings(o: Any) -> Iterable[str]:
    if isinstance(o, str):
        yield o
    else:
        for v in o.values() if isinstance(o, dict) else o if isinstance(o, list) else ():
            yield from _strings(v)


def documents(source: Dict[str, Any]) -> Iterable[Tuple[str, str]]:
    """(what decides whether it is held out, text) of every document a source names."""
    left = float(source.get("max_chars") or "inf")
    for p in source["files"]:
        if os.path.isdir(p):
            for dp, _dn, fn in sorted(os.walk(p)):
                for f in sorted(fn):
                    q = os.path.join(dp, f)
                    if f.rsplit(".", 1)[-1] in SOURCE_SUFFIXES and os.path.getsize(q) < (200_000 if f.endswith(".json") else 4_000_000):
                        with open(q, encoding="utf-8", errors="replace") as h:
                            yield f, h.read()
            continue
        if p.endswith(".parquet"):
            import pyarrow.parquet as pq

            col, where = source.get("field", "text"), source.get("where") or {}
            rows = (r for b in pq.ParquetFile(p).iter_batches(batch_size=512, columns=[col, *where]) for r in b.to_pylist() if all(r[k] == v for k, v in where.items()))
            texts: Iterable[str] = (r[col] for r in rows if r[col])
        else:
            with open(p, encoding="utf-8", errors="replace") as h:
                recs = [json.loads(x) for x in h if x.strip()] if p.endswith("l") else json.load(h)
            texts = ("\n".join(_strings(r)) for r in recs)
        for t in texts:
            if left <= 0:
                return
            left -= len(t)
            yield t[:200], t[:200_000]


def count_sources(tok: Any, sources: List[Dict[str, Any]]) -> Tuple[Dict[str, np.ndarray], List[Dict[str, Any]]]:
    """The counts of :func:`build` (all of it counts as generated text) and the sources with what was read of each: documents, tokens, the files' sha256."""
    out = {k: np.zeros(tok.n_vocab, np.int64) for k in ("train_out", "train_in", "held_out", "held_in")}
    told = []
    for s in sources:
        n, before, batch = 0, sum(int(v.sum()) for v in out.values()), []

        def flush() -> None:
            for (key, _t), ids in zip(batch, tok.encode_many([t for _k, t in batch]) if hasattr(tok, "encode_many") else [tok.encode(t) for _k, t in batch]):
                held = hashlib.sha1(key.encode("utf-8", "replace")).digest()[0] < 26
                np.add.at(out["held_out" if held else "train_out"], np.asarray(ids, dtype=np.int64), 1)
            batch.clear()
        for d in documents(s):
            batch.append(d)
            n += 1
            if len(batch) >= 2000:
                flush()
        flush()
        told.append({k: v for k, v in s.items() if k != "files"} | {"documents": n, "tokens": sum(int(v.sum()) for v in out.values()) - before,
                                                                     "sha256": {os.path.basename(p): sha256_of(p) for p in s["files"] if os.path.isfile(p)}})
    return out, told


def build(tek: Any, counts: Dict[str, np.ndarray], min_count: int = DEFAULT_MIN_COUNT, in_weight: float = 1.0, pad: int = 1) -> Tuple[np.ndarray, Dict[str, Any]]:
    """The list + its measured facts. ``in_weight``: how much a READ token counts beside a generated one (1.0: a model quotes what it
    read -- file contents, tool results -- so read text is generated text one turn later)."""
    score = counts["train_out"].astype(np.float64) + float(in_weight) * counts["train_in"].astype(np.float64)
    tekken = isinstance(tek, Tekken)
    ids = build_ids(score, tek.always_ids(), min_count, None if tekken else tek.foreign(), pad)
    meta = {
        "tokenizer": f"tekken {tek.version}" if tekken else f"byte-level BPE {tek.version}", "tokenizer_file": os.path.basename(tek.path), "tokenizer_sha256": sha256_of(tek.path),
        "vocab": tek.n_vocab, "n_ids": int(ids.size), "share_of_vocab": round(float(ids.size) / tek.n_vocab, 4),
        "rule": (f"control ids + byte ids (0..{tek.always() - 1}) + every id counted >= {int(min_count)} times (generated + {in_weight:g} x read)" if tekken else
                 f"control ids + pieces of characters + every id without a letter of another script that was counted >= {int(min_count)} times"
                 ) + (f"; filled up to a multiple of {int(pad)}" if pad > 1 else ""),
        "min_count": int(min_count), "in_weight": float(in_weight),
        "tokens_counted": {k: int(v.sum()) for k, v in counts.items()},
        "coverage_held_out": round(coverage(ids, counts["held_out"]), 6),
        "coverage_held_in": round(coverage(ids, counts["held_in"]), 6),
        "miss_per_1000_generated": round(1000.0 * (1.0 - coverage(ids, counts["held_out"])), 3),
    }
    return ids, meta


def write(path: str, ids: np.ndarray, meta: Dict[str, Any]) -> Dict[str, Any]:
    """``path`` (int32 LE, ascending) + ``path``.json (the facts + the list's own sha256)."""
    np.asarray(ids, dtype="<i4").tofile(path)
    meta = dict(meta, list_sha256=sha256_of(path), file=os.path.basename(path))
    with open(path + ".json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1, sort_keys=True)
        f.write("\n")
    return meta


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--tekken", help="the model's tekken.json")
    ap.add_argument("--hf", help="or its tokenizer.json (byte-level BPE), with --vocab")
    ap.add_argument("--vocab", type=int, default=0, help="rows of the model's head (--hf)")
    ap.add_argument("--sources", help="a json list of texts: see the module's head")
    ap.add_argument("--count", help="count the sources into this .npz and write what was read back into <this>.json")
    ap.add_argument("--pad", type=int, default=1, help="ids in multiples of this")
    ap.add_argument("--counts", help="an .npz with train_out / train_in / held_out / held_in (int64, vocabulary length)")
    ap.add_argument("--text", nargs="*", help="plain text files counted as generated text (instead of --counts)")
    ap.add_argument("--min-count", type=int, default=DEFAULT_MIN_COUNT)
    ap.add_argument("--in-weight", type=float, default=1.0)
    ap.add_argument("--out", help="the list to write (<out> + <out>.json)")
    a = ap.parse_args(argv)
    if bool(a.tekken) == bool(a.hf) or (a.hf and a.vocab <= 0):
        ap.error("--tekken, or --hf with --vocab")
    if not a.out and not a.count:
        ap.error("--out, or --count")
    tek = Tekken(a.tekken) if a.tekken else HfBpe(a.hf, a.vocab)
    sources = None
    if a.sources:
        with open(a.sources, encoding="utf-8") as f:
            sources = json.load(f)
    if a.count:
        counts, told = count_sources(tek, sources or ap.error("--count needs --sources"))
        np.savez_compressed(a.count, **counts)
        with open(a.count + ".json", "w", encoding="utf-8") as f:
            json.dump(told, f, indent=1)
        print(json.dumps(told, indent=1))
        return 0
    if a.counts:
        z = np.load(a.counts)
        counts = {k: np.asarray(z[k], dtype=np.int64) for k in ("train_out", "train_in", "held_out", "held_in")}
    elif a.text:
        counts = count_text(tek, a.text)
    else:
        ap.error("--counts or --text")
    if any(v.size != tek.n_vocab for v in counts.values()):
        ap.error(f"the counts are not of this tokenizer (vocabulary {tek.n_vocab})")
    ids, meta = build(tek, counts, a.min_count, a.in_weight, a.pad)
    if sources is not None:
        meta["sources"] = [{k: v for k, v in s.items() if k != "files"} for s in sources]
    meta = write(a.out, ids, meta)
    print(json.dumps(meta, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
