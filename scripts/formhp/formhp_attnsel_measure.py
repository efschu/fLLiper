#!/usr/bin/env python3
"""formhp-attnsel-1029: measure one A/B arm of the attention phase switches against a RUNNING server (client only: it boots
nothing, takes no GPU window -- the arm is booted with boot_formb.sh and FORMB_EXTRA_ENV, see --print-arms).

Per arm it prints one machine-parsable line

    FORMHP-ATTNSEL arm=<name> prefill_tok_s=<v> (n=<runs>, <tokens> tokens, TTFT of a fresh prompt) decode_ms_round=<v>
        decode_tok_s=<v> accept=<v> (n=<rounds>) kld_pd_mean=<v> kld_pd_p99=<v> kld_pd_max=<v> top1_pd=<v> (n=<positions>)

and stores the teacher-forced top-k log-probs in ``--out`` (JSON), so ``--compare REF.json CAND.json`` gives the KLD of an arm
against the reference arm (the line's default):

    FORMHP-ATTNSEL-CMP ref=<arm> cand=<arm> kld_mean=<v> kld_p99=<v> kld_max=<v> top1=<v> n=<positions>

Instruments (each figure names its source):
  * prefill_tok_s: prompt tokens / time-to-first-token of a streamed request with max_new_tokens=1 and a random nonce at the
    front (no radix/HiCache hit). Client wall clock, so it includes the scheduler's admission (a few ms against seconds).
  * decode_ms_round: (last-token time - first-token time) / meta_info.spec_verify_ct of a greedy 512-token generation;
    decode_tok_s = generated tokens / the same span; accept = completion tokens / spec_verify_ct.
  * kld_pd (prefill vs decode, WITHIN the arm -- what the rule is about): the same positions' next-token
    distributions once from the decode path (output_top_logprobs of the greedy generation: target verify) and once from the
    prefill path (input_top_logprobs of prompt + generated tokens sent as one prompt). KLD(decode || prefill) over the top-k
    support of the decode side; a token missing from the prefill top-k gets the prefill side's smallest top-k logprob (an
    upper bound of its probability, so the KLD is a LOWER bound for that term). top1_pd = argmax agreement.

Arms (FORMB_EXTRA_ENV strings) -- one boot each, same image, same test order:
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
import urllib.request
from typing import Dict, List, Optional, Tuple

ARMS: Dict[str, str] = {
    "line": "",
    "prefill-rows": "FLLIPER_QSA_PREFILL_KERNEL=rows",
    "prefill-rows-ptx": "FLLIPER_QSA_PREFILL_KERNEL=rows FLLIPER_PDFLIP_QSA_FP8_DECODE=ptx",
    "prefill-xqa": "FLLIPER_QSA_PREFILL_KERNEL=xqa",
    "decode-rows": "FLLIPER_QSA_DECODE_KERNEL=rows",
    "same-decode": "FLLIPER_ATTN_SAME_KERNEL=decode",
    "same-prefill": "FLLIPER_ATTN_SAME_KERNEL=prefill",
    "same-prefill-ptx": "FLLIPER_ATTN_SAME_KERNEL=prefill FLLIPER_PDFLIP_QSA_FP8_DECODE=ptx",
    "topk-sorted": "FLLIPER_QSA_TOPK_SORTED=1",
    "indexer-decode": "FLLIPER_QSA_INDEXER_PREFILL_KERNEL=decode",
    "xqa-split4": "FLLIPER_QSA_XQA_NB_SUB_SEQ=4",
}

__doc__ += "".join(f"    {k:18s} FORMB_EXTRA_ENV=\"{v}\"\n" for k, v in ARMS.items())


def _post(url: str, payload: dict, timeout: float = 1800.0) -> dict:
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def _stream(url: str, payload: dict, timeout: float = 1800.0) -> Tuple[float, float, float, dict]:
    """(t_send, t_first, t_last, last meta_info) of a streamed /generate."""
    payload = dict(payload, stream=True)
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    first = last = None
    meta: dict = {}
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw in r:
            line = raw.decode().strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            now = time.perf_counter()
            if first is None:
                first = now
            last = now
            meta = json.loads(line[5:]).get("meta_info", meta)
    return t0, first or t0, last or t0, meta


def _tokenizer(path: str):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(path, trust_remote_code=True)


def _corpus_ids(tok, n: int, seed: int) -> List[int]:
    """n tokens of natural text: this repository's own Python sources, from a seeded offset."""
    import glob
    import os

    root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "python", "flliper", "srt")
    files = sorted(glob.glob(os.path.join(root, "**", "*.py"), recursive=True))
    rnd = random.Random(seed)
    rnd.shuffle(files)
    ids: List[int] = []
    for f in files:
        with open(f, encoding="utf-8", errors="replace") as fh:
            ids.extend(tok.encode(fh.read(), add_special_tokens=False))
        if len(ids) >= n:
            break
    return ids[:n]


def measure_prefill(url: str, tok, tokens: int, runs: int, seed: int) -> Tuple[float, int]:
    rates = []
    for i in range(runs):
        nonce = tok.encode(f"[{random.Random(seed * 1000 + i).random():.12f}] ", add_special_tokens=False)
        ids = nonce + _corpus_ids(tok, tokens - len(nonce), seed + i)
        t0, t1, _, _ = _stream(url, {"input_ids": ids, "sampling_params": {"max_new_tokens": 1, "temperature": 0}})
        rates.append(len(ids) / max(t1 - t0, 1e-9))
    rates.sort()
    return rates[len(rates) // 2], len(rates)


def _top(entry) -> Dict[int, float]:
    return {int(t[1]): float(t[0]) for t in (entry or []) if t is not None}


def _kld(p: Dict[int, float], q: Dict[int, float]) -> float:
    """KLD(P||Q) over P's top-k support, both given as log-probs; Q's missing tokens at Q's smallest listed logprob."""
    if not p or not q:
        return float("nan")
    floor = min(q.values())
    return sum(math.exp(lp) * (lp - q.get(t, floor)) for t, lp in p.items())


def measure_decode_and_kld(url: str, tok, prompt_tokens: int, gen: int, topk: int, seed: int):
    prompt = _corpus_ids(tok, prompt_tokens, seed + 99)
    t0, t1, t2, meta = _stream(
        url,
        {"input_ids": prompt, "sampling_params": {"max_new_tokens": gen, "temperature": 0, "ignore_eos": True},
         "return_logprob": True, "top_logprobs_num": topk, "logprob_start_len": len(prompt)},
    )
    rounds = int(meta.get("spec_verify_ct") or 0)
    out_ids = [int(x[1]) for x in meta.get("output_token_logprobs", [])]
    dec_top = [_top(e) for e in meta.get("output_top_logprobs", [])]
    span = max(t2 - t1, 1e-9)
    # prefill path: the same tokens as one prompt; input_top_logprobs[j] = distribution of token j given tokens < j
    full = prompt + out_ids
    meta_p = _post(
        url,
        {"input_ids": full, "sampling_params": {"max_new_tokens": 1, "temperature": 0}, "return_logprob": True,
         "top_logprobs_num": topk, "logprob_start_len": len(prompt)},
    )["meta_info"]
    pre_top = [_top(e) for e in meta_p.get("input_top_logprobs", [])]
    # position j of the generation: decode dist dec_top[j] (predicts out_ids[j]); prefill dist pre_top[j] (predicts full[len+j])
    n = min(len(dec_top), len(pre_top))
    klds, agree = [], 0
    # j = 0 is the token the PROMPT's prefill forward produced (no decode involved): start at the first verify round
    for j in range(1, n):
        if not dec_top[j] or not pre_top[j]:
            continue
        klds.append(_kld(dec_top[j], pre_top[j]))
        agree += int(max(dec_top[j], key=dec_top[j].get) == max(pre_top[j], key=pre_top[j].get))
    return {
        "decode_ms_round": (span * 1000.0 / rounds) if rounds else float("nan"),
        "decode_tok_s": len(out_ids) / span,
        "accept": (len(out_ids) / rounds) if rounds else float("nan"),
        "rounds": rounds,
        "klds": klds,
        "top1": agree / max(1, len(klds)),
        "prefill_top": [{str(k): v for k, v in d.items()} for d in pre_top],
        "ids": full,
        "prompt_len": len(prompt),
    }


def _pct(xs: List[float], p: float) -> float:
    xs = sorted(x for x in xs if not math.isnan(x))
    if not xs:
        return float("nan")
    return xs[min(len(xs) - 1, int(round(p * (len(xs) - 1))))]


def compare(ref_path: str, cand_path: str) -> int:
    ref, cand = (json.load(open(p)) for p in (ref_path, cand_path))
    if ref["ids"] != cand["ids"]:
        # the arms generated different text: compare only the shared prefix of teacher-forced positions
        n = next((i for i, (a, b) in enumerate(zip(ref["ids"], cand["ids"])) if a != b), min(len(ref["ids"]), len(cand["ids"])))
        n = max(0, n - ref["prompt_len"])
    else:
        n = len(ref["prefill_top"])
    klds, agree = [], 0
    for j in range(min(n, len(ref["prefill_top"]), len(cand["prefill_top"]))):
        p = {int(k): v for k, v in ref["prefill_top"][j].items()}
        q = {int(k): v for k, v in cand["prefill_top"][j].items()}
        if not p or not q:
            continue
        klds.append(_kld(p, q))
        agree += int(max(p, key=p.get) == max(q, key=q.get))
    mean = sum(klds) / max(1, len(klds))
    print(f"FORMHP-ATTNSEL-CMP ref={ref['arm']} cand={cand['arm']} kld_mean={mean:.6g} kld_p99={_pct(klds, 0.99):.6g} "
          f"kld_max={max(klds) if klds else float('nan'):.6g} top1={agree / max(1, len(klds)):.4f} n={len(klds)} "
          f"(teacher-forced prefill distributions, top-k support of ref)")
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:30032")
    ap.add_argument("--arm", default="line", help="name of the arm this server was booted with (see --print-arms)")
    ap.add_argument("--tokenizer", default="/models/Qwen3.8-Flash-Next-ABLITERATED-NVFP4-dealignai")
    ap.add_argument("--prefill-tokens", type=int, default=32768)
    ap.add_argument("--prefill-runs", type=int, default=3)
    ap.add_argument("--kld-prompt-tokens", type=int, default=4096)
    ap.add_argument("--gen", type=int, default=512)
    ap.add_argument("--topk", type=int, default=20)
    ap.add_argument("--seed", type=int, default=1029)
    ap.add_argument("--out", default=None, help="JSON with the teacher-forced top-k log-probs (for --compare)")
    ap.add_argument("--compare", nargs=2, metavar=("REF_JSON", "CAND_JSON"))
    ap.add_argument("--print-arms", action="store_true")
    a = ap.parse_args(argv)
    if a.print_arms:
        for k, v in ARMS.items():
            print(f"{k}\tFORMB_EXTRA_ENV=\"{v}\"")
        return 0
    if a.compare:
        return compare(*a.compare)
    tok = _tokenizer(a.tokenizer)
    gen_url = a.url.rstrip("/") + "/generate"
    pf, pf_n = measure_prefill(gen_url, tok, a.prefill_tokens, a.prefill_runs, a.seed)
    d = measure_decode_and_kld(gen_url, tok, a.kld_prompt_tokens, a.gen, a.topk, a.seed)
    k = d["klds"]
    print(f"FORMHP-ATTNSEL arm={a.arm} prefill_tok_s={pf:.1f} (n={pf_n}, {a.prefill_tokens} tokens, TTFT of a fresh prompt) "
          f"decode_ms_round={d['decode_ms_round']:.2f} decode_tok_s={d['decode_tok_s']:.1f} accept={d['accept']:.2f} "
          f"(n={d['rounds']}) kld_pd_mean={sum(k) / max(1, len(k)):.6g} kld_pd_p99={_pct(k, 0.99):.6g} "
          f"kld_pd_max={max(k) if k else float('nan'):.6g} top1_pd={d['top1']:.4f} (n={len(k)})")
    if a.out:
        with open(a.out, "w") as fh:
            json.dump({"arm": a.arm, "ids": d["ids"], "prompt_len": d["prompt_len"], "prefill_top": d["prefill_top"]}, fh)
    return 0


if __name__ == "__main__":
    sys.exit(main())
