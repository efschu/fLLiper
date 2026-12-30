# SPDX-License-Identifier: Apache-2.0
"""formhp-int8g32-1030: the consumer of ``--formhp-kld-report`` (``FLLIPER_FORMHP_KLD_REPORT``): KL divergence of this
boot's dense / head precision against the BF16 reference boot, through the running server -- a REPORT, never a refusal.

After "ready to roll" (``http_server._wait_and_warmup``) a daemon thread of the Form B server process
  1. dumps teacher-forced top-K log-probabilities of a FIXED text set (every position of every text; native /generate,
     ``return_logprob``, ``logprob_start_len 0``, ``top_logprobs_num K``, ``max_new_tokens 1``) to
     ``<FLLIPER_FORMHP_KLD_DIR>/kld-dense_<d>-head_<h>.npz`` (+ the boot context: expert switches, CPU tier, drafter),
  2. compares it with the reference dumps present in the same directory -- ``bf16/bf16`` (the reference: the checkpoint's
     own precision, the default since formhp-densebf16-1030) and ``fp8/fp8`` (the pre-1030 default, now a measurement
     arm) -- and logs one line per reference:
       FORMHP-KLD dense=<d> head=<h> ref=<rd>/<rh> n=.. mean=.. median=.. p90=.. max=.. top1=.. gate=PASS|FAIL ctx=same|DIFFERS
     The gate thresholds are tools/formhp_kld_gate.py's (mean <= 0.002, top1 >= 0.99) -- printed, never acted on.
When it runs (``FLLIPER_FORMHP_KLD_DUMP``): ``auto`` (default) = only a boot whose dense/head pair is NOT the default
bf16/bf16 (a measurement boot -- fp8 / int8g32; the default boot sends no request of its own), ``always`` (e.g. a default
bf16/bf16 boot that (re)writes the reference), ``off``.

The text set and the KLD math are those of ``devtools/formhp_exprec_kld.py`` (the expert-precision KLD of 29.10.): the
KLD over the union of both top-K id sets per position, the mass outside one remainder bucket per side (a lower bound of
the full-vocabulary KLD, exact as K grows). Same texts, same order, same tokenizer: ``compare`` refuses two dumps of
different token ids. Context differences (expert switches, CPU tier, drafter) are named, because they move the logits
too: a dense/head KLD is only clean between boots that differ in dense/head alone.
"""

from __future__ import annotations

import json
import logging
import math
import os
import threading
import time
import urllib.request
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

MARK = "FORMHP-KLD"
REFERENCES = (("bf16", "bf16"), ("fp8", "fp8"))
#: formhp-densebf16-1030 (dense + head as in the original checkpoint, BF16): the default pair
DEFAULT_PAIR = ("bf16", "bf16")
GATE_MAX_KLD = 0.002
GATE_MIN_TOP1 = 0.99
EVIDENCE_DIR = "/var/lib/htsglang/evidence"

#: the fixed, mixed text set of devtools/formhp_exprec_kld.py (prose, code, numbers, German): every position is scored
TEXTS = [
    "The quick brown fox jumps over the lazy dog. In 1969, the first humans landed on the Moon, and the world watched live.",
    "def fib(n):\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a\n\nprint([fib(i) for i in range(12)])",
    "Die Kernfrage lautet: wie viel Genauigkeit kostet es, die Aktivierungen der Experten auf vier Bit zu runden, "
    "und lohnt sich der Tempogewinn auf der Grafikkarte?",
    "Matrix multiplication of a 2560 x 640 block with an 8-row activation tile is memory bound when the weights are read "
    "once per call; the arithmetic intensity is roughly 3.6 FLOP per byte per row.",
    "Q: What is 17 * 23? A: 17 * 23 = 391. Q: What is the derivative of x^3 sin(x)? A: 3x^2 sin(x) + x^3 cos(x).",
    "SELECT name, COUNT(*) AS n FROM orders o JOIN customers c ON o.cid = c.id WHERE o.ts > '2026-01-01' GROUP BY name "
    "ORDER BY n DESC LIMIT 10;",
]


def dump_path(directory: str, dense: str, head: str, variant: str = "") -> str:
    """``variant``: "" = the default side switches; a measurement arm (``shc_follow`` = FLLIPER_FORMHP_SHARED_HC_QUANT=follow,
    formhp-sharedhc-1030; ``act_a8`` = FLLIPER_FORMHP_DENSE_PREFILL_ACT=a8, formhp-a16-1030) gets its own file so it never
    overwrites the default pair's dump."""
    return os.path.join(directory, f"kld-dense_{dense}-head_{head}" + (f"-{variant}" if variant else "") + ".npz")


def variant_tag(dense: str, head: str, shc_switch: str = "bf16", act: str = "a16") -> str:
    """The dump-name tag of the non-default side switches that change THIS pair's numerics ("" = none): ``shc_follow`` only with an
    online dense set (a BF16 dense set keeps them BF16 either way), ``act_a8`` only with an FP8 dense set or head."""
    parts = []
    if shc_switch not in ("", "bf16") and dense != "bf16":
        parts.append(f"shc_{shc_switch}")
    if act not in ("", "a16") and "fp8" in (dense, head):
        parts.append(f"act_{act}")
    return "-".join(parts)


def kld_dir(configured: str = "") -> str:
    if configured:
        return configured
    if os.path.isdir(EVIDENCE_DIR):
        return os.path.join(EVIDENCE_DIR, "formhp-kld")
    return "/tmp/formhp-kld"


def boot_context() -> str:
    """What else moves the logits: expert switches, CPU tier arithmetic, drafter, model (env-resolved)."""
    parts: List[str] = []
    try:
        from flliper.srt.layers.moe import formhp_exprec as xp

        parts.append(xp.summary_line().replace(xp.MARK + " switches ", ""))
    except Exception as exc:  # noqa: BLE001
        parts.append(f"exprec=unknown({type(exc).__name__})")
    try:
        from flliper.srt.layers.moe.formhp_cpu_nvfp4_avx2 import requested_arith

        parts.append("cpu=" + requested_arith()[0])
    except Exception as exc:  # noqa: BLE001
        parts.append(f"cpu=unknown({type(exc).__name__})")
    parts.append("drafter=" + os.environ.get("FLLIPER_FORMHP_DRAFTER", ""))
    parts.append("dense_act=" + (os.environ.get("FLLIPER_FORMHP_DENSE_PREFILL_ACT", "a16") or "a16"))  # formhp-a16-1030
    try:
        # formhp-sharedhc-1030: the precision shared experts + HC mixers REALLY get (bf16 under the default switch or a BF16
        # dense set) -- a dump of another value is named ctx=DIFFERS against it
        from flliper.srt import formhp_dense_quant as fdq

        dense = os.environ.get("FLLIPER_FORMHP_DENSE_QUANT", "bf16") or "bf16"
        parts.append("shared_hc=" + fdq.shared_hc_effective(dense, fdq.shared_hc_switch()))
    except Exception as exc:  # noqa: BLE001
        parts.append(f"shared_hc=unknown({type(exc).__name__})")
    return " ".join(parts)


# ----------------------------------------------------------------------------------------------------------- dump
def _post(url: str, payload: dict, api_key: str = "", timeout: float = 600.0) -> dict:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def rows_from_meta(meta: dict, k: int) -> Tuple[List[np.ndarray], List[np.ndarray], List[int]]:
    """(ids rows, log-prob rows, scored token ids) of ONE /generate meta_info (the first position predicts nothing)."""
    itl = meta.get("input_token_logprobs") or []
    itop = meta.get("input_top_logprobs") or []
    ids_rows, lp_rows, toks = [], [], []
    for pos, top in enumerate(itop):
        if not top:
            continue
        ids = np.full(k, -1, dtype=np.int64)
        lp = np.full(k, -np.inf, dtype=np.float64)
        for j, ent in enumerate(top[:k]):
            lp[j], ids[j] = float(ent[0]), int(ent[1])
        ids_rows.append(ids)
        lp_rows.append(lp)
        toks.append(int(itl[pos][1]) if pos < len(itl) and itl[pos] else -1)
    return ids_rows, lp_rows, toks


def dump(base_url: str, out: str, k: int = 20, api_key: str = "", context: str = "") -> int:
    ids_rows: List[np.ndarray] = []
    lp_rows: List[np.ndarray] = []
    toks: List[int] = []
    for text in TEXTS:
        res = _post(base_url.rstrip("/") + "/generate", {
            "text": text, "sampling_params": {"max_new_tokens": 1, "temperature": 0.0},
            "return_logprob": True, "logprob_start_len": 0, "top_logprobs_num": int(k)}, api_key)
        meta = res["meta_info"] if isinstance(res, dict) else res[0]["meta_info"]
        a, b, c = rows_from_meta(meta, int(k))
        ids_rows += a
        lp_rows += b
        toks += c
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    tmp = out + ".tmp.npz"
    np.savez(tmp, ids=np.stack(ids_rows), lp=np.stack(lp_rows), tok=np.array(toks, dtype=np.int64), k=int(k),
             ctx=np.array(context), stamp=np.array(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())))
    os.replace(tmp, out)
    return len(ids_rows)


# ----------------------------------------------------------------------------------------------------------- compare
def kld_row(ia, la, ib, lb) -> float:
    """KLD(P_a || P_b) over the union of both top-K id sets + one remainder bucket (devtools/formhp_exprec_kld.py)."""
    keys = sorted(set(int(x) for x in ia if x >= 0) | set(int(x) for x in ib if x >= 0))
    pa = {int(i): math.exp(v) for i, v in zip(ia, la) if i >= 0}
    pb = {int(i): math.exp(v) for i, v in zip(ib, lb) if i >= 0}
    ra, rb = max(1e-12, 1.0 - sum(pa.values())), max(1e-12, 1.0 - sum(pb.values()))
    fa, fb = min(pa.values()) if pa else 1e-12, min(pb.values()) if pb else 1e-12
    kl = 0.0
    for key in keys:
        p = pa.get(key, min(fa, ra))
        q = pb.get(key, min(fb, rb))
        kl += p * math.log(max(p, 1e-12) / max(q, 1e-12))
    pr = max(1e-12, 1.0 - sum(pa.get(x, 0.0) for x in keys))
    qr = max(1e-12, 1.0 - sum(pb.get(x, 0.0) for x in keys))
    kl += pr * math.log(pr / qr)
    return max(0.0, kl)


def compare(ref_path: str, cand_path: str) -> Dict[str, object]:
    A, B = np.load(ref_path), np.load(cand_path)
    if A["tok"].shape != B["tok"].shape or not np.array_equal(A["tok"], B["tok"]):
        return {"error": "the dumps are not of the same token positions"}
    kls = np.array([kld_row(A["ids"][r], A["lp"][r], B["ids"][r], B["lp"][r]) for r in range(A["ids"].shape[0])])
    top1 = float(np.mean(A["ids"][:, 0] == B["ids"][:, 0]))
    ctx_a = str(A["ctx"]) if "ctx" in A.files else ""
    ctx_b = str(B["ctx"]) if "ctx" in B.files else ""
    return {"n": int(len(kls)), "mean": float(kls.mean()), "median": float(np.median(kls)),
            "p90": float(np.percentile(kls, 90)), "max": float(kls.max()), "top1": top1,
            "gate": "PASS" if (float(kls.mean()) <= GATE_MAX_KLD and top1 >= GATE_MIN_TOP1) else "FAIL",
            "ctx": "same" if ctx_a == ctx_b else "DIFFERS", "k": int(A["k"])}


def kld_lines(directory: str, dense: str, head: str, variant: str = "") -> List[str]:
    """One FORMHP-KLD line per reference dump present (never against itself)."""
    cand = dump_path(directory, dense, head, variant)
    if not os.path.exists(cand):
        return [f"{MARK} dense={dense} head={head} no dump of this pair ({cand})"]
    out: List[str] = []
    if variant:
        dense = f"{dense}+{variant}"  # the line names the measurement arm
    for rd, rh in REFERENCES:
        if (rd, rh) == (dense, head):
            continue
        ref = dump_path(directory, rd, rh)
        if not os.path.exists(ref):
            out.append(f"{MARK} dense={dense} head={head} ref={rd}/{rh} missing ({ref}; boot that pair once to write it)")
            continue
        r = compare(ref, cand)
        if "error" in r:
            out.append(f"{MARK} dense={dense} head={head} ref={rd}/{rh} ERROR {r['error']}")
            continue
        out.append(f"{MARK} dense={dense} head={head} ref={rd}/{rh} n={r['n']} mean={r['mean']:.6f} median={r['median']:.6f} "
                   f"p90={r['p90']:.6f} max={r['max']:.6f} top1={r['top1']:.4f} gate={r['gate']} ctx={r['ctx']} "
                   f"(top-{r['k']} union + remainder; report only)")
    return out


# ----------------------------------------------------------------------------------------------------------- boot hook
def wanted(dense: str, head: str, report: bool, mode: str, variant: str = "") -> bool:
    if not report or mode == "off":
        return False
    if mode == "always":
        return True
    return (dense, head) != DEFAULT_PAIR or bool(variant)


def run(base_url: str, dense: str, head: str, directory: str, k: int, api_key: str = "", variant: str = "") -> List[str]:
    out = dump_path(directory, dense, head, variant)
    n = dump(base_url, out, k, api_key, boot_context())
    lines = [f"{MARK} dump dense={dense} head={head}" + (f" variant={variant}" if variant else "") + f" rows={n} k={k} -> {out}"]
    if (dense, head) == REFERENCES[0] and not variant:
        lines.append(f"{MARK} dense={dense} head={head} is the REFERENCE (bf16/bf16): later boots compare against {out}")
    lines += kld_lines(directory, dense, head, variant)
    return lines


def maybe_start(server_args) -> Optional[threading.Thread]:
    """http_server._wait_and_warmup seam, after "ready to roll". None = not a Form B boot / not wanted. Never raises."""
    try:
        from flliper.srt.environ import envs

        if not bool(envs.FLLIPER_FORMHP.get()):
            return None
        dense = str(envs.FLLIPER_FORMHP_DENSE_QUANT.get())
        head = str(envs.FLLIPER_FORMHP_HEAD_QUANT.get())
        mode = str(envs.FLLIPER_FORMHP_KLD_DUMP.get() or "auto").strip().lower()
        variant = variant_tag(dense, head, str(envs.FLLIPER_FORMHP_SHARED_HC_QUANT.get() or "bf16").strip().lower(),
                              str(envs.FLLIPER_FORMHP_DENSE_PREFILL_ACT.get() or "a16").strip().lower())
        if not wanted(dense, head, bool(envs.FLLIPER_FORMHP_KLD_REPORT.get()), mode, variant):
            return None
        directory = kld_dir(str(envs.FLLIPER_FORMHP_KLD_DIR.get() or ""))
        k = max(1, int(envs.FLLIPER_FORMHP_KLD_TOPK.get()))
        host = str(getattr(server_args, "host", "") or "127.0.0.1")
        host = "127.0.0.1" if host in ("0.0.0.0", "::", "") else host
        url = f"http://{host}:{int(server_args.port)}"
        api_key = str(getattr(server_args, "api_key", "") or "")
    except Exception as exc:  # noqa: BLE001 -- an instrument
        logger.warning("%s not started: %s: %s", MARK, type(exc).__name__, exc)
        return None

    def _work():
        try:
            for line in run(url, dense, head, directory, k, api_key, variant):
                logger.info("%s", line)
        except Exception as exc:  # noqa: BLE001 -- a report, never a refusal
            logger.warning("%s dense=%s head=%s failed: %s: %s", MARK, dense, head, type(exc).__name__, exc)

    t = threading.Thread(target=_work, name="formhp-kld-report", daemon=True)
    t.start()
    logger.info("%s started dense=%s head=%s mode=%s dir=%s k=%d", MARK, dense, head, mode, directory, k)
    return t
