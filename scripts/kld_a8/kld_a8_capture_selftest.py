#!/usr/bin/env python3
"""kld_a8_capture_selftest.py -- hermetic test of kld_a8_capture.py + ppl_a8_compare.py against a fake /generate.

The fake server answers like flliper's native /generate with return_logprob (input_token_logprobs = [None-entry] +
[logprob, id, None] per input position from logprob_start_len; input_top_logprobs likewise with K rows), with a
deterministic per-(position, token) distribution, so two captures of the same set must agree exactly (dPPL 0, KL 0).
"""
import http.server
import json
import math
import os
import subprocess
import sys
import tempfile
import threading

HERE = os.path.dirname(os.path.abspath(__file__))
V = 97


def dist(prefix_last, pos):
    logits = [math.sin(0.37 * v + 0.11 * prefix_last + 0.013 * pos) * 4 for v in range(V)]
    z = math.log(sum(math.exp(x) for x in logits))
    return [x - z for x in logits]


class H(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b'{"data":[{"id":"fake"}]}')

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        ids, s, k = body["input_ids"], body["logprob_start_len"], body["top_logprobs_num"]
        itl, itp = [[None, ids[s], None]], [None]
        for p in range(s + 1, len(ids)):
            lsm = dist(ids[p - 1], p)
            itl.append([lsm[ids[p]], ids[p], None])
            top = sorted(range(V), key=lambda v: -lsm[v])[:k]
            itp.append([[lsm[v], v, None] for v in top])
        out = json.dumps({"text": "x", "meta_info": {"input_token_logprobs": itl, "input_top_logprobs": itp,
                                                     "cached_tokens": s, "prompt_tokens": len(ids)}}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(out)


def main():
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    port = srv.server_address[1]
    tmp = tempfile.mkdtemp()
    docs = [{"doc": i, "ids": [(i * 7 + j * 13) % V for j in range(100)]} for i in range(4)]
    ts = {"schema": "kld-a8-textset/1", "set_sha256": "0" * 64, "tokenizer_sha256": "0" * 64, "L": 100, "docs": docs}
    json.dump(ts, open(f"{tmp}/ts.json", "w"))
    for lab in ("a", "b"):
        subprocess.run([sys.executable, f"{HERE}/kld_a8_capture.py", "--port", str(port), "--textset", f"{tmp}/ts.json",
                        "--out", f"{tmp}/{lab}", "--window", "32", "--topk", "8", "--repeat", "2"], check=True,
                       stdout=subprocess.DEVNULL)
    r = subprocess.run([sys.executable, f"{HERE}/ppl_a8_compare.py", "--ref", f"{tmp}/a", "--test", f"{tmp}/b",
                        "--aa", f"{tmp}/a_rep", "--topk", "8", "--boot", "50", "--out", f"{tmp}/res.json"],
                       check=True, capture_output=True, text=True)
    res = json.load(open(f"{tmp}/res.json"))
    m = res["main"]
    assert m["docs"] == 4 and m["positions"] == 4 * 99, m["positions"]
    assert abs(m["dppl_pct"]) < 1e-9 and m["kl_max"] < 1e-9 and m["top1_agree"] == 1.0
    assert res["aa"]["docs"] == 2
    print("capture self-test ok:", r.stdout.strip().splitlines()[0][:160])


if __name__ == "__main__":
    main()
