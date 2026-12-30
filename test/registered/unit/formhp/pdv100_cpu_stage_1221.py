"""A V100-group stage as its own PROCESS on the CPU (the small model of the worker tests) for the supervisor's process test: role s1 creates
the link file, s2 attaches it; serves until SIGTERM. With <hang file> present, stage 1 hangs in its second chunk (the heartbeat goes on)."""
import os
import signal
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "models"))
sys.path.insert(0, HERE)

import torch  # noqa: E402

torch.set_num_threads(2)
import nc_ref as R  # noqa: E402
import test_formhp_pdv100_worker_1221 as WT  # noqa: E402

from flliper.srt import formhp_pdv100_block as B  # noqa: E402
from flliper.srt import formhp_pdv100_link as LK  # noqa: E402
from flliper.srt import formhp_pdv100_proc as PR  # noqa: E402
from flliper.srt.configs.mistral_large_5 import mistral_large_5_config_from_params  # noqa: E402
from flliper.srt.mem_cache.sparse_mqa_kv_pool import KV_ROW_ALIGN  # noqa: E402


def ckpt():
    torch.manual_seed(0)
    params = R.small_params(dim=128)
    params["head_dim"] = 64
    params["dsa"] = dict(params["dsa"], head_dim=16)
    return params, R.random_weights(params, seed=21), mistral_large_5_config_from_params(params)


def main():
    root, role, link_path, hang = sys.argv[1:5]
    ck = ckpt()
    params, w, cfg = ck
    ids = WT._model(ck).block_ids
    k = len(ids) // 2
    m, st = WT._stage_of(ck, ids[:k], [ids[0]]) if role == "s1" else WT._stage_of(ck, ids[k:], [])
    S, D = cfg.num_residual_streams, cfg.hidden_size
    if role == "s1":                                    # as the real boot: the old link gone first, stage 2 waits for the new one
        if os.path.exists(link_path):
            os.unlink(link_path)
        link = LK.Link.create(link_path, 2, 8, S, D)
    else:
        while not os.path.exists(link_path):
            time.sleep(0.05)
        time.sleep(0.2)
        link = LK.Link.attach(link_path, 2, 8, S, D)

    def rows_pool(layers, n_rows, kv, page):
        return B.RowsPool(n_rows, layers, 1, cfg.head_dim, cfg.index_head_dim, KV_ROW_ALIGN, torch.device("cpu"))

    calls = {"n": 0}

    def embed(t):
        calls["n"] += 1
        if calls["n"] == 2 and os.path.exists(hang):          # hangs: the compute never comes back, the heartbeat thread goes on
            while True:
                time.sleep(3600)
        return m.embed(t)

    p = PR.Proc(root, role, st, rows_pool, 8, link=link, embed=embed if role == "s1" else None,
                final_hidden=(lambda x: m.final_hidden(x)) if role == "s2" else None, conv_dtype=torch.float16,
                log=lambda s: print(s, flush=True))
    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    p.serve(stop)


if __name__ == "__main__":
    main()
