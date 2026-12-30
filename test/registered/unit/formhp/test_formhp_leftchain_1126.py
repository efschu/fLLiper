"""formhp-pf2b-leftchain-1126 (281): the path from a leftover tensor of the lent rows up to what keeps it alive.

Z1D66, the abort inside a stage pass that ended the server: "LEFTOVER after the episode ... 54.0MiB <- State.temporal | 2.4MiB <-
StageReqPool.req_to_token; QwenSparseAttnBackend.req_to_token" -- one level; who still held the stage's pools 1871 refused RETURNs long,
the line did not say."""
from __future__ import annotations

import os
import threading

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import torch  # noqa: E402

from flliper.srt import formhp_peer_rows as PR  # noqa: E402


class State:
    def __init__(self, t):
        self.temporal = t


class StageStatePool:
    def __init__(self, t):
        self.mamba_cache = State(t)


class StageBuild:
    def __init__(self, t):
        self.pools = [StageStatePool(t)]


def test_281_the_chain_ends_at_a_parked_threads_local():
    """A service thread parked in its loop holds the last episode's build in a local: gc does not see that -- the frame-locals index does."""
    import weakref

    box = {}
    go, stop = threading.Event(), threading.Event()

    def park():
        b = StageBuild(torch.zeros(4))                         # the local that keeps everything (nothing of it in a closure)
        box["wr"] = weakref.ref(b.pools[0].mamba_cache.temporal)
        go.set()
        stop.wait(5.0)

    th = threading.Thread(target=park, name="pf2b-round")
    th.start()
    try:
        assert go.wait(2.0)
        t = box["wr"]()
        frames, live = PR._frame_locals_index()
        ch = PR.holder_chain(t, frames=frames, live=live)
    finally:
        stop.set()
        th.join(2.0)
    parts = ch.split(" <- ")
    assert parts[0] == "State.temporal" and parts[1] == "StageStatePool.mamba_cache", ch
    assert parts[2].startswith("list(len 1)"), ch
    assert parts[3] == "StageBuild.pools", ch
    assert parts[-1].startswith("ROOT frame test_formhp_leftchain_1126.py:park:") and "local b (thread pf2b-round)" in parts[-1], ch


def test_281_the_chain_ends_at_a_module_a_finished_frame_or_names_what_it_could_not_follow(monkeypatch):
    import sys
    import types

    t = torch.zeros(4)
    mod = types.ModuleType("flliper.srt.fake_keep")
    mod.KEPT = StageBuild(t)
    ch = PR.holder_chain(t)
    assert ch.endswith("module fake_keep.KEPT <- ROOT module flliper.srt.fake_keep") and ch.startswith("State.temporal <- StageStatePool.mamba_cache"), ch
    del mod
    # a FINISHED frame kept by a stored exception's traceback (the pass's ``errors`` list)
    t2 = torch.zeros(4)
    errors = []

    def body():
        b = StageBuild(t2)                                     # noqa: F841
        raise RuntimeError("the host ended the episode")

    try:
        body()
    except RuntimeError as exc:
        errors.append(exc)
    ch = PR.holder_chain(t2, ignore={id(errors)})
    assert "ROOT FINISHED frame test_formhp_leftchain_1126.py:body:" in ch and "kept by a traceback or a cycle" in ch, ch
    errors.clear()
    # the budget is a bound: a chain that cannot be followed to its end says so, and never raises
    t3 = torch.zeros(4)
    keep = StageBuild(t3)                                      # noqa: F841 -- a local of THIS (running) frame: gc sees no referrer of it
    ch = PR.holder_chain(t3, budget=2)
    assert ch.startswith("State.temporal") and "ROOT ?" in ch and "budget spent" in ch, ch
    ch = PR.holder_chain(t3, referrers=lambda x: (_ for _ in ()).throw(RuntimeError("gc")))
    assert "chain not taken: RuntimeError" in ch


def test_281_the_leftover_scan_carries_the_chains_of_its_largest_hits():
    big, small = torch.zeros(64, dtype=torch.float32), torch.zeros(8, dtype=torch.float32)
    holder = [StageBuild(big), StageBuild(small)]
    lo = min(int(big.untyped_storage().data_ptr()), int(small.untyped_storage().data_ptr()))
    hi = max(int(big.untyped_storage().data_ptr()), int(small.untyped_storage().data_ptr())) + 256
    chains = []
    got = PR.leftover_tensors([(lo, hi - lo)], objects=[big, small], chains=chains, n_chains=1)
    assert len(got) == 2 and got[0].startswith("(64,) float32") and "State.temporal" in got[0]
    assert len(chains) == 1 and chains[0].startswith("(64,) 0.0MiB <- State.temporal <- StageStatePool.mamba_cache"), chains
    # without the list: the scan of before
    assert PR.leftover_tensors([(lo, hi - lo)], objects=[big, small]) == got
    del holder
    import inspect

    src = inspect.getsource(PR._leftover_said)
    assert "chains=chains" in src and "LEFTOVER-CHAIN #%d" in src
