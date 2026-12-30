"""07.11. 230v5m host death: the expandable-segments selftest captured a CUDA graph (_probe_graph_pool) in the ledger's side thread while the serving
threads ran -> SIGSEGV in capture_end. The runtime probe set must contain no probe that captures a graph. CPU only."""

import inspect

from flliper.srt import formhp_expandable as fx


def test_runtime_probes_never_capture_a_graph():
    names = [n for n, _ in fx.PROBES]
    assert "graph_private_pool" not in names, names
    for name, fn in fx.PROBES:
        src = inspect.getsource(fn)
        assert "torch.cuda.graph(" not in src and "CUDAGraph(" not in src, name


def test_the_other_probes_stay():
    assert [n for n, _ in fx.PROBES] == ["takes_effect", "mem_pool", "saver_region", "ipc"]
