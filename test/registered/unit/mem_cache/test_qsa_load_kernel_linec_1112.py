# SPDX-License-Identifier: Apache-2.0
"""formhp-linec-1112 (hf7d: PDFLIP-START-LOADING qsa_indexer=98..367 ms of scheduler-thread time): the QSA index mirror's ``direct`` load handed ``transfer_kv_direct`` a DEVICE row index; the op copies it to the host
(a host wait on the forward-fenced load stream). With device rows the load goes through the device-index kernel instead, the host rows cross once per load through pinned memory."""
import types

import pytest
import torch

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(__file__)

from flliper.srt.mem_cache import memory_pool_host as mph


class _Rows:
    """a device-resident row index: ``cpu()`` is the host wait the fix avoids"""
    is_cuda = True
    dtype = torch.int64
    device = types.SimpleNamespace(type="cuda", index=0)

    def __init__(self, tag):
        self.tag = tag
        self.cpu_called = 0

    def cpu(self):
        self.cpu_called += 1
        raise AssertionError("a device row index must not be copied to the host")


_CUDA = types.SimpleNamespace(type="cuda", index=0)


def _pool(monkeypatch, pinned=True):
    pool = object.__new__(mph.DeepSeekV4PagedHostPool)
    pool.slot_page_size = 4
    pool.layout = "layer_first"
    pool.item_bytes = 64
    pool.data_refs = [types.SimpleNamespace(is_pinned=lambda: pinned, tag=f"h{l}") for l in range(3)]
    pool.device_buffers = [types.SimpleNamespace(device=_CUDA, tag=f"d{l}") for l in range(3)]
    dev = _Rows("dev")
    pool._to_page_indices = lambda idx: dev if getattr(idx, "tag", None) == "dev_idx" else torch.arange(3)
    pool._has_transfer_indices = lambda h, d: True
    return pool, dev


def _fakes(monkeypatch):
    calls = {"kernel": [], "direct": [], "pin": 0}
    monkeypatch.setattr(mph, "transfer_kv_per_layer_mla", lambda **kw: calls["kernel"].append(kw), raising=False)
    monkeypatch.setattr(mph, "transfer_kv_direct", lambda **kw: calls["direct"].append(kw), raising=False)
    orig_pin = torch.Tensor.pin_memory
    monkeypatch.setattr(torch.Tensor, "pin_memory", lambda self, *a, **k: (calls.__setitem__("pin", calls["pin"] + 1), self)[1])
    monkeypatch.setattr(torch.Tensor, "to", (lambda orig: lambda self, *a, **k: self if (a and getattr(a[0], "type", None) == "cuda") else orig(self, *a, **k))(torch.Tensor.to))
    return calls


class _Idx:
    def __init__(self, tag, n=8):
        self.tag = tag
        self._n = n

    def numel(self):
        return self._n

    def to(self, *a, **k):
        return self


def test_a_device_row_index_goes_through_the_kernel_and_is_never_copied_to_the_host(monkeypatch):
    pool, dev = _pool(monkeypatch)
    calls = _fakes(monkeypatch)
    h, d = _Idx("host_idx"), _Idx("dev_idx")
    for layer in range(3):
        pool.load_to_device_per_layer(None, h, d, layer, "direct")
    assert len(calls["kernel"]) == 3 and calls["direct"] == [] and dev.cpu_called == 0
    assert [k["src"].tag for k in calls["kernel"]] == ["h0", "h1", "h2"] and [k["dst"].tag for k in calls["kernel"]] == ["d0", "d1", "d2"]
    assert calls["pin"] == 1, "the host rows crossed ONCE per load through pinned memory, not once per layer"
    assert all(k["dst_indices"] is dev for k in calls["kernel"]) and all(k["item_size"] == 64 for k in calls["kernel"])
    pool.load_to_device_per_layer(None, _Idx("host_idx"), _Idx("dev_idx"), 0, "direct")
    assert calls["pin"] == 2, "a new load rebuilds the rows"
    assert pool._pdflip_load_sub == {"kernel_layers": 4.0}, "the road each layer took rides the components line (qsa_indexer.kernel_layers)"


def test_mutant_switch_off_or_an_unpinned_mirror_takes_the_old_direct_path(monkeypatch):
    pool, dev = _pool(monkeypatch)
    calls = _fakes(monkeypatch)
    monkeypatch.setenv("FLLIPER_QSA_LOAD_KERNEL", "0")
    pool.load_to_device_per_layer(None, _Idx("host_idx"), _Idx("dev_idx"), 0, "direct")
    assert len(calls["direct"]) == 1 and calls["kernel"] == []
    assert pool._pdflip_load_sub == {"direct_why_switch_off": 1.0, "direct_layers": 1.0}, "the reason a load took the old road rides the components line"
    monkeypatch.delenv("FLLIPER_QSA_LOAD_KERNEL")
    pool2, _ = _pool(monkeypatch, pinned=False)
    pool2.load_to_device_per_layer(None, _Idx("host_idx"), _Idx("dev_idx"), 0, "direct")
    assert len(calls["direct"]) == 2 and calls["kernel"] == [], "the kernel reads the mirror over the bus: only a pinned mirror"


def test_host_resident_index_rows_take_the_kernel_too_hf7d3_never_fired_on_device_rows_only(monkeypatch):
    """hf7d3: kernel_layers=0 / direct_layers=12 on all 58 START-LOADING lines -- the first gate wanted DEVICE rows, the rows are host tensors there. Host rows go through pinned memory once per load, both indices, and the kernel."""
    pool, dev = _pool(monkeypatch)
    calls = _fakes(monkeypatch)
    pool._to_page_indices = lambda idx: torch.arange(4)           # host row tensors on both sides
    h, d = _Idx("h"), _Idx("d")
    for layer in range(3):
        pool.load_to_device_per_layer(None, h, d, layer, "direct")
    assert len(calls["kernel"]) == 3 and calls["direct"] == [] and calls["pin"] == 2, "kernel used; host_rows and device_rows each crossed once through pinned memory"
    assert pool._pdflip_load_sub == {"kernel_layers": 3.0}


def test_a_non_cuda_destination_names_why_it_took_the_old_road(monkeypatch):
    pool, dev = _pool(monkeypatch)
    calls = _fakes(monkeypatch)
    pool.device_buffers = [types.SimpleNamespace(device=types.SimpleNamespace(type="cpu"), tag="c") for _ in range(3)]
    pool.load_to_device_per_layer(None, _Idx("host_idx"), _Idx("dev_idx"), 0, "direct")
    assert len(calls["direct"]) == 1 and pool._pdflip_load_sub["direct_why_not_cuda"] == 1.0


def test_the_early_dsv4_road_and_the_kernel_io_roads_are_named_too(monkeypatch):
    """linec review N5: the token-granular early return (transfer_cache_dsv4_mla) and the io_backend=kernel roads add to the road counts as well, so a load there is not undecidable."""
    pool, dev = _pool(monkeypatch)
    calls = _fakes(monkeypatch)
    monkeypatch.setattr(mph, "transfer_cache_dsv4_mla", lambda **kw: calls.setdefault("dsv4", []).append(kw), raising=False)
    pool.data_ptrs = ["p0", "p1", "p2"]
    pool.device_ptrs = ["q0", "q1", "q2"]
    pool.load_to_device_per_layer(None, _Idx("h", n=7), _Idx("d", n=7), 0, "direct")        # 7 tokens, not whole 4-token pages
    assert pool._pdflip_load_sub == {"dsv4_token_granular_layers": 1.0} and len(calls["dsv4"]) == 1
    pool._pdflip_load_sub.clear()
    pool.load_to_device_per_layer(None, _Idx("h"), _Idx("d"), 0, "kernel")
    assert pool._pdflip_load_sub == {"kernel_io_layers": 1.0} and len(calls["kernel"]) == 1


def test_counts_never_ride_the_milliseconds_list():
    """linec review N4: ``*_layers`` and the ``direct_why_*`` reasons are COUNTS: they go to ``roads=[...]``, components_ms keeps milliseconds only."""
    from flliper.srt.mem_cache.hybrid_cache.hybrid_cache_controller import split_components_text

    ms, roads, dev = split_components_text({"kv": 3.0, "mamba": 14.0, "mamba.split": 6.0, "qsa_indexer": 186.0, "qsa_indexer.kernel_layers": 12.0, "qsa_indexer.direct_why_unpinned_mirror": 12.0,
                                            "qsa_indexer.disk_read_ms": 40.0, "qsa_indexer.dsv4_token_granular_layers": 1.0, "qsa_indexer.dev_prev_ms": 3.25})
    assert ms == "kv=3,mamba=14,mamba.split=6,qsa_indexer=186,qsa_indexer.disk_read_ms=40", ms
    assert roads == "qsa_indexer.direct_why_unpinned_mirror=12,qsa_indexer.dsv4_token_granular_layers=1,qsa_indexer.kernel_layers=12", roads
    assert dev == "qsa_indexer.dev_prev_ms=3.2" or dev == "qsa_indexer.dev_prev_ms=3.3", "device ms ride their own list, not components_ms"
    assert split_components_text(None) == ("", "", "")


class _Ev:
    log = []

    def __init__(self, enable_timing=False):
        self.done = False
        self.t = None

    def record(self, *a):
        _Ev.log.append(("record", id(self)))
        self.t = len(_Ev.log)

    def query(self):
        return self.done

    def elapsed_time(self, other):
        return 2.5 * (other.t - self.t)


def test_device_time_of_the_qsa_layers_is_read_from_events_one_load_later_without_a_sync(monkeypatch):
    """Review A2: an event pair around the kernel launches of one load on the load stream; its device ms appear in the NEXT load's sub-stages (qsa_indexer.dev_prev_ms), only when the end event has completed (query), never waited for."""
    pool, dev = _pool(monkeypatch)
    calls = _fakes(monkeypatch)
    evs = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "Event", lambda enable_timing=False: (evs.append(_Ev(enable_timing)), evs[-1])[1])
    h, d = _Idx("host_idx"), _Idx("dev_idx")
    for layer in range(3):
        pool.load_to_device_per_layer(None, h, d, layer, "direct")
    assert len(evs) == 2, "one start event and ONE end event per load (re-recorded after each layer)"
    assert "dev_prev_ms" not in pool._pdflip_load_sub, "nothing is read in the load that issued the events"
    pool._pdflip_load_sub.clear()
    pool.load_to_device_per_layer(None, _Idx("host_idx"), _Idx("dev_idx"), 0, "direct")      # the next load: the previous end event has NOT completed
    assert "dev_prev_ms" not in pool._pdflip_load_sub and len(pool._qsa_dev_pending) == 2, "not finished: kept, not waited for"
    evs[1].done = True                                                                        # the card finished the previous load
    pool._pdflip_load_sub.clear()
    pool.load_to_device_per_layer(None, _Idx("host_idx"), _Idx("dev_idx"), 0, "direct")
    assert pool._pdflip_load_sub["dev_prev_ms"] > 0 and pool._qsa_dev_max > 0, "device ms of the finished load read at the next load"


def test_a_host_index_row_outside_the_buffer_takes_the_old_road_and_says_so(monkeypatch):
    """Review (low): the kernel trusts its indices; the host-resident ones are checked against the buffer rows once per load."""
    pool, dev = _pool(monkeypatch)
    calls = _fakes(monkeypatch)
    pool.data_refs = [types.SimpleNamespace(is_pinned=lambda: True, tag=f"h{l}", shape=(8, 64)) for l in range(3)]
    pool._to_page_indices = lambda idx: torch.tensor([1, 2, 99]) if idx.tag == "host_idx" else torch.arange(3)       # 99 >= 8 buffer rows
    pool.load_to_device_per_layer(None, _Idx("host_idx"), _Idx("dev_idx"), 0, "direct")
    assert calls["kernel"] == [] and len(calls["direct"]) == 1 and pool._pdflip_load_sub["direct_why_bad_range"] == 1.0
    pool._pdflip_load_sub.clear()
    pool._to_page_indices = lambda idx: torch.tensor([1, 2, 7]) if idx.tag == "host_idx" else torch.arange(3)        # inside
    pool.load_to_device_per_layer(None, _Idx("host_idx"), _Idx("dev_idx"), 0, "direct")
    assert len(calls["kernel"]) == 1 and "direct_why_bad_range" not in pool._pdflip_load_sub
