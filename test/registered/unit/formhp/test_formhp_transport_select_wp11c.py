"""WP11c -- the exchange link: host-staged transport, directed barlink landing zones, per-direction choice (CPU only).

What is real: the shared-memory window file (``torch.from_file(shared=True)`` in a tmp dir), the host-staged
transport's put / flag / window code, the routed per-direction transport, the WP4 exchange running over it with three
thread-ranks, the layout math, the selection / fallback logic with a thread rendezvous. What is faked: the barlink
directed region (a recorder with the ``put`` / ``fence`` / ``tensor`` surface, writing through the raw pointer like the
copy engine would), because there is no GPU in this test.

Pinned: a boot never refuses because barlink is missing; one FORMHP-TRANSPORT line names the choice per direction;
the choice is uniform across ranks; a failing / raising / missing barlink region falls back with its reason;
``host_staged`` skips barlink; host -> peer rides BAR1 and peer -> host stays host-staged (the 5090 has no static
window); the fence sits between a payload put and its flag put; the peer-binding code the directed region reuses
touches only attributes the binder provides (AST pin).
"""

from __future__ import annotations

import os
import pathlib
import threading
from types import SimpleNamespace

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest
import torch

from flliper.srt.layers.moe import formhp_transport as ft
from flliper.srt.layers.moe.formhp_exchange import FormhpExchangeGeometry, FormhpExchangeV2
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

H, K = 16, 3
SRT = pathlib.Path(ft.__file__).parents[2]


def geometry() -> FormhpExchangeGeometry:
    base = dict(host_rank=0, peers=(1, 2), hidden_size=H, top_k=K, dtype_bytes=2, max_decode_rows=4,
                prefill_sub_chunk_rows=8, buffer_depth=2, layers_per_round=4, window_bytes=1)
    probe = FormhpExchangeGeometry(**base)
    base["window_bytes"] = max(probe.required_host_window_bytes, probe.required_peer_window_bytes)
    return FormhpExchangeGeometry(**base)


def run_ranks(fn, world=3):
    """Run ``fn(rv)`` as ``world`` threads over a ThreadRendezvous; return the per-rank results (or raise)."""
    rvs = ft.ThreadRendezvous.make(world)
    out, errs = [None] * world, []

    def body(r):
        try:
            out[r] = fn(rvs[r])
        except BaseException as e:  # noqa: BLE001
            errs.append((r, e))
            try:
                rvs[r]._s.bar.abort()
            except Exception:  # noqa: BLE001
                pass

    ts = [threading.Thread(target=body, args=(r,), name=f"rank{r}") for r in range(world)]
    [t.start() for t in ts]
    [t.join(120) for t in ts]
    if errs:
        raise errs[0][1]
    return out


# --------------------------------------------------------------------------
# window layout math
# --------------------------------------------------------------------------
def test_layout_stride_is_aligned_offsets_are_strides_and_total_is_the_product():
    lay = ft.window_layout(5 * 1024 * 1024 + 7, 3)
    assert lay.stride == 6 * 1024 * 1024 and lay.total == 3 * lay.stride
    assert [lay.offset(r) for r in range(3)] == [0, lay.stride, 2 * lay.stride]
    lay2 = ft.window_layout(4 * 1024 * 1024, 3)
    assert lay2.stride == 4 * 1024 * 1024  # already aligned: no padding
    assert ft.window_layout(4 * 1024 * 1024, 3, align=4096).stride == 4 * 1024 * 1024


def test_layout_spans_stay_inside_the_window_of_their_rank():
    lay = ft.window_layout(1 << 20, 3)
    assert lay.span(1, 16, 100) == (lay.stride + 16, lay.stride + 116)
    assert lay.span(2, 0, 1 << 20) == (2 * lay.stride, 2 * lay.stride + (1 << 20))
    with pytest.raises(ft.FormhpTransportUnavailable, match="overruns"):
        lay.span(0, (1 << 20) - 3, 4)  # would write into rank 1's window
    with pytest.raises(ft.FormhpTransportUnavailable, match="outside"):
        lay.offset(3)


def test_layout_refuses_nonsense_by_name():
    with pytest.raises(ft.FormhpTransportUnavailable, match="at least two"):
        ft.window_layout(1 << 20, 1)
    with pytest.raises(ft.FormhpTransportUnavailable, match="power of two"):
        ft.window_layout(1 << 20, 3, align=3000)
    with pytest.raises(ft.FormhpTransportUnavailable, match="check area"):
        ft.window_layout(1000, 3)


def test_check_pattern_differs_per_directed_pair_and_is_not_constant():
    pats = {(s, d): ft.check_pattern(s, d, 4096) for s in range(3) for d in range(3) if s != d}
    assert len({p.numpy().tobytes() for p in pats.values()}) == 6
    assert len(torch.unique(pats[(0, 1)])) > 100
    assert not torch.equal(pats[(0, 1)], torch.zeros(4096, dtype=torch.uint8))



# --------------------------------------------------------------------------
# host-staged transport: the real shared file, three thread-ranks, the real exchange
# --------------------------------------------------------------------------
def test_host_staged_runs_the_exchange_end_to_end_and_leaves_no_file(tmp_path):
    geo = geometry()
    lines = []
    results = {}
    h = torch.randn(3, H).to(torch.bfloat16)
    ids = torch.randint(0, 12, (3, K), dtype=torch.int32)
    w = torch.rand(3, K)

    def rank(rv):
        link = ft.select_exchange_link(rv, geo.window_bytes, mode="host_staged", directory=str(tmp_path), log=lines.append)
        ex = FormhpExchangeV2(link.make(rv.rank), geo, rv.rank, dtype=torch.bfloat16)
        assert ex.exchange_mode == "put"
        rv.barrier()
        if rv.rank == 0:
            plan = ex.send_request(h, ids, w, 0, 1)
            results["host_total"] = ex.collect_partials(0, 1, torch.zeros(3, H), plan.n_chunks, deadline_s=20.0)
        else:
            got_h, got_ids, got_w, n = ex.await_request(0, 1, 0, deadline_s=20.0)
            results[rv.rank] = (got_h, got_ids, got_w)
            ex.send_partial(torch.full((3, H), float(rv.rank)), 0, 1, 0, n, deadline_s=20.0)
        return link.name

    names = run_ranks(rank)
    assert names == ["host_staged"] * 3
    assert torch.equal(results["host_total"], torch.full((3, H), 3.0))
    for r in (1, 2):
        assert torch.equal(results[r][0], h) and torch.equal(results[r][1], ids) and torch.equal(results[r][2], w)
    assert len(lines) == 1 and lines[0].startswith("FORMHP-TRANSPORT chosen=host_staged to_peers=host_staged to_host=host_staged requested=host_staged")
    assert "selfcheck=ok" in lines[0] and "pinned=0" in lines[0]
    assert list(tmp_path.iterdir()) == []  # the window file is unlinked once every rank mapped it


def test_host_staged_collect_sums_the_peer_partials(tmp_path):
    geo = geometry()
    h = torch.randn(2, H).to(torch.bfloat16)
    ids = torch.randint(0, 12, (2, K), dtype=torch.int32)
    w = torch.rand(2, K)
    out = {}

    def rank(rv):
        link = ft.select_exchange_link(rv, geo.window_bytes, mode="host_staged", directory=str(tmp_path), log=lambda s: None)
        ex = FormhpExchangeV2(link.make(rv.rank), geo, rv.rank, dtype=torch.bfloat16)
        rv.barrier()
        if rv.rank == 0:
            plan = ex.send_request(h, ids, w, 0, 0)
            out["total"] = ex.collect_partials(0, 0, torch.zeros(2, H), plan.n_chunks, deadline_s=20.0)
        else:
            _h, _i, _w, n = ex.await_request(0, 0, 0, deadline_s=20.0)
            ex.send_partial(torch.full((2, H), float(rv.rank)), 0, 0, 0, n, deadline_s=20.0)

    run_ranks(rank)
    assert torch.equal(out["total"], torch.full((2, H), 3.0))  # 1 + 2, fixed seat order


def test_host_staged_put_refuses_overrun_and_unstaged_pointer(tmp_path):
    lay = ft.window_layout(1 << 20, 2)
    path = tmp_path / "w"
    path.write_bytes(b"\0" * lay.total)
    sw = ft.SharedWindows(lay, torch.from_file(str(path), shared=True, size=lay.total, dtype=torch.uint8), False, str(path))
    tp = ft.HostStagedExchangeTransport(sw, 0)
    tp.local_window(1 << 20)
    pay = torch.arange(64, dtype=torch.uint8)
    with pytest.raises(RuntimeError, match="staged"):
        tp.put(1, pay.data_ptr(), 64, 0)
    tp.stage(pay)
    with pytest.raises(ft.FormhpTransportUnavailable, match="overruns"):
        tp.put(1, pay.data_ptr(), 64, (1 << 20) - 8)
    tp.put(1, pay.data_ptr(), 64, 128)
    assert torch.equal(sw.view(1, 128, 64), pay) and int(sw.view(0, 0, 4096).sum()) == 0  # landed in rank 1 only
    tp.set_flag(1, 0, 2**32 - 1)  # near-wrap value survives the uint32 store
    peer = ft.HostStagedExchangeTransport(sw, 1)
    peer.local_window(1 << 20)
    assert peer.read_flag(0) == 2**32 - 1
    with pytest.raises(ft.FormhpTransportUnavailable, match="sized for"):
        peer.local_window(2 << 20)


# --------------------------------------------------------------------------
# the choice: fake barlink directed region
# --------------------------------------------------------------------------
class FakeRegion:
    """The ``DirectedRegion`` surface: ``tensor`` (own landing region, peers only), ``put`` (writes through the raw
    pointer into the destination's region, like the copy engine), ``fence``, ``close``."""

    def __init__(self, rank, sizes, registry):
        self.rank = rank
        self.tensor = torch.zeros(sizes[rank], dtype=torch.uint8) if sizes[rank] else None
        self.registry = registry
        registry[rank] = self
        self.log = []
        self.closed = False

    def put(self, dst, source_ptr, nbytes, offset=0, stream=None):
        import ctypes

        raw = ctypes.string_at(source_ptr, nbytes)
        self.registry[dst].tensor[offset: offset + nbytes] = torch.frombuffer(bytearray(raw), dtype=torch.uint8)
        self.log.append(("put", dst, nbytes, offset))

    def fence(self, dst, stream=None):
        self.log.append(("fence", dst))

    def close(self):
        self.closed = True


def make_opener(behaviour="ok", calls=None, registry=None):
    registry = {} if registry is None else registry

    def opener(cpu_group, device, sizes, edges, report):
        if calls is not None:
            calls.append((threading.current_thread().name, tuple(sizes), tuple(edges)))
        if behaviour == "raise":
            raise RuntimeError("holder refused the third region")
        if behaviour == "none":
            report.update(stage="byte_check", reason="rank 0 -> rank 1: 7 of 65536 bytes differ")
            return None
        rank = int(threading.current_thread().name.removeprefix("rank"))
        return FakeRegion(rank, sizes, registry)

    return opener


def select_with(tmp_path, opener, mode=None, device=torch.device("cpu"), group=object()):
    lines = []

    def rank(rv):
        return ft.select_exchange_link(rv, geometry().window_bytes, group=group, device=device, mode=mode,
                                       directory=str(tmp_path), bar1_opener=opener, log=lines.append)

    return run_ranks(rank), lines


def test_auto_upgrades_host_to_peer_to_bar1_and_keeps_peer_to_host_staged(tmp_path):
    calls = []
    links, lines = select_with(tmp_path, make_opener("ok", calls))
    assert [l.name for l in links] == ["bar1+host_staged"] * 3
    assert all((l.to_peers, l.to_host) == ("bar1", "host_staged") for l in links)
    assert len(lines) == 1 and "chosen=bar1+host_staged" in lines[0] and "to_peers=bar1 to_host=host_staged" in lines[0]
    assert "5090" in lines[0] or "static BAR1 window" in lines[0]  # the to_host reason is on the line
    # only the host -> peer edges are bound; the owners are the peers (the host gets a size of 0)
    assert len(calls) == 3
    assert all(ed == ((0, 1), (0, 2)) and sz[0] == 0 and sz[1] == sz[2] > 0 for _t, sz, ed in calls)
    routes = [l.make(r).route_names() for r, l in enumerate(links)]
    assert routes[0] == {1: "bar1", 2: "bar1"} and routes[1] == {0: "host_staged"} and routes[2] == {0: "host_staged"}


def test_the_exchange_runs_end_to_end_over_bar1_down_and_host_staged_up(tmp_path):
    geo = geometry()
    registry = {}
    h = torch.randn(3, H).to(torch.bfloat16)
    ids = torch.randint(0, 12, (3, K), dtype=torch.int32)
    w = torch.rand(3, K)
    got, total = {}, {}

    def rank(rv):
        link = ft.select_exchange_link(rv, geo.window_bytes, group=object(), device=torch.device("cpu"),
                                       directory=str(tmp_path), bar1_opener=make_opener("ok", None, registry),
                                       log=lambda s: None)
        tr = link.make(rv.rank)
        ex = FormhpExchangeV2(tr, geo, rv.rank, dtype=torch.bfloat16)
        # the windows are where the routes say: host inbox in host memory, peer inbox in the peer's BAR1 region
        if rv.rank != 0:
            assert ex.window.data_ptr() == registry[rv.rank].tensor.data_ptr()
        rv.barrier()
        if rv.rank == 0:
            plan = ex.send_request(h, ids, w, 0, 2)
            total["t"] = ex.collect_partials(0, 2, torch.zeros(3, H), plan.n_chunks, deadline_s=20.0)
        else:
            gh, gi, gw, n = ex.await_request(0, 2, 0, deadline_s=20.0)
            got[rv.rank] = (gh, gi, gw)
            ex.send_partial(torch.full((3, H), float(rv.rank)), 0, 2, 0, n, deadline_s=20.0)

    run_ranks(rank)
    for r in (1, 2):
        assert torch.equal(got[r][0], h) and torch.equal(got[r][1], ids) and torch.equal(got[r][2], w)
    assert torch.equal(total["t"], torch.full((3, H), 3.0))
    # host -> peer used the BAR1 route (payload, fence, flag per peer); peers wrote nothing through BAR1
    host_log = registry[0].log
    assert [e[0] for e in host_log[:3]] == ["put", "fence", "put"] and host_log[2][2] == 4
    assert registry[1].log == [] and registry[2].log == []


@pytest.mark.parametrize("behaviour,needle", [("none", "byte_check: rank 0 -> rank 1"), ("raise", "holder refused the third region")])
def test_a_failing_or_raising_region_falls_back_to_host_staged_with_its_reason(tmp_path, behaviour, needle):
    links, lines = select_with(tmp_path, make_opener(behaviour))
    assert [l.name for l in links] == ["host_staged"] * 3
    assert needle in links[0].reasons[0] and len(lines) == 1 and "chosen=host_staged" in lines[0] and needle in lines[0]
    assert links[0].make(0).route_names() == {1: "host_staged", 2: "host_staged"}


def test_no_cuda_device_is_a_reason_not_a_refusal(tmp_path):
    calls = []
    links, _ = select_with(tmp_path, make_opener("ok", calls), device=None)
    assert [l.name for l in links] == ["host_staged"] * 3 and "no CUDA device" in links[0].reasons[0] and calls == []


def test_missing_cpu_group_is_a_reason_not_a_refusal(tmp_path):
    links, _ = select_with(tmp_path, None, group=SimpleNamespace(cpu_group=None))
    assert [l.name for l in links] == ["host_staged"] * 3 and "no gloo cpu_group" in links[0].reasons[0]


def test_host_staged_mode_skips_barlink_entirely(tmp_path):
    calls = []
    links, lines = select_with(tmp_path, make_opener("ok", calls), mode="host_staged")
    assert [l.name for l in links] == ["host_staged"] * 3 and calls == []
    assert ft.ENV_TRANSPORT in links[0].reasons[0]


def test_forced_bar1_mode_still_falls_back_rather_than_refusing(tmp_path):
    links, _ = select_with(tmp_path, make_opener("none"), mode="bar1")
    assert [l.name for l in links] == ["host_staged"] * 3 and links[0].requested == "bar1"


def test_the_only_refusal_is_the_host_staged_windows_failing_and_it_names_them(tmp_path):
    with pytest.raises(ft.FormhpTransportUnavailable) as ei:
        select_with(tmp_path / "does" / "not" / "exist", make_opener("ok"))
    assert "last resort" in str(ei.value) and "cannot create the shared window file" in str(ei.value)


def test_unknown_mode_is_named():
    with pytest.raises(ft.FormhpTransportUnavailable, match="auto"):
        ft.requested_transport_mode("rdma")
    assert ft.requested_transport_mode("") == "auto" and ft.requested_transport_mode(" Host_Staged ") == "host_staged"


def test_env_selects_the_mode(monkeypatch):
    monkeypatch.setenv(ft.ENV_TRANSPORT, "host_staged")
    assert ft.requested_transport_mode() == "host_staged"
    monkeypatch.delenv(ft.ENV_TRANSPORT)
    assert ft.requested_transport_mode() == "auto"


def test_the_routed_transport_refuses_a_destination_it_has_no_route_to(tmp_path):
    links, _ = select_with(tmp_path, make_opener("ok"))
    peer = links[1].make(1)
    with pytest.raises(ft.FormhpTransportUnavailable, match="no route to rank 2"):
        peer.put(2, 0, 0, 0)


# --------------------------------------------------------------------------
# the bar1 adapter over a region: fence between payload put and flag put
# --------------------------------------------------------------------------
def test_region_adapter_fences_between_payload_and_flag_and_puts_into_the_region():
    reg = {}
    region = FakeRegion(1, (0, 1 << 20, 1 << 20), reg)
    reg[2] = FakeRegion(2, (0, 1 << 20, 1 << 20), reg)
    tr = ft.Bar1ExchangeTransport.from_region(region, 0, fence=True)
    pay = torch.arange(256, dtype=torch.uint8)
    tr.stage(pay)
    tr.put(2, pay.data_ptr(), 256, 64)
    tr.set_flag(2, 0, 5)
    tr.set_flag(2, 4, 6)  # second flag, nothing new to fence
    assert region.log == [("put", 2, 256, 64), ("fence", 2), ("put", 2, 4, 0), ("put", 2, 4, 4)]
    assert torch.equal(reg[2].tensor[64:320], pay)
    own = ft.Bar1ExchangeTransport.from_region(reg[2], 2).local_window(4096)
    assert own.data_ptr() == reg[2].tensor.data_ptr() and own.numel() == 4096 and own.dtype == torch.uint8
    nofence = FakeRegion(1, (0, 1 << 20, 1 << 20), reg)
    tr2 = ft.Bar1ExchangeTransport.from_region(nofence, 0, fence=False)
    tr2.stage(pay)
    tr2.put(2, pay.data_ptr(), 256, 0)
    tr2.set_flag(2, 0, 1)
    assert [e[0] for e in nofence.log] == ["put", "put"]


def test_the_flag_word_ring_no_longer_sticks_at_slot_zero():
    reg = {}
    region = FakeRegion(1, (0, 1 << 20, 1 << 20), reg)
    reg[2] = FakeRegion(2, (0, 1 << 20, 1 << 20), reg)
    tr = ft.Bar1ExchangeTransport.from_region(region, 0, fence=False)
    for i in range(130):
        tr.set_flag(2, 0, i)
    assert len(tr._flag_words) == 64


# --------------------------------------------------------------------------
# the source the directed region stands on, pinned
# --------------------------------------------------------------------------
def _self_attrs(src: str, fn: str) -> set:
    import ast

    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == fn:
            return {n.attr for n in ast.walk(node) if isinstance(n, ast.Attribute)
                    and isinstance(n.value, ast.Name) and n.value.id == "self"}
    raise AssertionError(fn)


def test_the_binder_provides_every_attribute_the_reused_binding_code_reads():
    """``_Binder`` stands in for ``self`` of ``BarlinkBar1Transport._bind_region`` / ``_resolve_region``: if either
    starts reading another attribute, the directed region would die on metal with an AttributeError -- pin it here."""
    src = (SRT / "distributed" / "device_communicators" / "barlink_bar1.py").read_text()
    provided = {"_cuda", "_holder", "bdfs", "rank", "patch_state", "_resolve_region"}
    assert _self_attrs(src, "_bind_region") <= provided, _self_attrs(src, "_bind_region") - provided
    assert _self_attrs(src, "_resolve_region") <= provided, _self_attrs(src, "_resolve_region") - provided
    ur = (SRT / "distributed" / "device_communicators" / "barlink_user_region.py").read_text()
    assert 'self.patch_state = BarlinkBar1Transport.patch_state' in ur and "_bind_region" in ur


def test_barlink_bar1_changes_add_no_broad_handler_the_poison_guard_would_have_to_allowlist():
    """The poison guard allowlists ``barlink_bar1.py`` handlers by LINE. formhp-va208-1026 had to touch the file (the BAR1
    slice's guarded mapping + the checked unregister); what the guard cares about is that no NEW broad ``except`` arrives
    with it -- the touched teardown lost two of them (they moved into ``barlink_iomap.release_mapping``, named)."""
    import subprocess

    out = subprocess.run(["git", "-C", str(SRT.parents[2]), "diff", "-U0", "wip/formhp-l-1025", "--",
                          "python/flliper/srt/distributed/device_communicators/barlink_bar1.py"],
                         capture_output=True, text=True)
    added = [ln for ln in out.stdout.splitlines() if ln.startswith("+") and not ln.startswith("+++")]
    assert not [ln for ln in added if "except Exception" in ln or "except BaseException" in ln or ln.strip() == "+except:"]


def test_construct_for_model_runner_selects_a_link_and_no_longer_guesses():
    src = (SRT / "formhp_construct.py").read_text()
    assert "_bar1_transport_of" not in src and "recv_window" not in src and "FormhpTransportUnavailable" not in src
    assert src.count("select_exchange_link(") == 1 and "make_transport=link.make" in src
    one = src[src.index("\ndef construct_for_model_runner("):]
    one = one[:one.index("\ndef ", 1)]
    assert one.count("xkw = exchange_kw_for(") == 1 and one.count("**xkw") == 2  # window sizing and construct_rank share the geometry knobs


def test_user_region_check_pattern_and_slot_agree_with_the_transport():
    ur = pytest.importorskip("flliper.srt.distributed.device_communicators.barlink_user_region")
    assert torch.equal(ur.user_region_check_pattern(2, 0, 65536), ft.check_pattern(2, 0, 65536))
    assert ur.USER_REGION_CHECK_SLOT == ft.CHECK_SLOT_BYTES


# --------------------------------------------------------------------------
# open_directed_region: the precondition vote, without a GPU (single-process gloo group)
# --------------------------------------------------------------------------
def test_open_directed_region_preconditions_are_a_uniform_none_with_a_reason(tmp_path):
    import torch.distributed as dist

    ur = pytest.importorskip("flliper.srt.distributed.device_communicators.barlink_user_region")
    if not dist.is_initialized():
        dist.init_process_group("gloo", init_method=f"file://{tmp_path}/pg", rank=0, world_size=1)
    g = dist.group.WORLD
    rep = {}
    assert ur.open_directed_region(g, torch.device("cpu"), [0, 0], [], report=rep) is None
    assert rep["stage"] == "precondition" and "2 sizes for 1 ranks" in rep["reason"]
    rep = {}
    assert ur.open_directed_region(g, torch.device("cpu"), [1 << 20], [(0, 0)], report=rep) is None
    assert rep["stage"] == "precondition" and "valid owners" in rep["reason"]
    rep = {}
    assert ur.open_directed_region(g, torch.device("cpu"), [1 << 20], [], report=rep) is None
    assert rep["stage"] == "precondition" and "no CUDA device" in rep["reason"]


# --------------------------------------------------------------------------
# the GPU probe's ping-pong, run on CPU over the real host-staged windows (protocol logic, no GPU)
# --------------------------------------------------------------------------
def test_the_gpu_probe_pingpong_runs_clean_over_host_staged_windows_on_cpu(tmp_path):
    import importlib.util

    path = SRT.parents[2] / "scripts" / "formhp" / "formhp_transport_probe.py"
    spec = importlib.util.spec_from_file_location("formhp_transport_probe", path)
    probe = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(probe)

    def rank(rv):
        link = ft.select_exchange_link(rv, 1 << 20, mode="host_staged", directory=str(tmp_path), log=lambda s: None)
        tr = link.make(rv.rank)
        win = tr.local_window(1 << 20)
        rows = []
        for n in (4096, 70000):
            rv.barrier()
            win[:128].zero_()
            rv.barrier()
            if rv.rank in (0, 1):
                rows.append(probe.pingpong(torch, tr, rv.rank, 0, 1, n, 20, torch.device("cpu"), win, timeout_s=20.0))
        return rows

    rows = run_ranks(rank, world=3)
    assert rows[0][0]["order_violations"] == 0 and rows[0][0]["timeouts"] == 0 and rows[0][0]["iters"] == 20
    assert rows[1][1]["order_violations"] == 0 and rows[1][1]["timeouts"] == 0
    assert "half_rtt_us_median" in rows[0][1] and rows[2] == []
