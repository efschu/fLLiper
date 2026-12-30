"""WP11 acceptance: the 3-process gloo/CPU trace test (pattern of the Form A
trace tests, ``test_qsa_form_a_dcp_s3c_239``: three REAL processes, a REAL gloo
communicator, every rank records the collectives it issues).

Three processes = host + two peers. The MoE path between them is the real WP4
exchange + WP11 forward over a SHARED-MEMORY transport (posted put + flag in
cross-process windows -- no collective, and gloo is only the boot / control
communicator). Asserted:

  * per communicator the collective sequence is IDENTICAL on all three ranks
    (boot all_gather_object + barrier, control phase, final barrier) -- the
    property that makes ranks hang when it breaks;
  * ZERO collectives in the MoE path on every rank (``CollectiveTrace``, plus a
    nested ``forbid`` tracer that would raise on the first one) over a decode
    pass, a prefill pass with sub-chunk credit and a short pass;
  * the instrument is not blind: a Form A carrier control phase on the same
    communicator records exactly one all_reduce per layer on every rank;
  * host and peers agree on every sequence number (flag traces shipped back to
    the parent, ``check_flag_agreement``), including the CPU door (host
    process, poller thread) whose seq is the protocol seq + 1;
  * the host's MoE outputs equal the dense fp32 reference, bit for bit.
"""

from __future__ import annotations

import os
import socket
import threading

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest
import torch
import torch.multiprocessing as mp

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=90, suite="base-a-test-cpu")

WORLD = 3
PASSES = (3, 10, 2)  # decode, prefill (2 sub-chunks of 8), short
DOOR_ROWS = 4


def _free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


class ShmTransport:
    """put + flag over cross-process shared-memory windows (what barlink's put
    is on the cards). ``stage`` hands the payload to ``put`` the way the WP4
    fake does."""

    ordered_puts = True

    def __init__(self, windows, rank):
        self.windows = windows
        self.rank = rank
        self._pending = None

    def stage(self, tensor):
        self._pending = tensor

    def put(self, dst, source_ptr, nbytes, offset=0):
        assert source_ptr == self._pending.data_ptr() and nbytes == self._pending.numel()
        self.windows[dst][offset : offset + nbytes] = self._pending

    def set_flag(self, dst, offset, value):
        self.windows[dst][offset : offset + 4].view(torch.uint32).fill_(value % (2**32))

    def read_flag(self, offset):
        return int(self.windows[self.rank][offset : offset + 4].view(torch.uint32).item())


def _events(trace):
    import dataclasses

    return [dataclasses.astuple(e) for e in trace.events]


def _worker(rank, port, windows, q_out):
    import torch.distributed as dist

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group("gloo", rank=rank, world_size=WORLD)
    try:
        import formhp_wp11_kit as kit
        from flliper.srt import formhp_worker_forward as fw
        from flliper.srt.form_a_worker_forward import publish_moe_input, receive_moe_input
        from flliper.srt.formhp_placement import TIER_CPU, TIER_HOST, TIER_PEER1, TIER_PEER2
        from flliper.srt.layers.moe import formhp_door as door
        from flliper.srt.layers.moe.formhp_exchange import FormhpExchangeV2

        tmap, W, geo = kit.make_tier_map(), kit.make_weights("exact"), kit.geometry()
        ex = FormhpExchangeV2(ShmTransport(windows, rank), geo, rank, dtype=kit.DT)
        ex.window = windows[rank]  # the shared segment IS this rank's window
        assert ex.exchange_mode == "put"
        trace = fw.FormhpFlagTrace(rank, "host" if rank == 0 else "peer")
        ct = fw.CollectiveTrace()
        out = {"rank": rank, "outputs": [], "served": 0}

        with ct.active():
            # ---- boot: collectives are allowed, and every rank issues the same
            decl = fw.formhp_declaration(tmap, ex)
            gathered = [None] * WORLD
            dist.all_gather_object(gathered, decl)
            fw.check_declarations(gathered)
            dist.barrier()
            n_boot = len(ct.ops)

            # ---- the MoE path: no collective, enforced by a nested forbid tracer
            with fw.CollectiveTrace(forbid=True).active():
                if rank == 0:
                    mailbox = door.BytesMailbox(door.MailboxLayout(max_rows=DOOR_ROWS, hidden=kit.H, topk=kit.K))
                    mirrors = fw.DoorAbortMirrors()
                    cpu_arena = kit.Arena(TIER_CPU, tmap, W)
                    tier = fw.DoorCpuTier(mailbox, mirrors, layers_per_round=kit.L)
                    poller = fw.DoorCpuPoller(
                        mailbox, mirrors,
                        lambda layer, x, rows, w: fw.reference_masked_partial(cpu_arena.apply, layer, x, rows, w),
                        layers_per_round=kit.L,
                    )
                    stop = threading.Event()
                    th = threading.Thread(target=lambda: poller.run(stop.is_set), daemon=True)
                    th.start()
                    host = fw.FormhpHostRuntime(
                        ex, tmap, fw.ReferenceTierExperts(kit.Arena(TIER_HOST, tmap, W).apply),
                        cpu_tier=tier,
                        cold_wave=lambda layer, h, s, w: fw.reference_masked_partial(cpu_arena.apply, layer, h, s, w),
                        trace=trace,
                    )
                    for T in PASSES:
                        rnd = host.round_no
                        for layer in range(kit.L):
                            h = kit.make_h(rnd, layer, T)
                            ids, w = kit.make_route(rnd, layer, T)
                            y = host.moe_forward(layer, h, ids, w, shared_out=kit.shared_out(W, h))
                            out["outputs"].append(y.float().numpy().copy())
                    stop.set()
                    th.join(10)
                    out["door_served"] = poller.served
                else:
                    tier_code = TIER_PEER1 if rank == 1 else TIER_PEER2
                    peer = fw.FormhpPeerRuntime(
                        ex, tmap, tier_code, fw.ReferenceTierExperts(kit.Arena(tier_code, tmap, W).apply),
                        trace=trace, deadline_s=60.0,
                    )
                    for _ in PASSES:
                        out["served"] = peer.serve_round()
                    out["rounds"] = peer.rounds_served
            n_moe = len(ct.ops)

            # ---- control: the Form A carrier on the same communicator IS seen
            def ar(t):
                dist.all_reduce(t)
                return t

            for layer in range(kit.L):
                if rank == 0:
                    publish_moe_input(torch.ones(2, kit.H), host_rank=0, carrier="all_reduce_zero", all_reduce=ar)
                else:
                    receive_moe_input(2, kit.H, dtype=torch.float32, device="cpu", host_rank=0,
                                      carrier="all_reduce_zero", all_reduce=ar)
            n_ctl = len(ct.ops)
            dist.barrier()

        out.update(
            per_group=ct.per_group(), ops=list(ct.ops), n_boot=n_boot, n_moe=n_moe, n_ctl=n_ctl,
            events=_events(trace),
        )
        q_out.put((rank, out))
    except Exception as exc:  # pragma: no cover - surfaced by the parent
        import traceback

        q_out.put((rank, "ERR " + traceback.format_exc() + repr(exc)))
    finally:
        dist.destroy_process_group()


@pytest.fixture(scope="module")
def run():
    import formhp_wp11_kit as kit
    from flliper.srt.layers.moe.formhp_exchange import FormhpExchangeGeometry  # noqa: F401

    geo = kit.geometry()
    nbytes = max(geo.required_host_window_bytes, geo.required_peer_window_bytes)
    windows = [torch.zeros(nbytes, dtype=torch.uint8).share_memory_() for _ in range(WORLD)]
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    port = _free_port()
    procs = [ctx.Process(target=_worker, args=(r, port, windows, q)) for r in range(WORLD)]
    for p in procs:
        p.start()
    got = {}
    for _ in range(WORLD):
        rank, res = q.get(timeout=240)
        got[rank] = res
    for p in procs:
        p.join(timeout=60)
    for r, res in got.items():
        assert not isinstance(res, str), f"rank {r}: {res}"
    return got


def test_per_communicator_collective_sequence_is_identical_on_every_rank(run):
    ref = run[0]["per_group"]
    assert ref  # boot + control phase happened on a real communicator
    for rank in (1, 2):
        assert run[rank]["per_group"] == ref, (rank, run[rank]["per_group"], ref)
    # boot: all_gather_object + barrier; control: L all_reduce; end: barrier
    import formhp_wp11_kit as kit

    assert ref["world"] == ["all_gather_object", "barrier"] + ["all_reduce"] * kit.L + ["barrier"]


def test_zero_collectives_in_the_moe_path_on_every_rank(run):
    for rank in (0, 1, 2):
        r = run[rank]
        assert r["n_moe"] == r["n_boot"], (rank, r["ops"][r["n_boot"] : r["n_moe"]])


def test_the_tracer_is_not_blind_the_form_a_carrier_control_is_recorded(run):
    import formhp_wp11_kit as kit

    for rank in (0, 1, 2):
        r = run[rank]
        control = [name for _g, name in r["ops"][r["n_moe"] : r["n_ctl"]]]
        assert control == ["all_reduce"] * kit.L  # one per layer, on every rank


def test_host_and_peers_agree_on_sequence_numbers_across_processes(run):
    import formhp_wp11_kit as kit
    from flliper.srt import formhp_worker_forward as fw

    def trace_of(rank):
        t = fw.FormhpFlagTrace(rank, "host" if rank == 0 else "peer")
        t.events = [fw.FlagEvent(*e) for e in run[rank]["events"]]
        return t

    host = trace_of(0)
    fw.check_flag_agreement(host, {1: trace_of(1), 2: trace_of(2)}, kit.L)
    total_windows = len(PASSES) * kit.L
    for r in (1, 2):
        assert run[r]["rounds"] == len(PASSES)
        assert len(trace_of(r).select("await_request")) >= total_windows
    assert {e.seq for e in host.select("put_request")} == set(range(total_windows))
    # the door lives in the host process: dense seq in the decode passes only
    # (pass 2 has 10 rows > the door's 4, so it uses the cold-wave hook)
    cpu = host.select("cpu_submit")
    assert len(cpu) == 2 * kit.L
    assert all(e.seq == e.round_no * kit.L + e.layer + 1 for e in cpu)
    assert run[0]["door_served"] == 2 * kit.L


def test_host_outputs_equal_the_dense_reference_bit_for_bit(run):
    import formhp_wp11_kit as kit

    W = kit.make_weights("exact")
    outs = run[0]["outputs"]
    assert len(outs) == len(PASSES) * kit.L
    i = 0
    for rnd, T in enumerate(PASSES):
        for layer in range(kit.L):
            h = kit.make_h(rnd, layer, T)
            ids, w = kit.make_route(rnd, layer, T)
            ref = kit.dense_reference(W, layer, h, ids, w).to(kit.DT).float()
            assert torch.equal(torch.from_numpy(outs[i]), ref), (rnd, layer)
            i += 1
