#!/usr/bin/env python3
"""S4c: host emulator for the Form B V100 experts peer (python/flliper/srt/layers/moe/formhp_v100_peer.py) -- SHM windows only.

Runs on the host in the V100 env, WITHOUT flliper (everything comes from the offsets of the handshake):
  ssh host 'cd /tmp && PYTHONDONTWRITEBYTECODE=1 nice -n 19 nvv /opt/flliper/v100/bin/python -I \
      /srv/rootfs/srv/flliper/wt-fl-v100-1106/tools/v100/v100_peer_emulator.py --scenario serve --ranks 3'

It plays the host side of FormhpExchangeV2 (put mode, pushed partials) for one or two V100 seats:
  * creates the test dir (default /dev/shm/v100peer-test-<id>), the detach board (DetachBoard format, host slot 0 with a
    heartbeat thread), the host window per seat (shm, flags initialised to counter_base) and writes the handshake (a golden
    file of tools/v100/v100_peer_golden_handshake.py, boot_id / deadlines overridden);
  * starts the peer (a child in the same nvv namespace, nice 19) and waits for reply "pinned" (probe read back through the
    emulator's own mapping of the peer window, layout / tier-map fingerprints recomputed) and "serving" (board slot SERVING);
  * per layer: header [seq, chunk, n_chunks, rows] | h bf16 | ids i32 | w f32 into the request slot of every seat, a full
    barrier, the arrival flag = use(round, layer, chunk); then spins on the partial flags in the host window, reads the
    partials (bf16 wire), raises the partial-consumed flag in the peer window. Round-trip per layer = request flag stored ->
    partial flag seen (perf_counter_ns, the emulator's CPU spin). SHM mode: the request side AND the partial side are HOST RAM
    (the peer spins on its window over PCIe, cudaHostRegister'd), not the V100's BAR1 -- these are host-RAM times;
  * after the peers have exited: the reference on the SAME card, formhp_v100_experts.V100Experts(...).partial() over the same
    experts, rounded to bf16 -- every recorded partial must be bit-identical.

Scenarios:
  serve    decode rounds M=1 and M=6 (and --prefill: a 100-row window + a 2-chunk window to the prefill seats only, the
           prefill=False seat skipped = the round resync), --ctrl (one seat): a COMMIT moving one V100 expert away, a PREPARE of
           other tiers (acks + fingerprints), then shutdown_seq -> clean exit (rc 0, reply "exited", board EXITED);
           --swap (one seat, S7): the handshake carries a swap mailbox (shm, SwapMailbox layout); LAND of a foreign expert y from a
           DOWN slot (its Marlin payload from the checkpoint), PREPARE of an own expert z into an UP slot (the bytes must equal the
           checkpoint's Marlin payload), COMMIT y in / z out, rounds, then LAND + COMMIT z back into the slot it vacated; the reference
           holds y too and follows every map version
  --format gguf|int4|fp8|mxfp4 (formhp-v100-formats-1107; default nvfp4 = everything as before): the handshake carries the kernel section of that
           checkpoint (--model-dir = a GGUF directory / an int4, FP8 or MXFP4 safetensors checkpoint of the SAME geometry as the golden:
           hidden 2560, inter 640, 512 experts, top 10), the swap mailbox payload is formhp_arena_1cat_raw's layout of that format, the PREPARE /
           LAND payload bytes are built straight from the checkpoint's raw blocks (checkpoint_payload), and the reference is
           formhp_v100_experts.make_experts(...) of that format compared by TOLERANCE (rel <= 5e-3), byte equality only for the PREPARE payload
  refuse   the prefill=False seat (rank 4) gets a prefill window: it must stop hard, naming prefill=False
  dead     the host's heartbeat stops (--dead-mode idle | midround): the peer must exit by itself within host_timeout_s
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import importlib.util
import json
import mmap
import os
import secrets
import struct
import subprocess
import sys
import threading
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
MOE = os.path.join(ROOT, "python", "flliper", "srt", "layers", "moe")
PEER_PY = os.path.join(MOE, "formhp_v100_peer.py")
FORMS_PY = os.path.join(MOE, "formhp_v100_forms.py")
RAW_PY = os.path.join(MOE, "formhp_arena_1cat_raw.py")
EXPERTS_PY = os.path.join(MOE, "formhp_v100_experts.py")
GOLDEN = os.path.join(HERE, "golden", "formhp_v100_handshake_golden_r{rank}_s4c.json")
BDF = {3: "0000:14:00.0", 4: "0000:11:00.0"}
SEQ = 2 ** 32
BOARD_MAGIC = 0x464F524D48505444
ST_EMPTY, ST_BOOT, ST_SERVING, ST_EXITED, ST_ERROR = 0, 1, 2, 3, 4
KIND_COMMIT, KIND_PREPARE, KIND_LAND = 0, 1, 2
INGEST_PY = os.path.join(MOE, "formhp_arena_1cat.py")
MB_DOWN, MB_UP, MB_HDR, MB_ALIGN = 0, 1, 64, 4096  # formhp_swap_cascade.SwapMailbox
_FENCE = threading.Lock()


def fence() -> None:
    """A locked instruction (lock acquire/release): orders the payload stores -- also non-temporal ones of a large memcpy --
    before the flag store that follows."""
    _FENCE.acquire()
    _FENCE.release()


def load_file(name: str, path: str):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def trim_tiers(hs, keep):
    """Shrink a golden for one card's VRAM: per layer keep the first keep[0] experts of tier 4 and keep[1] of tier 5 (in id order), move
    the rest to the CPU tier (tier 3, slot -1, the next cpu_row). Deterministic, so every seat's copy of the map stays the same; the
    handshake's experts list = its tier (+ prefill_tiers) of the trimmed map; fingerprint recomputed."""
    tm = hs["tier_map"]
    shape = tuple(tm["shape"])
    tof = np.frombuffer(base64.b64decode(tm["tier_of"]), np.uint8).reshape(shape).copy()
    sof = np.frombuffer(base64.b64decode(tm["slot_of"]), "<i2").reshape(shape).copy()
    cro = np.frombuffer(base64.b64decode(tm["cpu_row"]), "<i4").reshape(shape).copy()
    for L in range(shape[0]):
        for t, k in zip((4, 5), keep):
            ids = np.flatnonzero(tof[L] == t)
            for e in ids[k:]:
                tof[L, e], sof[L, e], cro[L, e] = 3, -1, int(cro[L].max()) + 1
    tm.update(tier_of=base64.b64encode(tof.tobytes()).decode(), slot_of=base64.b64encode(sof.astype("<i2").tobytes()).decode(),
              cpu_row=base64.b64encode(cro.astype("<i4").tobytes()).decode(), fingerprint=tier_digest(tof, sof, cro))
    mine = (hs["tier"], *hs.get("prefill_tiers", ()))
    hs["experts"] = {str(L): [int(e) for e in np.flatnonzero(np.isin(tof[L], mine))] for L in range(shape[0])}


def log(msg: str) -> None:
    print(f"[emu {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sno(a: int, b: int) -> bool:
    return (a - b) % SEQ < SEQ // 2


class EmuError(RuntimeError):
    pass


def write_json_atomic(path: str, obj) -> None:
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(obj, f, sort_keys=True)
    os.replace(tmp, path)


def tier_digest(tier_of, slot_of, cpu_row) -> str:
    h = hashlib.sha256()
    for t, dt in ((tier_of, "u1"), (slot_of, "<i2"), (cpu_row, "<i4")):
        a = np.ascontiguousarray(t, dtype=dt)
        h.update(str(tuple(a.shape)).encode())
        h.update(a.tobytes())
    return h.digest()[:8].hex()


def layout_fp(hs) -> str:
    keep = {k: hs[k] for k in ("geometry", "host_window_map", "peer_window_map", "control", "flags")}
    return hashlib.sha256(json.dumps(keep, sort_keys=True).encode()).hexdigest()[:16]


class Shm:
    def __init__(self, path: str, size: int, create: bool):
        fd = os.open(path, os.O_RDWR | (os.O_CREAT if create else 0), 0o600)
        try:
            if create and os.fstat(fd).st_size < size:
                os.ftruncate(fd, size)
            self.mm = mmap.mmap(fd, size, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
        finally:
            os.close(fd)
        self.path, self.size = path, size
        self.u32 = np.frombuffer(self.mm, dtype=np.uint32, count=size // 4)

    def close(self):
        del self.u32
        self.mm.close()


class Board:
    """formhp_detach.DetachBoard: header [magic, world, shutdown_seq, shutdown_ns, ...], slot r at 64 + 256 r:
    [pid, beat_seq, beat_ns, state, exit_code, t_state_ns], reason at +64."""

    def __init__(self, path: str, world: int):
        self.shm = Shm(path, 64 + 256 * world, True)
        self.u = np.frombuffer(self.shm.mm, dtype=np.uint64)
        self.u[1] = world
        self.u[0] = BOARD_MAGIC
        self._stop = threading.Event()

    def w(self, r, k):
        return (64 + 256 * r) // 8 + k

    def host_serving(self, rank=0):
        self.u[self.w(rank, 0)] = os.getpid()
        self.beat(rank)
        self.u[self.w(rank, 5)] = time.monotonic_ns()
        self.u[self.w(rank, 3)] = ST_SERVING

        def run():
            while not self._stop.wait(0.1):
                self.beat(rank)
        self._t = threading.Thread(target=run, daemon=True)
        self._t.start()

    def beat(self, rank=0):
        self.u[self.w(rank, 2)] = time.monotonic_ns()
        self.u[self.w(rank, 1)] = int(self.u[self.w(rank, 1)]) + 1

    def stop_heartbeat(self):
        self._stop.set()

    def request_shutdown(self):
        self.u[3] = time.monotonic_ns()
        self.u[2] = int(self.u[2]) + 1

    def state(self, r):
        return int(self.u[self.w(r, 3)])

    def reason(self, r):
        off = 64 + 256 * r + 64
        return bytes(self.shm.mm[off: off + 192]).split(b"\0", 1)[0].decode("utf-8", "replace")


class Seat:
    """One V100 peer seen from the host: its handshake, both windows, the flag formula, the request / partial wire."""

    def __init__(self, rank: int, d: str, board: Board, args, bdf: str):
        with open(GOLDEN.format(rank=rank) if not args.golden else args.golden.format(rank=rank)) as f:
            hs = json.load(f)
        hs["boot_id"] = f"s4c-{args.run_id}-r{rank}"
        if args.form == "grouped":  # formhp-v100-generic-1106: the generic form on the same golden (kernel section + the peer's switch)
            hs["kernel"] = {"format": "nvfp4", "form": "grouped", "act": "fp16", "n_experts": 512, "max_experts_per_layer": 512}
        self.fmt = getattr(args, "format", "nvfp4")
        self.sel = None
        if self.fmt != "nvfp4":   # formhp-v100-formats-1107: the checkpoint's kernel section; the model dir is the format's checkpoint
            F_ = load_file("formhp_v100_forms", FORMS_PY)
            self.sel = F_.select_for_checkpoint(args.model_dir)
            if self.sel.format != self.fmt:
                raise EmuError(f"--format {self.fmt} but {args.model_dir} is {self.sel.format}")
            hs["kernel"] = self.sel.handshake()
            hs["model_dir"] = args.model_dir
        hs["deadline_s"] = float(args.deadline_s)
        hs["host_timeout_s"] = float(args.host_timeout_s)
        if getattr(args, "trim_tiers", None):
            trim_tiers(hs, [int(x) for x in args.trim_tiers.split(",")])
        # a golden written for the container (S5d: /models/..., formhp-detach-golden.board): this emulator's board and model path
        hs["board"] = dict(hs["board"], path="formhp-detach-v100.board")
        if not os.path.isdir(hs["model_dir"]):
            hs["model_dir"] = args.model_dir
        if args.buckets:
            hs["decode_buckets"] = [int(x) for x in args.buckets.split(",")]
        if getattr(args, "compact4", False):
            # formhp-pfcompact-1106: the x4 (rank 4) takes PREFILL rows, compact (only its hit rows), pushed; the x16 holds no mirror
            hs.pop("prefill_tiers", None)
            if rank == 4:
                hs["prefill"], hs["prefill_rows"] = True, "compact"
            tm0 = hs["tier_map"]
            tof0 = np.frombuffer(base64.b64decode(tm0["tier_of"]), np.uint8).reshape(tuple(tm0["shape"]))
            hs["experts"] = {str(L): [int(e) for e in np.flatnonzero(tof0[L] == hs["tier"])] for L in range(tof0.shape[0])}
        self.hs, self.rank, self.d, self.board, self.bdf = hs, rank, d, board, bdf
        self.seat, self.tier, self.prefill = hs["seat"], hs["tier"], hs["prefill"]
        self.compact = hs.get("prefill_rows", "full") == "compact"
        self.compact_rows = []  # (dense rows, n) per compact prefill chunk the emulator put
        g = hs["geometry"]
        self.L, self.D, self.H, self.K = g["layers_per_round"], g["buffer_depth"], g["hidden_size"], g["top_k"]
        self.maxdec, self.sub, self.U = g["max_decode_rows"], g["prefill_sub_chunk_rows"], g["max_uses_per_window"]
        fl = hs["flags"]
        self.cb = fl["counter_base"]
        self.elt = {"decode": {"bf16": 2, "fp32": 4}[fl["partial_dtype"]["decode"]],
                    "prefill": {"bf16": 2, "fp32": 4}[fl["partial_dtype"]["prefill"]]}
        pm, hm = hs["peer_window_map"], hs["host_window_map"]
        self.req_flags, self.cons_flags, self.req_slots = pm["req_arrive_flags"], pm["part_consumed_flags"], pm["req_slots"]
        self.req_chunk = pm["req_chunk_bytes"]
        sm = next(x for x in hm["seats"] if x["rank"] == rank)
        assert sm["seat"] == self.seat
        self.part_flags, self.part_slots, self.req_consumed = sm["part_arrive_flags"], sm["part_slots"], hm["req_consumed_flags"]
        self.part_chunk = hm["part_chunk_bytes"]
        self.ctl = hs["control"]
        tm = hs["tier_map"]
        shape = tuple(tm["shape"])
        self.tier_of = np.frombuffer(base64.b64decode(tm["tier_of"]), np.uint8).reshape(shape).copy()
        self.slot_of = np.frombuffer(base64.b64decode(tm["slot_of"]), "<i2").reshape(shape).copy()
        self.cpu_row = np.frombuffer(base64.b64decode(tm["cpu_row"]), "<i4").reshape(shape).copy()
        if tier_digest(self.tier_of, self.slot_of, self.cpu_row) != tm["fingerprint"]:
            raise EmuError(f"rank {rank}: golden tier-map fingerprint does not digest")
        self.experts = {int(k): v for k, v in hs["experts"].items()}
        #: S5d prefill mirror: tiers this seat also computes in PREFILL windows (decode = its own tier only)
        self.pf_tiers = tuple(hs.get("prefill_tiers", ()))
        self.tier_of0 = self.tier_of.copy()
        # host window (shm) with every flag word at counter_base; the ack flag too (control seq = counter_base + n_sent)
        hw = hs["host_window"]
        self.host = Shm(os.path.join(d, hw["path"]), hw["size"], True)
        self.host.u32[: hm["flag_bytes"] // 4] = self.cb
        self.host.u32[self.ctl["ack_flag"] // 4] = self.cb
        self.peer = Shm(os.path.join(d, hs["peer_window"]["path"]), g["window_bytes"], True)  # the peer grows it to its size
        self.n_sent = 0
        self.proc = None
        self.logf = os.path.join(d, f"peer-r{rank}.log")
        self.reply = None
        self.map_version = 0  # bumped by every COMMIT the emulator sends (the reference follows it)
        self.extra = {}  # layer -> experts swapped in (the reference loads them too, unrouted until their COMMIT)
        self.mb = None
        if getattr(args, "swap", False):
            if self.sel is not None:
                nb = load_file("formhp_arena_1cat_raw", RAW_PY).payload_nbytes(self.sel, args.model_dir)
            else:
                G = load_file("formhp_arena_1cat", INGEST_PY)
                nb = G.marlin_codec().nbytes
            n_seats, slots = len(g["peers"]), 4
            stride = -(-(MB_HDR + nb) // MB_ALIGN) * MB_ALIGN
            size = n_seats * 2 * slots * stride
            path = os.path.join(d, f"formhp-swaps-test-r{rank}")
            self.mb = Shm(path, size, True)
            self.mb_seat, self.mb_slots, self.mb_stride, self.mb_nb = self.seat, slots, stride, nb
            hs["swap"] = {"kind": "shm", "path": os.path.basename(path), "size": size, "n_seats": n_seats, "seat": self.seat,
                          "slots": slots, "stride": stride, "payload_bytes": nb, "spare_per_layer": int(args.spare)}

    # -- swap mailbox (formhp_swap_cascade.SwapMailbox: header int32 job, layer, expert, valid -- valid last; payload at +64)
    def mb_base(self, direction, k):
        return ((self.mb_seat * 2 + direction) * self.mb_slots + k) * self.mb_stride

    def mb_put(self, direction, k, job, layer, expert, payload: bytes):
        b = self.mb_base(direction, k)
        struct.pack_into("<4i", self.mb.mm, b, 0, 0, 0, 0)
        self.mb.mm[b + MB_HDR: b + MB_HDR + len(payload)] = payload
        fence()
        struct.pack_into("<3i", self.mb.mm, b, job, layer, expert)
        fence()
        struct.pack_into("<i", self.mb.mm, b + 12, 1)

    def mb_get(self, direction, k):
        b = self.mb_base(direction, k)
        return struct.unpack_from("<4i", self.mb.mm, b), bytes(self.mb.mm[b + MB_HDR: b + MB_HDR + self.mb_nb])

    # -- protocol arithmetic (the handshake's flag formula)
    def use(self, r, layer, k):
        if k // self.D >= self.U:
            raise EmuError(f"chunk {k}: max_uses_per_window {self.U}")
        return (self.cb + (r * self.L + layer) * self.U + k // self.D + 1) % SEQ

    def seq(self, r, layer):
        return (r * self.L + layer) % SEQ

    # -- process
    def start(self, args):
        write_json_atomic(os.path.join(self.d, f"formhp-v100-handshake-r{self.rank}.json"), self.hs)
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
        if args.form == "grouped":
            env["FLLIPER_FORMHP_V100_FORM"] = "grouped"
        if args.readback is not None:
            env["FLLIPER_V100_READBACK"] = str(args.readback)
        cmd = ["nice", "-n", "19", sys.executable, "-I", PEER_PY, "--shm-dir", self.d, "--rank", str(self.rank), "--bdf", self.bdf,
               "--wait-s", "60"]
        self.lf = open(self.logf, "w")
        self.proc = subprocess.Popen(cmd, stdout=self.lf, stderr=subprocess.STDOUT, env=env)
        log(f"rank {self.rank}: peer pid {self.proc.pid} on {self.bdf} ({' '.join(cmd[3:])})")

    def tail(self, n=25):
        try:
            with open(self.logf) as f:
                return "".join(f.readlines()[-n:])
        except OSError:
            return ""

    def alive(self):
        if self.proc is not None and self.proc.poll() is not None:
            raise EmuError(f"rank {self.rank}: peer exited rc {self.proc.returncode}\n{self.tail()}")

    def read_reply(self):
        p = os.path.join(self.d, f"formhp-v100-reply-r{self.rank}.json")
        try:
            with open(p) as f:
                r = json.load(f)
        except (OSError, ValueError):
            return None
        return r if r.get("boot_id") == self.hs["boot_id"] else None

    def wait_state(self, want, timeout_s):
        t0 = time.time()
        while time.time() - t0 < timeout_s:
            r = self.read_reply()
            if r is not None and r.get("state") == "error":
                raise EmuError(f"rank {self.rank}: reply error: {r.get('error')}\n{self.tail()}")
            if r is not None and r.get("state") in want:
                return r
            self.alive()
            time.sleep(0.05)
        raise EmuError(f"rank {self.rank}: no reply {want} in {timeout_s}s\n{self.tail()}")

    def join_checks(self, r):
        """After 'pinned': map the peer window at its size, read the probe through it, compare the fingerprints."""
        pw = r["peer_window"]
        if pw.get("kind") != "shm":
            raise EmuError(f"rank {self.rank}: reply peer_window {pw}")
        self.peer.close()
        self.peer = Shm(pw["path"], pw["size"], False)
        got = bytes(self.peer.mm[r["probe"]["offset"]: r["probe"]["offset"] + 16]).hex()
        if got != r["probe"]["hex"]:
            raise EmuError(f"rank {self.rank}: probe {got} != {r['probe']['hex']}")
        if r["fingerprint"]["layout"] != layout_fp(self.hs) or r["fingerprint"]["tier_map"] != self.hs["tier_map"]["fingerprint"]:
            raise EmuError(f"rank {self.rank}: fingerprints {r['fingerprint']} vs layout {layout_fp(self.hs)} "
                           f"tier map {self.hs['tier_map']['fingerprint']}")
        if (r["seat"], r["tier"], r["rank"]) != (self.seat, self.tier, self.rank):
            raise EmuError(f"rank {self.rank}: reply seat/tier {r['seat']}/{r['tier']}")
        # the peer initialised its flag words to counter_base
        n = -(-(8 * self.D) // 16) * 4
        if any(int(x) != self.cb for x in self.peer.u32[:n]):
            raise EmuError(f"rank {self.rank}: peer window flags {list(self.peer.u32[:n])} != counter_base {self.cb}")

    # -- wire
    def put_request(self, r, layer, k, n, rows, h_b, ids_b, w_b, deadline_s=5.0):
        slot, use = k % self.D, self.use(r, layer, k)
        word = rows
        if self.compact and (n > 1 or rows > self.maxdec):
            # formhp-pfcompact-1106: only the rows whose top-k hit this seat's tier, ascending; word 3 = 1<<31 | rows<<16 | n
            ids = np.frombuffer(ids_b, "<i4").reshape(rows, self.K)
            hit = np.flatnonzero((self.tier_of[layer][ids] == self.tier).any(1))
            h_b = b"".join(h_b[i * self.H * 2:(i + 1) * self.H * 2] for i in hit)
            ids_b = b"".join(ids_b[i * self.K * 4:(i + 1) * self.K * 4] for i in hit)
            w_b = b"".join(w_b[i * self.K * 4:(i + 1) * self.K * 4] for i in hit)
            word = (1 << 31) | (rows << 16) | len(hit)
            self.compact_rows.append((rows, len(hit)))
            self.ridx = getattr(self, "ridx", {})
            self.ridx[(r, layer, k)] = hit
        if k >= self.D:  # credit: the peer consumed chunk k - D of this slot
            self.spin(self.host, self.req_consumed[slot], (use - 1) % SEQ, deadline_s, f"credit r{r} L{layer} k{k}")
        off = self.req_slots[slot]
        mm = self.peer.mm
        struct.pack_into("<4I", mm, off, self.seq(r, layer), k, n, word)
        a = off + 16
        mm[a: a + len(h_b)] = h_b
        a += len(h_b)
        mm[a: a + len(ids_b)] = ids_b
        a += len(ids_b)
        mm[a: a + len(w_b)] = w_b
        fence()
        self.peer.u32[self.req_flags[slot] // 4] = use
        return time.perf_counter_ns()

    def spin(self, shm, off, want, deadline_s, what):
        u = shm.u32
        i = off // 4
        t0 = time.monotonic()
        n = 0
        while not sno(int(u[i]), want):
            n += 1
            if (n & 4095) == 0:
                if time.monotonic() - t0 > deadline_s:
                    raise EmuError(f"rank {self.rank}: {what}: flag {int(u[i])} did not reach {want} in {deadline_s}s\n{self.tail()}")
                self.alive()
        return time.perf_counter_ns()

    def partial_ready(self, r, layer, k):
        return sno(int(self.host.u32[self.part_flags[k % self.D] // 4]), self.use(r, layer, k))

    def read_partial(self, r, layer, k, n, rows):
        slot = k % self.D
        off = self.part_slots[slot]
        hdr = struct.unpack_from("<4I", self.host.mm, off)
        pf = n > 1 or rows > self.maxdec
        if self.compact and pf:
            hit = self.ridx.pop((r, layer, k))
            want = (self.seq(r, layer), k, n, (1 << 31) | (rows << 16) | len(hit))
            if hdr != want:
                raise EmuError(f"rank {self.rank}: compact partial header {hdr} at r{r} L{layer} k{k}, expected {want}")
            eb = self.elt["prefill"]
            got = bytes(self.host.mm[off + 16: off + 16 + len(hit) * self.H * eb])
            dense = bytearray(rows * self.H * eb)  # +0.0 rows where the seat has no hit: the dense partial, scattered by ridx
            for j, i in enumerate(hit):
                dense[i * self.H * eb:(i + 1) * self.H * eb] = got[j * self.H * eb:(j + 1) * self.H * eb]
            self.peer.u32[self.cons_flags[slot] // 4] = self.use(r, layer, k)
            return bytes(dense)
        if hdr != (self.seq(r, layer), k, n, rows):
            raise EmuError(f"rank {self.rank}: partial header {hdr} at r{r} L{layer} k{k}, expected {(self.seq(r, layer), k, n, rows)}")
        pf = n > 1 or rows > self.maxdec
        nb = rows * self.H * self.elt["prefill" if pf else "decode"]
        data = bytes(self.host.mm[off + 16: off + 16 + nb])
        self.peer.u32[self.cons_flags[slot] // 4] = self.use(r, layer, k)  # partial consumed (the peer's xwin / credit wait)
        return data

    # -- control
    def send_record(self, kind, cells, fp_after_hex, job=0):
        self.n_sent += 1
        want = (self.cb + self.n_sent) % SEQ
        c = self.ctl
        hdr = struct.pack("<4I", want, len(cells), kind, job) + bytes.fromhex(fp_after_hex) + b"\0" * 8
        body = np.ascontiguousarray(cells, dtype="<i4").tobytes()
        mm = self.peer.mm
        mm[c["inbox_header"]: c["inbox_header"] + 32] = hdr
        mm[c["inbox_cells"]: c["inbox_cells"] + len(body)] = body
        fence()
        self.peer.u32[c["inbox_flag"] // 4] = want
        return want

    def ack(self, want, deadline_s=5.0):
        self.spin(self.host, self.ctl["ack_flag"], want, deadline_s, f"ack of record {want}")
        return bytes(self.host.mm[self.ctl["ack_fp"]: self.ctl["ack_fp"] + 8]).hex()


# =====================================================================================================================================
class Run:
    def __init__(self, seats, args):
        self.seats, self.args = seats, args
        self.rng = np.random.default_rng(args.seed)
        self.r = 0
        self.records = []  # (map_versions, rows, n, h_b, ids_b, w_b, {rank: partial bytes}, layer)
        self.times = {}  # phase -> {"layer": {rank: [ns]}, "layer0": {rank: [ns]}, "round": [ns]}
        self.force = {}  # layer -> expert id every request of that layer carries in row 0 (the ctrl phase's moved expert)

    def make_request(self, layer, rows):
        """h ~ N(0, 1) bf16, ids: per row 0..2 hits on each V100 tier's experts of this layer, the rest from the other tiers,
        w: positive, sums to 1 (the host router's renormalised top-10)."""
        import torch

        K = self.seats[0].K
        tof = self.seats[0].tier_of[layer]
        v100 = {t: np.flatnonzero(tof == t) for t in (4, 5)}
        other = np.flatnonzero((tof != 4) & (tof != 5))
        ids = np.empty((rows, K), np.int32)
        for i in range(rows):
            pick = []
            for t in (4, 5):
                if t == 5 and getattr(self, "no_tier5", False):
                    continue  # formhp-pfcompact-1106: a window without one x4 hit (every compact chunk n = 0)
                pick += list(self.rng.choice(v100[t], size=int(self.rng.integers(0, 3)), replace=False))
            pick += list(self.rng.choice(other, size=K - len(pick), replace=False))
            ids[i] = self.rng.permutation(np.array(pick, np.int32))
        for j, fe in enumerate(self.force.get(layer, ())):
            if fe not in ids[0]:
                ids[0, j] = fe
        w = self.rng.random((rows, K)).astype(np.float32) + 0.05
        w /= w.sum(1, keepdims=True)
        h = torch.from_numpy(self.rng.standard_normal((rows, self.seats[0].H)).astype(np.float32)).bfloat16()
        return h.view(torch.int16).numpy().tobytes(), ids.astype("<i4").tobytes(), w.astype("<f4").tobytes()

    def round(self, rows, phase, seats=None, record=True, layers=None, chunk_rows=None):
        """One round over all layers (``layers``: a prefix) to ``seats``; the other seats are skipped (their round counter
        stays behind: the round resync). Prefill rounds are split into sub-chunks like plan_chunks."""
        seats = seats or self.seats
        H, KB = seats[0].H, seats[0].K * 4
        sub = seats[0].sub
        plan = [(s, min(sub, rows - s)) for s in range(0, rows, sub)]
        n = len(plan)
        r = self.r
        reqs = [self.make_request(L, rows) for L in range(seats[0].L)]
        tm = self.times.setdefault(phase, {"layer": {}, "layer0": {}, "round": []})
        t_round0 = None
        for L in (layers if layers is not None else range(seats[0].L)):
            h_b, ids_b, w_b = reqs[L]
            t_put = {}
            for s in seats:
                for k, (a, c) in enumerate(plan):
                    t_put[(s.rank, k)] = s.put_request(r, L, k, n, c, h_b[a * H * 2:(a + c) * H * 2], ids_b[a * KB:(a + c) * KB],
                                                       w_b[a * KB:(a + c) * KB])
            if t_round0 is None:
                t_round0 = min(t_put.values())
            # spin on every (seat, chunk) partial flag; first-seen time each
            pend = {(s.rank, k): (s.host.u32, s.part_flags[k % s.D] // 4, s.use(r, L, k)) for s in seats for k in range(n)}
            seen = {}
            t0 = time.monotonic()
            spins = 0
            while pend:
                for key, (u, i, want) in list(pend.items()):
                    if (int(u[i]) - want) % SEQ < SEQ // 2:
                        seen[key] = time.perf_counter_ns()
                        del pend[key]
                spins += 1
                if (spins & 1023) == 0:
                    for s in seats:
                        s.alive()
                    if time.monotonic() - t0 > self.args.deadline_s:
                        raise EmuError(f"round {r} layer {L}: partials {sorted(pend)} missing after {self.args.deadline_s}s\n"
                                       + "\n".join(s.tail(8) for s in seats))
            parts = {}
            for s in seats:
                parts[s.rank] = b"".join(s.read_partial(r, L, k, n, c) for k, (a, c) in enumerate(plan))
                rtt = max(seen[(s.rank, k)] - t_put[(s.rank, k)] for k in range(n))
                (tm["layer0"] if L == 0 else tm["layer"]).setdefault(s.rank, []).append(rtt)
            if record:
                self.records.append(({s.rank: s.map_version for s in seats}, rows, h_b, ids_b, w_b, parts, L,
                                     n > 1 or rows > seats[0].maxdec))
        tm["round"].append(time.perf_counter_ns() - t_round0)
        self.r += 1
        if self.args.gap_ms:
            time.sleep(self.args.gap_ms / 1000.0)


def pct(xs, q):
    return float(np.percentile(np.asarray(xs, np.float64), q)) / 1000.0 if xs else float("nan")


def summarize(run, out):
    rows = []
    for phase, tm in run.times.items():
        for rank in sorted(tm["layer"] or tm["layer0"]):
            lay = tm["layer"].get(rank, [])
            l0 = tm["layer0"].get(rank, [])
            rows.append(dict(phase=phase, rank=rank, n_layers=len(lay), p50=pct(lay, 50), p90=pct(lay, 90), p99=pct(lay, 99),
                             max=pct(lay, 100), l0_p50=pct(l0, 50), round_p50_ms=pct(tm["round"], 50) / 1000.0))
    for x in rows:
        log(f"RTT {x['phase']:>12s} rank {x['rank']}: layers 1..47 p50 {x['p50']:.1f} p90 {x['p90']:.1f} p99 {x['p99']:.1f} "
            f"max {x['max']:.1f} us (n={x['n_layers']}); layer 0 p50 {x['l0_p50']:.1f} us; round p50 {x['round_p50_ms']:.2f} ms")
    out["rtt"] = rows


def verify(run, seats, out, ctrl_moves):
    """The reference on the same card (the peers are gone): V100Experts.partial() of the same experts, bf16 -- bit-identical (nvfp4); the other
    formats' libraries by tolerance."""
    import torch

    spec = importlib.util.spec_from_file_location("formhp_v100_experts", EXPERTS_PY)
    X = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(X)
    res = {}

    def same(a, b):
        """nvfp4: the same library on the same card -> bit-identical (as before). Every other format: kernel results compare by TOLERANCE
        (no bit-equality of computed results; the sm_70 kernels of gguf / int4 accumulate with atomics)."""
        if all(t.fmt == "nvfp4" for t in seats):
            return torch.equal(a.view(torch.int16), b.view(torch.int16))
        a, b = a.float(), b.float()
        return bool((a - b).norm() <= 5e-3 * (b.norm() + 1e-9))

    for s in seats:
        idx = next(i for i in range(torch.cuda.device_count())
                   if int(torch.cuda.get_device_properties(i).pci_bus_id) == int(s.bdf.split(":")[1], 16))
        dev = torch.device("cuda", idx)
        t0 = time.time()
        assign = {L: list(v) + [e for e in s.extra.get(L, []) if e not in v] for L, v in s.experts.items()}
        if s.sel is not None:   # formhp-v100-formats-1107: the reference in the peer's format (gguf / int4 / fp8 / mxfp4)
            lib = X.make_experts(s.hs["model_dir"], assign, dev, selection=s.sel, log=None, negative_control=False)
        elif s.hs.get("kernel", {}).get("form") == "grouped":  # formhp-v100-generic-1106: the reference in the peer's form
            F_ = X.load_forms()
            sel = F_.select("nvfp4", F_.geometry_from_checkpoint(s.hs["model_dir"]), env={F_.FORM_ENV: "grouped"})
            lib = X.make_experts(s.hs["model_dir"], assign, dev, selection=sel, log=None, negative_control=False)
        else:
            lib = X.V100Experts(s.hs["model_dir"], assign, dev, log=None, negative_control=False)
        log(f"rank {s.rank}: reference library on {dev} ({s.bdf}) loaded in {time.time() - t0:.1f}s")
        for L, ex in s.extra.items():  # swapped-in experts: unrouted until their COMMIT
            for e in ex:
                if e not in s.experts[L]:
                    lib.g2l[lib.li[L], e] = -1
        # the peer's views at boot: DECODE = the experts of its own tier, PREFILL = + the mirrored tiers (S5d)
        g2l_all = lib.g2l.clone()
        views0 = {}
        for kind, tiers in (("decode", (s.tier,)), ("prefill", (s.tier, *s.pf_tiers))):
            gv = g2l_all.clone()
            for L in lib.layers:
                for e in lib.experts[L]:
                    if int(s.tier_of0[L, e]) not in tiers:
                        gv[lib.li[L], e] = -1
            views0[kind] = gv
        n_ok = n_bad = n_zero = 0
        worst = None
        cur = None
        cnt = {"decode": 0, "prefill": 0, "mirror_hit_prefill": 0, "mirror_hit_decode_excluded": 0}
        views = {}
        for vers, rows, h_b, ids_b, w_b, parts, L, pf in run.records:
            if s.rank not in parts:
                continue
            v = vers[s.rank]
            if v != cur:  # the map version this window was served with
                for kind, g0 in views0.items():
                    gv = g0.clone()
                    for moves in ctrl_moves[:v]:
                        for (ML, Me, live) in moves:
                            if Me in lib.experts[ML]:  # a move of the swapping seat's experts; another seat does not load them
                                gv[lib.li[ML], Me] = lib.experts[ML].index(Me) if live else -1
                    views[kind] = gv
                cur = v
            h = torch.frombuffer(bytearray(h_b), dtype=torch.bfloat16).view(rows, s.H).to(dev)
            ids = torch.frombuffer(bytearray(ids_b), dtype=torch.int32).view(rows, s.K).to(dev)
            w = torch.frombuffer(bytearray(w_b), dtype=torch.float32).view(rows, s.K).to(dev)
            kind = "prefill" if pf else "decode"
            cnt[kind] += 1
            refs = {}
            for kk in (("decode", "prefill") if s.pf_tiers else (kind,)):
                lib.g2l.copy_(views[kk])
                refs[kk] = lib.partial(L, h, ids, w).to(torch.bfloat16).cpu()
            ref = refs[kind]
            if s.pf_tiers and not same(refs["decode"], refs["prefill"]):
                cnt["mirror_hit_prefill" if pf else "mirror_hit_decode_excluded"] += 1
            got = torch.frombuffer(bytearray(parts[s.rank]), dtype=torch.bfloat16).view(rows, s.H)
            if same(ref, got):
                n_ok += 1
                n_zero += int(not bool(ref.float().abs().sum() > 0))
            else:
                n_bad += 1
                d = (ref.float() - got.float()).abs().max().item()
                if worst is None or d > worst[0]:
                    worst = (d, L, rows, int((ref.view(torch.int16) != got.view(torch.int16)).sum()))
        res[s.rank] = dict(windows=n_ok + n_bad, bitequal=n_ok, differ=n_bad, all_zero=n_zero, worst=worst, **cnt,
                           pf_tiers=list(s.pf_tiers), prefill_seat=bool(s.prefill))
        log(f"VERIFY rank {s.rank}: {n_ok}/{n_ok + n_bad} windows {'bit-identical' if s.fmt == 'nvfp4' else 'within tolerance'} to partial() in bf16 ({n_zero} without a hit), "
            f"worst {worst}; windows {cnt} (pf_tiers {list(s.pf_tiers)})")
        del lib
        torch.cuda.empty_cache()
    out["verify"] = res
    ok = all(v["differ"] == 0 and v["windows"] > 0 for v in res.values())
    for rk, v in res.items():
        if not v["prefill_seat"] and v["prefill"]:
            ok = False
            log(f"FAIL rank {rk}: a prefill=False seat served {v['prefill']} prefill windows")
        if v["pf_tiers"] and v["prefill"] and not v["mirror_hit_prefill"]:
            ok = False
            log(f"FAIL rank {rk}: mirror holder, but no prefill window carried a mirrored-tier contribution")
    return ok


def stop_and_check(seats, board, how, timeout_s):
    t0 = time.time()
    if how == "shutdown":
        board.request_shutdown()
    elif how == "dead":
        board.stop_heartbeat()
    res = {}
    for s in seats:
        try:
            rc = s.proc.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            s.proc.kill()  # our own child, exact pid
            raise EmuError(f"rank {s.rank}: did not exit within {timeout_s}s after {how}\n{s.tail()}")
        r = s.read_reply() or {}
        res[s.rank] = dict(rc=rc, t_s=round(time.time() - t0, 2), reply=r.get("state"), reason=r.get("reason"), error=r.get("error"),
                           board=board.state(s.rank), board_reason=board.reason(s.rank), stats=r.get("stats"))
        log(f"rank {s.rank}: exit rc {rc} after {res[s.rank]['t_s']}s, reply {r.get('state')} ({r.get('reason') or r.get('error')}), "
            f"board {board.state(s.rank)} '{board.reason(s.rank)}', stats {r.get('stats')}")
    return res


def swap_phase(run, s, ctrl_moves):
    """S7, in the host's order for a partner arena built full (spare 0): the ring first -- PREPARE z (UP slot 1, bytes = the checkpoint's
    Marlin payload), COMMIT z -> CPU (its local slot freed) --, LAND y (DOWN slot 0) into that host slot, COMMIT y in, rounds (decode,
    prefill to the prefill seats); then y out the same way and z back into the slot y vacated (the release fence). Every record goes
    to every seat, every ack is checked against the host's digest."""
    G = load_file("formhp_arena_1cat", INGEST_PY)
    X = load_file("formhp_v100_experts", EXPERTS_PY)
    md = s.hs["model_dir"]
    L, job = 7, 21
    tof = s.tier_of[L]
    y = int(np.flatnonzero((tof != s.tier) & (tof != 4) & (tof != 5))[0])
    z = int(np.flatnonzero(tof == s.tier)[0])  # an expert of this seat's OWN tier (a mirror holder also lists mirrored ones)
    z_slot = int(s.slot_of[L, z])

    def payload(e):
        if s.sel is not None:   # formhp-v100-formats-1107: the checkpoint's raw blocks as the format's payload (what a sender holding the checkpoint writes)
            R_ = load_file("formhp_arena_1cat_raw", RAW_PY)
            return R_.checkpoint_payload(s.sel, md, L, e).numpy().tobytes()
        raw = X.load_layer_raw(md, L, [e])[e]
        return G.marlin_to_payload(*G.checkpoint_to_marlin(raw)).numpy().tobytes()

    def record(kind, cells, fp, j, phase, rounds=2):
        want = s.send_record(kind, np.array(cells, np.int32), fp, job=j)
        log(f"swap: {phase} record {want} sent ({len(cells)} cells, job {j})")
        for _ in range(rounds):
            run.round(6, phase)
        t0 = time.time()
        try:
            got = s.ack(want, 20.0)
        except EmuError as exc:
            raise EmuError(f"{exc}\n{s.tail(15)}") from exc
        if got != fp:
            raise EmuError(f"rank {s.rank}: {phase} ack fingerprint {got} != {fp}")
        return time.time() - t0

    res = {"layer": L, "y": y, "z": z, "z_slot": z_slot}
    pay_y, pay_z = payload(y), payload(z)
    s.extra.setdefault(L, []).append(y)
    run.force[L] = [y, z]
    fps = [tier_digest(s.tier_of, s.slot_of, s.cpu_row)]

    def commit(cells, moves, j, phase):
        for (Lc, e, t, sl, row) in cells:
            for t_ in run.seats:
                t_.tier_of[Lc, e], t_.slot_of[Lc, e], t_.cpu_row[Lc, e] = t, sl, row
        fp = tier_digest(s.tier_of, s.slot_of, s.cpu_row)
        for t_ in run.seats:
            t_.map_version += 1
        ctrl_moves.append(moves)
        fps.append(fp)
        others = [t_ for t_ in run.seats if t_ is not s]
        wants = [(t_, t_.send_record(KIND_COMMIT, np.array(cells, np.int32), fp, job=j)) for t_ in others]
        record(KIND_COMMIT, cells, fp, j, phase, rounds=1)
        for t_, w_ in wants:
            if t_.ack(w_, 20.0) != fp:
                raise EmuError(f"rank {t_.rank}: {phase} ack fingerprint mismatch")

    def other_records(kind, cells, fp, j):
        return [(t_, t_.send_record(kind, np.array(cells, np.int32), fp, job=j)) for t_ in run.seats if t_ is not s]

    def ack_others(wants, fp):
        for t_, w_ in wants:
            if t_.ack(w_, 20.0) != fp:
                raise EmuError(f"rank {t_.rank}: ack fingerprint mismatch")

    # the host's order with spare 0 (a partner arena is built full): the ring first -- z out (PREPARE: the V100 exports it into UP
    # slot 1, bytes = the checkpoint's Marlin payload; COMMIT z -> CPU frees its local slot), then y LANDs into that slot, COMMIT y in
    w = other_records(KIND_PREPARE, [[L, z, s.tier, z_slot, 1]], fps[-1], job)
    record(KIND_PREPARE, [[L, z, s.tier, z_slot, 1]], fps[-1], job, "swap-prepare")
    ack_others(w, fps[-1])
    hdr, up = s.mb_get(MB_UP, 1)
    res["prepare_header_ok"] = tuple(hdr) == (job, L, z, 1)
    res["prepare_bytes_equal"] = up == pay_z
    if not (res["prepare_header_ok"] and res["prepare_bytes_equal"]):
        raise EmuError(f"PREPARE z: UP slot header {hdr} (want {(job, L, z, 1)}), bytes equal {up == pay_z}")
    row = int(s.cpu_row[L].max()) + 1
    commit([(L, z, 3, -1, row)], [(L, z, False)], job, "swap-commit-ring")
    s.mb_put(MB_DOWN, 0, job + 1, L, y, pay_y)
    w = other_records(KIND_LAND, [[L, y, s.tier, z_slot, 0]], fps[-1], job + 1)
    record(KIND_LAND, [[L, y, s.tier, z_slot, 0]], fps[-1], job + 1, "swap-land")
    ack_others(w, fps[-1])
    commit([(L, y, s.tier, z_slot, -1)], [(L, y, True)], job + 1, "swap-commit")
    for M in (1, 6, 6):
        run.round(M, "swap-after")
    if run.args.prefill:
        run.round(100, "swap-pf", seats=[t_ for t_ in run.seats if t_.prefill])
    # back: y out (ring), z LANDs into the slot y vacated (the release fence of the round stream), COMMIT z in
    w = other_records(KIND_PREPARE, [[L, y, s.tier, z_slot, 1]], fps[-1], job + 2)
    record(KIND_PREPARE, [[L, y, s.tier, z_slot, 1]], fps[-1], job + 2, "swap-prepare2")
    ack_others(w, fps[-1])
    commit([(L, y, 3, -1, row + 1)], [(L, y, False)], job + 2, "swap-commit-ring2")
    s.mb_put(MB_DOWN, 2, job + 3, L, z, pay_z)
    w = other_records(KIND_LAND, [[L, z, s.tier, z_slot, 2]], fps[-1], job + 3)
    record(KIND_LAND, [[L, z, s.tier, z_slot, 2]], fps[-1], job + 3, "swap-land2")
    ack_others(w, fps[-1])
    commit([(L, z, s.tier, z_slot, -1)], [(L, z, True)], job + 3, "swap-commit2")
    for M in (1, 6, 6):
        run.round(M, "swap-after2")
    if run.args.prefill:
        run.round(100, "swap-pf2", seats=[t_ for t_ in run.seats if t_.prefill])
    log(f"swap: ring z={z} out (PREPARE bytes = checkpoint Marlin payload) / LAND+COMMIT y={y} in / y out / z back on layer {L} "
        f"(spare {s.hs['swap']['spare_per_layer']}): acked {fps}")
    res["fingerprints"] = fps
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", choices=("serve", "refuse", "dead"), default="serve")
    ap.add_argument("--ranks", default="3", help="3, 4 or 3,4 (both at once)")
    ap.add_argument("--rounds", type=int, default=30, help="measured decode rounds per M")
    ap.add_argument("--warm", type=int, default=3)
    ap.add_argument("--rows", default="1,6")
    ap.add_argument("--prefill", action="store_true")
    ap.add_argument("--compact4", action="store_true", help="formhp-pfcompact-1106: rank 4 (x4) prefill=1, prefill_rows=compact, no mirror")
    ap.add_argument("--pf-cycles", type=int, default=1, help="decode -> prefill -> decode cycles of --prefill")
    ap.add_argument("--trim-tiers", default=None, help="'K4,K5': keep K4 tier-4 and K5 tier-5 experts per layer (rest -> CPU tier), "
                    "e.g. a full S5d mirror golden does not fit one V100")
    ap.add_argument("--model-dir", default="/models/Qwen3.8-Flash-Next-NVFP4-nvidia",
                    help="used when the golden's model_dir does not exist here (a container path)")
    ap.add_argument("--ctrl", action="store_true")
    ap.add_argument("--swap", action="store_true", help="S7: LAND / PREPARE / COMMIT of the seat's own tier over a shm swap mailbox")
    ap.add_argument("--spare", type=int, default=0, help="swap.spare_per_layer of the handshake (the host's default 0)")
    ap.add_argument("--dead-mode", choices=("idle", "midround"), default="idle")
    ap.add_argument("--deadline-s", type=float, default=10.0)
    ap.add_argument("--host-timeout-s", type=float, default=3.0)
    ap.add_argument("--gap-ms", type=float, default=0.5, help="host time between rounds")
    ap.add_argument("--buckets", default=None, help="override decode_buckets (not in the layout fingerprint)")
    ap.add_argument("--readback", type=int, default=None, help="FLLIPER_V100_READBACK for the peer (default: the peer's)")
    ap.add_argument("--golden", default=None)
    ap.add_argument("--form", choices=("fast", "grouped"), default="fast",
                    help="formhp-v100-generic-1106: grouped = the handshake carries a grouped NVFP4 kernel and the peer runs the generic form")
    ap.add_argument("--format", choices=("nvfp4", "gguf", "int4", "fp8", "mxfp4"), default="nvfp4",
                    help="formhp-v100-formats-1107: the checkpoint format of --model-dir (nvfp4 = the golden's own, as before)")
    ap.add_argument("--dir", default=None)
    ap.add_argument("--seed", type=int, default=1106)
    ap.add_argument("--no-verify", action="store_true")
    ap.add_argument("--keep", action="store_true", help="keep the test dir")
    a = ap.parse_args()
    a.run_id = secrets.token_hex(3)
    d = a.dir or f"/dev/shm/v100peer-test-{a.run_id}"
    os.makedirs(d, exist_ok=False)
    out = {"scenario": a.scenario, "dir": d, "args": {k: v for k, v in vars(a).items()}}
    ranks = [int(x) for x in a.ranks.split(",")]
    board = Board(os.path.join(d, "formhp-detach-v100.board"), 5)
    board.host_serving(0)
    seats = [Seat(r, d, board, a, BDF[r]) for r in ranks]
    ok = True
    t_all = time.time()
    try:
        for s in seats:
            s.start(a)
        for s in seats:
            r = s.wait_state(("pinned", "serving"), 120)
            s.join_checks(r)
            log(f"rank {s.rank}: pinned, probe + fingerprints ok ({r['peer_window']})")
        for s in seats:
            s.reply = s.wait_state(("serving",), 600)
            if board.state(s.rank) != ST_SERVING:
                raise EmuError(f"rank {s.rank}: reply serving but board state {board.state(s.rank)}")
            log(f"rank {s.rank}: SERVING graphs {s.reply.get('graphs')} experts {s.reply.get('experts')} vram {s.reply.get('vram')}")
        out["join_s"] = round(time.time() - t_all, 1)
        run = Run(seats, a)
        ctrl_moves = []
        if a.scenario == "serve":
            for M in [int(x) for x in a.rows.split(",")]:
                for i in range(a.warm):
                    run.round(M, f"warm-M{M}")
                for i in range(a.rounds):
                    run.round(M, f"M{M}")
            if a.prefill:
                pseats = [s for s in seats if s.prefill]
                for c in range(a.pf_cycles):  # decode -> prefill -> decode, the mirror's view switches every time
                    run.round(100, "pf-100", seats=pseats)
                    run.round(seats[0].sub + 64, "pf-2chunk", seats=pseats)
                    for i in range(3):
                        run.round(6, "after-pf-M6")
                    run.round(1, "after-pf-M1")
                if a.compact4:  # a prefill round in which the x4 has no hit row at all (n = 0 in every chunk), then decode
                    run.no_tier5 = True
                    run.round(seats[0].sub + 64, "pf-nohit", seats=pseats)
                    run.no_tier5 = False
                    run.round(6, "after-nohit-M6")
                for s in seats:
                    if s.compact:
                        nn = sum(x[1] for x in s.compact_rows)
                        dd = sum(x[0] for x in s.compact_rows)
                        out.setdefault("compact", {})[s.rank] = dict(chunks=len(s.compact_rows), rows=nn, dense_rows=dd,
                                                                    zero_chunks=sum(1 for x in s.compact_rows if x[1] == 0))
                        log(f"compact rank {s.rank}: {len(s.compact_rows)} prefill chunks, {nn}/{dd} rows sent "
                            f"({nn / max(dd, 1):.3f}), {out['compact'][s.rank]['zero_chunks']} chunks with n = 0")
            if a.ctrl:
                s = seats[0]
                L = 7
                e = int(s.experts[L][0])
                # COMMIT: expert e of layer L leaves this V100 for the CPU tier (cpu_row = the next free row); acked digest checked
                cells = np.array([[L, e, 3, -1, int(s.cpu_row[L].max()) + 1]], np.int32)
                for t in seats:
                    t.tier_of[L, e], t.slot_of[L, e], t.cpu_row[L, e] = 3, -1, cells[0, 4]
                fp_new = tier_digest(s.tier_of, s.slot_of, s.cpu_row)
                wants = [(t, t.send_record(KIND_COMMIT, cells, fp_new, job=0)) for t in seats]
                for t in seats:
                    t.map_version += 1
                ctrl_moves.append([(L, e, False)])
                run.force[L] = [e]  # the moved expert stays in the requests: the partial must no longer contain it
                run.round(6, "ctrl-commit")  # the armed wait declines (SOFT ctrl), the peer applies, acks, replays
                for t, wnt in wants:
                    got = t.ack(wnt)
                    if got != fp_new:
                        raise EmuError(f"rank {t.rank}: COMMIT ack fingerprint {got} != {fp_new}")
                # PREPARE of other tiers (a 5090 <-> 3080 cascade): no map change, ack with the same digest
                o1 = int(np.flatnonzero(s.tier_of[3] == 1)[0])
                cells = np.array([[3, o1, 1, int(s.slot_of[3, o1]), 0]], np.int32)
                wants = [(t, t.send_record(KIND_PREPARE, cells, fp_new, job=7)) for t in seats]
                run.round(6, "ctrl-prepare")  # the armed wait lets a PREPARE pass; applied at the next round boundary
                run.round(6, "ctrl-prepare")
                for t, wnt in wants:
                    got = t.ack(wnt)
                    if got != fp_new:
                        raise EmuError(f"rank {t.rank}: PREPARE ack fingerprint {got} != {fp_new}")
                log(f"ctrl: COMMIT (layer {L} expert {e} -> CPU) and PREPARE (tier 1) acked with {fp_new}")
                out["ctrl"] = dict(moved=(L, e), fingerprint=fp_new)
            if a.swap:
                out["swap"] = swap_phase(run, seats[0], ctrl_moves)
            out["stop"] = stop_and_check(seats, board, "shutdown", 20)
            for rk, x in out["stop"].items():
                if x["rc"] != 0 or x["reply"] != "exited" or x["board"] != ST_EXITED:
                    ok = False
                    log(f"FAIL rank {rk}: unclean stop {x}")
        elif a.scenario == "refuse":
            s = next(x for x in seats if not x.prefill)
            for i in range(2):
                run.round(1, "M1")
            try:
                run.round(100, "pf-refuse", seats=[s], record=False, layers=[0])
                ok = False
                log("FAIL: the prefill window was served by a prefill=False seat")
            except EmuError as exc:
                log(f"prefill window -> {str(exc).splitlines()[0]}")
            rc = s.proc.wait(timeout=20)
            r = s.read_reply() or {}
            out["refuse"] = dict(rc=rc, reply=r.get("state"), error=r.get("error"), board=board.state(s.rank))
            log(f"refuse: rc {rc} reply {r.get('state')} error: {r.get('error')}")
            if rc != 1 or r.get("state") != "error" or "prefill=False" not in (r.get("error") or ""):
                ok = False
        elif a.scenario == "dead":
            for i in range(2):
                run.round(1, "M1")
            if a.dead_mode == "midround":  # half a round: layers 0..9 put and answered, then the host dies in-round
                run.round(1, "midround", layers=list(range(10)), record=True)
            out["stop"] = stop_and_check(seats, board, "dead", a.host_timeout_s + 10)
            for rk, x in out["stop"].items():
                if x["rc"] != 0 or x["reply"] != "exited" or "heartbeat" not in (x["reason"] or ""):
                    ok = False
                    log(f"FAIL rank {rk}: dead host not handled cleanly {x}")
        summarize(run, out)
        if not a.no_verify and run.records:
            ok = verify(run, seats, out, ctrl_moves) and ok
        # formhp-v100-generic-1106 (design rules §3b): every serving peer logged its ON line "V100-KERNEL side=peer format=..
        # form=.. act=.." -- a peer without it fails the run (mutant "line missing")
        out["on_line"] = {}
        for s in seats:
            try:
                with open(s.logf, errors="replace") as fh:
                    lines = [ln.strip() for ln in fh if "V100-KERNEL side=peer " in ln]
            except OSError:
                lines = []
            out["on_line"][s.rank] = lines[:1]
            if a.scenario == "serve" and not all(k in (lines[0] if lines else "") for k in ("format=", "form=", "act=")):
                ok = False
                log(f"FAIL rank {s.rank}: no ON line 'V100-KERNEL side=peer format= form= act=' in {s.logf}")
    except EmuError as exc:
        ok = False
        out["error"] = str(exc)
        log(f"ERROR: {exc}")
    finally:
        for s in seats:
            if s.proc is not None and s.proc.poll() is None:
                s.proc.kill()  # our own child, exact pid
                s.proc.wait()
        board.stop_heartbeat()
    out["ok"] = ok
    out["t_s"] = round(time.time() - t_all, 1)
    res = os.path.join("/tmp", f"v100peer-result-{a.run_id}.json")
    write_json_atomic(res, out)
    log(f"{'PASS' if ok else 'FAIL'} scenario {a.scenario} ranks {ranks} in {out['t_s']}s -> {res}")
    if not a.keep:
        for s in seats:
            s.host.close()
            s.peer.close()
            if s.mb is not None:
                s.mb.close()
                if os.path.exists(s.mb.path):
                    os.unlink(s.mb.path)
            for p in (s.host.path, s.peer.path, os.path.join(d, f"formhp-v100-handshake-r{s.rank}.json"),
                      os.path.join(d, f"formhp-v100-reply-r{s.rank}.json")):
                if os.path.exists(p):
                    os.unlink(p)
        log(f"windows removed; logs kept in {d}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
