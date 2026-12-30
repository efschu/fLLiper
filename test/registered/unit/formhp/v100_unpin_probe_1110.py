#!/usr/bin/env python3
"""A check on the cards of the memory window in which a V100 takes part in a long prompt: PeerWindow pin (NV_ESC_NVV_BAR1_PIN 240) -> descriptor round trip -> the CPU's and
the card's reads and writes through the BAR1 mapping -> PeerWindow.close() (UNPIN 241 -> munmap -> cuMemFree -> fd) -> free VRAM back -> the driver's line "BAR1 unpin ...
rc=0, live 0".  One V100 after the other, 3 cycles each.

pytest does not collect it: it wants V100s nobody else uses.  Run it with the V100s' own Python where their driver is visible, and name the cards.  PeerWindow is loaded BY PATH,
the pin / unpin (formhp_pf2b_epreg.PinDriver of the same tree) through the lean hull (v100_rank.py: guard + stub packages), never by a plain import of the flliper package.

    python -I v100_unpin_probe_1110.py --peer-file <tree>/python/flliper/srt/layers/moe/formhp_v100_peer.py --cards <PCI address>,<PCI address>
    python -I v100_unpin_probe_1110.py --dry-run            # a made-up driver, no card

WINDOW SIZES per cycle: 64, 325 (MAX_SEGS_CARD=1), 756 MiB (standard).

EXPECTATION (PASS):  every line ``UNPIN-PROBE step=... ok``; per cycle: pin runs=1, bar1_offset inside BAR1; descriptor round trip equal; CPU write ->
device read and device write -> CPU read equal at start/middle/end of the window; close() raises nothing and is idempotent; free VRAM after close
within 16 MiB of the value before the first pin (no leak); new dmesg lines contain ``BAR1 unpin <n> ... rc=0, live 0`` and NO ``revoked`` and no Xid.
Last line ``UNPIN-PROBE RESULT PASS``, exit code 0.  Anything else: ``RESULT FAIL <reason>``, exit code 1 (2 = usage / not startable).

ABORT CRITERIA (cleanup = close every open window, then FAIL): a step longer than 30 s (SIGALRM) or total > 300 s; a new ``Xid`` line in dmesg
(checked after every step); SIGTERM / SIGINT / SIGHUP / SIGPIPE; the card is busy (> --max-used-mib used after our own context: another process
holds VRAM -> abort at once, nothing is pinned); the peer file cannot be loaded or imports flliper.  Never kills a foreign process; only its own PID.
--dry-run [--fault no-unpin|leak|xid|runs2]: fake driver (cuda, ioctl, BAR1 file, dmesg), no GPU; --fault must turn the result into FAIL.
"""

from __future__ import annotations

import argparse
import atexit
import ctypes as C
import importlib.util
import mmap
import os
import re
import secrets
import signal
import struct
import subprocess
import sys
import tempfile
import time
from collections import Counter
from typing import Any, Dict, List, Optional

MIB = 1 << 20
TAG = "UNPIN-PROBE"
# the lease slot / window descriptor format is formhp_pf2b_epreg's (pack_reply / unpack_reply / LEASE_SLOT of the tree the lean hull imports); nothing of it is written here
UNPIN_LINE = re.compile(r"BAR1 unpin (\d+) .*rc=(-?\d+), live (\d+)")
XID_LINE = re.compile(r"\bXid\b", re.I)


class Probe:
    def __init__(self, a: argparse.Namespace):
        self.a, self.fails, self.open_windows, self.t_start = a, [], [], time.monotonic()
        self.dmesg_before: Counter = Counter()
        self.xid_before = 0
        self.m: Any = None
        self.epreg: Any = None
        self.fake: Optional["FakeDriver"] = None

    # ---- output ----------------------------------------------------------------------------------------------------------------------
    def emit(self, step: str, card: str, ok: bool, msg: str = "") -> bool:
        try:
            print(f"{TAG} step={step} card={card} {'ok' if ok else 'FAIL'} {msg}".rstrip(), flush=True)
        except (BrokenPipeError, OSError):
            pass
        if not ok:
            self.fails.append(f"{step}@{card}: {msg}"[:300])
        return ok

    # ---- cleanup ---------------------------------------------------------------------------------------------------------------------
    def cleanup(self, why: str) -> None:
        for w in list(self.open_windows):
            try:
                w.close()
                self.emit("cleanup", "-", True, f"window closed ({why})")
            except Exception as exc:  # noqa: BLE001
                self.emit("cleanup", "-", False, f"close failed: {type(exc).__name__}: {exc}")
            self.open_windows.remove(w)

    # ---- dmesg / Xid -----------------------------------------------------------------------------------------------------------------
    def dmesg(self) -> List[str]:
        if self.fake is not None:
            return list(self.fake.dmesg)
        try:
            out = subprocess.run(["dmesg"], capture_output=True, text=True, timeout=20)
            if out.returncode != 0:
                raise RuntimeError(f"dmesg rc={out.returncode}: {out.stderr.strip()[:120]}")
            return out.stdout.splitlines()
        except Exception:
            if self.a.no_dmesg:
                return []
            raise

    def new_lines(self) -> List[str]:
        before = Counter(self.dmesg_before)
        new = []
        for ln in self.dmesg():
            if before[ln] > 0:
                before[ln] -= 1
            else:
                new.append(ln)
        return new

    def check_xid(self, card: str, where: str) -> bool:
        bad = [ln for ln in self.new_lines() if XID_LINE.search(ln)]
        if bad:
            self.emit("xid", card, False, f"new Xid line after {where}: {bad[-1][:160]}")
            return False
        return True

    # ---- time limits -----------------------------------------------------------------------------------------------------------------
    def step_alarm(self, secs: float) -> None:
        left = self.a.total_timeout - (time.monotonic() - self.t_start)
        if left <= 0:
            raise TimeoutError(f"total timeout {self.a.total_timeout}s")
        signal.setitimer(signal.ITIMER_REAL, min(secs, left))

    # ---- loading the peer's PeerWindow BY PATH, its pin code (formhp_pf2b_epreg) through the LEAN HULL ----------------------------------
    def load_peer(self) -> bool:
        """S5a (Ein Code): PeerWindow pins through formhp_pf2b_epreg.PinDriver, a module of the SAME tree. The tree is made importable exactly as the V100 rank does
        it (v100_rank.py, stdlib only: the guard against heavy packages + the stub packages for the four heavy ``__init__``), then the peer file is loaded by
        path (its flliper imports are lazy and find the stubs) and epreg by name."""
        path = os.path.abspath(self.a.peer_file)
        if not os.path.isfile(path):
            return self.emit("load", "-", False, f"peer file not found: {path}")
        moe = os.path.dirname(path)
        tree_py = os.path.abspath(os.path.join(moe, "..", "..", "..", ".."))
        rank_py = os.path.join(moe, "formhp_v100_container", "v100_rank.py")
        if not os.path.isfile(rank_py) or not os.path.isdir(os.path.join(tree_py, "flliper")):
            return self.emit("load", "-", False, f"no lean hull next to the peer file: {rank_py} / {tree_py}/flliper (ship the tree's python/ directory)")
        rs = importlib.util.spec_from_file_location("v100_rank_probe", rank_py)
        rank = importlib.util.module_from_spec(rs)
        sys.modules[rs.name] = rank
        rs.loader.exec_module(rank)
        guard = rank.install_guard()
        if tree_py not in sys.path:
            sys.path.append(tree_py)
        rank.install_stubs(tree_py)
        spec = importlib.util.spec_from_file_location("formhp_v100_peer_probe", path)
        m = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = m
        spec.loader.exec_module(m)
        epreg = importlib.import_module("flliper.srt.formhp_pf2b_epreg")
        heavy = [h for h in rank.HEAVY if h in sys.modules]
        if heavy or guard.rejected:
            return self.emit("load", "-", False, f"heavy packages in the probe process: {heavy or sorted(guard.rejected)}")
        for need in ("NV_ESC_NVV_BAR1_UNPIN", "PinDriver", "bar1_pin", "bar1_unpin"):
            if not hasattr(epreg, need):
                return self.emit("load", "-", False, f"{need} missing in formhp_pf2b_epreg (not the S5a tree?)")
        if epreg.NV_ESC_NVV_BAR1_UNPIN != 241 or not hasattr(m.PeerWindow, "close") or hasattr(m, "NV_ESC_NVV_BAR1_UNPIN"):
            return self.emit("load", "-", False, "PeerWindow.close / unpin 241 missing, or a second pin implementation still stands in the peer file")
        self.m, self.epreg = m, epreg
        return self.emit("load", "-", True, f"PeerWindow by path from {path}, pin code = formhp_pf2b_epreg.PinDriver (lean hull of {tree_py})")

    # ---- one card --------------------------------------------------------------------------------------------------------------------
    def card_dev(self, bdf: str):
        import torch

        if self.fake is not None:
            return torch.device("cpu")
        idx = None
        for i in range(torch.cuda.device_count()):
            pb = getattr(torch.cuda.get_device_properties(i), "pci_bus_id", None)
            if pb is not None and int(bdf.split(":")[1], 16) == int(pb):
                idx = i
        if idx is None:
            raise RuntimeError(f"no CUDA device with bus {bdf} (visible: {torch.cuda.device_count()}) -- run it under nvv")
        dev = torch.device("cuda", idx)
        torch.cuda.set_device(dev)
        torch.zeros(1, device=dev)                 # our own context first: the baseline below includes it
        return dev

    def free_mib(self, dev) -> float:
        import torch

        if self.fake is not None:
            return self.fake.free / MIB
        torch.cuda.synchronize(dev)
        return torch.cuda.mem_get_info(dev)[0] / MIB

    def total_mib(self, dev) -> float:
        import torch

        return self.fake.total / MIB if self.fake is not None else torch.cuda.mem_get_info(dev)[1] / MIB

    def run_card(self, bdf: str) -> bool:
        import torch

        card = bdf
        m, a = self.m, self.a
        ok_all = True
        dev = self.card_dev(bdf)
        free0, total = self.free_mib(dev), self.total_mib(dev)
        used = total - free0
        if used > a.max_used_mib:
            return self.emit("busy", card, False, f"{used:.0f} MiB already used on the card after our own context (max {a.max_used_mib}): another process "
                                                  "holds it -- aborted, nothing pinned")
        self.emit("baseline", card, True, f"free={free0:.1f} MiB total={total:.0f} MiB used={used:.0f} MiB")
        for cyc, size_mib in enumerate(a.sizes, 1):
            tag = f"c{cyc}"
            w = None
            try:
                self.step_alarm(a.step_timeout)
                before = self.free_mib(dev)
                w = m.PeerWindow({"kind": "bar1"}, int(size_mib) * MIB, bdf, "/tmp", dev)
                self.open_windows.append(w)
                signal.setitimer(signal.ITIMER_REAL, 0)
                r = w.reply
                ok = r.get("kind") == "bar1" and r.get("runs") == 1 and int(r["size"]) >= size_mib * MIB and int(r["bar1_offset"]) % (64 << 10) == 0
                ok_all &= self.emit(f"pin-{tag}", card, ok, f"size={size_mib} MiB handle={w.handle} bar1_offset={int(r['bar1_offset']):#x} runs={r.get('runs')} "
                                                         f"uuid={r.get('gpu_uuid')} free_drop={before - self.free_mib(dev):.1f} MiB")
                ok_all &= self.check_xid(card, f"pin {tag}")

                # descriptor round trip with the epreg-identical slot format (what _publish_window writes into the host's lease slot)
                raw = self.epreg.pack_reply(cyc, int(r["size"]), {0: int(r["bar1_offset"]), 1: int(r["bar1_offset"]), 2: int(r["bar1_offset"])})
                size_b, offs, _h = self.epreg.unpack_reply(raw, cyc)
                ok_all &= self.emit(f"descriptor-{tag}", card, size_b == int(r["size"]) and set(offs.values()) == {int(r["bar1_offset"])} and len(raw) == self.epreg.LEASE_SLOT,
                                    f"slot {len(raw)} B writers={sorted(offs)}")

                # CPU (resource1_wc at bar1_offset) <-> device view of the same VRAM, start / middle / end of the window
                self.step_alarm(a.step_timeout)
                spots = [0, (int(r["size"]) // 2) // 4096 * 4096, int(r["size"]) - 8192]
                bad = 0
                for k, off in enumerate(spots):
                    pa, pb = secrets.token_bytes(4096), secrets.token_bytes(4096)
                    w.mm[off: off + 4096] = pa                                          # CPU write through BAR1 ...
                    got = bytes(w.t[off: off + 4096].cpu().numpy().tobytes()) if dev.type == "cuda" else bytes(w.t[off: off + 4096].numpy().tobytes())
                    bad += got != pa                                                    # ... read on the device
                    src = torch.frombuffer(bytearray(pb), dtype=torch.uint8)
                    w.t[off + 4096: off + 8192].copy_(src.to(w.t.device))               # device write ...
                    if dev.type == "cuda":
                        torch.cuda.synchronize(dev)
                    bad += bytes(w.mm[off + 4096: off + 8192]) != pb                    # ... read through BAR1
                signal.setitimer(signal.ITIMER_REAL, 0)
                ok_all &= self.emit(f"rw-{tag}", card, bad == 0, f"3 spots x (CPU write -> device read, device write -> CPU read), mismatches={bad}")
                ok_all &= self.check_xid(card, f"rw {tag}")

                # the point of the branch: close = unpin 241 -> munmap -> cuMemFree -> fd
                self.step_alarm(a.step_timeout)
                err = ""
                try:
                    w.close()
                    w.close()                                                           # idempotent
                except Exception as exc:  # noqa: BLE001
                    err = f"{type(exc).__name__}: {exc}"
                signal.setitimer(signal.ITIMER_REAL, 0)
                self.open_windows = [x for x in self.open_windows if x is not w]
                ok_all &= self.emit(f"close-{tag}", card, not err and getattr(w, "mm", 1) is None, err or "unpin + munmap + cuMemFree + fd close, second close a no-op")
                w = None
                after = self.free_mib(dev)
                drift = free0 - after
                ok_all &= self.emit(f"free-{tag}", card, abs(drift) <= a.drift_mib, f"free_before={before:.1f} free_after={after:.1f} drift_vs_baseline={drift:.1f} MiB "
                                                                                   f"(limit {a.drift_mib})")
                new = self.new_lines()
                xids = [ln for ln in new if XID_LINE.search(ln)]
                unp = [(ln, UNPIN_LINE.search(ln)) for ln in new if "BAR1 unpin" in ln]
                good = [ln for ln, mt in unp if mt and mt.group(2) == "0" and mt.group(3) == "0" and "revoked" not in ln]
                revoked = [ln for ln in new if "revoked" in ln and "BAR1" in ln]
                self.dmesg_before = Counter(self.dmesg())          # the next cycle looks only at its own new lines
                if xids:
                    ok_all &= self.emit("xid", card, False, f"new Xid line during close {tag}: {xids[-1][:160]}")
                if a.no_dmesg:
                    ok_all &= self.emit(f"dmesg-{tag}", card, True, "skipped (--no-dmesg): unpin line not verified")
                else:
                    why_d = (good[-1].strip()[-140:] if good else f"no 'BAR1 unpin ... rc=0, live 0' line among {len(new)} new lines"
                             + (f"; unpin lines: {[ln.strip()[-90:] for ln, _ in unp]}" if unp else ""))
                    why_d += f"; REVOKED: {revoked[-1].strip()[-90:]}" if revoked else ""
                    ok_all &= self.emit(f"dmesg-{tag}", card, bool(good) and not revoked, why_d)
            except BaseException as exc:  # noqa: BLE001 -- incl. step timeout / signals: clean up, report, stop this card
                signal.setitimer(signal.ITIMER_REAL, 0)
                self.emit(f"abort-{tag}", card, False, f"{type(exc).__name__}: {exc}")
                self.cleanup("abort")
                return False
            if not ok_all:
                self.cleanup("a step failed")
                self.emit("stop", card, False, "a step failed: later cycles of this card are skipped")
                return False
        return ok_all

    def run(self) -> int:
        a = self.a
        for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP, signal.SIGPIPE):
            signal.signal(sig, self._on_signal)
        signal.signal(signal.SIGALRM, self._on_alarm)
        atexit.register(lambda: self.cleanup("exit"))
        if a.dry_run:
            self.fake = FakeDriver(a.fault)
        try:
            self.dmesg_before = Counter(self.dmesg())
        except Exception as exc:  # noqa: BLE001
            if not a.no_dmesg:
                self.emit("dmesg-baseline", "-", False, f"{type(exc).__name__}: {exc} (use --no-dmesg to run without the kernel log)")
                return self.finish()
            self.dmesg_before = Counter()
        if not self.load_peer():
            return self.finish()
        if self.fake is not None:
            self.fake.install(self.m, self.epreg)
        try:
            for bdf in a.cards:
                if not self.run_card(bdf):
                    break
        except BaseException as exc:  # noqa: BLE001
            self.emit("run", "-", False, f"{type(exc).__name__}: {exc}")
            self.cleanup("exception")
        finally:
            if self.fake is not None:
                self.fake.uninstall()
        return self.finish()

    def finish(self) -> int:
        self.cleanup("end")
        why = "; ".join(self.fails[:4]) if self.fails else f"{len(self.a.cards)} card(s) x {len(self.a.sizes)} cycles: pin, descriptor, rw, unpin+free, no leak, dmesg unpin rc=0 live 0, no Xid"
        print(f"{TAG} RESULT {'FAIL' if self.fails else 'PASS'} {why}", flush=True)
        return 1 if self.fails else 0

    def _on_signal(self, signum, _frame):
        raise KeyboardInterrupt(f"signal {signum}")

    def _on_alarm(self, _s, _f):
        raise TimeoutError(f"step longer than {self.a.step_timeout}s")


# ====================================================================================================================================
# --dry-run: a fake card (cuda calls, the two ioctls, the BAR1 file, free VRAM, dmesg). No GPU, no ssh.
# ====================================================================================================================================
class FakeDriver:
    BAR_START = 0x38_0000_0000

    def __init__(self, fault: str = "none", total_mib: int = 16160):
        self.fault, self.total, self.free = fault, total_mib * MIB, (total_mib - 400) * MIB
        self.dmesg: List[str] = ["[    1.0] nvidia_v: loaded"]
        self.allocs: Dict[int, int] = {}        # va -> size
        self.pins: Dict[int, Dict[str, int]] = {}
        self.next_handle, self.live = 1, 0
        self.tmp = tempfile.TemporaryFile()
        self.tmp.truncate(2048 * MIB)           # sparse "VRAM + BAR1"
        self.fd = self.tmp.fileno()
        self.vram = mmap.mmap(self.fd, 2048 * MIB)
        self._saved: Dict[str, Any] = {}
        self.fds: Dict[int, str] = {}
        self.epreg: Any = None

    # va <-> file offset: va = 0x7000_0000_0000 + off
    VA0 = 0x7000_0000_0000

    def _alloc_off(self, n: int) -> int:
        off, end = 1 * MIB, None
        for o, s in sorted((v - self.VA0, s) for v, s in self.allocs.items()):
            if off + n <= o:
                break
            off = max(off, o + s)
        return off

    def install(self, m: Any, epreg: Any) -> None:
        import fcntl

        import torch

        fk = self
        C_lib = type("Lib", (), {})()

        def cuMemAlloc_v2(ref, n):
            n = int(n.value if hasattr(n, "value") else n)
            off = fk._alloc_off(n)
            ref._obj.value = fk.VA0 + off
            fk.allocs[fk.VA0 + off] = n
            fk.free -= n
            return 0

        def cuMemFree_v2(p):
            va = int(p.value)
            n = fk.allocs.pop(va, None)
            if n is None:
                return 1
            if fk.fault != "leak":
                fk.free += n
            return 0

        C_lib.cuMemAlloc_v2 = cuMemAlloc_v2
        C_lib.cuMemFree_v2 = cuMemFree_v2
        C_lib.cuMemsetD8_v2 = lambda *a: 0
        C_lib.cuCtxSynchronize = lambda: 0
        C_lib.cuGetErrorString = lambda r, ref: 0
        C_lib.cuMemHostUnregister = lambda p: 0
        self._saved["cu"] = epreg.PinDriver._cu
        epreg.PinDriver._cu = lambda self_: C_lib

        def ioctl(fd, req, arg, mut=True):
            nr = req & 0xFF
            if nr == 240:
                va, length, _rng, _cap, _a, _h, _b, _p, _e, _n, _s, _u = struct.unpack(epreg.PIN_FMT, bytes(arg))
                if va not in fk.allocs:
                    struct.pack_into(epreg.PIN_FMT, arg, 0, va, length, 0, 0, 0, 0, 0, 0, 0, 0, -22, b"\0" * 16)
                    return 0
                h = fk.next_handle
                fk.next_handle += 1
                bar1 = fk.BAR_START + (va - fk.VA0)
                nruns = 2 if fk.fault == "runs2" else 1
                fk.pins[h] = dict(va=va, length=length)
                fk.live += 1
                struct.pack_into(epreg.PIN_FMT, arg, 0, va, length, 0, 16, 0, h, bar1, 65536, length // 65536, nruns, 0, b"\xab" * 16)
                fk.dmesg.append(f"[  {len(fk.dmesg)}.0] NVRM: nvidia_v barlink: BAR1 pin {h} va {va:#x} len {length:#x} -> bar1 {bar1:#x}, {length // 65536} x 65536 B in "
                                f"{nruns} run(s), live {fk.live}")
                return 0
            if nr == 241:
                h, _st, _pad = struct.unpack(epreg.UNPIN_FMT, bytes(arg))
                if fk.fault == "no-unpin":
                    return 0                                             # a module that ignores the unpin: no table change, no log line
                p = fk.pins.pop(h, None)
                if p is None:
                    struct.pack_into(epreg.UNPIN_FMT, arg, 0, h, -2, 0)
                    return 0
                fk.live -= 1
                fk.dmesg.append(f"[  {len(fk.dmesg)}.0] NVRM: nvidia_v barlink: BAR1 unpin {h} (va {p['va']:#x} len {p['length']:#x}) rc=0, live {fk.live}")
                if fk.fault == "xid":
                    fk.dmesg.append(f"[  {len(fk.dmesg)}.0] NVRM: Xid (PCI:0000:14:00): 31, pid=1, Ch 0000000a, MMU Fault (fake)")
                return 0
            raise OSError(25, "ENOTTY")

        self._saved["ioctl"] = fcntl.ioctl
        fcntl.ioctl = ioctl
        real_open = os.open
        self._saved["open"] = real_open

        def fake_open(path, flags, *a, **k):
            p = str(path)
            if p == "/dev/nvidiactl":
                fd = real_open("/dev/null", os.O_RDWR)
                fk.fds[fd] = "ctl"
                return fd
            if p.endswith("/resource1_wc"):
                return real_open(f"/proc/self/fd/{fk.fd}", os.O_RDWR)
            return real_open(path, flags, *a, **k)
        os.open = fake_open
        self._saved["bar"] = epreg.pci_bar_start
        epreg.pci_bar_start = lambda bdf, bar: (fk.BAR_START, 2048 * MIB)

        def device_tensor(ptr, n, dev):
            return torch.frombuffer(fk.vram, dtype=torch.uint8, count=n, offset=int(ptr) - fk.VA0)
        self._saved["dt"] = epreg._device_tensor
        epreg._device_tensor = device_tensor
        self.m, self.epreg = m, epreg

    def uninstall(self) -> None:
        epreg = self.epreg
        if epreg is None:
            return
        import fcntl

        epreg.PinDriver._cu, epreg.pci_bar_start, epreg._device_tensor = self._saved["cu"], self._saved["bar"], self._saved["dt"]
        fcntl.ioctl = self._saved["ioctl"]
        os.open = self._saved["open"]


def parse(argv: Optional[List[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--peer-file", required=True, help="path of formhp_v100_peer.py inside a tree's python/ directory (PeerWindow is loaded from it by path; the tree's lean hull supplies epreg)")
    ap.add_argument("--cards", default="0000:14:00.0,0000:11:00.0", help="PCI BDFs, serial (r3 then r4)")
    ap.add_argument("--sizes-mib", default="64,325,756", help="window size of cycle 1, 2, 3 (MiB)")
    ap.add_argument("--step-timeout", type=float, default=30.0)
    ap.add_argument("--total-timeout", type=float, default=300.0)
    ap.add_argument("--drift-mib", type=float, default=16.0)
    ap.add_argument("--max-used-mib", type=float, default=900.0, help="abort when more than this is used on the card after our own context (a foreign process)")
    ap.add_argument("--no-dmesg", action="store_true", help="run without the kernel log (dmesg unreadable); the unpin / Xid checks are then skipped")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--fault", default="none", choices=["none", "no-unpin", "leak", "xid", "runs2"], help="dry-run only: a fault the probe must catch")
    a = ap.parse_args(argv)
    a.cards = [c.strip() for c in a.cards.split(",") if c.strip()]
    a.sizes = [int(x) for x in a.sizes_mib.split(",") if x.strip()]
    if a.fault != "none" and not a.dry_run:
        ap.error("--fault needs --dry-run")
    return a


def main(argv: Optional[List[str]] = None) -> int:
    return Probe(parse(argv)).run()


if __name__ == "__main__":
    sys.exit(main())
