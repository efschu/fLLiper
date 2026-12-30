# SPDX-License-Identifier: Apache-2.0
"""How fast the dense products of DeepSeek-V4.1's prompt run on ONE card, against what its tensor cores can do at the clock they really have: is a better launch in fp16 worth writing?

    ds41_products_times.py [seconds a product]          (DRY=1: the same way through the script on the CPU, small shapes, no numbers of a card)

Made-up numbers in the real shapes; every product runs for a while, so that the card is at its power limit as in a prompt, and the clock and the power are read meanwhile. A line PRODUKT each. What is possible: 1 024 operations a
cycle and SM, fp16 with sums in fp16 (V100, Ampere, Ada and Blackwell alike by NVIDIA's own figures: 125, 119 and 419 TFLOPS of a V100, an RTX 3080 and an RTX 5090 at their nominal clocks)."""
import os
import subprocess
import sys
import threading
import time
import types

import torch

EACH, T0, TREE, DRY = float(sys.argv[1]) if len(sys.argv) > 1 else 0.7, time.time(), os.environ.get("BAUM", "/b"), os.environ.get("DRY") == "1"
sys.path.insert(0, os.path.join(TREE, "python"))
for name in ("flliper", "flliper.srt", "flliper.srt.layers", "flliper.srt.layers.moe", "flliper.srt.layers.quantization", "flliper.srt.models", "flliper.srt.expfmt", "flliper.srt.expfmt.kernel_impl"):
    mod = types.ModuleType(name)
    mod.__path__ = [os.path.join(TREE, "python", *name.split("."))]
    sys.modules[name] = mod
    if "." in name:
        setattr(sys.modules[name.rpartition(".")[0]], name.rpartition(".")[2], mod)
none = types.ModuleType("flliper.srt.projection")
none.runtime = lambda: None
sys.modules["flliper.srt.projection"] = sys.modules["flliper.srt"].projection = none
DEV, SMALL = torch.device("cpu" if DRY else "cuda:0"), 32 if DRY else 1
SMS = 170 if DRY else torch.cuda.get_device_properties(0).multi_processor_count


class Meter:
    """Clock of the SMs and power, ten times a second."""

    def __init__(self):
        self.seen, self.run = [], None
        if DRY:
            return
        try:
            self.run = subprocess.Popen(["nvidia-smi", "-i", "0", "--query-gpu=clocks.sm,power.draw", "--format=csv,noheader,nounits", "-lms", "100"], stdout=subprocess.PIPE, text=True)
            threading.Thread(target=self._read, daemon=True).start()
        except OSError as exc:
            print(f"TAKT unbekannt: {exc}", flush=True)

    def _read(self):
        for line in self.run.stdout:
            try:
                self.seen.append((time.time(), *(float(v) for v in line.split(","))))
            except ValueError:
                pass

    def between(self, a, b):
        got = [s for s in self.seen if a + 0.15 <= s[0] <= b] or [s for s in self.seen if a <= s[0] <= b]
        return tuple(sum(s[i] for s in got) / len(got) for i in (1, 2)) if got else (2000.0, 0.0) if DRY else (0.0, 0.0)

    def close(self):
        if self.run is not None:
            self.run.terminate()


METER, LINES = Meter(), []


def sync():
    if not DRY:
        torch.cuda.synchronize()


def steady(what, run, flop, share=0.0):
    """``run`` over and over for :data:`EACH` seconds. ``share`` = operations of it a token and block of a prompt needs (0 = a product for comparison alone)."""
    for _ in range(3):
        run()
    sync()
    a, n = time.time(), 0
    while time.time() - a < EACH:
        for _ in range(8):
            run()
        sync()
        n += 8
    b = time.time()
    mhz, watt = METER.between(a, b)
    did, can = flop * n / (b - a) / 1e12, SMS * 1024 * mhz * 1e6 / 1e12
    print(f"PRODUKT {what}: {1e3 * (b - a) / n:.3f} ms = {did:.0f} TFLOPS bei {mhz:.0f} MHz und {watt:.0f} W; moeglich bei diesem Takt {can:.0f}" + (f", also {100 * did / can:.0f} %" if can else ""), flush=True)
    LINES.append((what, share, did, can))


class Slow:
    """The launches' stand-in without a card."""
    hgemm_recon = staticmethod(lambda x, w, y: y.copy_(x.float() @ w.float()))
    hgemm_batched = staticmethod(lambda x, w, y: y.copy_(torch.bmm(x.float(), w.float())))


def main():
    if DRY:
        ext = Slow
    else:
        from flliper.srt.expfmt.kernel_impl import exl3_cuda

        ext = exl3_cuda.ext()
        status = getattr(ext, "hgemm_f16acc_status", None)
        print("KARTE", torch.cuda.get_device_name(0), SMS, "SMs | Produkte summieren in fp16:", None if status is None else status(0), flush=True)
    half = lambda *s: torch.randn(s, device=DEV).mul_(0.02).half()  # noqa: E731

    def product(what, rows, k, n, share, plain=False):
        rows, k, n = max(1, rows // SMALL), k // SMALL, n // SMALL
        x, w, y = half(rows, k), half(k, n), torch.empty((rows, n), dtype=torch.float16, device=DEV)
        steady(f"{what}, {rows} x {k} x {n}", (lambda: torch.matmul(x, w, out=y)) if plain else (lambda: ext.hgemm_recon(x, w, y)), 2.0 * rows * k * n, share)

    # as the wide pieces have them: ranges of 4096 rows, the queries and the groups 1024 at a time
    product("wq_a", 4096, 5120, 1280, 2.0 * 5120 * 1280)
    product("wkv", 4096, 5120, 512, 2.0 * 5120 * 512)
    product("wq_b", 1024, 1280, 32768, 2.0 * 1280 * 32768)
    T, k, n = 1024 // SMALL, 4096 // SMALL, 1024 // SMALL
    a, m, y = half(8, T, k), half(8, k, n), torch.empty((8, T, n), dtype=torch.float16, device=DEV)
    steady(f"wo_a, 8 mal {T} x {k} x {n}", lambda: ext.hgemm_batched(a, m, y), 2.0 * 8 * T * k * n, 2.0 * 8 * 4096 * 1024)
    del a, m, y
    product("wo_b", 4096, 8192, 5120, 2.0 * 8192 * 5120)
    product("geteilter Experte w1 (w3 gleich)", 4096, 5120, 2304, 2 * 2.0 * 5120 * 2304)
    product("geteilter Experte w2", 4096, 2304, 5120, 2.0 * 2304 * 5120)
    # what this very launch does at its best, in shapes the model does not have
    product("zum Vergleich: gross und quadratisch", 8192, 4096, 4096, 0.0)
    product("zum Vergleich: wq_b in 4096 Zeilen", 4096, 1280, 32768, 0.0)
    # and cuBLAS by itself
    product("cuBLAS: wq_b", 1024, 1280, 32768, 0.0, plain=True)
    product("cuBLAS: wo_b", 4096, 8192, 5120, 0.0, plain=True)
    product("cuBLAS: gross und quadratisch", 8192, 4096, 4096, 0.0, plain=True)
    now = sum(s / d for _w, s, d, _c in LINES if s and d) / 1e6
    print(f"SUMME je Token und Schicht: {now:.3f} us in Produkten; bei 80 % des Moeglichen {sum(s / (0.8 * c) for _w, s, _d, c in LINES if s and c) / 1e6:.3f} us; "
          f"auf 100 000 Token und 20 Schichten {2 * now:.2f} s gegen {2 * sum(s / (0.8 * c) for _w, s, _d, c in LINES if s and c) / 1e6:.2f} s", flush=True)


with torch.inference_mode():
    main()
METER.close()
print(f"ENDE nach {time.time() - T0:.0f} s", flush=True)
