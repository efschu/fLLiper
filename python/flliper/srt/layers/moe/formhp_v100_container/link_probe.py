#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""link_probe.py [<PCI address>] -- FORMHP-PEER-LINK: how fast the link of ONE card is right now, by a short copy: pinned host RAM to the card and back, the driver's copy engine, nothing else.

Run by the launcher (entrypoints/foreign_rank_links) once a start and card, before any rank is there, in the namespace and with the interpreter of the rank that will own the card: the driver a card lives
under is known to that namespace alone. The standard library and the driver's own library, no torch. CUDA_VISIBLE_DEVICES names the card (the caller sets it by UUID). One JSON line on stdout.

A copy between pinned host memory and the device is synchronous with respect to the host (CUDA Driver API, "API synchronization behavior"): the clock around the call is the copy's."""
import ctypes
import json
import sys
import time

MIB, COPIES = 32, 5


def width(bdf):
    """(lanes, GT/s) the link runs at now; None where the system does not say."""
    try:
        base = f"/sys/bus/pci/devices/{bdf}/current_link_"
        return int(open(base + "width").read()), float(open(base + "speed").read().split()[0])
    except (OSError, ValueError, IndexError):
        return None


def main(argv):
    cuda, n = ctypes.CDLL("libcuda.so.1"), MIB << 20

    def call(name, *args):
        rc = getattr(cuda, name)(*args)
        if rc:
            raise RuntimeError(f"{name}: CUDA error {rc}")

    dev, ctx, host, card = ctypes.c_int(), ctypes.c_void_p(), ctypes.c_void_p(), ctypes.c_uint64()
    t0 = time.perf_counter()
    call("cuInit", 0)
    call("cuDeviceGet", ctypes.byref(dev), 0)
    call("cuCtxCreate_v2", ctypes.byref(ctx), 1, dev)          # 1 = CU_CTX_SCHED_SPIN: nobody sleeps beside so short a copy
    try:
        call("cuMemHostAlloc", ctypes.byref(host), ctypes.c_size_t(n), 0)
        call("cuMemAlloc_v2", ctypes.byref(card), ctypes.c_size_t(n))
        ctypes.memset(host, 0x5A, n)
        took = {"to": [], "back": []}
        for i in range(COPIES + 1):                            # the first one wakes the link up
            for way, name, args in (("to", "cuMemcpyHtoD_v2", (card, host)), ("back", "cuMemcpyDtoH_v2", (host, card))):
                t = time.perf_counter()
                call(name, *args, ctypes.c_size_t(n))
                if i:
                    took[way].append(time.perf_counter() - t)
        link = width(argv[1]) if len(argv) > 1 else None
    finally:
        cuda.cuCtxDestroy_v2(ctx)                              # the card is empty again, whatever happened
    gbs = {way: round(n / sorted(v)[len(v) // 2] / 1e9, 3) for way, v in took.items()}
    print(json.dumps({"to_gbs": gbs["to"], "back_gbs": gbs["back"], "width": link and link[0], "gts": link and link[1], "ms": round((time.perf_counter() - t0) * 1e3)}))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
