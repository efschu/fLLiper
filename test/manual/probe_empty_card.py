# SPDX-License-Identifier: Apache-2.0
"""Which calls wait until the card is empty, and which of them hold back what other threads send it meanwhile? One card, under a minute, some 1.2 GiB of its memory. It cannot stand still: the kernel it all
runs beside ends by itself.

    PYTHONPATH=python CUDA_DEVICE_MAX_CONNECTIONS=32 python test/manual/probe_empty_card.py

First table: ms until the call is through beside a kernel of HOLD ms on another stream. Near HOLD = it waits for the empty card. Second table: a second thread makes the call, and 5 ms later this one sends the
card 160 bytes on a stream of its own and looks at the event behind them. Near HOLD in "through" = the call holds the others back too; the longest single look says whether the driver's lock is held meanwhile.
What came out stands at formhp_blocking_sync.nothing_owed."""

import ctypes
import mmap
import os
import sys
import threading
import time

import torch

HOLD, SIZE = 400.0, 64 << 20
dev = torch.device("cuda:0")
free, _total = torch.cuda.mem_get_info(dev)
print(f"{torch.cuda.get_device_name(dev)}: {free >> 20} MiB free; CUDA_DEVICE_MAX_CONNECTIONS={os.environ.get('CUDA_DEVICE_MAX_CONNECTIONS', '-')} CUDA_MODULE_LOADING={os.environ.get('CUDA_MODULE_LOADING', '-')}")
if free < (1200 << 20):
    sys.exit("not enough memory free, nothing measured")

from flliper.srt.formhp_devorder import own_stream  # noqa: E402
from flliper.srt.mem_cache import kv_vmm_backing as K  # noqa: E402

drv, ck, rt = K._driver(), K._check, torch.cuda.cudart()
A, B, C = own_stream(dev), own_stream(dev), own_stream(dev)
x, small, big = torch.ones(1 << 20, device=dev), torch.zeros(40, dtype=torch.int32, device=dev), torch.zeros(32 << 20, dtype=torch.uint8, device=dev)
pin, bigpin = torch.zeros(40, dtype=torch.int32).pin_memory(), torch.zeros(32 << 20, dtype=torch.uint8).pin_memory()
for s in (A, B, C):                                             # what is meant to be warm has run once on every stream
    with torch.cuda.stream(s):
        x.add_(0), small.copy_(pin, non_blocking=True), big.copy_(bigpin, non_blocking=True), torch.cuda._sleep(1000)
torch.cuda.synchronize(dev)
first, last = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
first.record(), torch.cuda._sleep(4_000_000), last.record(), last.synchronize()
CYCLES = 4_000_000 / max(1e-3, first.elapsed_time(last))        # a ms

page = K.query_granularity(0)
prop, access = drv.CUmemAllocationProp(), drv.CUmemAccessDesc()
prop.type = drv.CUmemAllocationType.CU_MEM_ALLOCATION_TYPE_PINNED
prop.location.type = access.location.type = drv.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
prop.location.id = access.location.id = 0
access.flags = drv.CUmemAccess_flags.CU_MEM_ACCESS_FLAGS_PROT_READWRITE
va, zero = int(ck(drv.cuMemAddressReserve(page, page, 0, 0), "reserve")), ck(drv.cuStreamCreateWithPriority(1, -1), "stream")
area = mmap.mmap(-1, SIZE)
at = int(ctypes.addressof(ctypes.c_char.from_buffer(area)))
have = {}
cold = iter([lambda: x.erfinv_(), lambda: torch.lgamma(x), lambda: torch.special.i1e(x), lambda: torch.digamma(x)])      # each for the first time in this process


def on(stream, fn):
    with torch.cuda.stream(stream):
        fn()
    stream.synchronize()


CALLS = [
    ("a kernel that has run before", lambda: on(B, lambda: x.add_(0))),
    ("copy of 160 bytes, host to card", lambda: on(B, lambda: small.copy_(pin, non_blocking=True))),
    ("copy of 32 MB, host to card", lambda: on(B, lambda: big.copy_(bigpin, non_blocking=True))),
    ("a kernel's first launch", lambda: on(B, next(cold))),
    ("cuMemCreate", lambda: have.update(h=ck(drv.cuMemCreate(page, prop, 0), "create"))),
    ("cuMemMap", lambda: ck(drv.cuMemMap(va, page, 0, have["h"], 0), "map")),
    ("cuMemSetAccess", lambda: ck(drv.cuMemSetAccess(va, page, [access], 1), "access")),
    ("memset of a page, waited for", lambda: (ck(drv.cuMemsetD8Async(va, 0, page, zero), "memset"), ck(drv.cuStreamSynchronize(zero), "wait"))),
    ("cuMemUnmap", lambda: ck(drv.cuMemUnmap(va, page), "unmap")),
    ("cuMemRelease", lambda: ck(drv.cuMemRelease(have.pop("h")), "release")),
    ("torch takes 256 MB from the driver", lambda: have.update(t=torch.empty(256 << 20, dtype=torch.uint8, device=dev))),
    ("torch.cuda.empty_cache gives them back", lambda: (have.pop("t"), torch.cuda.empty_cache())),
    ("cuMemAlloc", lambda: have.update(d=ck(drv.cuMemAlloc(SIZE), "alloc"))),
    ("cuMemFree", lambda: ck(drv.cuMemFree(have.pop("d")), "free")),
    ("cudaHostAlloc", lambda: have.update(p=torch.empty(SIZE, dtype=torch.uint8, pin_memory=True))),
    ("cudaFreeHost", lambda: (have.pop("p"), torch._C._host_emptyCache())),
    ("cudaHostRegister", lambda: rt.cudaHostRegister(at, SIZE, 0)),
    ("cudaHostUnregister", lambda: rt.cudaHostUnregister(at)),
    ("a new stream", lambda: have.update(s=own_stream(dev))),
    ("the first copy on it", lambda: on(have.pop("s"), lambda: big.copy_(bigpin, non_blocking=True))),
    ("cudaDeviceSynchronize", lambda: torch.cuda.synchronize(dev)),
]


def hold():
    """The card computes on stream A from here on, HOLD ms."""
    torch.cuda.synchronize(dev)
    with torch.cuda.stream(A):
        torch.cuda._sleep(int(HOLD * CYCLES))
    end = torch.cuda.Event()
    end.record(A)
    time.sleep(0.02)
    return end


def ms(fn):
    t = time.perf_counter()
    fn()
    return (time.perf_counter() - t) * 1e3


print(f"beside a kernel of {HOLD:.0f} ms: ms until the call is through")
for name, fn in CALLS:
    end = hold()
    took = ms(fn)
    print(f"{name:40s} {took:8.2f}   the kernel {'is over' if end.query() else 'still runs'}", flush=True)
print("the call in a second thread, 160 bytes from this one")
for name, fn in CALLS:
    end, out = hold(), {}

    def beside():
        torch.cuda.set_device(dev)
        out["ms"] = ms(fn)

    t = threading.Thread(target=beside)
    t.start(), time.sleep(0.005)
    ev, longest, t0 = torch.cuda.Event(), 0.0, time.perf_counter()
    with torch.cuda.stream(C):
        sent = ms(lambda: (small.copy_(pin, non_blocking=True), ev.record(C)))
    done = False
    while not done:
        look = time.perf_counter()
        done = ev.query()
        longest = max(longest, (time.perf_counter() - look) * 1e3)
    through = (time.perf_counter() - t0) * 1e3
    t.join()
    print(f"{name:40s} the call {out['ms']:8.2f} | sent {sent:7.2f}, through {through:7.2f}, longest look {longest:7.2f}", flush=True)
torch.cuda.synchronize(dev)
