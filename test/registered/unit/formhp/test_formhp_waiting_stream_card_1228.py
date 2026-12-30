# SPDX-License-Identifier: Apache-2.0
"""How far a card gets with a stream's work while another stream waits (skipped without a card; it only prints).

Beside a stream that waits for a word in host memory (``cuStreamWaitValue32``) a part of a wide piece ran for some launches and then no further until the waiting was over: on a 3080 2 of 8, on the 5090 16 of
80 (test_formhp_pd_card_1228). One small kernel beside up to 31 waiting streams runs at once. So something is used up: a time, a number of launches, room, or a kind
of launch. Here 300 launches of one kind are given to a free stream, and the card writes behind each of them how far it is: the same time for kernels of 2 us and of 0.5 ms means a time, the same number a number.

A process of its own does it, the parent lets the waiting stream go when nothing is heard for 4 s: a launch may stand, with Python's lock in hand."""
import multiprocessing
import os
import tempfile
import time
import traceback

import numpy as np
import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a card")
N, LOOK_S, PARKED_S = 300, 1.2, 2.0


def works(dev):
    """{name: one launch of it on the current stream}"""
    small, large = torch.zeros(256, device=dev), torch.zeros(1 << 26, device=dev)
    a, b, c = (torch.zeros((2048, 2048), dtype=torch.float16, device=dev) for _ in range(3))
    d, e = (torch.zeros(1 << 26, dtype=torch.uint8, device=dev) for _ in range(2))
    host, few = torch.zeros(1 << 24, dtype=torch.uint8, pin_memory=True), torch.zeros(1 << 10, dtype=torch.uint8)
    return {"kleiner Kern": lambda: small.add_(1), "grosser Kern": lambda: large.add_(1), "Matrixprodukt": lambda: torch.mm(a, b, out=c), "Kopie auf der Karte": lambda: d.copy_(e),
            "Kopie aus gesperrtem RAM": lambda: d[: 1 << 24].copy_(host, non_blocking=True), "kleine Kopie aus freiem RAM": lambda: small.view(torch.uint8).copy_(few, non_blocking=True)}


def child(said, path, card):
    import ctypes
    import mmap

    try:
        with open(path, "r+b") as f:
            mm = mmap.mmap(f.fileno(), 4096)
        word, at, cu = ctypes.c_void_p(ctypes.addressof(ctypes.c_char.from_buffer(mm))), ctypes.c_uint64(), ctypes.CDLL("libcuda.so.1")
        page, dev = np.frombuffer(mm, dtype=np.uint32), torch.device("cuda", card)               # (word 0: what the waiting stream waits for, 1: how far the card is)
        torch.cuda.set_device(dev)
        torch.zeros(1, device=dev)
        for call, *a in (("cuMemHostRegister_v2", word, ctypes.c_size_t(4096), ctypes.c_uint(3)), ("cuMemHostGetDevicePointer_v2", ctypes.byref(at), word, ctypes.c_uint(0))):
            assert getattr(cu, call)(*a) == 0, call
        free, waits, third = (torch.cuda.Stream(dev) for _ in range(3))
        kinds, t = works(dev), torch.zeros(1, device=dev)
        t0, n = time.perf_counter(), 40_000_000
        torch.cuda._sleep(n), torch.cuda.synchronize(dev)
        turn = n / (time.perf_counter() - t0)                                                    # (what ``_sleep`` counts in a second here)

        def give(run):
            page[1] = 0
            t0 = time.perf_counter()
            with torch.cuda.stream(free):
                for k in range(1, N + 1):
                    run()
                    cu.cuStreamWriteValue32_v2(ctypes.c_void_p(free.cuda_stream), ctypes.c_uint64(at.value + 4), ctypes.c_uint32(k), ctypes.c_uint(0))
            given, seen, when = time.perf_counter() - t0, 0, 0.0
            while time.perf_counter() - t0 < max(LOOK_S, given + 0.3) and seen < N:
                now = int(page[1])
                if now != seen:
                    seen, when = now, time.perf_counter() - t0
            return seen, 1e3 * when, 1e3 * given

        said.send(("Karte", torch.cuda.get_device_name(dev), f"{torch.version.cuda}, Schlangen {os.environ.get('CUDA_DEVICE_MAX_CONNECTIONS')}"))
        for name, run in kinds.items():
            give(run), torch.cuda.synchronize(dev)                                               # (nothing is loaded for the first time below)
        number = 0
        for how in ("nichts wartet", "ein Strom wartet auf ein Wort im RAM", "ein Strom wartet auf einen langen Kern", "ein langer Kern laeuft"):
            for name, run in kinds.items():
                number += 1
                if "Wort" in how:
                    assert cu.cuStreamWaitValue32_v2(ctypes.c_void_p(waits.cuda_stream), at, ctypes.c_uint32(number), ctypes.c_uint(0)) == 0
                    with torch.cuda.stream(waits):
                        t.add_(1)
                elif "Kern" in how:
                    with torch.cuda.stream(third):
                        torch.cuda._sleep(int(PARKED_S * turn))
                    if "wartet" in how:
                        waits.wait_stream(third)
                        with torch.cuda.stream(waits):
                            t.add_(1)
                said.send(("beginnt", number, how, name))
                got = give(run)
                page[0] = number
                t0 = time.perf_counter()
                torch.cuda.synchronize(dev)
                said.send(("fertig", number, how, name, *got, 1e3 * (time.perf_counter() - t0)))
        said.send(("Ende",))
    except BaseException:  # noqa: BLE001
        said.send(("failed", traceback.format_exc()))


def test_how_far_a_card_gets_beside_a_waiting_stream(monkeypatch):
    monkeypatch.setenv("CUDA_DEVICE_MAX_CONNECTIONS", os.environ.get("CUDA_DEVICE_MAX_CONNECTIONS", "32"))
    fd, path = tempfile.mkstemp(dir="/dev/shm")
    os.truncate(fd, 4096)
    word, ctx = np.memmap(path, dtype=np.uint32, mode="r+"), multiprocessing.get_context("spawn")
    here, there = ctx.Pipe(duplex=False)
    p = ctx.Process(target=child, args=(there, path, torch.cuda.device_count() - 1), daemon=True)
    p.start(), there.close()
    said, t0, stood = ("",), time.monotonic(), set()
    try:
        while said[0] != "Ende":
            if not here.poll(30 if said[0] in ("", "Karte") else 4):
                assert said[0] == "beginnt" and said[1] not in stood and time.monotonic() - t0 < 85, said
                stood.add(said[1])
                print(f"HALT {said[2]} | {said[3]}: der Aufruf selbst steht, auf der Karte fertig bis Nr. {int(word[1])}")
                word[0] = said[1]
                continue
            said = here.recv()
            assert said[0] != "failed", said[1]
            if said[0] == "Karte":
                print("\nHALT", *said[1:])
            if said[0] == "fertig" and said[1] not in stood:
                _f, _n, how, name, done, ms, given, rest = said
                print(f"HALT {how} | {name}: fertig {done} von {N} nach {ms:.1f} ms (ausgegeben in {given:.1f}), der Rest {rest:.0f} ms nach dem Loslassen")
    finally:
        word[0] = 1 << 20
        p.join(5)
        if p.is_alive():
            p.kill()
        os.close(fd), os.unlink(path)
