# SPDX-License-Identifier: Apache-2.0
"""``python -m flliper.srt.rank_template_check``: does CUDA work in a process that ``rank_template`` has forked? Without a model, in the container of the server.

The templates import what the ranks of a server import, the processes are forked the way the server forks them: one for each card named by ``--cards`` (indices of ``CUDA_VISIBLE_DEVICES``'s
kind), and one for each rank of ``FLLIPER_FOREIGN_RANKS`` behind its own driver. Each wakes its driver, takes 64 MiB of the card and calculates in them, registers 64 MiB of its own memory with
the driver and copies through them, starts a Triton kernel of this tree (where Triton knows the card) and the kernels that calculate an EXL3 expert, against the float64 reference. One line a
process, ``RANK-TEMPLATE Kartentest <card>: ok`` or what went wrong; the exit code is the number of cards that failed."""

import argparse
import dataclasses
import os
import sys
import time

if __name__ == "__main__":
    os.environ.setdefault("FLLIPER_FORMHP", "1")                      # a rank of Form B, with the modules it brings
    from flliper.srt import rank_template

    rank_template.start()

MIB64 = 64 << 20


def _memory(torch) -> None:
    a = torch.arange(MIB64 // 4, dtype=torch.float32, device="cuda")
    got, want = float((a.to(torch.int64) % 1024).sum()), float(MIB64 // 4 // 1024 * (1023 * 512))
    if got != want:
        raise RuntimeError(f"sum over 64 MiB: {got} instead of {want}")
    g = torch.Generator().manual_seed(1)
    x, y = torch.rand((512, 512), generator=g), torch.rand((512, 512), generator=g)
    off = float(((x.cuda() @ y.cuda()).cpu() - x @ y).abs().max())
    if not off < 1e-2:
        raise RuntimeError(f"matrix product: off by {off}")


def _registered(torch) -> None:
    import ctypes
    import mmap

    m = mmap.mmap(-1, MIB64)
    host = torch.frombuffer(m, dtype=torch.int32)
    host.copy_(torch.arange(MIB64 // 4, dtype=torch.int32))
    rt = torch.cuda.cudart()
    rc = int(rt.cudaHostRegister(host.data_ptr(), MIB64, 0))
    if rc != 0:
        raise RuntimeError(f"cudaHostRegister: {rc}")
    try:
        if not host.is_pinned():
            raise RuntimeError("cudaHostRegister: the driver does not know the memory as pinned")
        card = host.to("cuda", non_blocking=True) + 1
        host.copy_(card, non_blocking=True)
        torch.cuda.synchronize()
        if not torch.equal(host, torch.arange(1, MIB64 // 4 + 1, dtype=torch.int32)):
            raise RuntimeError("the copy through registered memory came back different")
    finally:
        rc = int(rt.cudaHostUnregister(host.data_ptr()))
    if rc != 0:
        raise RuntimeError(f"cudaHostUnregister: {rc}")


def _triton(torch) -> None:
    from flliper.srt.models import deepseek_v41_kernels as K

    g = torch.Generator().manual_seed(2)
    x, w = torch.randn((8, 640), generator=g), torch.rand(640, generator=g) + 0.5
    want = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * w
    off = float((K.rms16(x.cuda(), w.cuda(), 1e-6).float().cpu() - want).abs().max())
    if not off < 1e-2:
        raise RuntimeError(f"Triton kernel (rms16): off by {off}")


def expert(torch, behind: bool, dev: str = "cuda", hidden: int = 2560, inter: int = 1152, rows: int = 2, top: int = 6):
    """Two random EXL3 experts through the card's kernels: (the result, its rel. L2 distance to the reference of the codec)."""
    from flliper.srt.expfmt.kernel_impl import exl3_arena as A

    g = torch.Generator().manual_seed(3)
    f = {}
    for name, (shape, dtype) in A.field_shapes(hidden, inter, 3, 3, 2).items():
        shape = (2, *shape)
        f[name] = torch.randint(-32768, 32768, shape, generator=g, dtype=torch.int32).to(torch.int16) if dtype == torch.int16 else \
            ((torch.rand(shape, generator=g) + 0.5) * (torch.randint(0, 2, shape, generator=g) * 2 - 1) * (1.0 if name.startswith("su") else 0.02)).to(dtype)
    block = A.Exl3ArenaBlock(codebook="mul1", **f)
    ids = torch.full((rows, top), -1, dtype=torch.int32)
    ids[:, 0], ids[:, 1] = torch.arange(rows) % 2, (torch.arange(rows) + 1) % 2
    w, h = torch.rand((rows, top), generator=g), (torch.randn((rows, hidden), generator=g) * 0.5).to(torch.bfloat16)
    key = (hidden, inter, rows, top)
    if key not in _WANT:                                              # (seconds on the CPU)
        _WANT[key] = A.masked_moe(h.float(), block, ids, w, out_fp32=True).double()
    want = _WANT[key]
    if behind:
        from flliper.srt.layers.moe import formhp_v100_exl3 as X

        got = X.layer_call(X.open_lib(), X.Exl3Work(rows, top, hidden, inter, dev), {k: v.to(dev) for k, v in f.items()}, torch.arange(2, dtype=torch.int32).to(dev), h.to(dev), ids.to(dev),
                           w.to(dev), "mul1")
    else:
        got = A.masked_moe(h.to(dev), A.copy_block(block, dev), ids.to(dev), w.to(dev), out_fp32=True)
    return got, float((got.double().cpu() - want).norm() / want.norm())


_WANT = {}


def _expert(torch, behind: bool) -> float:
    rel = expert(torch, behind)[1]
    if not rel < 5e-3:
        raise RuntimeError(f"EXL3 expert: rel. L2 {rel:.2e} against the reference (limit 5e-3)")
    return rel


def card(conn, behind: bool = False) -> int:
    """In the forked process."""
    name, t0 = os.environ.get("CUDA_VISIBLE_DEVICES", "?"), time.monotonic()
    try:
        import torch

        from flliper.srt import rank_template as T

        if torch.cuda._is_in_bad_fork() or T.FROZEN == 0:
            raise RuntimeError("not forked from a template" if T.FROZEN == 0 else "CUDA was awake before the fork")
        torch.set_num_threads(4)
        name = f"{torch.cuda.get_device_name(0)} (CUDA_VISIBLE_DEVICES={name}, torch {torch.__version__})"
        _memory(torch)
        _registered(torch)
        if not behind:
            _triton(torch)
        rel = _expert(torch, behind)
        text, bad = f"ok, 64 MiB calculated and registered, {'' if behind else 'Triton, '}EXL3 expert rel. L2 {rel:.1e}, {time.monotonic() - t0:.1f} s", 0
    except BaseException as exc:  # noqa: BLE001 -- the answer
        import traceback

        traceback.print_exc()
        text, bad = f"FEHLER {type(exc).__name__}: {exc}", 1
    conn.send((name, text, bad))
    conn.close()
    return bad


def card_process(conn) -> None:
    sys.exit(card(conn))


def card_main(argv) -> int:
    """A process behind another driver (``entrypoints/foreign_rank``): the pipe comes as a descriptor."""
    from multiprocessing.connection import Connection

    return card(Connection(int(argv[argv.index("--ready-fd") + 1]), readable=False), behind=True)


def main() -> int:
    import logging
    import multiprocessing as mp

    from flliper.srt.entrypoints import foreign_rank, foreign_rank_cards
    from flliper.srt.utils.common import maybe_reindex_device_id

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    p = argparse.ArgumentParser(prog="python -m flliper.srt.rank_template_check")
    p.add_argument("--cards", default="0", help="comma separated; empty = none of this driver")
    p.add_argument("--arch", default="DeepseekV41ForCausalLM", help="whose module the templates import as well")
    p.add_argument("--timeout", type=float, default=120.0)
    a = p.parse_args()
    os.environ["FLLIPER_ONE_VISIBLE_DEVICE_PER_PROCESS"] = "1"        # as the engine sets it with --rank-gpu-id
    if "FLLIPER_FORMHP_EXTERNAL_PEERS" in os.environ:                 # changed by the server on its way to the ranks: an import that has read the whole environment shows here
        os.environ["FLLIPER_FORMHP_EXTERNAL_PEERS"] = "0"
    T = rank_template
    if not T.active():
        print("RANK-TEMPLATE Kartentest: FEHLER no template (the line above says why)", flush=True)
        return 1
    modules = T.modules_for([a.arch])
    cards, specs = [int(c) for c in a.cards.split(",") if c.strip()], []
    for _, s in sorted(foreign_rank_cards.bound_specs_from_env().items()):
        specs.append(dataclasses.replace(s, entry=foreign_rank.scheduler_main_path()))
    foreign_rank.prepare_template(specs, modules, least=1)
    for c in cards:
        with maybe_reindex_device_id(c):
            T.prepare(modules)
    got = []
    for c in cards:
        r, w = mp.Pipe(duplex=False)
        with maybe_reindex_device_id(c):
            q = T.process(target=card_process, args=(w,), daemon=True)
            q.start()
        w.close()
        got.append((f"card {c}", q, r))
    for s in specs:
        q = foreign_rank.from_template(foreign_rank.with_member_env(s), "", None, call=(__spec__.name, "card_main"))
        got.append((f"card {s.bdf}", *(q or (None, None))))
    T.finish()
    bad, end = 0, time.monotonic() + a.timeout
    for name, q, r in got:
        try:
            if q is None:
                raise RuntimeError("no process out of the template (the line above says why)")
            if not r.poll(max(0.1, end - time.monotonic())):
                raise RuntimeError(f"no answer within {a.timeout:.0f} s")
            name, text, wrong = r.recv()
        except (RuntimeError, EOFError, OSError) as exc:
            text, wrong = f"FEHLER {type(exc).__name__}: {str(exc) or 'the process has ended without an answer'}", 1
        print(f"RANK-TEMPLATE Kartentest {name}: {text}", flush=True)
        bad += wrong
        if q is not None:
            q.join(10)
            if q.is_alive():
                q.kill()
    return bad


if __name__ == "__main__":
    sys.exit(main())
