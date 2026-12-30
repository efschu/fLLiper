# SPDX-License-Identifier: Apache-2.0
"""``python -m flliper.srt.card_code_check``: do the cards calculate the same after their programs have been moved into a file (``card_code_file``)? Without a model, in the container of the server.

One process a card: the cards named by ``--cards`` (indices as ``CUDA_VISIBLE_DEVICES`` counts), and those of ``FLLIPER_FOREIGN_RANKS`` behind their own driver. Each calculates with a Triton
kernel of this tree (where Triton knows the card), the kernels of an EXL3 expert and some of PyTorch's biggest modules, twice; moves the programs; calculates the same again, which must be equal
bit for bit (where the first two runs were); then starts kernels it has not used before, out of modules that have been moved -- the driver has to read their code from the file now -- and out of
new ones. One line a card, ``CARD-CODE-FILE Kartentest <card>: ok`` or what went wrong; the exit code is the number of cards that failed."""

import argparse
import dataclasses
import json
import os
import subprocess
import sys
import time

if __name__ == "__main__" and "--one" in sys.argv:                      # behind another driver: ``python -I`` knows no tree
    tree = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
    if tree not in sys.path:
        sys.path.insert(0, tree)


def _kernels(torch, behind: bool, dev: str):
    """``{name: function without arguments -> tensors on the CPU}``: what has run before the move."""
    from flliper.srt import rank_template_check as R

    g = torch.Generator().manual_seed(5)
    x, i = torch.randn((512, 1024), generator=g).to(dev), torch.randint(0, 512, (4096,), generator=g).to(dev)
    y = torch.randn((4096, 1024), generator=g).to(dev)
    out = {
        "index_add": lambda: torch.zeros_like(x).index_add_(0, torch.arange(512, device=dev), x),
        "index_select": lambda: x.index_select(0, i),
        "sum": lambda: y.sum(1),
        "cumsum": lambda: x.cumsum(1),
        "sort": lambda: x.sort(1).values,
        "matmul": lambda: x @ x.T,
        "pow": lambda: x.abs().pow(1.7),
        "expert": lambda: R.expert(torch, behind, dev)[0],
    }
    if not behind and dev == "cuda":
        from flliper.srt.models import deepseek_v41_kernels as K

        w = (torch.rand(640, generator=g) + 0.5).to(dev)
        out["triton rms16"] = lambda: K.rms16(x[:, :640], w, 1e-6)
    return {k: (lambda f=f: f().detach().cpu()) for k, f in out.items()}


def _new_kernels(torch, dev: str):
    """Kernels nobody has started: ``{name: (on the card, on the CPU)}``. The first ones belong to modules that are loaded: other types of what ran before."""
    g = torch.Generator().manual_seed(6)
    x, n = torch.randn((512, 512), generator=g, dtype=torch.float64), torch.randint(-9, 9, (512, 512), generator=g, dtype=torch.int32)
    a = torch.arange(512)
    todo = {
        "index_add float64": lambda t: torch.zeros_like(t(x)).index_add_(0, t(a), t(x)),
        "cumsum int32": lambda t: t(n).cumsum(1),
        "sort int32": lambda t: t(n).sort(1).values,
        "sum float64": lambda t: t(x).sum(1),
        "pow float64": lambda t: t(x).abs().pow(1.7),
        "erfinv": lambda t: torch.erfinv(t(x).clamp(-0.9, 0.9)),
        "tril": lambda t: t(n).tril(),
        "scatter": lambda t: torch.zeros_like(t(n)).scatter_(1, (t(n).long() + 9), t(n).abs() * 0 + 1),
    }
    return {k: (f(lambda v: v.to(dev)).cpu(), f(lambda v: v)) for k, f in todo.items()}


def one(behind: bool, dev: str) -> str:
    import torch

    from flliper.srt import card_code_file as F

    torch.set_num_threads(4)
    kernels = _kernels(torch, behind, dev)
    first = {k: f() for k, f in kernels.items()}
    again = {k: f() for k, f in kernels.items()}
    same = {k for k in kernels if torch.equal(first[k], again[k])}
    os.environ["FLLIPER_CARD_CODE_FILE"] = "1"
    before = F._own_mib()
    got = F.run()
    if got is None or got[0] == 0:
        raise RuntimeError("no program has been moved (the line above says why)" if got is None else "no program of the card found in this process's memory")
    after = F._own_mib()
    for k, f in kernels.items():
        r = f()
        if k in same and not torch.equal(r, first[k]):
            raise RuntimeError(f"{k}: other bits after the move")
        if k not in same and not torch.allclose(r, first[k], rtol=1e-3, atol=1e-5):
            raise RuntimeError(f"{k}: another result after the move")
    unused = F.back_mib()
    for k, (card, cpu) in _new_kernels(torch, dev).items():
        if not (torch.equal(card, cpu) if not card.is_floating_point() else torch.allclose(card, cpu, rtol=1e-6, atol=1e-9)):
            raise RuntimeError(f"new kernel {k}: wrong result")
    F.check()
    back = F.back_mib()
    if dev == "cuda":
        torch.cuda.synchronize()
    return (f"ok, {got[0]} programs, {got[1] / 2**20:.0f} MiB moved, private memory {before:.0f} -> {after:.0f} MiB; {len(same)} of {len(kernels)} kernels equal bit for bit"
            + (f" (not repeatable by themselves: {', '.join(sorted(set(kernels) - same))})" if len(same) < len(kernels) else "")
            + f"; new kernels right; read again: {unused:.1f} MiB by the known kernels, {back:.1f} MiB with the new ones")


def child(a) -> int:
    t0, name = time.monotonic(), os.environ.get("CUDA_VISIBLE_DEVICES", "?")
    import logging

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        import torch

        if a.device == "cuda":
            name = f"{torch.cuda.get_device_name(0)} ({name})"
        text, bad = f"{one(a.behind, a.device)}; {time.monotonic() - t0:.1f} s", 0
    except BaseException as exc:  # noqa: BLE001 -- the answer
        import traceback

        traceback.print_exc()
        text, bad = f"FEHLER {type(exc).__name__}: {exc}", 1
    print("ANSWER " + json.dumps([name, text, bad]), flush=True)
    return bad


def main() -> int:
    p = argparse.ArgumentParser(prog="python -m flliper.srt.card_code_check")
    p.add_argument("--cards", default="0", help="comma separated; empty = none of this driver")
    p.add_argument("--timeout", type=float, default=120.0)
    p.add_argument("--one", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--behind", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--device", default="cuda", help=argparse.SUPPRESS)
    a = p.parse_args()
    if a.one:
        return child(a)
    from flliper.srt.entrypoints import foreign_rank, foreign_rank_cards

    running, here = [], os.path.abspath(__file__)
    for c in (x.strip() for x in a.cards.split(",")):
        if c:
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=c)
            running.append((f"card {c}", subprocess.Popen([sys.executable, "-W", "ignore", "-m", "flliper.srt.card_code_check", "--one"], env=env, stdout=subprocess.PIPE, text=True)))
    for _, s in sorted(foreign_rank_cards.bound_specs_from_env().items()):
        s = foreign_rank.with_member_env(dataclasses.replace(s, entry=here))
        argv = [*([s.wrapper] if s.wrapper else []), s.python, "-I", "-W", "ignore", here, "--one", "--behind"]
        env = foreign_rank.child_env(s)
        for k in ("FLLIPER_CARD_CODE_DIR", "TRITON_CACHE_DIR"):
            if k in os.environ:
                env[k] = os.environ[k]
        running.append((f"card {s.bdf}", subprocess.Popen(argv, env=env, stdout=subprocess.PIPE, text=True, stdin=subprocess.DEVNULL)))
    bad, end = 0, time.monotonic() + a.timeout
    for name, q in running:
        try:
            out, _ = q.communicate(timeout=max(1.0, end - time.monotonic()))
            got = [z[7:] for z in out.splitlines() if z.startswith("ANSWER ")]
            name, text, wrong = json.loads(got[-1]) if got else (name, f"FEHLER the process has ended without an answer (exit code {q.returncode})", 1)
            if not wrong and q.returncode != 0:
                text, wrong = f"FEHLER it did not end well (exit code {q.returncode}) after: {text}", 1
        except subprocess.TimeoutExpired:
            q.kill()
            text, wrong = f"FEHLER no answer within {a.timeout:.0f} s", 1
        print(f"CARD-CODE-FILE Kartentest {name}: {text}", flush=True)
        bad += wrong
    return bad


if __name__ == "__main__":
    sys.exit(main())
