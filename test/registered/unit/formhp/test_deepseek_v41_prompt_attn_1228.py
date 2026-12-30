"""A prompt's attention through Basalt's kernel (formhp_ds41_attn.cuh): the kernel as it stands over a host simulation of the card's threads and tensor cores, against the rule in fp64; what it is built
into for the 5090 and the 3080; that nobody waits for it. On a card: its times and its distance from fp64 beside the Triton launch's."""
import os
import re
import shutil
import subprocess
import threading
import time
import types

import pytest
import torch

CARD = torch.cuda.is_available()
if not CARD:
    os.environ["TRITON_INTERPRET"] = "1"

from flliper.srt.models import deepseek_v41 as D
from flliper.srt.models import deepseek_v41_kernels as K
from flliper.srt.models import deepseek_v41_prompt_attn as P

H, W = P.HEADS, P.DIM


def rule(q, turn, near, first, sink, scale, window, groups, table=None, pick=None, seen=None):
    """``V41Text.attention``'s rule in fp64 -> (the sums, the sums rounded to e4m3), both [groups, T, H / groups x W]."""
    T, me = int(q.shape[0]), type("Turn", (), {"dim": P.TURN})()
    turn, take = tuple(v.double() for v in turn), torch.arange(T, device=q.device)[:, None] + first + torch.arange(1 - window, 1, device=q.device)[None]
    rows, free = near.double()[take.clamp_min(0)], take < 0
    if pick is not None:
        rows = torch.cat([rows, D.unpack_rows(table[pick.clamp(0, len(table) - 1).flatten()]).double().unflatten(0, pick.shape)], 1)
        free = torch.cat([free, (pick < 0) | (pick >= seen[:, None])], 1)
        rows = rows.masked_fill(free[..., None], 0.0)
    s = (D.Rope.turn(me, q.double(), turn) @ rows.transpose(1, 2)) * scale
    s = torch.cat([s.masked_fill(free[:, None], -torch.inf), sink.double()[None, :, None].expand(T, -1, 1)], -1).softmax(-1)[..., :-1]
    o = D.Rope.turn(me, s @ rows, turn, back=True).reshape(T, groups, -1).transpose(0, 1)
    return o, D.quant_e4m3(o.float()).double()


def made_up(T, first, k, dev, n=1500, loud=0.7, seed=0):
    """Queries, angles, raw rows, sinks and picked rows as ``_attended`` hands them over; some picks are none, some behind what the token sees."""
    g = torch.Generator().manual_seed(1000 * seed + T + k)
    r = lambda *shape: torch.randn(shape, generator=g)  # noqa: E731
    a = torch.rand((T, P.TURN // 2), generator=g) * 6
    args = [(r(T, H, W) * loud).half(), (a.cos(), a.sin()), P.TURN, D.quant_e4m3(r(first + T + 9, W)).half(), first, r(H), W ** -0.5, 128, 8]
    if k:
        pick = torch.stack([torch.randperm(n, generator=g)[:k].sort().values for _ in range(T)])
        pick[0, -3:] = -1
        if T > 1:
            pick[T - 1] = torch.where(torch.arange(k) % 2 == 0, pick[T - 1], -1)
        args += [D.pack_rows(r(n, W) * torch.logspace(-2, 0.5, n)[:, None]), pick, torch.arange(n - 100, n - 100 + T)]
    move = lambda v: tuple(move(x) for x in v) if isinstance(v, tuple) else v.to(dev) if torch.is_tensor(v) else v  # noqa: E731
    return [move(v) for v in args]


def ruled(args):
    q, turn, _rd, *rest = args
    return rule(q, turn, *rest)


def off(got, args):
    """(distance from the rounded sums of fp64, share of the values that came out another step, whether every such one is the neighbouring step)."""
    plain, want = ruled(args)
    got = got.double()
    most = plain.abs().unflatten(-1, (-1, 32)).amax(-1, keepdim=True).expand(-1, -1, -1, 32).flatten(-2)
    return float((got - want).norm() / want.norm()), float((got != want).double().mean()), bool(((got - want).abs() <= 0.13 * plain.abs() + 2 ** -8 * most).all())


@pytest.fixture(scope="module")
def sim():
    return P.load("sim")


@pytest.fixture(scope="module")
def sim70():
    return P.load("sim70")


@pytest.mark.parametrize("T,first,k,loud", [(1, 0, 0, 0.7), (2, 60, 0, 3.0), (2, 700, 0, 0.7), (2, 5, 45, 0.7), (2, 200, 512, 0.7), (1, 127, 512, 4.0)])
def test_the_kernel_is_the_rule(sim, sim70, monkeypatch, T, first, k, loud):
    """Prompts' first tokens (fewer raw rows than the window), whole windows, picks that fill no tile, picks that are none. Beside it Triton's launch, through its interpreter: with sums in fp32 the new kernel is
    no further from fp64, with sums in fp16 it may be."""
    args, far = made_up(T, first, k, "cpu", loud=loud), {}
    for acc, said in ((0, "0"), (32, "1"), (16, "16"), (70, "1")):
        monkeypatch.setattr(P, "SIM", sim70 if acc == 70 else sim)
        monkeypatch.setenv(P.ENV, said)
        got = K.attend(*args)
        assert got.dtype == torch.float16 and got.shape == (8, T, 8 * W)
        far[acc] = off(got, args)
        assert far[acc][0] < 1.5e-2 and far[acc][1] < 0.05 and far[acc][2], far
    print(f"ABSTAND {T, first, k, loud}: " + " | ".join(f"{n} {far[a][0]:.2e}, {100 * far[a][1]:.2f} %" for a, n in ((0, "Triton"), (32, "fp32"), (16, "fp16"), (70, "V100"))))
    for acc in (32, 70):
        assert far[acc][0] <= 1.1 * far[0][0] + 2e-4 and far[acc][1] <= 1.1 * far[0][1] + 5e-4, far


@pytest.mark.parametrize("card", ["sim", "sim70"])
def test_no_row_is_read_that_must_not_be(request, monkeypatch, card):
    """Rows of later tokens, of tokens behind the window and of picks a token does not see hold what makes a sum NaN or huge."""
    monkeypatch.setattr(P, "SIM", request.getfixturevalue(card))
    args = made_up(1, 140, 40, "cpu")
    want = K.attend(*args)
    near, table, pick, seen = args[3].clone(), args[9].clone(), args[10].clone(), args[11]
    near[:140 - 127], near[141:] = float("nan"), float("nan")
    pick[0, 5], pick[0, 9], pick[0, 11] = -1, int(seen[0]), int(seen[0]) + 40
    table[int(seen[0]):] = 0x7F
    got = K.attend(*args[:3], near, *args[4:9], table, pick, seen)
    assert bool(got.isfinite().all())
    far = off(got, [*args[:3], near.nan_to_num(0.0), *args[4:9], table, pick, seen])[0]
    assert far < 1.5e-2 and not torch.equal(got, want)


def test_what_it_does_not_take(sim, monkeypatch):
    """Other widths, a table of other rows, the switch: ``None``, and ``deepseek_v41_kernels.attend`` goes on with Triton's launch."""
    seen = []
    monkeypatch.setattr(P, "SIM", lambda *a: seen.append(a) or 0)
    args = made_up(1, 3, 4, "cpu")
    assert P.attend(*args) is not None and len(seen) == 1
    assert P.attend(args[0][:, :32], *args[1:]) is None and P.attend(args[0][..., :256], *args[1:]) is None
    assert P.attend(*args[:2], 32, *args[3:]) is None and P.attend(*args[:9], args[9][:, :256].contiguous(), *args[10:]) is None and P.attend(*args[:9], args[9][:, :], *args[10:], block=32) is None
    for said, way in (("0", 0), ("off", 0), ("1", 32), ("", 32), ("16", 16)):
        monkeypatch.setenv(P.ENV, said)
        assert P.adds_up_in() == way
    monkeypatch.setenv(P.ENV, "0")
    assert P.attend(*args) is None and len(seen) == 1


def test_nobody_waits_for_the_library(monkeypatch, caplog):
    """A prompt that comes while it is being built, or where it cannot be built, has its answer from Triton's launch; it is asked for once."""
    gate, asked = threading.Event(), []

    def load(kind="cuda"):
        asked.append(kind)
        gate.wait(20)
        raise RuntimeError("no compiler here")

    class Card(torch.Tensor):
        is_cuda, device = True, torch.device("cpu")

    monkeypatch.setattr(P, "load", load), monkeypatch.setattr(P, "kind_of", lambda d: "cuda"), monkeypatch.setattr(P, "_LIB", {}), monkeypatch.setattr(P, "_THREAD", None), monkeypatch.setattr(P, "_SAID", set())
    args = made_up(1, 3, 0, "cpu")
    args[0] = args[0].as_subclass(Card)
    t0 = time.perf_counter()
    assert P.attend(*args) is None and P.attend(*args) is None
    assert time.perf_counter() - t0 < 2.0 and P._LIB == {}
    gate.set()
    P._THREAD.join()
    assert P._LIB == {"cuda": None} and P.attend(*args) is None and asked == ["cuda"]
    P.prepare(torch.device("cpu")), P.warm(torch.device("cpu"))
    assert asked == ["cuda"]
    said = [r.getMessage() for r in caplog.records if r.levelname == "WARNING" and P.MARK in r.getMessage()]
    assert len(said) == 2 and all("NOT IN USE" in t and P.PRICE in t for t in said) and "still being built" in said[0] and "RuntimeError: no compiler here" in said[1] and "prebuild" in said[1]


def test_whoever_goes_without_it_says_why_and_what_it_costs(monkeypatch, caplog):
    """A card the library has no code for, and one whose answers are wrong: a line each, once, at a level nobody filters out. A card that has it says nothing of the kind."""
    monkeypatch.setattr(P, "_SAID", set()), monkeypatch.setattr(P, "_LIB", {}), monkeypatch.setattr(P, "_THREAD", None), monkeypatch.setattr(P, "_CHECKED", {})
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda d: (8, 0))
    for _ in range(3):
        P.prepare(torch.device("cuda", 0))
    assert P._LIB == {} and P._THREAD is None and [("compute capability" in r.getMessage(), "has 8.0" in r.getMessage(), P.PRICE in r.getMessage()) for r in caplog.records] == [(True, True, True)]
    caplog.clear()
    monkeypatch.setattr(P, "_launch", lambda *a, **k: None), monkeypatch.setattr(P, "_LIB", {"cuda": object()}), monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    assert not P._right(torch.device("cpu")) and not P._right(torch.device("cpu"))
    said = [(r.levelname, r.getMessage()) for r in caplog.records]
    assert [s[0] for s in said] == ["ERROR", "WARNING"] and "WRONG" in said[0][1] and "are wrong" in said[1][1] and P.PRICE in said[1][1]


@pytest.mark.parametrize("default", ["bfloat16", "another device"])
def test_the_probe_while_a_model_is_being_loaded(sim, monkeypatch, default):
    """torch's default type is the model's own then, bfloat16."""
    monkeypatch.setattr(P, "_SAID", set()), monkeypatch.setattr(P, "_LIB", {"cuda": sim})
    torch.set_default_dtype(torch.bfloat16) if default == "bfloat16" else torch.set_default_device("meta")
    try:
        with torch.inference_mode(default == "bfloat16"):
            assert P._probe(torch.device("cpu"))
    finally:
        torch.set_default_dtype(torch.float32), torch.set_default_device(None)


@pytest.mark.parametrize("bad", [32, 16])
def test_no_number_among_the_answers_is_a_wrong_answer(sim, monkeypatch, caplog, bad):
    """One value that is none, with sums in fp32 or in fp16: the kernel is not taken. (``max(0.0, nan)`` is 0.0.)"""
    launch = P._launch

    def spoiled(run, acc, *a):
        got = launch(run, acc, *a)
        if acc == bad:
            got.flatten()[-1:].fill_(torch.nan)
        return got

    monkeypatch.setattr(P, "_SAID", set()), monkeypatch.setattr(P, "_LIB", {"cuda": sim})
    assert P._probe(torch.device("cpu"))
    monkeypatch.setattr(P, "_launch", spoiled)
    assert not P._probe(torch.device("cpu")) and "WRONG" in caplog.text and "inf" in caplog.text


def test_arguments_it_is_not_written_for_are_said(monkeypatch, caplog):
    """Triton's launch answers in its place, and a line says so, once a kind; switched off nothing is said."""
    monkeypatch.setattr(P, "_SAID", set()), monkeypatch.setattr(P, "SIM", None)
    args = made_up(1, 200, 40, "cpu")
    for _ in range(2):
        assert P.attend(*args[:2], 32, *args[3:]) is None and P.attend(*args[:9], args[9][:, :-8], *args[10:]) is None
    said = [r.getMessage() for r in caplog.records if "NOT IN USE" in r.getMessage()]
    assert len(said) == 2 and "was asked for (64, 512), 32," in said[0] and "compressed rows of 280 bytes" in said[1]
    caplog.clear(), monkeypatch.setattr(P, "_SAID", set()), monkeypatch.setenv(P.ENV, "0")
    assert P.attend(*args[:2], 32, *args[3:]) is None and not caplog.records


def test_a_first_launch_that_fails_does_not_end_the_start(monkeypatch, caplog):
    """CUDA refuses the launch (or there is no memory for the made-up tokens): said loudly, once, and Triton's launch goes on. RED before: the error went up through the start."""
    class Card(torch.Tensor):
        is_cuda, device = True, torch.device("cpu")

    asked = []

    def refuses(*a, **k):
        asked.append(1)
        raise RuntimeError(f"{P.MARK}: the launch failed, CUDA error 209")

    monkeypatch.setattr(P, "_SAID", set()), monkeypatch.setattr(P, "_CHECKED", {}), monkeypatch.setattr(P, "_LIB", {"cuda": object()}), monkeypatch.setattr(P, "kind_of", lambda d: "cuda")
    monkeypatch.setattr(P, "_launch", refuses), monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    P.warm(torch.device("cpu"))
    args = made_up(1, 3, 0, "cpu")
    args[0] = args[0].as_subclass(Card)
    assert P.attend(*args) is None and P.attend(*args) is None and len(asked) == 1
    said = [(r.levelname, r.getMessage()) for r in caplog.records]
    assert [s[0] for s in said] == ["ERROR", "WARNING"] and "CUDA error 209" in said[0][1] and "NOT IN USE" in said[1][1] and P.PRICE in said[1][1]


# ---- what the library is made of --------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def copied(tmp_path, monkeypatch):
    """The sources in a folder of their own, where they may be changed."""
    csrc = tmp_path / "moe" / "formhp_csrc"
    shutil.copytree(P.CSRC, csrc)
    shutil.copy(os.path.join(os.path.dirname(P.CSRC), "formhp_door_protocol.h"), csrc.parent)
    monkeypatch.setattr(P, "CSRC", str(csrc)), monkeypatch.setenv("FLLIPER_FORMHP_GRAPH_LIB_DIR", str(tmp_path / "lib"))
    return csrc


@pytest.mark.parametrize("kind", P.KINDS)
def test_the_name_changes_with_every_file_the_library_is_made_of(copied, kind):
    """The file that is compiled, the Makefile, what is included and what that includes: each of them is another library. Files that have nothing to do with it are not."""
    name, seen = P.library_path(kind), set()
    assert {P.MAKEFILE, P.KINDS[kind][2], "formhp_ds41_attn.cuh"} <= set(P.sources(kind))
    for n in P.sources(kind):
        path = copied / n
        text = path.read_bytes()
        path.write_bytes(text + b"\n")
        seen.add(P.library_path(kind))
        path.write_bytes(text)
    assert len(seen) == len(P.sources(kind)) and name not in seen and P.library_path(kind) == name
    (copied / "formhp_zc_math.cuh").write_text("// another library's\n")
    assert P.library_path(kind) == name


def test_a_file_somebody_includes_later_belongs_to_it(copied):
    before = P.library_path()
    (copied / "formhp_new.cuh").write_text("// a\n")
    assert P.library_path() == before
    cuh = copied / "formhp_ds41_attn.cuh"
    cuh.write_text(cuh.read_text() + '\n#include "formhp_new.cuh"\n')
    with_it = P.library_path()
    (copied / "formhp_new.cuh").write_text("// b\n")
    assert "formhp_new.cuh" in P.sources() and len({before, with_it, P.library_path()}) == 3


def test_a_library_of_other_sources_is_never_taken(copied, monkeypatch, tmp_path):
    """One that was built before the sources changed lies there; the compiler is asked all the same."""
    calls, old = [], P.library_path()
    os.makedirs(os.path.dirname(old))
    open(old, "w").close()
    monkeypatch.setattr(P.subprocess, "run", lambda cmd, **k: calls.append(cmd) or open(cmd[-1], "w").close() or types.SimpleNamespace(returncode=0, stdout="", stderr=""))
    monkeypatch.setattr(P.shutil, "which", lambda n: "/bin/" + n)
    assert P.build_library() == old and not calls
    cuh = copied / "formhp_ds41_attn.cuh"
    cuh.write_text(cuh.read_text().replace("//", "// ", 1))
    new = P.build_library()
    assert new != old and os.path.exists(new) and len(calls) == 1 and P.build_library() == new and len(calls) == 1


@pytest.mark.parametrize("kind,compiler", [("sim", "g++"), ("cuda", "/usr/local/cuda/bin/nvcc")])
def test_the_compiler_reads_no_other_file_of_ours(kind, compiler):
    """What it says it reads (``-M``) is what the name is made of."""
    if shutil.which(compiler) is None:
        pytest.skip(f"needs {compiler}")
    r = subprocess.run([compiler, "-std=c++17", "-M", P.KINDS[kind][2]], cwd=P.CSRC, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr[-1500:]
    ours = os.path.dirname(P.CSRC)
    read = {os.path.normpath(os.path.join(P.CSRC, w)) for w in r.stdout.replace("\\\n", " ").partition(":")[2].split()}       # ("target : file file", with a blank or without)
    assert {os.path.relpath(f, P.CSRC) for f in read if f.startswith(ours + os.sep)} == set(P.sources(kind)) - {P.MAKEFILE}


def kernels_of(said):
    """What ptxas says: {the kernel's plain name: the registers of its versions}, bytes spilled."""
    regs = {}
    for name, n in re.findall(r"entry function '_ZN11formhp_ds41\d+([a-z]+)\w*'.*?Used (\d+) registers", said, re.S):
        regs.setdefault(re.sub("^(attend|spread|collapse|weights|dots).*", r"\1", name), []).append(int(n))
    return regs, [int(v) for v in re.findall(r"(\d+) bytes spill", said)]


@pytest.mark.skipif(not os.path.exists("/usr/local/cuda/bin/nvcc"), reason="needs nvcc, no card")
def test_it_is_built_for_both_cards(tmp_path):
    """sm_86 and sm_120, warnings are errors: one block of 512 threads a processor's registers (65 536) hold, nothing spilled, and the shared memory both cards have."""
    so, said = P.build("cuda", extra="-Xptxas -v", out_dir=str(tmp_path))
    regs, spilled = kernels_of(said)
    print("KERN", regs, spilled)
    assert os.path.exists(so) and len(regs["attend"]) == 4 and max(regs["attend"]) <= 128 and not any(spilled), said[-1500:]
    assert all(max(regs[n]) <= 65536 // threads for n, threads in (("spread", 512), ("collapse", 512), ("dots", 384))), regs            # (formhp_ds41_streams.cuh: two blocks of a row at once, six of 64)
    smem = subprocess.run(["grep", "-c", "kSmem", os.path.join(P.CSRC, "formhp_ds41_attn.cuh")], capture_output=True, text=True)
    assert int(smem.stdout) and (32 * 520 * 2 + 32 * 40) * 2 + (2 * 32 * 32 + 64) * 4 + 128 <= 99 * 1024
    assert P.build("cuda", out_dir=str(tmp_path)) == (so, "")                          # (once a version of the sources)


@pytest.mark.skipif(not os.path.exists(os.environ.get("FLLIPER_V100_NVCC", "/usr/local/cuda-12.8/bin/nvcc")), reason="needs the V100's compiler, no card")
def test_it_is_built_for_the_v100(tmp_path, monkeypatch):
    """sm_70, warnings are errors: 512 threads in a processor's registers, nothing spilled, and no more shared memory than it has."""
    monkeypatch.setenv("FLLIPER_V100_CACHE", str(tmp_path))
    so = P.build_sm70()
    assert os.path.exists(so) and P.build_sm70() == so
    nvcc = os.environ.get("FLLIPER_V100_NVCC", "/usr/local/cuda-12.8/bin/nvcc")
    said = subprocess.run([nvcc, "-std=c++17", "-O2", "-gencode", "arch=compute_70,code=sm_70", "-Wno-deprecated-gpu-targets", "-Xptxas", "-v", "-shared", "-Xcompiler", "-fPIC", os.path.join(P.CSRC, P.SM70[0]),
                           "-o", str(tmp_path / "v.so")], capture_output=True, text=True, timeout=200)
    regs, spilled = kernels_of(said.stderr + said.stdout)
    print("KERN V100", regs, spilled)
    assert len(regs["attend"]) == 1 and max(regs["attend"]) <= 128 and not any(spilled), said.stderr[-1500:]
    assert all(max(regs[n]) <= 65536 // threads for n, threads in (("spread", 512), ("collapse", 512), ("dots", 384))), regs


# ---- on the cards ----------------------------------------------------------------------------------------------------------------------------------
CARDS = [i for i in range(torch.cuda.device_count()) if P.served(torch.device("cuda", i))] if CARD else []
#: the ways side by side: name -> what the switch says
WAYS = {"Triton": "0", "neu, Summen fp32": "1", "neu, Summen fp16": "16"}


def took(f, times=5):
    """The card's ms of ``f`` (the middle one of ``times``), and what it gave."""
    ms, got = [], None
    for _ in range(times):
        a, e = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        torch.cuda.synchronize(), a.record()
        got = f()
        e.record(), torch.cuda.synchronize()
        ms.append(a.elapsed_time(e))
    return sorted(ms)[len(ms) // 2], got


@pytest.fixture(params=CARDS or [None])
def card(request):
    if request.param is None:
        pytest.skip("needs a 5090 or a 3080")
    with torch.cuda.device(request.param):
        dev, t0 = torch.device("cuda", request.param), time.perf_counter()
        P.prepare(dev, wait=True)
        built = time.perf_counter() - t0
        assert P._LIB.get("cuda") is not None, "the library is not there"
        t0 = time.perf_counter()
        assert P._right(dev)
        print(f"\nZEIT {torch.cuda.get_device_name(dev)}: Bibliothek {built:.1f} s, erster Aufruf mit Probe {1e3 * (time.perf_counter() - t0):.0f} ms", flush=True)
        yield dev
        torch.cuda.empty_cache()


def test_card_times_and_distance(card, monkeypatch):
    """ms of 1 024 tokens, window alone and with 512 picks; the distance from fp64 of 64 tokens with flat and with sharp weights. The new kernel may not be further off than Triton's launch."""
    name, args = torch.cuda.get_device_name(card)[-8:], {k: made_up(1024, 300, k, card, n=44000) for k in (0, 512)}
    for k, a in args.items():
        got = {}
        for way, said in WAYS.items():
            monkeypatch.setenv(P.ENV, said)
            K.attend(*a)
            got[way] = took(lambda: K.attend(*a))[0]
        print(f"ZEIT {name}, 1024 Token, {k} Zeilen gewaehlt: " + ", ".join(f"{w} {v:.2f} ms" for w, v in got.items()) + " | je 8192 Token " + " / ".join(f"{8 * v:.1f}" for v in got.values()), flush=True)
    worst = {}
    for loud in (0.7, 4.0):
        a, said_ = made_up(64, 300, 512, card, n=44000, loud=loud, seed=1), []
        for way, said in WAYS.items():
            monkeypatch.setenv(P.ENV, said)
            far, share, _most = off(K.attend(*a), a)
            worst.setdefault(way, []).append((far, share))
            said_.append(f"{way} {far:.2e}, {100 * share:.3f} %")
        print(f"ZEIT {name}, Abstand von float64 (gerundete Summen), Anteil anderer Stufen, Queries x {loud}: " + " | ".join(said_), flush=True)
    for (far, share), (far0, share0) in zip(worst["neu, Summen fp32"], worst["Triton"]):
        assert far <= 1.1 * far0 + 1e-5 and share <= 1.1 * share0 + 1e-5, worst


def both_ways(dev, name, text, monkeypatch, T, at, wide):
    """Blocks 0 (window alone), 2 (writes rows and picks) and 3 (reads) over ``T`` tokens behind ``at``: as the pieces of a prompt's middle run them (``deepseek_v41_pd.Piece``: ranges of ``wide``), and half of
    them as today's pass does (``V41Text.block``), with every kernel. -> what the pieces' times say of the last way."""
    from flliper.srt.formhp_pd_supply import Supply
    from flliper.srt.models import deepseek_v41_pd as PD

    class NoExperts(Supply):
        """The pieces' own supply with nothing to bring: whatever a piece comes to ask of one is there."""

        def __init__(self):
            super().__init__(None, None, lambda block: 0, 2, 1, dev if dev.type == "cuda" else None)

        def add(self, block, out, x, ids, weights):
            pass

    c, m, n = text
    m.engram = None
    g = torch.Generator(device=dev).manual_seed(5)
    x, table = torch.randn((T, c.hidden), device=dev, generator=g), D.pack_rows(torch.randn((at // 2, 512), device=dev, generator=g))
    keys, window = torch.randn((at // 2, 128), device=dev, generator=g).to(D.KEY_DTYPE), D.quant_e4m3(torch.randn((127, 512), device=dev, generator=g))

    def state():
        st = D.V41State.new(c)
        st.pos = at
        for l in (0, 2, 3):
            st.window[l] = window.clone()
        st.rows[2], st.keys[2] = torch.cat([table, torch.zeros((T, table.shape[1]), dtype=table.dtype, device=dev)]), torch.cat([keys, torch.zeros((T, 128), device=dev).to(D.KEY_DTYPE)])
        return st

    out, ms, went = {}, {}, {}
    monkeypatch.setenv(PD.ENV_RANGE, str(wide))
    forms = (f"P/D, {T} Token in Bereichen zu {wide}", f"Durchgang, {T // 2} Token")
    for way in WAYS:
        monkeypatch.setenv(P.ENV, WAYS[way])
        for form in forms:
            for _ in range(2):                                                # (the first one brings Triton's kernels and the card's memory)
                st, rows = state(), T if form == forms[0] else T // 2
                if rows == T:
                    supply = NoExperts()
                    piece, clock = PD.Piece(m, supply, torch.zeros(T, dtype=torch.int64), st, lambda: x), supply.clock
                    assert piece.at == list(range(0, T + 1, wide))
                    clock.mark("")
                    backs, run = [clock.over(m, call, name_) for call, name_ in PD.TIMED], piece.block
                else:
                    held, shared, backs = [x[:rows].float()[:, None].repeat(1, n, 1), torch.nn.functional.one_hot(torch.zeros(rows, dtype=torch.long, device=dev), n).float()], {}, []

                    def run(l):
                        held[:] = m.block(l, *held, st, shared)[:2]
                for l in (0, 2, 3):
                    ms[form, l, way], _ = took(lambda: run(l), 1)
                for back in backs:
                    back()
                if rows == T:
                    clock.mark("dense")
                    if clock.card is not None:
                        torch.cuda.synchronize()
                    went[way] = PD.told(clock.read(), clock.dry)
            out[form, way] = (piece.h if rows == T else held[0]).float().cpu()
            piece = supply = held = st = run = clock = backs = None
    for form in forms:
        a = out[form, "Triton"]
        far = {way: float((out[form, way] - a).norm() / a.norm()) for way in WAYS}
        print(f"ZEIT {name}, {form}: " + ", ".join(f"Block {l} " + " / ".join(f"{ms[form, l, way]:.1f}" for way in WAYS) + " ms" for l in (0, 2, 3)) + " (heute / neu fp32 / neu fp16) | Abstand der Stroeme vom "
              f"heutigen Kern {far['neu, Summen fp32']:.1e} / {far['neu, Summen fp16']:.1e}", flush=True)
        assert all(bool(v.isfinite().all()) for v in out.values()) and far["neu, Summen fp32"] < 2e-2, (form, far)
    print(f"ZEIT {name}, Anteile der drei Bloecke, {T} Token: " + " | ".join(f"{way}: {went[way]}" for way in ("Triton", "neu, Summen fp32")), flush=True)
    return went


def small_text():
    """``real_text`` for a machine without a card: the model's figures but for its widths, plain matrices for the packed ones."""
    import dataclasses

    import test_deepseek_v41_prompt_1227 as Q

    c = dataclasses.replace(Q.real_config(), hidden=96, inter=32, experts=12)
    g, w = torch.Generator().manual_seed(1), {}
    packed = {"attn.wq_a": (96, 40), "attn.wkv": (96, 512), "attn.wq_b": (40, 32768), "attn.wo_b": (192, 96), "attn.indexer.wq_b": (40, 4096), **{f"attn.wo_a.slice.{i}": (4096, 24) for i in range(8)},
              "ffn.shared_experts.w1": (96, 32), "ffn.shared_experts.w3": (96, 32), "ffn.shared_experts.w2": (32, 96)}
    plain = {"attn.attn_sink": (64,), "attn.q_norm.weight": (40,), "attn.kv_norm.weight": (512,), "attn.compressor.wkv.weight": (512, 96), "attn.compressor.wgate.weight": (512, 96),
             "attn.compressor.norm.weight": (512,), "attn.indexer.wk.weight": (128, 512), "attn.indexer.k_norm.weight": (128,), "attn.indexer.weights_proj.weight": (32, 96), "attn_norm.weight": (96,),
             "ffn_norm.weight": (96,), "ffn.gate.weight": (12, 96), "ffn.gate.bias": (12,), **{f"hc_{s}_{n}": v for s in ("attn", "ffn") for n, v in (("fn", (24, 384)), ("base", (24,)), ("scale", (3,)))}}
    for n, s in packed.items():
        w[n] = torch.randn(s, generator=g) * s[0] ** -0.5
    for n, s in plain.items():
        w[n] = torch.randn(s, generator=g) * 0.02 + (1.0 if "norm" in n else 0.0)
    cut = lambda n: w[n.split(".", 2)[2]]  # noqa: E731
    return c, D.V41Text(c, lambda n, x: x.float() @ cut(n), cut, lambda l, x, ids, p: x, torch.device("cpu")), c.hc


@pytest.mark.skipif(CARD, reason="the card's own test says more")
def test_the_block_s_test_runs_without_a_card(monkeypatch):
    """What :func:`test_card_a_block_both_ways` asks of the pieces is there: twice it fell over a field its stand-in for the experts had not got, on the card."""
    monkeypatch.setattr(K, "on", lambda t: False)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a: None)
    monkeypatch.setattr(torch.cuda, "Event", lambda **k: type("Now", (), {"record": lambda s, *a: setattr(s, "t", time.perf_counter()), "elapsed_time": lambda s, o: 1e3 * (o.t - s.t)})())
    assert len(both_ways(torch.device("cpu"), "CPU", small_text(), monkeypatch, 64, 4000, 16)) == len(WAYS)


def test_card_a_block_both_ways(card, monkeypatch):
    """The whole dense part of a block over 16 384 tokens in ranges of 4 096, and over 8 192 in one: between the two kernels less lies than between two orders of adding up. And what the parts of it take."""
    from test_deepseek_v41_prompt_1227 import real_text

    both_ways(card, torch.cuda.get_device_name(card)[-8:], real_text(card), monkeypatch, 16384, 4000, 4096)
