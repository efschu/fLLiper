"""srt/rank_template.py: the server's processes are forked from one that has imported everything -- before a thread, before the CUDA driver, and never where ``spawn`` would have made another
child. A stand-in libcuda says whether somebody woke it, a stand-in NVML shows a 5090 and two 3080s and starts a thread when it is asked, as driver 595's does; imports, forks, pipes and signals are the real ones."""

import json
import os
import shutil
import subprocess
import sys
import textwrap

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
PY = os.path.abspath(os.path.join(HERE, "..", "..", "..", "..", "python"))

CUDA = """
static int n;
int cuInit(unsigned f) { n = 1; return 100; }
int cuDriverGetVersion(int *v) { *v = 13000; return 0; }
int cuDeviceGetCount(int *c) { *c = 0; return n ? 0 : 3; }
int cuGetExportTable(const void **t, const void *u) { *t = 0; return 100; }
"""
NVML = r"""
#define _GNU_SOURCE
#include <pthread.h>
#include <unistd.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static struct { int ma, mi; const char *n, *u, *b; int cores; unsigned long long mem; } T[] = {
  {12, 0, "NVIDIA GeForce RTX 5090", "GPU-aaaa", "00000000:15:00.0", 21760, 32607ull << 20}, {8, 6, "NVIDIA GeForce RTX 3080", "GPU-bbbb", "00000000:18:00.0", 8704, 20480ull << 20},
  {8, 6, "NVIDIA GeForce RTX 3080", "GPU-cccc", "00000000:19:00.0", 8704, 20480ull << 20}};
#define H(d) (T[(long)(d) - 1])
static void thread(void) { static pthread_t t; if (!t) { pthread_create(&t, 0, (void *(*)(void *))pause, 0); pthread_setname_np(t, "cuda00001800007"); } }   /* driver 595's NVML */
int nvmlInit(void) { thread(); return 0; } int nvmlInit_v2(void) { thread(); return 0; } int nvmlInitWithFlags(unsigned f) { thread(); return 0; } int nvmlShutdown(void) { return 0; }
const char *nvmlErrorString(int e) { return "stand-in"; }
int nvmlDeviceGetCount_v2(unsigned *c) { *c = 3; return 0; } int nvmlDeviceGetHandleByIndex_v2(unsigned i, void **d) { *d = (void *)(long)(i + 1); return i < 3 ? 0 : 2; }
int nvmlDeviceGetCudaComputeCapability(void *d, int *a, int *b) { *a = H(d).ma; *b = H(d).mi; return 0; }
int nvmlDeviceGetName(void *d, char *s, unsigned l) { snprintf(s, l, "%s", H(d).n); return 0; } int nvmlDeviceGetUUID(void *d, char *s, unsigned l) { snprintf(s, l, "%s", H(d).u); return 0; }
struct P { char l[16]; unsigned dom, bus, dev, id, sub; char b[32]; };
int nvmlDeviceGetPciInfo_v3(void *d, struct P *p) { memset(p, 0, sizeof *p); snprintf(p->b, 32, "%s", H(d).b); snprintf(p->l, 16, "%s", H(d).b + 4); p->bus = strtol(H(d).b + 9, 0, 16); return 0; }
int nvmlDeviceGetNumGpuCores(void *d, unsigned *c) { *c = H(d).cores; return 0; }
int nvmlDeviceGetMemoryInfo(void *d, unsigned long long *m) { m[0] = m[1] = H(d).mem; m[2] = 0; return 0; }
"""
#: what the children run and the modules a template must refuse
MODULES = {
    "child_1227": """
        import os, sys, time
        def report(conn, code):
            import ctypes, gc, random, resource, threading
            import numpy, psutil, torch
            attr, size, libc = (ctypes.c_char * 64)(), ctypes.c_size_t(), ctypes.CDLL(None)
            libc.pthread_getattr_default_np(attr); libc.pthread_attr_getstacksize(attr, ctypes.byref(size))
            T = sys.modules.get("flliper.srt.rank_template"); C = sys.modules.get("flliper.srt.utils.common")
            conn.send(dict(parent=psutil.Process().parent().pid, files=resource.getrlimit(resource.RLIMIT_NOFILE)[0], stack=size.value, card=os.environ.get("CUDA_VISIBLE_DEVICES"), posture=[os.getpriority(os.PRIO_PROCESS, 0), sorted(os.sched_getaffinity(0))],
                           mark=os.environ.get("MARK_1227"), kind=C.get_device_capability_no_init() if C else None, dead_cuda=torch.cuda._is_in_bad_fork(), frozen=getattr(T, "FROZEN", 0), gc=gc.isenabled(),
                           scheduler="flliper.srt.managers.scheduler" in sys.modules, vllm="vllm" in sys.modules, threads=threading.active_count(), dice=(random.random(), float(numpy.random.rand())), cwd=os.getcwd()))
            conn.close()
            sys.exit(code)
        def sleep(conn, code):
            conn.send(os.getpid()); time.sleep(60)
    """,
    "vllm": "_custom_ops = None",                                                                                            # installed beside the V100 ranks; nobody here needs it to serve
    "starts_a_thread_1227": "import threading, time; threading.Thread(target=time.sleep, args=(60,), daemon=True, name='poller').start()",
    "starts_a_native_thread_1227": """
        import ctypes
        libc, t = ctypes.CDLL(None), ctypes.c_ulong()
        libc.pthread_create(ctypes.byref(t), None, ctypes.cast(libc.pause, ctypes.c_void_p), None)
    """,
    "asks_nvml_itself_1227": "import ctypes; ctypes.CDLL('libnvidia-ml.so.1').nvmlInit_v2()",
    "asks_pynvml_1227": """
        import pynvml as n                                                                                                # as sgl_kernel does when it is imported
        n.nvmlInit(); h = n.nvmlDeviceGetHandleByIndex(1)
        GOT = [n.nvmlDeviceGetCount(), n.nvmlDeviceGetCudaComputeCapability(h), n.nvmlDeviceGetName(h), n.nvmlDeviceGetUUID(h), n.nvmlDeviceGetPciInfo(h).busId]; n.nvmlShutdown()
    """,
    "asks_pynvml_too_much_1227": "import pynvml as n; n.nvmlInit(); n.nvmlSystemGetDriverVersion()",
    "wakes_the_driver_1227": "import ctypes; ctypes.CDLL('libcuda.so.1').cuInit(0)",
    "asks_too_much_1227": "import torch; torch.cuda.get_device_properties(0).pci_bus_id",
    "reads_1227": "import os; X = os.environ.get('READ_1227'); ALL = [k for k, v in os.environ.items() if k.startswith('NOBODY')]",
    "decides_by_the_card_1227": "from flliper.srt.utils.common import get_device_capability_no_init; NEW = get_device_capability_no_init()[0] >= 10",
}


@pytest.fixture(scope="module")
def box(tmp_path_factory):
    d = tmp_path_factory.mktemp("box")
    cc = shutil.which("cc") or shutil.which("gcc")
    if cc is None:
        pytest.skip("no C compiler for the stand-in driver")
    for name, src in (("libcuda.so.1", CUDA), ("libnvidia-ml.so.1", NVML)):
        (d / "s.c").write_text(src)
        subprocess.run([cc, "-w", "-shared", "-fPIC", f"-Wl,-soname,{name}", "-o", str(d / name), str(d / "s.c")], check=True)
    for name, src in MODULES.items():
        (d / f"{name}.py").write_text(textwrap.dedent(src))
    return d


def _run(box, body, **env):
    """``body`` as the server's main module; what it puts into ``out`` comes back."""
    head = """
        import os, sys
        if __name__ == "__main__":
            argv, sys.orig_argv = sys.orig_argv, [sys.executable, "-m", "flliper.launch_server"]
            import flliper
            sys.orig_argv = argv
            import json, logging, multiprocessing as mp, resource, signal
            from flliper.srt import card_free_import as C, rank_template as T
            out, said = {}, []
            class Said(logging.Handler):
                def emit(self, r): said.append(r.getMessage())
            T.logger.setLevel(logging.INFO); T.logger.addHandler(Said())
            def child(name, code=0, card=None):
                import child_1227
                if card is None: os.environ.pop("CUDA_VISIBLE_DEVICES", None)
                else: os.environ["CUDA_VISIBLE_DEVICES"] = card
                r, w = mp.Pipe(duplex=False)
                p = T.process(target=getattr(child_1227, name), args=(w, code)); p.start(); w.close()
                return p, r.recv()
            def end():
                out["said"] = said
                print("OUT " + json.dumps(out)); sys.stdout.flush(); os._exit(0)
    """
    prog = box / "main_1227.py"
    prog.write_text(textwrap.dedent(head) + textwrap.indent(textwrap.dedent(body), "    "))
    e = {k: v for k, v in os.environ.items() if not k.startswith(("FLLIPER_", "PYTORCH_NVML")) and k != "CUDA_VISIBLE_DEVICES"}
    e.update(LD_LIBRARY_PATH=f"{box}:{e.get('LD_LIBRARY_PATH', '')}", PYTHONPATH=f"{PY}:{box}", CUDA_DEVICE_ORDER="PCI_BUS_ID", **env)
    p = subprocess.run([sys.executable, "-W", "ignore", str(prog)], env=e, capture_output=True, text=True, timeout=300, cwd=str(box))
    got = [z[4:] for z in p.stdout.splitlines() if z.startswith("OUT ")]
    assert len(got) == 1, p.stdout[-2000:] + p.stderr[-6000:]
    return json.loads(got[0])


def test_ranks_come_out_of_a_process_without_a_thread_or_the_driver(box):
    """THE rule: what the server's main module and the ranks of the served models import starts no thread and wakes no driver, or this is red (the line says which)."""
    o = _run(box, """
        T.start()
        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        resource.setrlimit(resource.RLIMIT_NOFILE, (soft - 24, hard)); out["files"] = soft - 24      # what the server changes after the fork
        os.setpriority(os.PRIO_PROCESS, 0, 3); cpus = sorted(os.sched_getaffinity(0))[:3]; os.sched_setaffinity(0, cpus); out["posture"] = [3, cpus]
        os.environ["MARK_1227"] = "later"                                                          # whoever walks the whole environment at import has read it: known ones only
        out["asleep"] = not C.driver_awake()
        from flliper.srt.models.registry import index_model_classes
        have = index_model_classes("flliper.srt.models")
        models = sorted({have[a] for a in have if a.startswith(("DeepseekV41", "MistralLarge5", "Qwen4", "NemoChonk", "NemotronH", "Qwen3_5"))}); out["models"] = models
        mods = ["flliper.srt.managers.scheduler", *T.FORM_B, *models]
        for card in "012":
            os.environ["CUDA_VISIBLE_DEVICES"] = card; T.prepare(mods)
        out["kinds"] = len(T._KINDS); templates = [T._ROOT.pid, *(c.pid for c in T._KINDS.values())]
        ps = [child("report", 7, card) for card in ("0", "1", "2", None)]
        out["got"] = [r for _, r in ps]; out["me"] = os.getpid()
        for p, _ in ps: p.join(20)
        out["codes"] = [p.exitcode for p, _ in ps]
        p, pid = child("sleep"); out["alive"] = p.is_alive() and p.pid == pid; p.kill(); p.join(20); out["killed"] = p.exitcode
        T.finish(); out["left"] = [t for t in templates if os.path.exists(f"/proc/{t}")]; out["after"] = type(T.process(target=print)).__module__
        end()
    """, MARK_1227="first")
    text = "\n".join(o["said"])
    assert "off" not in text.replace("offered", ""), text                                                                 # neither template is "off: an import started a thread ..."
    assert text.count("forked for NVIDIA GeForce RTX 5090") == 1 and text.count("forked for NVIDIA GeForce RTX 3080") == 2, text
    assert text.count("forked for the server's own view") == 2 and "the old way" not in text, text
    assert o["asleep"] and o["kinds"] == 3 and len(o["models"]) >= 3
    assert o["codes"] == [7, 7, 7, 7] and o["alive"] and o["killed"] == -9
    for g, card, kind in zip(o["got"], ("0", "1", "2", None), ([12, 0], [8, 6], [8, 6], [12, 0])):
        assert (g["parent"], g["files"], g["card"], g["mark"], g["kind"]) == (o["me"], o["files"], card, "later", kind)   # a child of the server, with the server's limits and environment
        assert g["posture"] == o["posture"]
        assert not g["dead_cuda"] and g["gc"] and g["threads"] == 1 and g["frozen"] > 100000 and g["cwd"] == str(box)
        assert g["scheduler"] == (card is not None) and not g["vllm"]                                                     # (it asks NVML when it is imported: "came with vllm._C", 27.12.2026)
    assert len({g["dice"][1] for g in o["got"]}) == 4 and len({g["dice"][0] for g in o["got"]}) == 4
    assert o["left"] == [] and o["after"] != "flliper.srt.rank_template"


def test_a_template_with_a_thread_or_the_driver_awake_is_refused(box):
    """The rule's own check: each violation is seen, named, and the process starts the old way."""
    o = _run(box, """
        T.FIRST, T.NEUTRAL, T.SERVER = ("flliper.srt.utils.common",), (), ("json",)
        T.start()
        for m in ("starts_a_thread_1227", "starts_a_native_thread_1227", "asks_nvml_itself_1227", "asks_pynvml_too_much_1227", "wakes_the_driver_1227", "asks_too_much_1227"):
            T._KINDS.clear(); os.environ["CUDA_VISIBLE_DEVICES"] = "0"; T.prepare([m]); root, T._ROOT = T._ROOT, None
            try:
                next(iter(T._KINDS.values())).fork("process", dict(os.environ), []); out[m] = "forked"
            except T.TemplateError as exc: out[m] = str(exc)
            T._ROOT = root
        T._KINDS.clear(); T.prepare(["starts_a_thread_1227"]); real = T._ROOT; T._ROOT = T.Channel(real.sock, real.name, real.pid)
        T._ROOT.fork = lambda *a, **k: (_ for _ in ()).throw(T.TemplateError("gone"))
        p, g = child("report", 5, "0"); p.join(60); out["old"] = [p.exitcode, g["card"], g["frozen"]]
        end()
    """)
    assert "poller" in o["starts_a_thread_1227"] and "thread" in o["starts_a_thread_1227"]
    assert "cuda00001800007 (native)" in o["asks_nvml_itself_1227"]                                                          # seen on a server
    assert "cuda00001800007 came with asks_nvml_itself_1227 <- " in o["asks_nvml_itself_1227"]                                # the import by its name
    assert "(native)" in o["starts_a_native_thread_1227"] and "woke the CUDA driver" in o["wakes_the_driver_1227"]
    assert "NVML does not know: nvmlSystemGetDriverVersion" in o["asks_pynvml_too_much_1227"]
    assert "NVML does not know" in o["asks_too_much_1227"]
    assert o["old"] == [5, "0", 0] and any("the old way" in z for z in o["said"])


def test_a_child_spawn_would_have_made_differently_is_not_forked(box):
    o = _run(box, """
        T.FIRST, T.NEUTRAL, T.SERVER = ("flliper.srt.utils.common",), (), ("decides_by_the_card_1227",)
        os.environ["READ_1227"] = os.environ["WALKED_1227"] = "a"
        T.start(); reads = next(iter(T._KINDS.values()))
        def ask(**env):
            try: reads.ask(dict(op="fork", kind="call", env={**os.environ, **env}, main=0, posture=T._posture(), call=("os", "_exit"), argv=[])); return "forked"
            except T.TemplateError as exc: return str(exc)
        T._KINDS.clear(); T.prepare(["asks_pynvml_1227"]); reads = next(iter(T._KINDS.values())); out["pynvml"] = [ask(), ask(CUDA_VISIBLE_DEVICES="1")]
        T._KINDS.clear(); T.prepare(["decides_by_the_card_1227"]); reads = next(iter(T._KINDS.values()))
        out["other card"] = ask(CUDA_VISIBLE_DEVICES="1"); out["same view"] = ask(CUDA_VISIBLE_DEVICES="0,1,2")
        out["not read"] = ask(NOT_READ_1227="1"); T._KINDS.clear(); T.prepare(["not_there_1227"]); reads = next(iter(T._KINDS.values())); out["not there"] = ask(); T._KINDS.clear(); T.prepare(["reads_1227"]); reads = T._KINDS[T._key()]
        out["read"] = ask(READ_1227="b"); out["walked"] = ask(WALKED_1227="b"); out["unchanged"] = ask()
        os.environ["LD_PRELOAD"] = "/x/hook.so"; out["preload"] = T._unlike_an_exec(); del os.environ["LD_PRELOAD"]
        end()
    """)
    assert "another kind of card (decides_by_the_card_1227)" in o["other card"] and "takes an exec" in o["preload"]
    assert o["pynvml"][0] == "forked" and "another kind of card (asks_pynvml_1227)" in o["pynvml"][1]                        # answered from the list, without a thread, and written down
    assert "READ_1227 (reads_1227.<module>)" in o["read"] and "WALKED_1227" in o["walked"]                                  # who walks the whole environment has read every name
    assert o["same view"] == o["not read"] == o["unchanged"] == o["not there"] == "forked"                                   # (what cannot be imported cannot be imported by the child either)


def test_a_question_without_an_answer_starts_the_server_again_without_templates(box):
    o = _run(box, """
        T.FIRST, T.NEUTRAL, T.SERVER = ("asks_too_much_1227",), (), ()
        out["on"] = T.start(); out["env"] = [os.environ.get(T.ENV), os.environ.get(T._WHY)]; T.active()
        p, g = child("report", 4, "1"); p.join(60); out["old"] = [p.exitcode, g["card"], g["frozen"]]
        end()
    """)
    assert o["on"] is False and o["env"] == [None, None] and o["old"] == [4, "1", 0]
    assert any("off" in z and "pci_bus_id" in z for z in o["said"]), o["said"]


def test_the_switch_leaves_everything_as_it_was(box):
    o = _run(box, """
        out["on"] = T.start(); p, g = child("report", 6, "2"); p.join(60); out["old"] = [p.exitcode, g["card"], g["frozen"]]; end()
    """, FLLIPER_RANK_TEMPLATE="0")
    assert o["on"] is False and o["old"] == [6, "2", 0] and o["said"] == []


def test_the_ranks_behind_another_driver_share_a_template_too(box):
    """entrypoints/foreign_rank: one interpreter behind the wrapper, both ranks forked from it; what the wrapper put into the environment reaches them; a payload that does not load is still
    a ``failed`` message and exit code 78."""
    (box / "nvv.sh").write_text('#!/bin/bash\nexport BEHIND_1227=yes\ncmd=$1; shift; exec "$cmd" "$@"\n')
    (box / "nvv.sh").chmod(0o755)
    o = _run(box, """
        T.FIRST, T.NEUTRAL, T.SERVER = ("flliper.srt.utils.common",), (), ("json",)
        T.start(); T.active()
        from flliper.srt.entrypoints import foreign_rank as F
        F.logger.setLevel(logging.INFO); F.logger.addHandler(Said())
        here = os.path.dirname(os.path.abspath(sys.argv[0])); os.environ["LD_LIBRARY_PATH_1227"] = "x"
        specs = [F.ForeignRankSpec(tp_rank=r, python=sys.executable, entry=F.scheduler_main_path(), wrapper=here + "/nvv.sh", bdf=b, env=(("CUDA_VISIBLE_DEVICES", u), ("LD_LIBRARY_PATH", os.environ["LD_LIBRARY_PATH"])))
                 for r, b, u in ((3, "0000:18:00.0", "GPU-bbbb"), (4, "0000:19:00.0", "GPU-cccc"))]
        F.prepare_template(specs, ["json"])
        got = [F.launch_scheduler_rank(s, here + "/no-payload.pkl") for s in specs]
        out["msg"] = [r.recv() for _, r in got]
        for p, _ in got: p.join(30)
        out["codes"] = [p.exitcode for p, _ in got]; T.finish(); end()
    """)
    assert [m["status"] for m in o["msg"]] == ["failed", "failed"] and [m["rank"] for m in o["msg"]] == [3, 4] and o["codes"] == [78, 78]
    assert sum("forked pid=" in z and "behind nvv.sh" in z for z in o["said"]) == 2, o["said"]


def test_the_boot_still_freezes_its_own_objects(monkeypatch):
    from flliper.srt import rank_template as T
    from flliper.srt.pdflip import gc_instrument as G

    monkeypatch.setattr(G.gc, "get_freeze_count", lambda: 800000)
    done = []
    monkeypatch.setattr(G.gc, "freeze", lambda: done.append(1))
    monkeypatch.setattr(T, "FROZEN", 799000)
    assert G.permanent_generation_populated() and G.freeze_after_boot(0) is True and done == [1]                            # nobody may unfreeze the template's, the boot's own come on top
    monkeypatch.setattr(T, "FROZEN", 0)
    assert G.freeze_after_boot(0) is False and done == [1]
