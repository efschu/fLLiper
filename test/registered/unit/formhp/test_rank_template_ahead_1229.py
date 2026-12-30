# SPDX-License-Identifier: Apache-2.0
"""The template behind another driver starts with the server's first step and is asked later whether it fits (srt/rank_template._ahead, entrypoints/foreign_rank.prepare_ahead, FLLIPER_RANK_TEMPLATE_AHEAD). Real processes, with
the stand-in libraries of test_rank_template_1227. Each case names the fault it would find:

* it starts behind the server's own imports, or a second one is started although it fits, or a rank holds a copy of the server's end and keeps it alive as long as the server -> ``first``;
* a rank forked from a template whose imports have read something that has changed -> ``read``; from one the wrapper would have started otherwise -> ``wrapper``;
* a template that stays behind when the server starts itself again -> ``again``;
* it starts where nobody will ask for it, or without knowing the model -> ``nobody``;
* what starting it reads counts as read by the server's imports, and no rank can be forked any more -> ``unseen``.
"""

import json
import os
import sys
import textwrap

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import test_rank_template_1227 as RT  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=120, suite="base-a-test-cpu")

box = pytest.fixture(scope="module")(getattr(RT.box, "__wrapped__", RT.box))

HEAD = """
    import dataclasses
    T.FIRST, T.NEUTRAL, T.SERVER = ("flliper.srt.utils.common", "looks_1229"), (), ("json",)
    here = os.path.dirname(os.path.abspath(sys.argv[0])); ARGV = ["--tp-size", "5", "--model-path", here + "/model"]; sys.argv = ["server", *ARGV]
    from flliper.srt.entrypoints import foreign_rank as F, foreign_rank_cards as FC
    F.logger.setLevel(logging.INFO); F.logger.addHandler(Said())
    def started():
        return [int(z) for z in open(here + "/started_1229")] if os.path.exists(here + "/started_1229") else []
    def alive():
        return [p for p in started() if os.path.exists(f"/proc/{p}") and open(f"/proc/{p}/stat").read().rsplit(")", 1)[1].split()[0] != "Z"]
    def launch():
        specs = [s for _r, s in sorted(FC.bound_specs_from_env().items())]
        F.prepare_template(specs, ["json"])
        got = [F.launch_scheduler_rank(F.with_member_env(dataclasses.replace(s, entry=F.scheduler_main_path())), here + "/no-payload.pkl") for s in specs]
        msg = [r.recv() for _, r in got]
        for p, _ in got: p.join(30)
        return [[m["status"], m["rank"]] for m in msg]
"""
FAILED = [["failed", 3], ["failed", 4]]                                          # (there is no payload: a rank says so and ends, which is all that is asked of it here)


@pytest.fixture
def server(box):
    """``server(body, **env)`` = :func:`test_rank_template_1227._run` with two ranks behind a wrapper, which writes down the interpreters it starts."""
    def script(name, text):
        (box / name).write_text("#!/bin/bash\n" + textwrap.dedent(text))
        (box / name).chmod(0o755)

    script("nvv_1229.sh", f"""\
        [ "$1" = nvidia-smi ] || echo $$ >> {box}/started_1229
        exec "$@"
    """)
    script("nvidia-smi", """\
        echo "0, GPU-bbbb, 00000000:18:00.0, 20480, 0, NVIDIA GeForce RTX 3080"
        echo "1, GPU-cccc, 00000000:19:00.0, 20480, 0, NVIDIA GeForce RTX 3080"
    """)
    (box / "looks_1229.py").write_text(textwrap.dedent(f"""\
        import os, time
        end = time.monotonic() + 3.0
        while not os.path.exists("{box}/started_1229") and time.monotonic() < end:
            time.sleep(0.01)
        THERE = os.path.exists("{box}/started_1229")
    """))
    (box / "model").mkdir(exist_ok=True)
    (box / "model" / "config.json").write_text(json.dumps({"architectures": ["DeepseekV41ForCausalLM"]}))
    (box / "started_1229").unlink(missing_ok=True)
    ranks = [{"tp_rank": r, "bdf": b, "wrapper": str(box / "nvv_1229.sh"), "python": sys.executable, "env": {"LD_LIBRARY_PATH": f"{box}:{os.environ.get('LD_LIBRARY_PATH', '')}"}}
             for r, b in ((3, "0000:18:00.0"), (4, "0000:19:00.0"))]

    def run(body, ranks=ranks, **env):
        return RT._run(box, HEAD + textwrap.indent(textwrap.dedent(body), "    "), **{"FLLIPER_FOREIGN_RANKS": json.dumps(ranks), "PATH": f"{box}:{os.environ['PATH']}", **env})

    run.ranks = ranks
    return run


def test_it_starts_first_and_both_ranks_come_out_of_it(server):
    o = server("""
        out["on"] = T.start(); out["there"] = sys.modules["looks_1229"].THERE; T.active()
        os.environ["FLLIPER_FORMHP_READ_BY_NOBODY_1229"] = "1"                     # what the arguments set
        rank, _pid = child("sleep")                                               # a rank of the server's own kind of card, forked from a template that came after this one
        out["msg"] = launch(); out["started"] = len(started()); T.finish(); out["left"] = alive(); out["rank"] = rank.exitcode in (None, 0); rank.kill(); rank.join(20)      # (it sleeps for a minute, and a full machine may take longer for this: nobody has ended it)
        end()
    """)
    assert o["on"] and o["there"]                                                 # in front of the first module the server imports
    assert o["msg"] == FAILED and o["started"] == 1 and o["left"] == [] and o["rank"]
    assert sum("forked pid=" in z and "behind nvv_1229.sh" in z for z in o["said"]) == 2, o["said"]
    line = [z for z in o["said"] if "before it was asked for" in z]
    assert len(line) == 1 and line[0].endswith("read by no import: FLLIPER_FORMHP_READ_BY_NOBODY_1229") and not any("does not fit" in z for z in o["said"]), o["said"]


def test_a_template_that_has_read_what_has_changed_is_not_used(server):
    """The scheduler's module takes FLLIPER_TEST_RETRACT when it is imported."""
    o = server("""
        T.start(); T.active(); os.environ["FLLIPER_TEST_RETRACT"] = "1"
        out["msg"] = launch(); out["started"] = started(); out["alive"] = alive(); T.finish(); out["left"] = alive()
        end()
    """)
    assert o["msg"] == FAILED and len(o["started"]) == 2 and o["alive"] == o["started"][1:] and o["left"] == []
    assert sum("does not fit" in z and "FLLIPER_TEST_RETRACT" in z for z in o["said"]) == 1, o["said"]
    assert sum("forked pid=" in z and "behind nvv_1229.sh" in z for z in o["said"]) == 2, o["said"]


@pytest.mark.parametrize("what", ["another preload hook", "another wrapper"])
def test_one_the_wrapper_would_have_started_otherwise_is_not_used(server, what):
    o = server("""
        T.start(); T.active()
        if WHAT == "another wrapper":
            os.path.exists(here + "/nvv_other_1229.sh") or os.link(here + "/nvv_1229.sh", here + "/nvv_other_1229.sh")
            os.environ["FLLIPER_FOREIGN_RANKS"] = os.environ["FLLIPER_FOREIGN_RANKS"].replace("nvv_1229.sh", "nvv_other_1229.sh")
        else:
            os.environ["DREI_V100_PEER_ENV"] = "FLLIPER_V100_TMS_SO=/x/hook.so"
        F.prepare_template([s for _r, s in sorted(FC.bound_specs_from_env().items())], ["json"])
        end_1229 = __import__("time").monotonic() + 5.0
        while len(started()) < 2 and __import__("time").monotonic() < end_1229: pass
        out["started"], out["alive"] = started(), alive(); T._leave_all(); out["left"] = alive()
        end()
    """.replace("WHAT", repr(what)))
    assert len(o["started"]) == 2 and o["alive"] == o["started"][1:] and o["left"] == []
    assert sum("does not fit" in z and ("through another interpreter" if what == "another wrapper" else "FLLIPER_V100_TMS_SO") in z for z in o["said"]) == 1, o["said"]


def test_a_server_that_starts_itself_again_leaves_none_behind(server):
    o = server("""
        T.FIRST = ("looks_1229", "asks_too_much_1227")
        out["on"] = T.start(); out["started"], out["alive"] = len(started()), alive()
        end()
    """)
    assert (o["on"], o["started"], o["alive"]) == (False, 1, [])                  # (started by the first image, ended before the second)


def test_none_starts_where_nobody_will_ask_for_it(server):
    o = server("""
        import time
        def ahead(argv=ARGV, **env):
            old = {k: os.environ.get(k) for k in env}; os.environ.update(env); sys.argv = ["server", *argv]; n, end_ = len(started()), time.monotonic() + 5.0
            T._ahead(); there = len(T._OTHERS)
            while there and len(started()) == n and time.monotonic() < end_: time.sleep(0.01)
            T._leave_all(); F._AHEAD = None
            for k, v in old.items(): os.environ.pop(k) if v is None else os.environ.__setitem__(k, v)
            return [there, len(started()) - n]
        one = json.dumps(json.loads(os.environ["FLLIPER_FOREIGN_RANKS"])[:1]); wrong = os.environ["FLLIPER_FOREIGN_RANKS"].replace("0000:19", "0000:77")
        out["got"] = dict(plain=ahead(), equals=ahead(["--model-path=" + here + "/model"]), off=ahead(**{T.ENV_AHEAD: "0"}), nobody=ahead(FLLIPER_FOREIGN_RANKS=""), alone=ahead(FLLIPER_FOREIGN_RANKS=one),
                          no_launch=ahead(FLLIPER_FOREIGN_RANK_LAUNCH="0"), no_model=ahead([]), no_checkpoint=ahead(["--model-path", here]), cut_off=ahead(["--model-path"]), no_card=ahead(FLLIPER_FOREIGN_RANKS=wrong))
        T._say(); end()
    """)
    assert o["got"] == dict(plain=[1, 1], equals=[1, 1], **{k: [0, 0] for k in ("off", "nobody", "alone", "no_launch", "no_model", "no_checkpoint", "cut_off", "no_card")})
    assert sum("none ahead" in z and "0000:77:00.0" in z for z in o["said"]) == 1, o["said"]


def test_starting_it_goes_unseen_by_what_the_servers_imports_have_read(server):
    """The modules it takes read nothing from the environment when they are imported, and it imports no other: ``start`` calls it between two recordings, so what it did there nobody would write down."""
    o = server("""
        import importlib
        for m in [m for m in sys.modules if m.startswith("flliper.srt.") and m.split(".")[-1] in ("foreign_rank", "foreign_rank_cards", "formhp_v100_home", "formhp_topology", "formhp_card_profile")]: del sys.modules[m]
        with T.EnvReads() as reads:
            for m in ("formhp_v100_home", "entrypoints.foreign_rank", "entrypoints.foreign_rank_cards", "formhp_topology", "formhp_card_profile"): importlib.import_module("flliper.srt." + m)
        out["reads"], before = dict(reads.names), {m for m in sys.modules if m.startswith("flliper")}
        sys.modules["flliper.srt.entrypoints.foreign_rank"].prepare_ahead(ARGV); out["more"] = sorted({m for m in sys.modules if m.startswith("flliper")} - before); out["n"] = len(T._OTHERS)
        T._leave_all(); end()
    """)
    assert o["reads"] == {} and o["more"] == [] and o["n"] == 1
