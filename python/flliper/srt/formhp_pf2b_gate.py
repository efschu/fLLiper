"""formhp-pf2b-runner-1108: the GATE of the stage runner -- default ON, ACTIVE only when the stage selftest of this process
passes, and the scheduler's hook at the start of a long-rest episode.

Selftest (once per process, on the planner's worker thread -- never on the scheduler thread; until it finished the gate is inactive):
  cpu_coherence   the device driver (formhp_pf2b_runner.DeviceDriver) on the CPU toy, 2 stages, == the sequential run;
  build_sites     every stage module kind has a construction site that passes its constructor to skip_on_worker (AST scan of the model
                  files): a shell without a build cannot be materialized;
  device_smoke    a device smoke log (``FLLIPER_FORMHP_PF2B_DEVICE_SMOKE`` = path of the stage smoke's log) ending in
                  ``PF2B-STAGESMOKE DONE rc=0``;
  real_runner     the runner over the REAL layers exists (REAL_RUNNER, 09.11.: host pass executor formhp_pf2b_exec, 3080 stage service
                  formhp_pf2b_stagesvc + stage MoE sender formhp_pf2b_sender, V100 stage in the peer);
  seams           the three call seams that put the runner into the live path are really there (AST, resolved through the imports):
                  eager_runner -> formhp_pf2b_exec.host_forward, formhp_host_mlp -> formhp_pf2b_sender.current_stage_sender,
                  formhp_worker_route -> formhp_pf2b_stagesvc.worker_route, and for the DETACHED live 3080 (formhp_detach, serve_forever)
                  serve_round -> _pf2b_detached_round -> formhp_pf2b_stagesvc.detached_round -- and each target is defined in its module;
  effect_lines    the executor emits its effect line FORMHP-PF2B-RUN and FEATURE-EFFECT pf2b-run (constants of formhp_pf2b_exec).
``episode_begin`` (formhp_chunk_fit._longrest_begin): None at once while inactive (today's path, nothing changes); active: the stage plan of
the episode's rest when the planner says ``stages`` (the threshold incl. fill), else None.
"""

from __future__ import annotations

import ast
import concurrent.futures
import dataclasses
import logging
import os
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

MARK = "FORMHP-PF2B-RUNNER"
SMOKE_ENV = "FLLIPER_FORMHP_PF2B_DEVICE_SMOKE"
#: S1g part 3 (the runner over the real layers): built (formhp-pf2b-runner-1108, 09.11.) -- default ON; the gate stays
#: inactive with a named reason until every check below passes (seams, effect lines, device smoke)
REAL_RUNNER = True
#: the stage kinds whose construction sites must carry a build (a stage's dense of a decoder layer)
REQUIRED_KINDS = ("linear_attn", "self_attn", "o_proj", "hyper_connection")
MODEL_FILES = ("models/qwen3_5.py", "models/qwen4_exp.py")
#: the call seams of the real runner: (name, file relative to srt, enclosing function or None = anywhere, fully qualified call target)
SEAMS = (
    ("eager_runner->exec.host_forward", "model_executor/runner/eager_runner.py", None, "flliper.srt.formhp_pf2b_exec.host_forward"),
    ("formhp_host_mlp->current_stage_sender", "formhp_worker_forward.py", "formhp_host_mlp",
     "flliper.srt.formhp_pf2b_sender.current_stage_sender"),
    ("formhp_worker_route->stagesvc", "formhp_worker_forward.py", "formhp_worker_route", "flliper.srt.formhp_pf2b_stagesvc.worker_route"),
    # the LIVE Form B 3080 is detached (formhp_detach: serve_forever, no scheduler batch) -- its stage pass is taken in serve_round
    ("serve_round->detached_round", "formhp_worker_forward.py", "serve_round", "flliper.srt.formhp_worker_forward._pf2b_detached_round"),
    ("_pf2b_detached_round->stagesvc", "formhp_worker_forward.py", "_pf2b_detached_round", "flliper.srt.formhp_pf2b_stagesvc.detached_round"),
)
#: the executor's effect line and FEATURE-EFFECT name (formhp_pf2b_exec.MARK / FE_NAME)
EFFECT_CONSTS = (("formhp_pf2b_exec.py", "MARK", "FORMHP-PF2B-RUN"), ("formhp_pf2b_exec.py", "FE_NAME", "pf2b-run"))


@dataclasses.dataclass
class GateState:
    switch: bool
    done: bool
    checks: dict
    reasons: List[str]

    @property
    def active(self) -> bool:
        return self.switch and switch_on() and self.done and not self.reasons

    def summary(self) -> str:
        if not (self.switch and switch_on()):
            return "off"
        if not self.done:
            return "inactive(selftest pending)"
        return "active" if self.active else f"inactive({self.reasons[0]})"


_STATE: dict = {"state": None, "pending": False}
_QSA_UNSET = object()
_LOCK = threading.Lock()
_POOL: Optional[concurrent.futures.ThreadPoolExecutor] = None


def switch_on() -> bool:
    return str(os.environ.get("FLLIPER_FORMHP_PF2B_RUNNER", "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def build_sites(srt_dir: Optional[str] = None) -> dict:
    """kind -> (sites, sites with a build) over the model files' skip_on_worker calls of DECODER LAYERS (AST; a call with a literal prefix is a
    model-level module and not counted)."""
    base = srt_dir or os.path.dirname(os.path.abspath(__file__))
    out: dict = {}
    for rel in MODEL_FILES:
        try:
            tree = ast.parse(open(os.path.join(base, rel)).read())
        except OSError:
            continue
        for n in ast.walk(tree):
            if isinstance(n, ast.Call) and getattr(n.func, "id", getattr(n.func, "attr", "")) == "skip_on_worker" and n.args:
                k = n.args[0]
                # a literal prefix names a model-level module (e.g. "hyper_connection_mixer"): no layer, never a stage module
                if len(n.args) > 1 and isinstance(n.args[1], ast.Constant):
                    continue
                if isinstance(k, ast.Constant) and isinstance(k.value, str):
                    s, b = out.get(k.value, (0, 0))
                    out[k.value] = (s + 1, b + int(any(kw.arg == "build" for kw in n.keywords)))
    return out


_ARCH_FILE: Dict[str, Optional[str]] = {}


def architecture_of(model_dir: str) -> Optional[str]:
    """The architecture class name a checkpoint declares: ``architectures[0]`` of its config.json, else of the declared config view of a Mistral-format
    checkpoint (``configs.mistral_large_5.declared_config_view``: params.json); None = no readable declaration."""
    import json

    if not model_dir:
        return None
    try:
        with open(os.path.join(model_dir, "config.json")) as fh:
            cfg = json.load(fh)
    except (OSError, ValueError):
        cfg = None
    if cfg is None:
        try:
            from flliper.srt.configs.mistral_large_5 import declared_config_view

            cfg = declared_config_view(model_dir)
        except Exception:  # noqa: BLE001
            cfg = None
    arch = (cfg or {}).get("architectures") if isinstance(cfg, dict) else None
    return str(arch[0]) if isinstance(arch, (list, tuple)) and arch else None


def model_file_of(arch: str, srt_dir: Optional[str] = None) -> Optional[str]:
    """The ``models/<file>.py`` (relative to srt) that DEFINES the class ``arch`` (a text scan of the models directory for ``class <arch>(``), cached; None = none."""
    if arch in _ARCH_FILE:
        return _ARCH_FILE[arch]
    base = srt_dir or os.path.dirname(os.path.abspath(__file__))
    found = None
    mdir = os.path.join(base, "models")
    try:
        names = sorted(n for n in os.listdir(mdir) if n.endswith(".py"))
    except OSError:
        names = []
    needle = f"class {arch}("
    for n in names:
        try:
            if needle in open(os.path.join(mdir, n), encoding="utf-8", errors="replace").read():
                found = f"models/{n}"
                break
        except OSError:
            continue
    _ARCH_FILE[arch] = found
    return found


def model_has_stage_path(model_dir: str, srt_dir: Optional[str] = None) -> Optional[bool]:
    """nemochonk-1220 (v100): does the checkpoint's model have a PF2b stage path at all -- is the file that defines its architecture class one of the
    model files the stage path was built for (:data:`MODEL_FILES`, the files whose stage shells :func:`build_sites` checks)? A capability of the CODE, asked by
    the checkpoint's own declaration, no model named here. None = unknown (no model dir, no declaration, no defining file) -- the caller keeps the old booking."""
    arch = architecture_of(model_dir)
    if not arch:
        return None
    f = model_file_of(arch, srt_dir)
    if f is None:
        return None
    return f in MODEL_FILES


def _import_aliases(nodes) -> dict:
    """alias -> fully qualified name of the ``import`` / ``from .. import`` statements among ``nodes`` (no recursion into nested defs)."""
    out: dict = {}
    for n in nodes:
        if isinstance(n, ast.Import):
            for a in n.names:
                out[a.asname or a.name.split(".")[0]] = a.name if a.asname else a.name.split(".")[0]
        elif isinstance(n, ast.ImportFrom) and n.module and not n.level:
            for a in n.names:
                out[a.asname or a.name] = f"{n.module}.{a.name}"
    return out


def _qualname(func: ast.AST, aliases: dict) -> Optional[str]:
    parts: List[str] = []
    while isinstance(func, ast.Attribute):
        parts.append(func.attr)
        func = func.value
    if not isinstance(func, ast.Name) or func.id not in aliases:
        return None
    return ".".join([aliases[func.id]] + parts[::-1])


def _defines(srt_dir: str, qual: str) -> bool:
    """``flliper.srt.<mod>.<fn>``: the module file under ``srt_dir`` defines ``fn`` at top level."""
    mod, fn = qual.rsplit(".", 1)
    rel = mod[len("flliper.srt."):].replace(".", "/") + ".py" if mod.startswith("flliper.srt.") else None
    if rel is None:
        return False
    try:
        tree = ast.parse(open(os.path.join(srt_dir, rel)).read())
    except (OSError, SyntaxError):
        return False
    return any(isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == fn for n in tree.body)


def seams(srt_dir: Optional[str] = None) -> dict:
    """seam name -> True when its file calls the target (resolved through the module's and the enclosing function's imports, inside the named
    function when one is given) AND the target is defined in its module; else a short reason string. AST only -- nothing is imported."""
    base = srt_dir or os.path.dirname(os.path.abspath(__file__))
    out: dict = {}
    for name, rel, fn, target in SEAMS:
        try:
            tree = ast.parse(open(os.path.join(base, rel)).read())
        except (OSError, SyntaxError) as exc:
            out[name] = f"{rel} unreadable ({type(exc).__name__})"
            continue
        mod_alias = _import_aliases(tree.body)
        own = "flliper.srt." + rel[:-3].replace("/", ".")
        for n in tree.body:   # a module-level function of the same file is called by its bare name
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
                mod_alias.setdefault(n.name, f"{own}.{n.name}")
        scopes = [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and (fn is None or n.name == fn)]
        if fn is not None and not scopes:
            out[name] = f"{rel}: function {fn} missing"
            continue
        hit = False
        for sc in scopes:
            al = dict(mod_alias)
            al.update(_import_aliases(ast.walk(sc)))
            if any(isinstance(c, ast.Call) and _qualname(c.func, al) == target for c in ast.walk(sc)):
                hit = True
                break
        if not hit:
            out[name] = f"{rel}{':' + fn if fn else ''} does not call {target}"
        elif not _defines(base, target):
            out[name] = f"{target} not defined"
        else:
            out[name] = True
    return out


def effect_lines(srt_dir: Optional[str] = None) -> dict:
    """constant -> True when the module assigns the expected literal (the effect line / FEATURE-EFFECT name the runner emits), else a reason."""
    base = srt_dir or os.path.dirname(os.path.abspath(__file__))
    out: dict = {}
    for rel, const, want in EFFECT_CONSTS:
        try:
            tree = ast.parse(open(os.path.join(base, rel)).read())
        except (OSError, SyntaxError) as exc:
            out[const] = f"{rel} unreadable ({type(exc).__name__})"
            continue
        vals = [n.value.value for n in tree.body if isinstance(n, ast.Assign) and isinstance(n.value, ast.Constant)
                and any(isinstance(t, ast.Name) and t.id == const for t in n.targets)]
        out[const] = True if want in vals else f"{rel}: {const} != {want!r} ({vals[:1] or 'missing'})"
    return out


def _cpu_coherence() -> bool:
    import torch

    from flliper.srt import formhp_pf2b_program as P
    from flliper.srt import formhp_pf2b_runner as R
    from flliper.srt import formhp_pf2b_toy as TY

    cards, rows = ["5090", "3080a"], [6, 5, 7]
    devs = {c: torch.device("cpu") for c in cards}
    m = TY.TorchToy(rows, layers=8, dim=8, experts=4, topk=2, owners=cards, devices=devs, seed=11)
    prog = P.compose([("5090", 0, 4), ("3080a", 4, 8)], rows, owners=cards, qsa=m.qsa, dense_ms=lambda c, l, r, j: 1.0,
                     expert_ms=lambda c, r: 1.0, link_gbps={c: 10.0 for c in cards})
    res = R.DeviceDriver(prog, m, qsa=m.qsa, devices=devs).run()
    ref = TY.sequential(TY.TorchToy(rows, layers=8, dim=8, experts=4, topk=2, owners=cards, devices=devs, seed=11), "5090", len(rows))
    return all(torch.allclose(res.out[j], ref[j], rtol=1e-4, atol=1e-3) for j in range(len(rows)))


def _device_smoke_ok() -> Optional[bool]:
    path = str(os.environ.get(SMOKE_ENV, "") or "").strip()
    if not path:
        return None
    try:
        return "PF2B-STAGESMOKE DONE rc=0" in open(path, errors="replace").read()
    except OSError:
        return False


def selftest() -> GateState:
    checks: dict = {}
    reasons: List[str] = []
    try:
        checks["cpu_coherence"] = _cpu_coherence()
    except Exception as exc:  # noqa: BLE001
        checks["cpu_coherence"] = False
        reasons.append(f"cpu_coherence raised {type(exc).__name__}: {str(exc)[:80]}")
    if checks.get("cpu_coherence") is False and not reasons:
        reasons.append("cpu_coherence: the stage program differs from the sequential run")
    sites = build_sites()
    checks["build_sites"] = {k: sites.get(k, (0, 0)) for k in REQUIRED_KINDS}
    missing = [k for k in REQUIRED_KINDS if sites.get(k, (0, 0))[1] < max(1, sites.get(k, (0, 0))[0])]
    if missing:
        reasons.append("build_sites missing: " + ",".join(missing))
    sm = _device_smoke_ok()
    checks["device_smoke"] = sm
    if sm is not True:
        reasons.append("device_smoke " + ("not given" if sm is None else "not passed"))
    checks["real_runner"] = bool(REAL_RUNNER)
    if not REAL_RUNNER:
        reasons.append("real_runner not built (S1g part 3)")
    sm_ = seams()
    checks["seams"] = sm_
    bad = [f"{k}: {v}" for k, v in sm_.items() if v is not True]
    if bad:
        reasons.append("seams missing: " + "; ".join(bad))
    ef = effect_lines()
    checks["effect_lines"] = ef
    bad = [str(v) for v in ef.values() if v is not True]
    if bad:
        reasons.append("effect_lines missing: " + "; ".join(bad))
    return GateState(switch=switch_on(), done=True, checks=checks, reasons=reasons)


def state() -> GateState:
    st = _STATE["state"]
    return st if st is not None else GateState(switch=switch_on(), done=False, checks={}, reasons=[])


def ensure_selftest(sync: bool = False) -> None:
    """Start the selftest once (on its own worker thread; ``sync`` for tests)."""
    global _POOL
    with _LOCK:
        if _STATE["state"] is not None or _STATE["pending"]:
            return
        _STATE["pending"] = True

    def work() -> None:
        st = selftest()
        _STATE["state"] = st
        _STATE["pending"] = False
        logger.info("%s ON switch=%d active=%d checks=%s reasons=%s (the stage runner is used only when the selftest passes; until then every "
                    "episode runs today's path)", MARK, int(st.switch), int(st.active), st.checks, st.reasons or "-")

    if sync:
        work()
        return
    with _LOCK:
        if _POOL is None:
            _POOL = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="formhp-pf2b-gate")
    _POOL.submit(work)


def reset_for_tests() -> None:
    _P3E[0] = None
    _RTP[0] = None
    _STATE.update(state=None, pending=False)
    P1_STATS.update(events=0, earned=0, alt_from_first=0)
    _FORCE.update(left=None, n=0)
    _NO_STAGE_SAID["said"] = False
    _LAST_PLAN.update(key=None, t=0.0, ep=None)
    try:
        from flliper.srt import formhp_vram_haus as _vh

        _vh._SCHED_TID[0] = None
    except Exception:  # noqa: BLE001
        pass


# ---------------------------------------------------------------------------------------------------------------------------------------------
# formhp-einecode FORCE (Entscheidung 12.11. zum erzwungenen PF2b-Testlauf): the first N prefill episodes after READY that are long enough for PF2b run AS PF2b even when
# the planner says pf2a -- first with three cards (5090 + 3080a + 3080b), then with every card once the V100 are ready. After them the planner decides again. A refusal of a forced episode
# is a FINDING (the FORMHP-PF2B-FORCED line of the episode names it), never a silent return to today's path.
# ---------------------------------------------------------------------------------------------------------------------------------------------
FORCE_FIRST_N_ENV = "FLLIPER_FORMHP_PF2B_FORCE_FIRST_N"
FORCE_CARDS_ENV = "FLLIPER_FORMHP_PF2B_FORCE_CARDS"
FORCE_MIN_TOKENS_ENV = "FLLIPER_FORMHP_PF2B_FORCE_MIN_TOKENS"
FORCE_THREE_FIRST_ENV = "FLLIPER_FORMHP_PF2B_FORCE_THREE_FIRST"
FORCE_EARLY_ENV = "FLLIPER_FORMHP_PF2B_FORCE_EARLY"
FORCE_MARK = "FORMHP-PF2B-FORCED"
#: formhp-pf2brun-b5-1113 (boot E4 7e0ea0eb40: all three forced episodes were planned with FIVE cards, so a V100's
#: reading / graph / TMS decided whether the test could run at all, and none ran): the default is six forced episodes, the FIRST THREE with 5090 + 3080a + 3080b only (no V100 in the way), the
#: later ones with every card once the V100 are ready. 0 = off (N); THREE_FIRST 0 = every forced episode with the whole pool as before.
FORCE_FIRST_N_DEFAULT = 6
FORCE_THREE_FIRST_DEFAULT = 3
#: an episode below this many tokens is no PF2b episode (the weights' P2P copy alone costs more than it can win; formhp-pf2brun-b5-1113: below ~8k rows the episode has too few passes left to
#: reach READY after its plan -- the Q1B2 / BS2 / hf5 minima were 6.2-6.6k, the medians 11-17k) -- it does not use up a forced slot
FORCE_MIN_TOKENS_DEFAULT = 8192
#: a forced plan is made below every real gain (MIN_GAIN = 0.10 cannot refuse the test)
FORCE_MIN_GAIN = -1.0e9
_FORCE: Dict[str, Any] = {"left": None, "n": 0}


def force_first_n() -> int:
    raw = str(os.environ.get(FORCE_FIRST_N_ENV, "") or "").strip()
    try:
        return max(0, int(raw)) if raw else FORCE_FIRST_N_DEFAULT
    except ValueError:
        logger.warning("%s %s=%r is no integer: the default %d stands", FORCE_MARK, FORCE_FIRST_N_ENV, raw, FORCE_FIRST_N_DEFAULT)
        return FORCE_FIRST_N_DEFAULT


def force_three_first() -> int:
    """How many of the forced episodes (counted from the first) are planned with 5090 + the 3080s only."""
    raw = str(os.environ.get(FORCE_THREE_FIRST_ENV, "") or "").strip()
    try:
        return max(0, int(raw)) if raw else FORCE_THREE_FIRST_DEFAULT
    except ValueError:
        logger.warning("%s %s=%r is no integer: the default %d stands", FORCE_MARK, FORCE_THREE_FIRST_ENV, raw, FORCE_THREE_FIRST_DEFAULT)
        return FORCE_THREE_FIRST_DEFAULT


#: formhp-pf2b-pendingfloor-1130 (429): 100k, counted in pending tokens and not in the depth of the context --
#: a PF2b episode that nobody forced begins only when the uncached rest (the tokens still to compute: the request's chunked rest + the seatable
#: queue, what formhp_chunk_fit hands the gate) is at least this many tokens. The context DEPTH does not count: 150k of context with 39 new tokens
#: is no episode, a session that crossed a YaRN stage (everything from 0 is computed again) is one. Device Z1E56 (750f14fcb8): "plan
#: episode: verdict=stages reason=gain +31.4 % ... tokens=45851" -> the request took 15.3 s, the same prompt on today's path 12.0-12.9 s (the
#: planner's figure below 100k is not what the cards do). 0 = no floor (the planner decides alone, as before).
MIN_PENDING_ENV = "FLLIPER_FORMHP_PF2B_MIN_PENDING_TOKENS"
MIN_PENDING_DEFAULT = 100000
_PENDING_FLOOR: Dict[str, int] = {"last": 0, "n": 0}


def min_pending_tokens() -> int:
    try:
        return max(0, int(os.environ.get(MIN_PENDING_ENV, MIN_PENDING_DEFAULT)))
    except (TypeError, ValueError):
        return MIN_PENDING_DEFAULT


def below_pending_floor(rest_rows: int) -> bool:
    """(429) True = no PF2b episode begins for this rest (scheduler thread, at the room decision): fewer pending tokens than
    ``min_pending_tokens()`` and no forced test episode left (a force is a test's will and keeps its own minimum, ``FORCE_MIN_TOKENS``).
    One line per request (the rest falls from pass to pass: only a rest above the last one seen is a new request). Never raises."""
    try:
        from flliper.srt import projection as _projection

        if _projection.PENDING[0]:
            return True   # FORMHP-PROJECTION: the stage cards compute the attention of their layers themselves and know no strength per request
        floor = min_pending_tokens()
        n = int(rest_rows)
        if floor <= 0 or n >= floor or force_left() > 0:
            _PENDING_FLOOR["last"] = 0
            return False
        _PENDING_FLOOR["n"] = int(_PENDING_FLOOR["n"]) + 1
        if n > int(_PENDING_FLOOR["last"]):
            logger.info("%s episode begin (%d rows): below the %d PENDING tokens a PF2b episode needs (the uncached rest, not the context depth) "
                        "-- no episode, no plan: today's path (%s=0 = no floor; %d rest(s) below it so far; formhp-pf2b-pendingfloor-1130)",
                        MARK, n, floor, MIN_PENDING_ENV, int(_PENDING_FLOOR["n"]))
        _PENDING_FLOOR["last"] = n
        return True
    except Exception:  # noqa: BLE001 -- the gate decides as before
        return False


#: formhp-pf2b-pendingrule-1130 (430): at / above the floor the threshold decides, not a price. Device Z1E58 (d64c45e567), the
#: first request of the boot WITHOUT a force: "plan episode: verdict=pf2a reason=layer-bound, measured this boot: 108779 episode rows -> stage
#: 22127 ms (fix 5138 ms + the median of 3 episode(s) ...) tokens=125163", "PF2B-LBPRICE plan: rest=125163 tokens ... stage 26975 ms vs today
#: 25054 ms (4996 tok/s, near-idle) = -7.1 % -> SHADOW verdict=today (... break-even rest 199911 tokens)" -- the request ran today's path in
#: 30.6 s; the forced episode of the same prompt two minutes earlier 25.4 s. "today 25054 ms" was never measured on a request of that length; the
#: three "measured" episodes were the cold first one of the boot (51.8 s) and a 45 851-token one. PF2b is the operating state for a prefill of
#: 100k pending tokens and more: a price that says otherwise is NAMED on the line, it does not take the request off PF2b.
PENDING_RULE_STATS: Dict[str, int] = {"gain": 0, "measured": 0}


def at_pending_floor(tok_all: int) -> bool:
    """(430) True = this many pending tokens are at / above the floor (and a floor stands): the threshold decides."""
    fl = min_pending_tokens()
    return fl > 0 and int(tok_all) >= fl


def _pending_rule(p: Any, tok_all: int) -> Any:
    """(430) A plan the planner turned to "pf2a" ONLY for its price ("gain ... below ...") keeps its cut: at / above the floor it is the
    episode's plan again (verdict "stages", the planner's own reason named behind). A plan without a stage beside the 5090, "no cut fits" and
    every other refusal stand. -> ``p``. Never raises."""
    try:
        if (at_pending_floor(tok_all) and str(getattr(p, "verdict", "")) == "pf2a" and str(getattr(p, "reason", "") or "").startswith("gain ")
                and any(str(getattr(st, "card", "")) != "5090" and int(getattr(st, "layers", 0) or 0) > 0 for st in (getattr(p, "stages", None) or ()))):
            p.verdict, p.reason = "stages", (f">= {min_pending_tokens()} pending tokens: the threshold decides, not the price; "
                                             f"the planner's own: {str(p.reason)[:80]}")
            PENDING_RULE_STATS["gain"] += 1
    except Exception:  # noqa: BLE001 -- the planner's verdict stands
        pass
    return p


def force_min_tokens() -> int:
    try:
        return int(os.environ.get(FORCE_MIN_TOKENS_ENV, FORCE_MIN_TOKENS_DEFAULT))
    except ValueError:
        return FORCE_MIN_TOKENS_DEFAULT


#: formhp-pf2b-execlive-1126 (271): ``FLLIPER_FORMHP_PF2B_EXEC=0`` is read at every PLAN (the switch file, formhp_pf2b_switches) -- "0 = never",
#: as formhp_pf2b_exec says of it, also in the running server. Until now it was read once, at the boot (the executor's install).
EXEC_ENV = "FLLIPER_FORMHP_PF2B_EXEC"
EXEC_LIVE_STATS: Dict[str, int] = {"plans_off": 0}


def exec_off_now() -> bool:
    return str(os.environ.get(EXEC_ENV, "1") or "1").strip().lower() in ("0", "false", "no", "off")


def _exec_off_verdict(p: Any) -> str:
    """(271) A plan made while the switch says 0 runs today's path: a "stages" verdict becomes "pf2a" with the named reason. -> the verdict.

    Why: the comparison of PF2b against today's path in ONE boot needs today's path for a prompt the planner sends through the stages. Z1D62
    (4b1a4df8cc), the rows "N normaler Weg (PF2B_EXEC=0)" of the tempo table: "PF2B-PIPE episode=20
    result=RAN ... cards=5 ... forced=-", "episode=25 ... cards=5 ... forced=-" -- both were natural five-card episodes; every "normal" figure
    above the planner's threshold measured since (247) with this switch was PF2b's own."""
    try:
        if exec_off_now() and str(getattr(p, "verdict", "")) == "stages":
            EXEC_LIVE_STATS["plans_off"] += 1
            p.verdict, p.reason = "pf2a", (f"switched off at this plan ({EXEC_ENV}=0, read in the running server; formhp-pf2b-execlive-1126); "
                                           f"the planner's own: {str(getattr(p, 'reason', '') or '-')[:80]}")
    except Exception:  # noqa: BLE001 -- the planner's verdict stands
        pass
    return str(getattr(p, "verdict", ""))


#: nemochonk-1222 (v100): named once a process (the boot, formhp_construct._pf2b_stage_path_of_boot, and every later first asker)
_NO_STAGE_SAID: Dict[str, bool] = {"said": False}


def no_stage_path() -> bool:
    """nemochonk-1222 (v100): True = the boot's model has NO PF2b stage path
    (formhp_plan.boot_pf2b_stage_path() False -- the class of its architecture is not defined in one of :data:`MODEL_FILES`; Mistral Large 5 lives in
    models/mistral_large_5.py). No episode of such a boot can become READY, so its forced test episodes never begin and are never used up
    (:func:`force_left` counts what RAN): every request above the prep floor bridged PREP_PASS_MAX small passes of 4096 rows for the whole boot (device
    d850f33781: 8 x "PREP PASS SMALL ends ... no episode is READY"). Unknown (None) = False: the rules of before. Named once. Never raises."""
    try:
        from flliper.srt import formhp_plan as _fp

        if _fp.boot_pf2b_stage_path() is not False:
            return False
    except Exception:  # noqa: BLE001 -- unknown: the rules of before
        return False
    if not _NO_STAGE_SAID["said"]:
        _NO_STAGE_SAID["said"] = True
        logger.info("%s PF2b has no stage path for this model: no prep bridging, no forced episodes (formhp_plan.boot_pf2b_stage_path False: the "
                    "architecture's model file is not among %s; %s is not counted; nemochonk-1222)", FORCE_MARK, ", ".join(MODEL_FILES),
                    FORCE_FIRST_N_ENV)
    return True


def force_left() -> int:
    """Forced episodes still to run (initialised from the environment at the first call after boot / reset).

    formhp-pf2b-forcefollow-1126 (247): the count FOLLOWS ``FLLIPER_FORMHP_PF2B_FORCE_FIRST_N`` when it changes in the running server (the switch file,
    formhp_pf2b_switches) -- it is the boot's TOTAL of forced episodes, so what is left is that total minus the ones that ran. Z1D47 (23560943f2):
    "PF2B-SWITCHES poll ... label=P72 PF2b erzwungen 5 Karten 72k: FORCE_FIRST_N=5000", and then "episode=72 refused: planner verdict pf2a
    (today's path)" -- the 60 of the boot were used up, the count was read once, a comparison of PF2b against today's path in ONE boot had to be a
    new boot. 0 = no forced episode from here on (the planner decides)."""
    if exec_off_now():
        return 0            # (271) switched off in the running server: no forced episode either (the count is not touched)
    if no_stage_path():
        return 0            # nemochonk-1222: a model without a stage path never runs one (the count is not touched)
    with _LOCK:
        cur = force_first_n()
        if _FORCE["left"] is None:
            _FORCE["left"] = cur
        elif _FORCE.get("seen") is not None and int(_FORCE["seen"]) != int(cur):
            was = int(_FORCE["left"])
            _FORCE["left"] = max(0, int(cur) - int(_FORCE["n"]))
            logger.info("%s the forced count follows %s: %s -> %d in the running server (%d forced episode(s) ran) -- left %d (was %d)", FORCE_MARK,
                        FORCE_FIRST_N_ENV, _FORCE["seen"], int(cur), int(_FORCE["n"]), int(_FORCE["left"]), was)
        _FORCE["seen"] = int(cur)
        return int(_FORCE["left"])


def _force_cards(S: Any, v100: Dict[str, Any], n: Optional[int] = None) -> Tuple[Tuple[str, ...], str]:
    """(the card set of the forced plans, the named reason when it is smaller than the whole pool). ``FLLIPER_FORMHP_PF2B_FORCE_CARDS`` (comma list, must hold the 5090) wins; the default is EVERY
    card with a valid stage -- a V100 is ready when its planning-event NVML figure is current, no stage service excludes it and it is not out of PF2b; when a V100 is not ready the set falls back
    to the 5090 and the 3080s, the reason named."""
    raw = str(os.environ.get(FORCE_CARDS_ENV, "") or "").strip()
    if raw:
        cards = tuple(x.strip().lower() for x in raw.split(",") if x.strip())
        return cards, f"{FORCE_CARDS_ENV}={raw}"
    k3 = force_three_first()
    if n is not None and int(n) <= k3:   # formhp-pf2brun-b5-1113: the test STARTS with three cards -- no V100 reading / graph / TMS can keep it from running
        return tuple(c for c in S.CARDS5 if c not in S.V100_CARDS), f"forced #{int(n)} of the first {k3} runs with 5090 + the 3080s only ({FORCE_THREE_FIRST_ENV})"
    ex = dict(S.pf2b_excluded())
    nos = dict(getattr(S, "_NO_STAGE", {}) or {})
    out, why = [], []
    for c in S.CARDS5:
        if c in S.V100_CARDS:
            if v100.get(c) is None:
                why.append(f"{c} not ready (no current NVML figure)")
                continue
            if c in ex:
                why.append(f"{c} out of PF2b ({ex[c]})")
                continue
            if nos.get(c):
                why.append(f"{c} has no stage service ({nos[c]})")
                continue
        out.append(c)
    return tuple(out), ("; ".join(why) if why else "")


def _force_unplanned(n: int, cards: Tuple[str, ...], tokens: int, why: str, left: Optional[int] = None) -> None:
    """A forced slot was used up and no forced plan came out of it: the Soll-Kennzahl counts it (``unplanned``), never silent."""
    try:
        from flliper.srt import formhp_pf2b_forcefx as _fx

        _fx.note_unplanned(n, cards, tokens, why, left_after=left)
    except Exception:  # noqa: BLE001 -- an instrument
        pass


def force_early_on() -> bool:
    return str(os.environ.get(FORCE_EARLY_ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def _early_force(ep: "Episode", rows: list, S: Any, *, v100: Dict[str, Any], caps: Any, offers: Any, t0: float) -> bool:
    """formhp-pf2brun-b5-2-1113 (decision 13.11. structurally, no blocking hold, no timer): the plan of a THREE-CARD forced episode is published FIRST.

    Measured (boots + the D logs): the natural plan of an episode takes 1.4-2.1 s (24 of 28 stages-verdict plans), a forced plan 3.5-6.6 s (E4 7e0ea0eb40:
    natural plan + P1 re-cut + forced plan + the plan without a V100 stage); the episode ended 1-39 s after the plan line (median 6 s), four of the 28 in phase plan, the E4 forced #1 (7681
    rows) 2 s after a 4.2 s plan. The three-card forced plan prices 3! orders and needs no V100: it is made BEFORE the natural 5-card plan, published (``ep.plan``) at once, so the executor can book
    at the very next forward event; the natural plan is computed AFTER it, for the line only (``natural=``), and never replaces it. Event-driven: nothing waits, nothing runs on a clock.

    Consequence (named): an episode that falls in one of the first FORCE_THREE_FIRST slots takes the slot even when the planner would have given it stages -- the test comes first; the natural
    plan is still priced and written. Off with FLLIPER_FORMHP_PF2B_FORCE_EARLY=0 (then ``_maybe_force`` as before). -> True = the early plan is published (``ep.forced`` set)."""
    import time

    if not force_early_on() or force_left() <= 0:
        return False
    tokens = int(sum(int(x) for x in rows))
    try:
        min_tok = int(os.environ.get(FORCE_MIN_TOKENS_ENV, FORCE_MIN_TOKENS_DEFAULT))
    except ValueError:
        min_tok = FORCE_MIN_TOKENS_DEFAULT
    if tokens < min_tok:
        return False
    with _LOCK:
        n_next = int(_FORCE["n"]) + 1
    if n_next > force_three_first():
        return False
    cards, why = _force_cards(S, v100, n_next)
    if any(c in S.V100_CARDS for c in cards):      # an early plan needs no V100 reading: only a set without a V100 card (FORCE_CARDS may name one)
        return False
    with _LOCK:
        _FORCE["left"] = int(_FORCE["left"]) - 1
        _FORCE["n"] += 1
        n = int(_FORCE["n"])
        left = int(_FORCE["left"])
    ep.force_slot_taken = n
    try:
        fp = S.plan(rows, ep.prefix0, cards=cards, min_gain=FORCE_MIN_GAIN, rs=S.rates(v100_free=v100 or None), cap_mib=caps or None, v100_qsa=ep.v100_qsa, requests=ep.requests, rope_stage=int(getattr(ep, "rope_stage", 1) or 1), offers=offers or None)
    except Exception as exc:  # noqa: BLE001 -- a finding, named; the natural flow goes on
        logger.warning("%s forced #%d (%d tokens, cards=%s): the early forced plan raised %s: %s -- the planner's verdict stands", FORCE_MARK, n, tokens, "+".join(cards), type(exc).__name__, str(exc)[:200])
        _force_unplanned(n, cards, tokens, f"raised {type(exc).__name__}", left)
        return False
    if getattr(fp, "verdict", "") != "stages":
        logger.warning("%s forced #%d (%d tokens, cards=%s): NOT planned -- verdict %s: %s [%d forced left]", FORCE_MARK, n, tokens, "+".join(cards), fp.verdict, str(getattr(fp, "reason", "") or "-")[:200], left)
        _force_unplanned(n, cards, tokens, f"verdict {fp.verdict}", left)
        return False
    try:
        forced = {"n": n, "cards": cards, "tokens": tokens, "tok_s": float(fp.tok_s), "pf2a_tok_s": float(fp.pf2a_tok_s),
                  "natural": "pending (the early forced plan is published before the natural one)", "fallback_why": why, "early": True}
        stages_txt = "".join(f"{st.card}[{st.l0},{st.l1})" for st in fp.stages)
        gain_pct = 100.0 * float(fp.gain)
    except Exception as exc:  # noqa: BLE001 -- a plan object without its figures: a finding, the natural flow goes on (never an exception out of the planning)
        logger.warning("%s forced #%d (%d tokens, cards=%s): the early forced plan cannot be read (%s: %s) -- the planner's verdict stands", FORCE_MARK, n, tokens, "+".join(cards), type(exc).__name__, str(exc)[:200])
        _force_unplanned(n, cards, tokens, f"unreadable {type(exc).__name__}", left)
        return False
    ep.forced = forced
    ep.plan_no_v100 = None      # no V100 stage in the plan: nothing to swap to
    ep.plan_ms = (time.perf_counter() - t0) * 1e3
    ep.verdict = fp.verdict
    published = False
    if not ep.ended:
        ep.plan = fp            # LAST: ``ready`` = plan is not None and not ended
        published = True
    refunded = False
    if not published:
        # pf5l3m5-1114 (PF5L3m4 boot 90f15d48f2 Z.19920: forced #3, 66027 tokens, "published=no (the episode had ended) after 391 ms", [3 forced left]): a forced slot is a TEST of the PF2b episode -- an episode
        # that ended before its plan could be published ran nothing, so the slot goes back (the next real episode takes it). The episode keeps ``force_slot_taken`` (``_maybe_force`` does not take another).
        with _LOCK:
            if int(_FORCE["n"]) == n:
                _FORCE["n"] = n - 1
                _FORCE["left"] = int(_FORCE["left"]) + 1
                left = int(_FORCE["left"])
                refunded = True
        ep.force_refunded = n if refunded else None
    logger.info("%s forced #%d PLANNED EARLY: cards=%s%s tokens=%d stages=%s tok_s=%.0f pf2a_tok_s_predicted=%.0f (gain %+.1f %%) published=%s after %.0f ms, before the natural plan [%d forced left]", FORCE_MARK, n,
                "+".join(cards), f" (smaller than the pool: {why})" if why else "", tokens, stages_txt, forced["tok_s"], forced["pf2a_tok_s"], gain_pct, "yes" if published else "no (the episode had ended)" + (" -- slot REFUNDED" if refunded else ""),
                ep.plan_ms, left)
    if refunded:
        return True
    try:
        from flliper.srt import formhp_pf2b_forcefx as _fx

        _fx.note_planned(n, cards, tokens, forced["tok_s"], forced["pf2a_tok_s"], left_after=left, early_ms=ep.plan_ms)
    except Exception:  # noqa: BLE001 -- an instrument
        pass
    return True


def _maybe_force(ep: "Episode", rows: list, p: Any, S: Any, *, v100: Dict[str, Any], caps: Any, offers: Any) -> Optional[Any]:
    """The forced plan of this episode, or None (the planner's own verdict stands). Counted: an episode long enough that the planner did NOT choose the stages consumes one forced slot."""
    if getattr(ep, "force_slot_taken", None) is not None:      # formhp-pf2brun-b5-2: the early path took (or failed with) this episode's slot
        return None
    if getattr(p, "verdict", "") == "stages" or force_left() <= 0:
        return None
    tokens = int(sum(int(x) for x in rows))
    try:
        min_tok = int(os.environ.get(FORCE_MIN_TOKENS_ENV, FORCE_MIN_TOKENS_DEFAULT))
    except ValueError:
        min_tok = FORCE_MIN_TOKENS_DEFAULT
    if tokens < min_tok:
        return None
    with _LOCK:
        _FORCE["left"] = int(_FORCE["left"]) - 1
        _FORCE["n"] += 1
        n = int(_FORCE["n"])
        left = int(_FORCE["left"])
    cards, why = _force_cards(S, v100, n)
    natural = f"{getattr(p, 'verdict', '?')}: {str(getattr(p, 'reason', '') or '-')[:80]}"
    try:
        fp = S.plan(rows, ep.prefix0, cards=cards, min_gain=-1.0e9, rs=S.rates(v100_free=v100 or None), cap_mib=caps or None, v100_qsa=ep.v100_qsa, requests=ep.requests, rope_stage=int(getattr(ep, "rope_stage", 1) or 1),
                    offers=offers or None)
    except Exception as exc:  # noqa: BLE001 -- a finding, named; the planner's verdict stands
        logger.warning("%s forced #%d (%d tokens, cards=%s): the forced plan raised %s: %s -- the planner's verdict (%s) stands", FORCE_MARK, n, tokens, "+".join(cards), type(exc).__name__,
                       str(exc)[:200], natural)
        _force_unplanned(n, cards, tokens, f"raised {type(exc).__name__}", left)
        return None
    if getattr(fp, "verdict", "") != "stages":
        logger.warning("%s forced #%d (%d tokens, cards=%s): NOT planned -- verdict %s: %s (natural: %s) [%d forced left]", FORCE_MARK, n, tokens, "+".join(cards), fp.verdict,
                       str(getattr(fp, "reason", "") or "-")[:200], natural, left)
        _force_unplanned(n, cards, tokens, f"verdict {fp.verdict}", left)
        return None
    ep.forced = {"n": n, "cards": cards, "tokens": tokens, "tok_s": float(fp.tok_s), "pf2a_tok_s": float(fp.pf2a_tok_s), "natural": natural, "fallback_why": why}
    try:   # formhp-pf2brun-b5-1113: the Soll-Kennzahl of the forced test (FEATURE-EFFECT pf2b-forced-run): planned here, RAN / REFUSED at the executor's outcome line
        from flliper.srt import formhp_pf2b_forcefx as _fx

        _fx.note_planned(n, cards, tokens, float(fp.tok_s), float(fp.pf2a_tok_s), left_after=left)
    except Exception:  # noqa: BLE001 -- an instrument never breaks the plan
        pass
    # pf2bspec-b2-1113: the booking SWAPS to a plan without a V100 stage when a V100 reading is too old (``use_plan_without_v100``) -- the natural verdict of a forced episode is pf2a, so
    # ``_plan_into`` had no such plan and the episode was refused whole ("V100 reading too old ... and no plan without a V100 stage", boot E4, episodes 3 and 4). The forced plan
    # gets its own: the same forced set minus the V100 cards, same caps / offers, no gain threshold -- the 5090 / 3080 stages still run, ONLY the V100 stage drops out, named.
    if _has_v100_stage(fp, S):
        import time as _time

        t1 = _time.perf_counter()
        try:
            q = S.plan(rows, ep.prefix0, cards=tuple(c for c in cards if c not in S.V100_CARDS), min_gain=-1.0e9, rs=S.rates(v100_free={c: None for c in S.V100_CARDS}),
                       cap_mib=caps or None, v100_qsa=ep.v100_qsa, requests=ep.requests, rope_stage=int(getattr(ep, "rope_stage", 1) or 1), offers=offers or None)
            ep.plan_no_v100 = q if (getattr(q, "verdict", "") == "stages" and not _has_v100_stage(q, S)) else None
            logger.info("%s forced #%d: the forced plan without a V100 stage is %s (computed %.0f ms, for the booking to swap to when a V100 reading is too old)", FORCE_MARK, n,
                        "ready" if ep.plan_no_v100 is not None else f"none (verdict {getattr(q, 'verdict', '?')})", (_time.perf_counter() - t1) * 1e3)
        except Exception as exc:  # noqa: BLE001 -- a finding, named; the booking then refuses by name as before
            ep.plan_no_v100 = None
            logger.warning("%s forced #%d: the forced plan without a V100 stage raised %s: %s", FORCE_MARK, n, type(exc).__name__, str(exc)[:200])
    logger.info("%s forced #%d PLANNED: cards=%s%s tokens=%d stages=%s tok_s=%.0f pf2a_tok_s_predicted=%.0f (gain %+.1f %%) natural verdict %s [%d forced left]", FORCE_MARK, n,
                "+".join(cards), f" (smaller than the pool: {why})" if why else "", tokens, "".join(f"{st.card}[{st.l0},{st.l1})" for st in fp.stages), float(fp.tok_s),
                float(fp.pf2a_tok_s), 100.0 * float(fp.gain), natural, left)
    return fp


class Episode:
    """An episode's handle. ``begin`` only QUEUES the planning on the gate's worker thread (the plan prices every order exactly: ~0.2-0.4 s of
    CPU -- never on the scheduler thread); ``plan`` stays None until it is done (``ready`` = an event), and the passes before run today's path.
    ``booking`` / ``cascade`` are set by the runner once it books (formhp_pf2b_book)."""

    def __init__(self, rest_rows: int, prefix0: int, *, v100_qsa: Optional[bool] = None, qsa_why: str = "mm-unknown", requests: int = 1):
        self.rest_rows, self.prefix0 = int(rest_rows), int(prefix0)
        #: formhp-pf2b-qsarunner-1109 R1: the episode's text-only fact X (True = every request known text; False = image / mRoPE; None = not known),
        #: why it is not True, and the request count -- the planner's ``v100_qsa`` / ``requests`` (formhp_pf2b_qsa)
        self.v100_qsa, self.qsa_why, self.requests = v100_qsa, str(qsa_why), max(1, int(requests))
        self.plan: Optional[object] = None
        #: vramask-1110: the V100 free snapshot of this planning event {card name: (free_mib, src, t_ns) | None} (the gate worker's one ask per V100)
        self.v100_free: Dict[str, Any] = {}
        self.verdict = "planning"
        #: formhp-einecode FORCE: set by ``_maybe_force`` when this episode runs as PF2b although the planner chose pf2a (the dict the FORCED line reads)
        self.forced: Optional[Dict[str, Any]] = None
        #: formhp-pf2brun-b5-2: the forced slot number the EARLY path took for this episode (None = none); ``_maybe_force`` then leaves the episode alone
        self.force_slot_taken: Optional[int] = None
        self.booking: Optional[object] = None
        self.cascade: Optional[object] = None
        self.ended = False
        self.plan_ms = 0.0

    @property
    def ready(self) -> bool:
        return self.plan is not None and not self.ended


#: formhp-einecode P1: this boot's counters of the planning events -- ``earned`` = events where the end-of-planning take gave a V100 a figure the start did not have (the re-cut ran WITH it),
#: ``alt_from_first`` = the first plan served as the plan without a V100 stage (no third planning pass). On the plan-episode V100 line.
P1_STATS: Dict[str, int] = {"events": 0, "earned": 0, "alt_from_first": 0}

#: the second reading of a V100 that carries a stage differs from the first by more than this (MiB; the household's own 64 MiB tolerance) -> the plan is cut again on the newer one
V100_RECUT_TOL_MIB = 64.0


def _v100_snapshot(reads: Dict[int, Any], by_rank: Dict[int, str]) -> Dict[str, Any]:
    return {by_rank[c]: (None if r is None else (r.free, r.src, r.t_ns)) for c, r in reads.items() if c in by_rank}


NO_CUT_FALLBACK_ENV = "FLLIPER_FORMHP_PF2B_NO_CUT_WITHOUT_V100"


def _without_v100_when_no_cut(p: Any, ep: Any, rows: list, S: Any, caps: Any, offers: Any, tok_all: int) -> Any:
    """formhp-pf2b-v100padshape-1201 (447): the planner found NO stage plan while a boot-captured V100 stood in its pool -- plan once more without
    the V100 (they stay expert owners) and take that plan when it stages. A V100's boot range is pinned: with it in the pool only chains that
    hold that range are checked ("subset=5090+3080a+3080b+v100a+v100b chains_checked=[...:9081]"), and when none of them fits the episode would
    go today's way although the 5090 + 3080 stages fit. Until (447) a V100 left the pool by itself above 270 336 tokens (its boot pools), so
    this was the three-card plan of every long episode; with boot pools of the full length it is the fallback. Never raises: ``p`` as it was."""
    try:
        if getattr(p, "verdict", "") == "stages":
            return p
        if str(os.environ.get(NO_CUT_FALLBACK_ENV, "1") or "1").strip().lower() in ("0", "false", "no", "off"):
            return p
        pinned = [c for c in sorted(S.V100_CARDS) if S.boot_ranges().get(c) is not None]
        if not pinned:
            return p
        t1 = time.perf_counter()
        q = S.plan(rows, ep.prefix0, rs=S.rates(v100_free={c: None for c in S.V100_CARDS}), cap_mib=caps or None, v100_qsa=ep.v100_qsa,
                   requests=ep.requests, rope_stage=int(getattr(ep, "rope_stage", 1) or 1), offers=offers or None)
        _pending_rule(q, tok_all)
        if getattr(q, "verdict", "") != "stages" or _has_v100_stage(q, S):
            return p
        logger.info("%s plan episode: no stage plan WITH the V100 (%s: %s) -- the plan without a V100 stage is taken: %s (computed %.0f ms; %s=0 = "
                    "the verdict of before)", MARK, getattr(p, "verdict", "?"), str(getattr(p, "reason", ""))[:120],
                    "".join(f"{st.card}[{st.l0},{st.l1})" for st in q.stages), (time.perf_counter() - t1) * 1e3, NO_CUT_FALLBACK_ENV)
        return q
    except Exception as exc:  # noqa: BLE001 -- the planner's verdict stands
        logger.warning("%s plan episode: the plan without a V100 stage could not be computed (%s: %s)", MARK, type(exc).__name__, str(exc)[:160])
        return p


def _has_v100_stage(p: Any, S: Any) -> bool:
    return getattr(p, "verdict", "") == "stages" and any(st.card in S.V100_CARDS and st.layers > 0 for st in getattr(p, "stages", ()))


def _plan_text(S, p) -> str:
    """pf2b5k-1110: the planner's own account of what the plan stands on (the chains checked with their tok/s, the chosen one, owner_src, the household offer read, the
    per-link transports, the 5090's dense credit) -- one fragment on the gate's plan line; never raises (a test double without the fields: '')."""
    try:
        return S.pf2b5k_text(p)
    except Exception:  # noqa: BLE001 -- an instrument
        return ""


def _plan_into(ep: Episode, rows: list) -> None:
    import time

    from flliper.srt import formhp_pf2b_stages as S

    from flliper.srt import formhp_pf2b_book as _pb

    from flliper.srt import formhp_pf2b_qsa as _qsa

    t0 = time.perf_counter()
    t_cpu0 = time.thread_time()    # formhp-pf2brun-b5-3: the gate worker's own CPU of this planning event (the target of the PH2B5 order: well under the round's cost) on the plan line
    # vramask-1110 (review P3): the NVML ask per V100 for this planning event is made HERE, on the gate worker -- never the scheduler thread. The snapshot {card name: (free, src, t_ns) |
    # None} hangs on the episode and is what ``rates`` (the plan) uses; the booking reads the household's copy of the same reading with its age (BOOK line, limit in formhp_pf2b_book)
    # formhp-einecode P1 (review 12.11.): this FIRST ask is the very first thing of the event (before the QSA configuration, the capability refresh, the caps, the plan): the ask is a
    # pending event (take the answer of an EARLIER event, send this event's), and the answer of THIS ask is taken at the end of the planning below -- a fresh figure only if the seat had the
    # whole planning time to answer. The answer of the event before is, in practice, always older than V100_EVENT_READING_MAX_S (2.5 s).
    from flliper.srt.formhp_pf2b_program import RANKS as _RANKS

    _by_rank = {int(r): c for c, r in _RANKS.items()}
    ep.rows = rows
    v100 = _v100_snapshot(_pb.event_readings(), _by_rank)
    ep.v100_free = v100
    _qsa.ensure_configured()            # R4: the staged-YaRN limit, once, before the first plan
    _qsa.refresh_capability()           # R3: the V100 seats' capability (the whole current set), on this worker thread
    caps = _pb.cover_caps()             # pf2bfix-1110 (C): the household's last words that STILL stand (re-measured at this event, dropped when their cause moved)
    offers = _pb.offers()               # pf2b5k-1110 (Ae2): the Hauptverteiler's offer per card (free / ceiling / lend path) at this planning event; the planner only reads it
    early = _early_force(ep, rows, S, v100=v100, caps=caps, offers=offers, t0=t0)   # formhp-pf2brun-b5-2: a three-card forced plan is published BEFORE the (slower) natural 5-card plan
    # formhp-pf2brun-b5-3-1113 (PH2B5): the exact plan costs the gate worker 1.3-3.3 s of Python CPU per episode and holds the
    # GIL against the prefill collect (OM1B5: 15 of 15 episodes verdict pf2a). An episode bracketed by two plans of THIS boot's memo that are both clearly pf2a is answered from the memo, no plan
    # (formhp_pf2b_prefilter); anything else plans exactly as before. The forced test episodes do not read the memo (their plans are made in _early_force / _maybe_force).
    from flliper.srt import formhp_pf2b_prefilter as _pfm

    rs_nat = S.rates(v100_free=v100 or None)
    # (406) the prefilter memo keys on what it was told; a staged-YaRN stage >= 2 prices other RoPE rows -- such an episode plans without the memo
    sig = _pfm.signature(rs_nat, S, v100_qsa=ep.v100_qsa, requests=int(ep.requests)) if (_pfm.enabled() and int(getattr(ep, "rope_stage", 1) or 1) <= 1) else None
    tok_all = int(sum(int(x) for x in rows))
    if at_pending_floor(tok_all):
        sig = None                      # (430) the memo answers with a stub "pf2a" from two priced plans: at / above the floor the cut is planned
    memo = _pfm.decide(sig, tok_all, ep.prefix0, S.MIN_GAIN) if sig is not None else None
    if memo is not None:
        p = _pfm.stub_plan(S, memo, tok_all, ep.prefix0, rs_nat)
        logger.info("%s", _pfm.line(memo, tok_all))
    else:
        t_pl = time.perf_counter()
        p = S.plan(rows, ep.prefix0, rs=rs_nat, cap_mib=caps or None, v100_qsa=ep.v100_qsa, requests=ep.requests, rope_stage=int(getattr(ep, "rope_stage", 1) or 1), offers=offers or None)   # R1
        _pending_rule(p, tok_all)   # (430) at / above the floor a price does not turn the cut down
        if sig is not None:
            _pfm.note_plan(sig, tok_all, ep.prefix0, p, (time.perf_counter() - t_pl) * 1e3)
        p = _without_v100_when_no_cut(p, ep, rows, S, caps, offers, tok_all)     # (447) never worse than the 5090 + 3080 stages
    # review A1b: the plan WITHOUT a V100 stage is computed here, at the same event (same caps, the V100 stay expert owners), so that the booking -- on the scheduler thread -- can only
    # SWAP to it when a V100 reading is too old, never plan. None = no such plan (the V100 carries no stage anyway, or it does not stage without the V100). It is computed BEFORE the
    # second ask (review R1) so that the reading the booking sees is the one taken after ALL the planning work
    ep.plan_no_v100 = None
    has_v100 = _has_v100_stage(p, S)
    if has_v100:
        t1 = time.perf_counter()
        q = S.plan(rows, ep.prefix0, rs=S.rates(v100_free={c: None for c in S.V100_CARDS}), cap_mib=caps or None, v100_qsa=ep.v100_qsa, requests=ep.requests, rope_stage=int(getattr(ep, "rope_stage", 1) or 1), offers=offers or None)
        _pending_rule(q, tok_all)   # (430) at / above the floor a price does not turn the cut down
        ep.plan_no_v100 = q if (q.verdict == "stages" and not _has_v100_stage(q, S)) else None
        logger.info("%s plan episode: the plan without a V100 stage is %s (computed %.0f ms, for the booking to swap to when a V100 reading is too old)", MARK,
                    "ready" if ep.plan_no_v100 is not None else f"none (verdict {q.verdict})", (time.perf_counter() - t1) * 1e3)
    recut = ""
    # review A1b (recommended) + R1: ONE more ask per V100 at the very END of the planning, after the plan without the V100 stage (at most two per V100 and event, both on this worker):
    # the reading at the booking is then only as old as the gap between the end of the planning and the booking; a V100 that carries a stage and moved by more than the tolerance
    # (or went silent) cuts the plan again on the newer figure, here, not on the scheduler thread.
    # formhp-einecode P1: this second call runs ALWAYS, not only when the first plan has a V100 stage -- without a figure at the start a V100 gets no stage (the planner never plans on a seed),
    # so ``has_v100`` was False exactly when the answer was missing and the answer of the first ask (taken only here) was never read: a V100 never got a stage in the PF2b. Its take of the
    # first ask's answer is the fresh figure; a V100 that had none at the start and has one now cuts the plan again WITH it (the existing re-cut way).
    v100b = _v100_snapshot(_pb.event_readings(), _by_rank)
    stage_cards = [st.card for st in p.stages if st.card in S.V100_CARDS and st.layers > 0] if has_v100 else []
    moved = [c for c in stage_cards if (v100.get(c) is None) != (v100b.get(c) is None) or (v100.get(c) is not None and v100b.get(c) is not None
                                                                                      and abs(v100[c][0] - v100b[c][0]) > V100_RECUT_TOL_MIB)]
    earned = [c for c in sorted(v100b) if v100b.get(c) is not None and v100.get(c) is None and c not in moved]   # P1: the first ask's answer arrived and the first plan had no figure for the card
    if v100b:
        v100 = ep.v100_free = v100b
    P1_STATS["events"] += 1
    if earned:
        P1_STATS["earned"] += 1
    if (moved or earned) and memo is None:
        p_first = p
        recut = ",".join(moved + earned)
        p = S.plan(rows, ep.prefix0, rs=S.rates(v100_free=v100 or None), cap_mib=caps or None, v100_qsa=ep.v100_qsa, requests=ep.requests, rope_stage=int(getattr(ep, "rope_stage", 1) or 1), offers=offers or None)
        _pending_rule(p, tok_all)   # (430) at / above the floor a price does not turn the cut down
        if earned and ep.plan_no_v100 is None and _has_v100_stage(p, S):
            # the booking needs a plan WITHOUT a V100 stage to swap to when the reading is too old at the booking (review A1b). Review of P1: the FIRST plan of this event is that plan
            # (it carried no V100 stage, verdict "stages", and was made at the same event with the same caps) -- taken as it is, no third planning pass (a plan prices every order exactly:
            # ~0.2-0.4 s of the gate worker). Only a first plan that does not qualify is replaced by one made without V100 figures.
            if getattr(p_first, "verdict", "") == "stages" and not _has_v100_stage(p_first, S):
                ep.plan_no_v100 = p_first
                P1_STATS["alt_from_first"] += 1
            else:
                t1 = time.perf_counter()
                q = S.plan(rows, ep.prefix0, rs=S.rates(v100_free={c: None for c in S.V100_CARDS}), cap_mib=caps or None, v100_qsa=ep.v100_qsa, requests=ep.requests, rope_stage=int(getattr(ep, "rope_stage", 1) or 1), offers=offers or None)
                _pending_rule(q, tok_all)   # (430) at / above the floor a price does not turn the cut down
                ep.plan_no_v100 = q if (q.verdict == "stages" and not _has_v100_stage(q, S)) else None
                logger.info("%s plan episode: the re-cut gave a V100 stage; the plan without it is %s (computed %.0f ms)", MARK,
                            "ready" if ep.plan_no_v100 is not None else f"none (verdict {q.verdict})", (time.perf_counter() - t1) * 1e3)
    if early:
        nat = f"{getattr(p, 'verdict', '?')}: {str(getattr(p, 'reason', '') or '-')[:80]}"
        if isinstance(ep.forced, dict):
            ep.forced["natural"] = nat
        logger.info("%s forced #%d: the natural plan, priced after the early publish (%.0f ms after the episode began planning), is %s", FORCE_MARK, int(ep.forced["n"]) if ep.forced else 0,
                    (time.perf_counter() - t0) * 1e3, nat)
    else:
        forced = _maybe_force(ep, rows, p, S, v100=v100, caps=caps, offers=offers)
        if forced is not None:
            p = forced
        else:
            _lb_measured_verdict(p, rows)       # (187) a NATURAL stages verdict reads this boot's measured layer-bound price
            _exec_off_verdict(p)                # (271) FLLIPER_FORMHP_PF2B_EXEC=0 in the running server: today's path
        ep.plan_ms = (time.perf_counter() - t0) * 1e3
        ep.verdict = p.verdict
    # pf2bfix-1110 (C): the planner's own reason on the line (7xc3: five episodes "verdict=pf2a" and the reason -- "no cut fits" under a stale cap -- was nowhere in the log)
    logger.info("%s plan episode: verdict=%s reason=%s v100_qsa=%s plan_ms=%.0f gate_cpu_ms=%.0f prefilter=%s prefix0=%d requests=%d v100_layers=%s no_qsa=%s household_caps=%s tokens=%d stages=%s tok_s=%.0f pf2a_tok_s=%.0f stage_dropped=%s %s", MARK, p.verdict,
                str(getattr(p, "reason", "") or "-")[:240], ep.v100_qsa, ep.plan_ms, (time.thread_time() - t_cpu0) * 1e3, "skipped" if memo is not None else "planned", ep.prefix0, ep.requests, dict(_qsa.v100_attn_layers(p)) or "-",
                dict(getattr(p, "no_qsa", {}) or {}) or "-", {c: round(m) for c, m in sorted(caps.items())} or "-", int(getattr(p, "tokens", 0) or 0),
                "".join(f"{st.card}[{st.l0},{st.l1})" for st in (getattr(p, "stages", None) or ())) or "-", float(getattr(p, "tok_s", 0.0) or 0.0),
                float(getattr(p, "pf2a_tok_s", 0.0) or 0.0), dict(getattr(p, "dropped", {}) or {}) or "-", _plan_text(S, p))   # pf2bplan-1110 + pf2b5k-1110 (chains checked / chosen, owner_src, offer, xfer_ms, host_dense_credit): the price and the cut on the line, the cards left out of the chain named
    logger.info("%s plan episode V100 readings: %s recut=%s p1_earned=%d/%d events (a V100 without a figure at the start that the first ask's answer gave one; this boot) alt_from_first=%d", MARK,
                {c: (None if r is None else f"{r[0]:.0f}MiB/{r[1]}") for c, r in sorted(v100.items())} or "-", recut or "-", P1_STATS["earned"], P1_STATS["events"], P1_STATS["alt_from_first"])
    if p.verdict == "stages" and not early:
        # formhp-pf2b-planreuse-ended-1130 (411): the finished plan object, ALSO when this episode ended while it was planned -- what the next
        # episode of the same signature takes (_reuse_plan). Z1E38 (d575b23af0) 30.11., the first natural stages verdict for a
        # real request (150 651 rows, prefix0=64): the episode of the request's first decision ended inside the 526 ms of its planning,
        # so its ``plan`` was never set; the episode of the next decision 0.1 s later "REUSED the plan of the episode 0.1 s ago (... verdict=
        # stages)" -- verdict and plan_done, no plan object, no planning task. "episode=1 END reason=episode ended in phase plan: the gate's
        # plan was not published at any of the 12 host forward(s) this attempt saw (verdict=stages, plan none, planning 526 ms)": the whole
        # request ran today's path in 40 s against a plan of 26 s ("+28.4 %"). The forced measuring runs never met it (a forced plan is not
        # reused) and their requests begin once (prefix0=0).
        ep.plan_made = p
    if p.verdict == "stages" and not ep.ended and not early:
        ep.plan = p


#: pf5l3g-1114: a stage that
#: does not fit is NOT a reason to end the episode -- the plan is made AGAIN without the card that lacks the room (the planner's own ``cards=`` subset; "Teil-Zuteilung bis 0": zero stage cards left =
#: the 5090's own prefill, the single-card path every other prefill takes). Never the 5090 (it is the host). At most DEGRADE_MAX times per episode.
DEGRADE_MAX = 3


def degrade_plan(ep: Any, drop: Any, why: str, *, sync: bool = False) -> bool:
    """Re-plan ``ep`` without the stage cards in ``drop`` (names): the worker computes the plan of the remaining cards (same inputs as the first plan, no gain threshold for a forced episode), publishes it as
    ``ep.plan`` (stages) or settles ``ep.verdict`` (``pf2a``: the remaining stages are not worth it -- today's path, an economic verdict, never a space refusal). -> True = a degrade is under way. The
    caller ends its attempt; the executor starts a new one when the new plan is ready (``ep.degrade_gen``)."""
    global _POOL
    try:
        if ep is None or getattr(ep, "ended", False):
            return False
        n = int(getattr(ep, "degrades", 0))
        cur = getattr(ep, "plan", None) if getattr(ep, "plan", None) is not None else getattr(ep, "plan_prev", None)
        rows = getattr(ep, "rows", None)
        if n >= DEGRADE_MAX or cur is None or not rows:
            return False
        drop = {str(c) for c in drop}
        # pf5l3h-1114 (review PF5L3g defect 1): a natural plan names a card once PER SEGMENT (3080a / 3080b twice, boot PF5L3e Z.82862) -- ``stage_cards_env`` refuses a duplicate (stages.py:527-528): one name per card
        full = tuple(dict.fromkeys(st.card for st in cur.stages if int(getattr(st, "layers", 1)) > 0))
        keep = tuple(c for c in full if c not in drop)
        if "5090" not in keep or len(keep) == len(full):
            return False       # nothing droppable (the host is never dropped; the cards named are not in the plan)
        ep.degrades = n + 1
        ep.plan_prev, ep.plan, ep.verdict = cur, None, "planning"
        ep.degrade_gen = int(getattr(ep, "degrade_gen", 0)) + 1
        ep.degrade_log = list(getattr(ep, "degrade_log", [])) + [(sorted(drop), str(why))]
        logger.info("%s DEGRADE episode: no stage is rejected for lack of room -- re-planning WITHOUT %s (%s); %d of %d degrade(s) used", MARK, ",".join(sorted(drop)), str(why)[:200], ep.degrades, DEGRADE_MAX)
        if sync:
            _degrade_into(ep, keep, why)
            return True
        with _LOCK:
            if _POOL is None:
                _POOL = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="formhp-pf2b-gate")
        _POOL.submit(_degrade_into, ep, keep, why)
        return True
    except Exception as exc:  # noqa: BLE001 -- the caller refuses as before
        logger.warning("%s DEGRADE raised %s: %s", MARK, type(exc).__name__, str(exc)[:160])
        return False


def _degrade_into(ep: Any, keep: Tuple[str, ...], why: str) -> None:
    import time

    from flliper.srt import formhp_pf2b_book as _pb
    from flliper.srt import formhp_pf2b_stages as S

    t0 = time.perf_counter()
    try:
        forced = bool(getattr(ep, "forced", None))
        v100 = dict(getattr(ep, "v100_free", {}) or {})
        p = S.plan(ep.rows, ep.prefix0, cards=tuple(keep), min_gain=(FORCE_MIN_GAIN if forced else S.MIN_GAIN), rs=S.rates(v100_free=v100 or None), cap_mib=_pb.cover_caps() or None,
                   v100_qsa=ep.v100_qsa, requests=ep.requests, rope_stage=int(getattr(ep, "rope_stage", 1) or 1), offers=_pb.offers() or None)
    except Exception as exc:  # noqa: BLE001 -- no degraded plan: today's path, named
        logger.warning("%s DEGRADE plan raised %s: %s -- the episode runs today's path", MARK, type(exc).__name__, str(exc)[:160])
        ep.verdict = "pf2a"
        return
    ep.plan_no_v100 = None
    try:   # pf5l3h-1114 (review PF5L3g defect 4): the degraded plan keeps its own "without a V100 stage" alternative (formhp_pf2b_book: a failed V100 ask drops the V100 stage, it never ends the episode)
        from flliper.srt.formhp_pf2b_program import is_external as _is_ext   # formhp-pf2b-world-1121

        nov = tuple(c for c in keep if not _is_ext(c))
        if nov != tuple(keep) and getattr(p, "verdict", "") == "stages":
            alt = S.plan(ep.rows, ep.prefix0, cards=nov, min_gain=(FORCE_MIN_GAIN if forced else S.MIN_GAIN), rs=S.rates(v100_free=None), cap_mib=_pb.cover_caps() or None,
                         v100_qsa=ep.v100_qsa, requests=ep.requests, rope_stage=int(getattr(ep, "rope_stage", 1) or 1), offers=_pb.offers() or None)
            ep.plan_no_v100 = alt if getattr(alt, "verdict", "") == "stages" else None
    except Exception as exc:  # noqa: BLE001 -- no alternative: the old behaviour for this part
        logger.warning("%s DEGRADE plan without a V100 stage raised %s: %s", MARK, type(exc).__name__, str(exc)[:160])
    ep.plan_ms = (time.perf_counter() - t0) * 1e3
    ep.verdict = getattr(p, "verdict", "pf2a")
    logger.info("%s DEGRADE episode: the plan without the lacking card(s) is %s (%s) stages=%s tok_s=%.0f pf2a_tok_s=%.0f, %.0f ms", MARK, ep.verdict, str(getattr(p, "reason", "") or "-")[:100],
                "".join(f"{st.card}[{st.l0},{st.l1})" for st in (getattr(p, "stages", None) or ())) or "-", float(getattr(p, "tok_s", 0.0) or 0.0), float(getattr(p, "pf2a_tok_s", 0.0) or 0.0), ep.plan_ms)
    if ep.verdict == "stages" and not ep.ended:
        ep.plan = p        # LAST: ``ready``


def use_plan_without_v100(ep: Any, stale: Dict[str, float], limit_ms: float, failed: Optional[Dict[str, str]] = None, graph_missing: Optional[Dict[str, str]] = None) -> bool:
    """formhp-v100vramask-1110 (review A1b): a V100 stage's planning-event reading is older than the limit at the booking -> ONLY the V100 stage of this episode drops out, named: the
    episode takes the plan WITHOUT a V100 stage that the gate worker computed at the same event (``ep.plan_no_v100``) -- an O(1) swap on the scheduler thread, nothing is planned or asked
    there -- and the 5090 / 3080 stages are booked with it. Once per episode. -> True = swapped; False = there is no such plan (the caller refuses by name: today's path)."""
    if getattr(ep, "v100_dropped", None):
        return False
    ep.v100_dropped = dict(stale)
    alt = getattr(ep, "plan_no_v100", None)
    if graph_missing:   # pf5l3d-1113 (K14): a V100 stage that reports no graph measurement (its boot capture was refused / never ran) -- not a reading problem
        logger.info("%s episode: the V100 stage(s) %s report no graph measurement (%s): dropped; %s", MARK, ",".join(sorted(graph_missing)),
                    "; ".join(f"{c}: {w}" for c, w in sorted(graph_missing.items())),
                    "the episode goes on with the other stages (the gate's plan without a V100 stage)" if alt is not None else "there is no plan without a V100 stage: today's path")
        if alt is None:
            return False
        ep.plan = alt
        return True
    if failed:   # formhp-pf2bfresh-1113: the booking's own fresh ask failed (formhp_pf2b_book.fresh_v100_at_booking named the peer and the wait): there IS no fresh reading for these cards
        logger.info("%s episode: the booking's fresh V100 ask failed (%s): the V100 STAGE of this episode is dropped (%s); %s", MARK,
                    ",".join(f"{c}: {w}" for c, w in sorted(failed.items())), ",".join(sorted(stale)),
                    "the episode goes on with the other stages (the gate's plan without a V100 stage)" if alt is not None else "there is no plan without a V100 stage: today's path")
        if alt is None:
            return False
        ep.plan = alt
        return True
    logger.info("%s episode: the V100 reading is %s ms old at the booking (limit %.0f ms): the V100 STAGE of this episode is dropped (%s); %s", MARK,
                ",".join(f"{c}={a:.0f}" for c, a in sorted(stale.items())), float(limit_ms), ",".join(sorted(stale)),
                "the episode goes on with the other stages (the gate's plan without a V100 stage)" if alt is not None else "there is no plan without a V100 stage: today's path")
    if alt is None:
        return False
    ep.plan = alt
    return True


PF5L3E_ENV = "FLLIPER_FORMHP_PF2B_PF5L3E"
_P3E: List[Optional[bool]] = [None]


def pf5l3e_on() -> bool:
    """z1-basis17-1114: ``FLLIPER_FORMHP_PF2B_PF5L3E`` (default ON): the three parts of a61b77e161 (PF5L3e) as ONE switch -- A the per-episode state-capacity refusal lifted (formhp_pf2b_exec ``_region_plan``),
    B the late rows booking for natural stage episodes (:func:`rows_decision_open` / :func:`rows_book_late`), D the plan reuse (:func:`_reuse_plan`). 0 = the stage before a61b77e161 for those three (a boot can bisect the commit
    against the round times); everything built on top of it (PF5L3f ff.) then simply finds no late booking and no reused plan. Read ONCE (round-path callers)."""
    v = _P3E[0]
    if v is None:
        v = _P3E[0] = str(os.environ.get(PF5L3E_ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")
    return bool(v)


ROWS_BOOK_MIB_ENV = "FLLIPER_FORMHP_PF2B_ROWS_BOOK_MIB"
ROWS_BOOK_MIB_DEFAULT = 4096
_ROWS_ID = [0]
_WARM_SAID = [False]


def early_slot_next(rest_rows: int) -> bool:
    """pf5l3b-1113 (review (b)): will THIS episode take a forced slot on the early path (``_early_force``)? Its conditions, read at the booking (scheduler thread): the early path on,
    a forced slot left, the rest long enough (``FORCE_MIN_TOKENS``), the episode's number within ``FORCE_THREE_FIRST`` (the early plan is the three-card plan), and no V100 card named by
    ``FORCE_CARDS`` (an early plan needs none). Only then is a rows booking certain to belong to a forced test episode: ``_maybe_force`` (the natural verdict was not stages) is decided on the gate
    worker AFTER the booking and is not covered -- a natural episode never books. A booking whose plan then turns out not forced is released by :func:`rows_sweep`."""
    if not force_early_on() or force_left() <= 0 or int(rest_rows) < force_min_tokens():
        return False
    with _LOCK:
        n_next = int(_FORCE["n"]) + 1
    if n_next > force_three_first():
        return False
    raw = str(os.environ.get(FORCE_CARDS_ENV, "") or "").strip()
    if raw:
        try:
            from flliper.srt import formhp_pf2b_stages as _S

            if any(x.strip().lower() in _S.V100_CARDS for x in raw.split(",") if x.strip()):
                return False
        except Exception:  # noqa: BLE001 -- unknown card names: no booking
            return False
    return True


def _book_rows(ep: Any, mib: float, why: str, kind: str) -> None:
    """pf5l3e-1113: ONE booking path for the early (begin, forced slot) and the late (stages plan published) rows booking; ``ep.rows_kind`` says which. The result is NAMED either way."""
    try:
        from flliper.srt import formhp_vram_haus as _vh2

        _ROWS_ID[0] += 1
        ep.rows_episode = _ROWS_ID[0]
        ep.rows_kind = kind
        ep.rows_booked = _vh2.BOSS.pf2b_rows_book(ep.rows_episode, mib, why=why)
        queued = bool(_vh2.BOSS.pf2b_rows_wanted(int(ep.rows_episode)))
        if (ep.rows_booked and ep.rows_booked[0]) or queued:   # a QUEUED want (pf5l3f) is listed too: the sweep drops it with the episode
            with _LOCK:
                _ROWS_LIVE[int(ep.rows_episode)] = ep
        if not (ep.rows_booked and ep.rows_booked[0]) and not queued:
            logger.info("%s ROWS-BOOK %s episode=%s NOT booked by the household: %s", MARK, kind, ep.rows_episode, (ep.rows_booked or (False, "?"))[1])
    except Exception as exc:  # noqa: BLE001
        ep.rows_booked = (False, f"{type(exc).__name__}: {exc}")
        logger.warning("%s ROWS-BOOK %s booking raised %s: %s", MARK, kind, type(exc).__name__, str(exc)[:160])


def rows_book_why_not(rest_rows: int) -> str:
    """pf5l3e-1113: why :func:`rows_book_mib` gave 0 (a named reason, read-only)."""
    try:
        from flliper.srt import formhp_vram_haus as _vh

        if not _vh.rows_book_on():
            return "the switch FLLIPER_FORMHP_PF2B_ROWS_BOOK is off"
        if not force_early_on():
            return "FLLIPER_FORMHP_PF2B_FORCE_EARLY is off (no early forced slot)"
        if force_left() <= 0:
            return "no forced slot left"
        if int(rest_rows) < force_min_tokens():
            return f"the rest {int(rest_rows)} is below the forced minimum {force_min_tokens()}"
        with _LOCK:
            n_next = int(_FORCE["n"]) + 1
        if n_next > force_three_first():
            return f"this is not one of the first {force_three_first()} forced episodes (forced #{n_next}): booked late if its plan is stages"
        other = rows_booking_standing()
        if other:
            return f"the rows of episode {other} are still booked"
        return "the early-slot condition is not met (FORCE_CARDS names a V100)"
    except Exception as exc:  # noqa: BLE001
        return f"unreadable ({type(exc).__name__})"


def _plan_needs_swap(plan: Any) -> bool:
    """A plan with a 3080 stage (TP rank 1 / 2) needs the place swap -- and so mapped 5090 rows. A 5090-only / V100-only plan does not."""
    try:
        from flliper.srt.formhp_pf2b_program import RANKS as _R

        return any(int(_R[s.card]) in (1, 2) and int(getattr(s, "layers", 1)) > 0 for s in getattr(plan, "stages", ()))
    except Exception:  # noqa: BLE001
        return False


ROUNDPATH_NOOP_ENV = "FLLIPER_FORMHP_PF2B_ROUNDPATH_NOOP"
_RTP: List[Optional[bool]] = [None]


def roundpath_noop_on() -> bool:
    """z1-basis17-1114 (Verwalter -357: a61b77e161 puts PF2b calls on paths that run EVERY round: ``round_tick -> handback_tick -> ChunkFit.room -> _pf2b_haus_episode`` (chunk_fit.py, ``rows_book_late``),
    the executor's per-forward ``rows_sweep`` (formhp_pf2b_exec.py ``_on_forward``) and the late-booking wait check of ``advance``): ``FLLIPER_FORMHP_PF2B_ROUNDPATH_NOOP`` (default ON) makes each of
    them a plain no-op while there is nothing for it to do (no open episode with an armed, untried late booking / no live rows booking). 0 = exactly the a61b77e161 behaviour (every call made) -- the switch exists so a boot
    can bisect a61b77e161 against the round times. Read ONCE (a per-round env read would be a round-path cost of its own); ``reset_for_tests`` clears it."""
    v = _RTP[0]
    if v is None:
        v = _RTP[0] = str(os.environ.get(ROUNDPATH_NOOP_ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")
    return bool(v)


def rows_late_pending(ep: Any) -> bool:
    """z1-basis17-1114: can :func:`rows_book_late` / :func:`rows_decision_open` do anything for ``ep`` at all? Attribute reads only (no import, no env, no household call): an open episode with a published plan whose late
    rows booking is armed, not tried and not booked yet."""
    return (ep is not None and not getattr(ep, "ended", False) and getattr(ep, "plan", None) is not None and bool(getattr(ep, "rows_late_armed", False))
            and not getattr(ep, "rows_late_tried", False) and getattr(ep, "rows_episode", None) is None)


def rows_decision_open(ep: Any) -> bool:
    """pf5l3e-1113: True while a PUBLISHED stages plan that needs the place swap still waits for its rows decision (late booking not tried yet): the executor does not book the episode before it."""
    try:
        from flliper.srt import formhp_vram_haus as _vh

        if not pf5l3e_on():
            return False
        if ep is None or getattr(ep, "ended", False) or getattr(ep, "plan", None) is None or not _vh.rows_book_on() or not getattr(ep, "rows_late_armed", False):
            return False
        if getattr(ep, "exec_decided", False) or getattr(ep, "booking", None) is not None:
            return False   # pf5l3f-1114 (review R2): the executor has booked (or refused) this episode already -- a late rows booking would map up to ROWS_BOOK_MIB for nothing
        if getattr(ep, "rows_episode", None) is not None or getattr(ep, "rows_late_tried", False):
            return False
        return _plan_needs_swap(ep.plan)
    except Exception:  # noqa: BLE001
        return False


def rows_book_late(ep: Any) -> bool:
    """pf5l3e-1113 (the stage episodes that matter -- boot 6db857a49d episodes 8 / 10: +43.5 % / +29.8 % -- are NATURAL ones; only the first FORCE_THREE_FIRST episodes booked rows, so every natural stage
    episode met the 5090's 27-29 mapped free rows against a need of >= 1240 and died at the place swap). Called at EVERY room decision (formhp_chunk_fit._pf2b_haus_episode, before the lend): the
    first decision after the episode's stages plan is published books the rows -- once (``ep.rows_late_tried``) -- through the same household path as the early booking (one booking at a time, the surplus
    guards, soft at runtime). -> True = booked now. An episode whose plan is pf2a never books (nothing was guessed, nothing to release)."""
    try:
        if not rows_decision_open(ep):
            return False
        ep.rows_late_tried = True
        other = rows_booking_standing()
        if other:
            logger.info("%s ROWS-BOOK late episode: not booked -- the rows of episode %s are still booked (one booking at a time)", MARK, other)
            return False
        mib = max(0.0, float(os.environ.get(ROWS_BOOK_MIB_ENV, "") or ROWS_BOOK_MIB_DEFAULT))
        if mib <= 0.0:
            return False
        _book_rows(ep, mib, f"stage episode (plan stages), {int(getattr(ep, 'rest_rows', 0))} rows", "late")
        return bool(ep.rows_booked and ep.rows_booked[0])
    except Exception as exc:  # noqa: BLE001 -- the room decision never breaks
        logger.warning("%s ROWS-BOOK late raised %s: %s", MARK, type(exc).__name__, str(exc)[:160])
        return False


def rows_booking_standing() -> str:
    """pf5l3c-1113: the id(s) of the rows booking(s) that still stand (the gate's list and the household's), '' = none."""
    ids = set(str(k) for k in _ROWS_LIVE)
    try:
        from flliper.srt import formhp_vram_haus as _vh

        ids |= set(str(k) for k in _vh.BOSS._pf2b_rows) | set(str(k) for k in getattr(_vh.BOSS, "_pf2b_want", {}))
    except Exception:  # noqa: BLE001
        pass
    return ",".join(sorted(ids))


def rows_book_mib(rest_rows: int) -> float:
    """formhp-pf5l2-1113: MiB of 5090 rows a FORCED stage episode books above the plan (0 = none): only while the episode will take an early forced slot (:func:`early_slot_next`: slot left, the rest long
    enough for one (``FORCE_MIN_TOKENS``), within ``FORCE_THREE_FIRST``), the switch ``FLLIPER_FORMHP_PF2B_ROWS_BOOK`` on. A natural episode never books (production prefill is untouched). The
    size: ``FLLIPER_FORMHP_PF2B_ROWS_BOOK_MIB`` (default 4096 = the dense need of the first forced episodes, ~1430 rows of ~2.64 MiB); the household cuts it to what its guards allow."""
    try:
        from flliper.srt import formhp_vram_haus as _vh

        if not _vh.rows_book_on() or not early_slot_next(rest_rows):
            return 0.0
        other = rows_booking_standing()
        if other:   # pf5l3c-1113 (B1): ONE booking at a time -- the release of the old one (the ceiling goes down by ITS levels, ``ex._pf2b_rows`` is one slot) would cut under the new one's experts
            logger.info("%s ROWS-BOOK not booked for this episode: the rows of episode %s are still booked (their place swap has not written its experts back yet) -- this one runs without booked rows (named, "
                        "its place swap refuses by name if the mapped rows do not suffice)", MARK, other)
            return 0.0
        return max(0.0, float(os.environ.get(ROWS_BOOK_MIB_ENV, "") or ROWS_BOOK_MIB_DEFAULT))
    except Exception:  # noqa: BLE001 -- no booking: the swap takes what is mapped
        return 0.0


def episode_begin(rest_rows: int, prefix0: Optional[int] = None, *, pass_rows: int = 13440, sync: bool = False, v100_qsa: object = _QSA_UNSET,
                  requests: Optional[int] = None) -> Optional[Episode]:
    """The scheduler's hook at the start of a long-rest episode (scheduler thread, an event): inactive -> None at once (a dict read); active ->
    an :class:`Episode` whose plan arrives from the gate's worker thread (the scheduler thread never plans). ``sync`` for tests.

    formhp-pf2b-qsarunner-1109 R1: ``prefix0`` / ``v100_qsa`` / ``requests`` default to the scheduler's facts of this pass (formhp_pf2b_qsa:
    the largest cached prefix, X = every request known text, the request count); explicit arguments win. X False / None never rejects the episode --
    the planner then puts no QSA layer on a V100 (named)."""
    global _POOL
    if not switch_on():
        return None
    st = _STATE["state"]
    if st is None:
        ensure_selftest()
        return None
    if not st.active:
        return None
    n = max(1, int(rest_rows))
    rows = [pass_rows] * (n // pass_rows) + ([n % pass_rows] if n % pass_rows else [])
    from flliper.srt import formhp_pf2b_qsa as _qsa

    f = _qsa.begin_episode(prefix0=_qsa._UNSET if prefix0 is None else prefix0, v100_qsa=v100_qsa if v100_qsa is not _QSA_UNSET else _qsa._UNSET,
                           requests=_qsa._UNSET if requests is None else requests)
    try:   # pf2bfix2-1110 (N2): THE planning event on the scheduler thread -- the 3080 households' room ceilings are read from the mirror HERE (only here and at a booking)
        from flliper.srt import formhp_vram_haus as _vh

        _vh.mark_planning_event()
    except Exception as exc:  # noqa: BLE001 -- the ceilings stand as the last event set them
        logger.warning("%s planning event: ceilings not refreshed: %s: %s", MARK, type(exc).__name__, str(exc)[:120])
    if getattr(f, "warm", False):
        # pf5l3m5-1114 (PF5L3m4 boot 90f15d48f2, D log ..._154254.D.log): forced #1 / #2 (Z.10168 / 10307, 14336 / 12992 tokens) were episodes of the boot WARM-UP requests (rid ``formhp-cxxwarm-rec-*``,
        # Z.8992 ff.; the warm phases were over, Z.19614): the executor never starts an attempt on them (Z.10309 "WARM-UP forward ... no PF2b attempt starts"), but the gate had taken a forced slot,
        # queued a 4096 MiB rows want (Z.10115 / 10294: the pass start capped the lend by it) and planned -- two of the three three-card slots burned before READY. A warm-up episode is no PF2b episode.
        if not _WARM_SAID[0]:
            _WARM_SAID[0] = True
            logger.info("%s episode begin (%d rows): a boot WARM-UP request is in the pass (rid prefix formhp-cxxwarm-): no PF2b episode -- no forced slot, no rows booking, no plan (the executor never runs one on it)", MARK, n)
        return None
    ep = Episode(n, f.prefix0, v100_qsa=f.text_only, qsa_why=f.why, requests=f.requests)
    #: (406) the staged-YaRN stage of the episode's request(s) (formhp_pf2b_qsa facts): the planner prices the stage cards' RoPE reserve and the
    #: V100's QSA by it; part of the plan key (a plan of another stage is no plan for this episode)
    ep.rope_stage = max(1, int(getattr(f, "rope_stage", 1) or 1))
    ep.plan_key = (n, int(f.prefix0), int(f.requests), None if f.text_only is None else bool(f.text_only), ep.rope_stage)
    reused = _reuse_plan(ep)
    mib = rows_book_mib(n)
    if mib > 0.0:   # formhp-pf5l2-1113: a forced test episode books its rows in THIS room decision, before the lend (the household's guards decide; a refusal is named and the episode runs today's path)
        _book_rows(ep, mib, f"forced stage episode, {n} rows", "early")
    else:
        # pf5l3e-1113 (boot 6db857a49d: NOT ONE ROWS-BOOK line in 10 episodes -- silent): every episode says what became of its rows booking at the begin; a natural stage episode books LATE
        # (:func:`rows_book_late`, at the first room decision after its stages plan is published)
        logger.info("%s ROWS-BOOK episode begin (%d rows): not booked at the begin -- %s", MARK, n, rows_book_why_not(n))
        try:
            from flliper.srt import formhp_vram_haus as _vh3

            ep.rows_late_armed = bool(_vh3.rows_book_on())   # only an episode the gate began arms the late booking (a stand-in episode of a test never waits for it)
        except Exception:  # noqa: BLE001
            ep.rows_late_armed = False
    if reused:
        return ep
    if sync:
        _plan_into_done(ep, rows)
        return ep
    with _LOCK:
        if _POOL is None:
            _POOL = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="formhp-pf2b-gate")
    _POOL.submit(_plan_into_done, ep, rows)
    return ep


#: pf5l3e-1113 (the bote's finding on boot 6db857a49d: -17 % prefill at chunks >= 12288 tokens beside 22 PF2b episodes in 12 min): the gate worker's exact plan is Python CPU that holds the GIL against the
#: prefill's collect (see _plan_into: "1.3-3.3 s of Python CPU per episode"). 44 plan lines in that boot cost 10 002 ms of gate CPU; 14 of them re-planned a request signature (tokens, prefix0, requests)
#: that an episode 0-2 s earlier had planned with the same result (D log: tokens=89758 prefix0=0 requests=1 / :44 / :44; 2395 ms of the CPU). The episode of a decision that follows
#: within PLAN_REUSE_S of a finished, unforced plan of the SAME signature takes that plan at once: no worker task, no CPU, the plan is READY at the first forward.
PLAN_REUSE_S_ENV = "FLLIPER_FORMHP_PF2B_PLAN_REUSE_S"
PLAN_REUSE_S_DEFAULT = 5.0
_LAST_PLAN: Dict[str, Any] = {"key": None, "t": 0.0, "ep": None}


def plan_reuse_s() -> float:
    try:
        return max(0.0, float(os.environ.get(PLAN_REUSE_S_ENV, "") or PLAN_REUSE_S_DEFAULT))
    except ValueError:
        return PLAN_REUSE_S_DEFAULT


def _reuse_plan(ep: "Episode") -> bool:
    """True = ``ep`` took the plan of the previous episode of the same signature (see above). Never an episode that took a forced slot (the slot accounting is its own), never a plan that was not finished."""
    try:
        import time as _t

        if not pf5l3e_on():
            return False
        win = plan_reuse_s()
        with _LOCK:
            prev, key, t0 = _LAST_PLAN["ep"], _LAST_PLAN["key"], float(_LAST_PLAN["t"])
        if win <= 0.0 or prev is None or key != getattr(ep, "plan_key", None) or (_t.monotonic() - t0) > win:
            return False
        if getattr(prev, "degrades", 0) or not getattr(prev, "plan_done", False) or getattr(prev, "forced", None) or getattr(prev, "force_slot_taken", None) is not None or prev.verdict not in ("pf2a", "stages"):
            return False
        # (411) a stages verdict is reused only WITH its plan object: the previous episode's published plan, or -- it ended while it was planned --
        # the plan its planning made. Neither: this episode plans itself (a verdict without a plan waits for a plan nobody makes).
        src = getattr(prev, "plan", None)
        from_ended = False
        if src is None:
            src, from_ended = getattr(prev, "plan_made", None), True
        if prev.verdict == "stages" and src is None:
            PLAN_REUSE_STATS["no_plan"] = PLAN_REUSE_STATS.get("no_plan", 0) + 1
            logger.info("%s plan episode: NOT reused -- the episode %.1f s ago has the verdict stages and no plan object (it ended before one was published): this episode plans itself (411)",
                        MARK, _t.monotonic() - t0)
            return False
        ep.plan_no_v100, ep.v100_free, ep.plan_ms, ep.verdict = getattr(prev, "plan_no_v100", None), dict(getattr(prev, "v100_free", {}) or {}), float(prev.plan_ms), prev.verdict
        ep.plan_done, ep.plan_reused = True, True
        if prev.verdict == "stages":
            ep.plan_made = src
            ep.plan = src                # LAST: ``ready`` = plan is not None and not ended
        logger.info("%s plan episode: REUSED the plan of the episode %.1f s ago (same signature tokens=%d prefix0=%d requests=%d, verdict=%s%s): no planning task, ~%.0f ms of gate-thread CPU saved", MARK,
                    _t.monotonic() - t0, ep.plan_key[0], ep.plan_key[1], ep.plan_key[2], prev.verdict,
                    "; that episode had ended while it was planned -- the plan its planning made is taken (411)" if (from_ended and prev.verdict == "stages") else "",
                    float(getattr(prev, "gate_cpu_ms", 0.0) or prev.plan_ms))
        PLAN_REUSE_STATS["reused"] += 1
        return True
    except Exception:  # noqa: BLE001 -- the gate plans as before
        return False


PLAN_REUSE_STATS: Dict[str, int] = {"reused": 0}
LB_GATE_STATS: Dict[str, int] = {"asked": 0, "today": 0, "stages": 0}


def _lb_measured_verdict(p: Any, rows: Any) -> str:
    """formhp-pf2b-lbgate-1125 (187): a NATURAL plan whose verdict is "stages" while the layer-bound form runs is checked against this boot's
    MEASURED layer-bound episodes (formhp_pf2b_lbprice.plan_verdict; today's rate = the faster reading, formhp_pf2b_gain.today_rate_high).
    Measured slower than today's path (below MIN_GAIN): the verdict becomes "pf2a" with the measured reason -- the request runs today's
    path. Nothing measured yet / the switch off / a forced plan: the planner's verdict stands. -> the verdict it leaves. Never raises.

    The planner prices the multi-sender form: Z1C86 boot a "planned_tok_s=11425 pf2a_tok_s_predicted=7792 ... natural=stages: gain +42.4 %"
    for 72 064 tokens that ran 21.3-23.4 s as an episode against 17.9-19.0 s today's way; the measured line of the same boot puts the
    break-even at ~103 000 tokens."""
    try:
        if str(getattr(p, "verdict", "")) != "stages":
            return str(getattr(p, "verdict", ""))
        from flliper.srt import formhp_pf2b_gain as _g
        from flliper.srt import formhp_pf2b_lbpool as _lbp
        from flliper.srt import formhp_pf2b_lbprice as _lbpr

        if not _lbp.on():
            return "stages"
        v = _lbpr.plan_verdict(int(sum(int(x) for x in rows)), float(_g.today_rate_high(_lbpr.GATE_FIRST_PASS_ROWS)))
        if v is None:
            return "stages"
        LB_GATE_STATS["asked"] += 1
        LB_GATE_STATS[v["verdict"]] += 1
        if v["verdict"] == "today" and at_pending_floor(int(sum(int(x) for x in rows))):
            # (430) at / above the floor the measured price is NAMED, the verdict stays (see PENDING_RULE_STATS)
            PENDING_RULE_STATS["measured"] += 1
            p.reason = (f">= {min_pending_tokens()} pending tokens: the threshold decides, not the price; named only: "
                        f"{str(v['text'])[:150]}")
        elif v["verdict"] == "today":
            p.verdict, p.reason = "pf2a", f"{v['text']}; the planner's own: {str(getattr(p, 'reason', '') or '-')[:80]}"
        else:
            p.reason = f"{str(getattr(p, 'reason', '') or '-')[:80]}; {v['text']}"
        return str(p.verdict)
    except Exception:  # noqa: BLE001 -- the planner's verdict stands
        return str(getattr(p, "verdict", ""))


def _plan_into_done(ep: Episode, rows: list) -> None:
    """``_plan_into`` and then ``ep.plan_done`` (also when the planning raised): the rows sweep reads it -- a booked episode whose planning finished without a forced slot gives its rows back."""
    try:
        _plan_into(ep, rows)
    finally:
        ep.plan_done = True
        try:   # formhp-pf2b-lbprice-1124 (134b): the measured price of this rest beside the planner's verdict (a shadow line; the verdict stands)
            from flliper.srt import formhp_pf2b_lbpool as _lbp
            from flliper.srt import formhp_pf2b_lbprice as _lbpr

            if _lbp.on():
                _lbpr.plan_shadow(int(sum(int(x) for x in rows)), forced=(getattr(ep, "forced", None) or {}).get("n"))
        except Exception:  # noqa: BLE001 -- an instrument
            pass
        try:   # pf5l3e-1113: this episode's finished plan is what the next decision's episode of the same signature may take
            import time as _t

            if getattr(ep, "plan_key", None) is not None and ep.verdict in ("pf2a", "stages") and not getattr(ep, "forced", None):
                with _LOCK:
                    _LAST_PLAN.update(key=ep.plan_key, t=_t.monotonic(), ep=ep)
        except Exception:  # noqa: BLE001
            pass


_ROWS_LIVE: Dict[int, Any] = {}   # rows episode id -> Episode of a booking that is still held (pf5l3b-1113)


def rows_release(ep: Optional[object], *, force: bool = False) -> bool:
    """formhp-pf5l2-1113: the episode's rows go back (idempotent): the fill hold goes, the ceiling comes down. Never raises. -> True when the rows went back now.

    pf5l3b-1113 (review, blocker): NOT while the episode's place swap still has experts on the booked rows. ``shrink_ceiling`` -> ``grow(..., 'surplus-give')`` unmaps exactly the rows
    above the lowered ceiling (kv_elastic:5404-5411) = the rows that hold the swap's moved 3080 experts until it has written them back (formhp_pf2b_xfer.py:21-22 ``WRITE moved experts 5090 rows ->
    original slots ... release the 5090 rows``): Xid or wrong weights. The swap object is on the episode (``ep.rows_swap``, set by the executor when it built one); while its state is not ``idle`` the
    release is DEFERRED (``ep.rows_release_due``) and the swap's own return callback (``on_returned``, fired in ``PlaceSwap.step`` after ``release_host_rows``) calls this with ``force=True``.
    No swap (never built, the booking refused the build): nothing sits on the rows, the release is immediate."""
    rid = getattr(ep, "rows_episode", None)
    if rid is None:
        return False
    if not force:
        sw = getattr(ep, "rows_swap", None)
        if sw is not None and getattr(sw, "state", "idle") != "idle":
            if not getattr(ep, "rows_release_due", False):
                ep.rows_release_due = True
                ep.rows_defer_t = time.monotonic()
            return False
    why = "gate episode end"
    t_def = getattr(ep, "rows_defer_t", None)
    if t_def is not None:   # pf5l3c-1113 (review risk R2): a release that came AFTER the episode's end (the swap returned at a later boundary, possibly inside a decode) is told apart and its delay measured
        why = f"DELAYED {1e3 * (time.monotonic() - float(t_def)):.0f} ms after the episode end (the swap returned its host rows at a later boundary)"
    try:
        from flliper.srt import formhp_vram_haus as _vh

        _vh.BOSS.pf2b_rows_release(int(rid), why)
    except Exception:  # noqa: BLE001
        pass
    with _LOCK:
        _ROWS_LIVE.pop(int(rid), None)
    return True


def rows_sweep(current: Optional[object] = None) -> int:
    """pf5l3b-1113 (review (c)): the executor's per-forward event. A booking whose episode is NOT the live one (the request was aborted / the room decision never ended it) or whose planning finished without
    a forced slot (the booking was a guess, :func:`early_slot_next`) goes back -- through :func:`rows_release`, so a swap that still holds experts on the rows defers it. -> bookings released now.
    One dict read while nothing is booked."""
    if not _ROWS_LIVE:
        return 0
    n = 0
    with _LOCK:
        live = list(_ROWS_LIVE.values())
    for ep in live:
        stale = ep is not current or bool(getattr(ep, "ended", False))
        unforced = bool(getattr(ep, "plan_done", False)) and getattr(ep, "plan", None) is None and not getattr(ep, "forced", None)   # a guess that turned out pf2a (a published stages plan keeps its rows)
        if (stale or unforced) and rows_release(ep):
            n += 1
    return n


def episode_end(ep: Optional[object]) -> None:
    """The episode's end (household mode: the prefill is done; LONGREST mode: _longrest_end) -- the booking returns (formhp_pf2b_book.end)
    when the runner booked one; an inactive gate never began one."""
    if ep is not None and hasattr(ep, "ended"):
        ep.ended = True
    rows_release(ep)
    deferred = False
    try:   # PF2b regions per episode: the executor's attempt closes NOW (END out, regions freed, leases back) -- not at the next host forward
        import sys as _sys

        _ex = _sys.modules.get("flliper.srt.formhp_pf2b_exec")
        if _ex is not None and ep is not None:
            deferred = bool(_ex.episode_ended(ep))
    except Exception:  # noqa: BLE001 -- the gate's own end goes on
        deferred = False
    if deferred:
        ep.pf2b_deferred = True     # the END could not go out yet: the executor returns the booking once it did (formhp_pf2b_exec.tick)
    b = getattr(ep, "booking", None)
    if b is not None and not deferred:
        from flliper.srt import formhp_pf2b_book as _pb

        _pb.end(b, cascade=getattr(ep, "cascade", None))
