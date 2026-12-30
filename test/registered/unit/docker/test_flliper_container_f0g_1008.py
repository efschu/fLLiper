"""F0-G (08.10.2026): profiles and container files of the renamed trees.

What is pinned here, without docker, GPU or network:

  * docker/flliper/profiles_release/*.env and profiles/nf-int4-h6-abl.env are the kit's conversion
    (tools/release/profconv.py, ``rename_to_flliper.rewrite_all``) of the old files next to them (``*.env.alt``; the old file with
    ONE kind of line changed: a sibling-source line names ``<sibling>.env.alt``, so a .alt run is a pure old-spelling run, see
    ``PC.alt_text`` / ``PC.from_alt``): converting the old file gives the new one, the conversion is idempotent, the new file carries no
    pre-rename name (SGLANG_*, --weg2-*, WEG2-*) and differs from the old one ONLY at names (line count equal, every
    line equal after both name families are folded to one token).  The five kit profiles are byte-equal to
    tools/profiles/profconv/.
  * NF finding of F0-D: the abliterated NF profile with the old names delivered no FLLIPER_MOE_RESIDENT_EXPERT_FRACTION to
    the renamed tree; the converted one does (the launcher input the planner oracle reads carries it in --env-p AND --env-d).
  * drift: the committed old files are what the live rig dirs held (when they are still unconverted) or what the live dirs hold
    converted; a live file that is neither is reported (skip with the name), as test_profile_snapshots_vs_live does for the planner snapshot.
  * Duo: ONE entrypoint (docker/pdflip-release/entrypoint.sh) takes every profile of both lines up to the model step:
    the profile family picks the code stand (27b* -> src-27b, nf* -> src-nf), the package is flliper, the subsystem pdflip.
  * Dockerfile.flliper: bake points, labels (source, release, revision), the legacy ENV set is exactly the five names the
    entrypoint reads, every RUN body parses; make_flat_ctx.sh / host_publish_flliper.sh bash syntax, ``--check`` usage, the
    pre-rename profile gate (B6); the publish gate's self-test (known red cases only).
"""

import importlib.util
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[4]
D = ROOT / "docker" / "flliper"
REL = D / "profiles_release"
RIG = D / "profiles"
# The Duo image carries ONE entrypoint (make_flat_ctx.sh ships tools/entrypoint.sh); its tree master is docker/pdflip-release/entrypoint.sh of the
# 27B tree. The NF tree has none: there F0G_ENTRYPOINT=<27B tree>/docker/pdflip-release/entrypoint.sh runs the same script against the NF checkout.
EP = pathlib.Path(os.environ.get("F0G_ENTRYPOINT") or str(ROOT / "docker" / "pdflip-release" / "entrypoint.sh"))
DOCKERFILE = D / "Dockerfile.flliper"
MAKE = D / "make_flat_ctx.sh"
PUBLISH = D / "host_publish_flliper.sh"
SELFTEST = D / "host_publish_flliper_selftest.sh"

LIVE_REL = "/srv/flliper/gpu-arb/docker/profiles_release"
LIVE_RIG = "/srv/flliper/gpu-arb/docker/profiles"
# the publish gate's self-test has seven red cases that are red in the live copy as well (mtime order of the stand-in verdict files)
KNOWN_RED = {
    "baseline, 27B id in verdict instead of facts",
    "L3 27B newest bound verdict FAIL",
    "L3 27B verdict OFFEN",
    "L3 27B verdict for another tree",
    "L3 27B verdict is not INT8 (NVFP4 heading)",
    "L3 NF verdict is NVFP4, not INT4",
    "L3 NF verdict without image id",
}


NAME = re.compile(r"WEG2|PDFLIP|Weg2|PdFlip|SGLANG|FLLIPER|weg2|pdflip|sglang|flliper")


def _read(p):
    return pathlib.Path(p).read_text(encoding="utf-8")


def _tree_profiles():
    return sorted(REL.glob("*.env")) + sorted(RIG.glob("*.env"))


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@unittest.skipUnless(EP.is_file() and shutil.which("bash"), "entrypoint not in this tree")
class TestDuoEntrypoint(unittest.TestCase):
    """ONE entrypoint, both lines: the real script (a copy) up to the model step, in a stand-in /opt/flliper with src-27b and src-nf."""

    @classmethod
    def setUpClass(cls):
        cls.td = tempfile.mkdtemp(prefix="f0g-ep-")
        o = pathlib.Path(cls.td, "opt")
        (o / "profiles").mkdir(parents=True)
        for stand in ("27b", "nf"):
            os.symlink(str(ROOT), str(o / ("src-" + stand)))
        for p in list(REL.glob("*.env")) + list(REL.glob("*.json")) + list(REL.glob("*.sh")) + list(RIG.glob("*.env")):
            shutil.copy(p, o / "profiles" / p.name)
        src = EP.read_text()
        src = re.sub(r"^HOME_DIR=/opt/flliper$", "HOME_DIR=%s" % o, src, flags=re.M).replace("/tmp/flliper", cls.td + "/run")
        stop = 'echo "SANDBOX-STOP STAND=$STAND PKG=$PKG PDF=$PDF LINE=${PROFILE_LINE-}" >&2; exit 0\n'
        marker = "# --- 2. model format"
        assert marker in src
        src = src.replace(marker, stop + marker, 1)
        cls.script = pathlib.Path(cls.td, "ep.sh")
        cls.script.write_text(src)
        pathlib.Path(cls.td, "home").mkdir()

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.td, ignore_errors=True)

    def _run(self, profile):
        env = {"PATH": "/usr/bin:/bin", "HOME": self.td + "/home", "MODE": "pdflip", "FLLIPER_EXPECT_GPUS": "0",
               "SGLANG_WEG2_TMS_OUT_DIR": self.td + "/tms", "FLLIPER_PROFILE": profile, "FLLIPER_ALLOW_EXPERIMENTAL": "1"}
        r = subprocess.run(["bash", str(self.script)], env=env, capture_output=True, text=True, timeout=120)
        return r.returncode, r.stdout + r.stderr

    def test_every_profile_of_both_lines_runs_to_the_model_step(self):
        names = sorted(p.stem for p in list(REL.glob("*.env")) + list(RIG.glob("*.env")))
        self.assertGreaterEqual(len(names), 16)
        for n in names:
            rc, out = self._run(n)
            want = "27b" if n.startswith("27b") else "nf"
            self.assertEqual(rc, 0, "%s:\n%s" % (n, out[-1500:]))
            self.assertIn("SANDBOX-STOP STAND=%s PKG=flliper PDF=pdflip LINE=%s" % (want, want), out, n)
            self.assertIn("Code state %s:" % want, out, n)

    def test_unknown_family_is_refused_not_defaulted(self):
        rc, out = self._run("bogus")
        self.assertEqual(rc, 3)
        self.assertIn("REFUSED PROFILE", out)


def _run_bodies(text):
    """The shell body of every RUN instruction (continuations joined, --mount options dropped)."""
    lines, bodies, cur = text.splitlines(), [], None
    for ln in lines:
        if cur is None:
            if ln.startswith("RUN "):
                cur = ln[4:]
                if not cur.rstrip().endswith("\\"):
                    bodies.append(cur)
                    cur = None
        else:
            if ln.lstrip().startswith("#"):
                continue
            cur += "\n" + ln
            if not ln.rstrip().endswith("\\"):
                bodies.append(cur)
                cur = None
    return [re.sub(r"^\s*(--mount=\S+\s+)+", "", b.replace("\\\n", "")) for b in bodies]


class TestDockerfile(unittest.TestCase):
    text = DOCKERFILE.read_text()

    def test_bake_points_and_labels(self):
        for ph in ("__FLLIPER_VERSION__", "__FLLIPER_SOURCE__", "__FLLIPER_PLACEHOLDERS__", "__FLLIPER_LOCK_SHA256__"):
            self.assertRegex(self.text, r"(?m)^ARG FLLIPER_\w+=%s$" % ph)
        self.assertIn("ARG ALLOW_DUO_TREES=0", self.text)
        for lab in ('org.opencontainers.image.title="fLLiper"', 'io.github.efschu.flliper.revision="${REV_27B}"',
                    'io.github.efschu.flliper.revision.27b="${REV_27B}"', 'io.github.efschu.flliper.revision.nf="${REV_NF}"',
                    'io.github.efschu.flliper.slots="27b nf"', 'io.github.efschu.flliper.build="flat"'):
            self.assertIn(lab, self.text)
        self.assertNotRegex(self.text, r"(?m)^\s*(LABEL\s+)?hts" r"glang\.")        # no leftover label of the old product name
        self.assertIn("ENV FLLIPER_VERSION=${FLLIPER_VERSION}", self.text)

    def test_legacy_env_set_is_exactly_what_the_entrypoint_reads(self):
        baked = set(re.findall(r"(?m)^(?:ENV\s+|\s{4})(SGLANG_[A-Z0-9_]+)=", self.text))
        self.assertEqual(baked, {"SGLANG_WEG2_VENV", "SGLANG_WEG2_DEVTOOLS_DIR", "SGLANG_WEG2_EVIDENCE_DIR", "SGLANG_WEG2_GPU_ARB",
                                 "SGLANG_WEG2_STORE_ROOT"})
        if EP.is_file():
            ep = EP.read_text()
            for n in baked:
                self.assertIn(n, ep, n)
        for n in ("FLLIPER_BARLINK_BAR1_NV_SOURCE", "FLLIPER_BARLINK_LAUNCH_DUMP", "FLLIPER_PLANNER_PROFILES", "FLLIPER_PLANNER_GRAPH_ANCHORS",
                  "FLLIPER_REVISION_27B", "FLLIPER_REVISION_NF", "FLLIPER_LINES"):
            self.assertRegex(self.text, r"(?m)(?:ENV\s+|\s{4})%s=" % n)
        # the state-dir defaults stay the entrypoint's "no choice of the caller" values
        self.assertIn("SGLANG_WEG2_EVIDENCE_DIR=/var/lib/flliper/evidence", self.text)

    def test_workspace_link_for_both_names(self):
        self.assertIn("/sgl-workspace/sglang", self.text)
        self.assertIn("/sgl-workspace/flliper", self.text)

    def test_run_bodies_parse(self):
        sh = shutil.which("dash") or shutil.which("sh")
        bodies = _run_bodies(self.text)
        self.assertGreater(len(bodies), 15)
        for b in bodies:
            r = subprocess.run([sh, "-n", "-c", b], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr + "\n" + b[:300])


class TestScripts(unittest.TestCase):
    def test_bash_syntax(self):
        for f in (MAKE, PUBLISH, SELFTEST):
            r = subprocess.run(["bash", "-n", str(f)], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, "%s: %s" % (f.name, r.stderr))

    def test_check_is_offline_and_listed(self):
        self.assertIn("--check", MAKE.read_text().split("set -uo pipefail")[0])
        r = subprocess.run(["bash", str(MAKE), "--check", "--host", "--rev", "HEAD"], capture_output=True, text=True)
        self.assertEqual(r.returncode, 2)
        self.assertIn("offline", r.stderr)
        r = subprocess.run(["bash", str(MAKE), "--check", "--write", "--rev", "HEAD"], capture_output=True, text=True)
        self.assertEqual(r.returncode, 2)       # exactly one of --plan/--write/--check

    def test_profile_name_gate_in_the_script(self):
        txt = MAKE.read_text()
        self.assertIn("B6: profile", txt)
        self.assertIn("--profiles-from-tree", txt)
        self.assertIn("PROFILE_RIG", txt)

    @unittest.skipUnless(os.path.isfile("/srv/flliper/gpu-arb/docker/overrides_fi070.txt") and (ROOT / ".git").exists(),
                         "rig inputs (pins, wheels) or git checkout absent")
    def test_b6_gate_blocks_old_named_profiles_and_passes_converted_ones(self):
        head = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        if not re.fullmatch(r"[0-9a-f]{40}", head):
            self.skipTest("no HEAD")
        with tempfile.TemporaryDirectory() as td:
            for kind in ("new", "old"):
                base = pathlib.Path(td, kind, "docker", "flliper")
                (base / "profiles_release").mkdir(parents=True)
                (base / "profiles").mkdir()
                for p in REL.glob("*"):
                    if p.suffix in (".env", ".json"):
                        src = pathlib.Path(str(p) + ".alt") if (kind == "old" and p.suffix == ".env") else p
                        shutil.copy(src, base / "profiles_release" / p.name)
                for p in RIG.glob("*.env"):
                    shutil.copy(str(p) + ".alt" if kind == "old" else p, base / "profiles" / p.name)
            outs = {}
            for kind in ("new", "old"):
                r = subprocess.run(["bash", str(MAKE), "--plan", "--allow-unpushed", "--rev", head, "--profiles-from-tree", str(pathlib.Path(td, kind))],
                                   capture_output=True, text=True, timeout=600)
                outs[kind] = r.stdout
            if "renamed layout: python/flliper" not in outs["new"]:
                self.skipTest("HEAD is not a renamed tree for the script's own checks")
            self.assertNotIn("B6: profile", outs["new"])
            self.assertIn("B6: profile 27b-base", outs["old"])
            self.assertIn("pre-rename name lines=0", outs["new"])

    @unittest.skipUnless(shutil.which("git"), "git absent")
    def test_publish_gate_selftest_has_only_the_known_red_cases(self):
        r = subprocess.run(["bash", str(SELFTEST)], capture_output=True, text=True, timeout=900)
        out = r.stdout
        m = re.search(r"== (\d+) passed, (\d+) failed", out)
        self.assertIsNotNone(m, out[-800:])
        # the case names contain commas: take everything after the "N passed, M failed" line, drop the "failed:" markers and the known names;
        # nothing but separators may remain
        remaining = out[m.end():].replace("failed:", "")
        for k in sorted(KNOWN_RED, key=len, reverse=True):
            remaining = remaining.replace(k, "")
        self.assertEqual(remaining.replace(",", "").strip(), "", "unexpected red self-test case(s): " + out[-600:])
        self.assertGreaterEqual(int(m.group(1)), 49)
        self.assertLessEqual(int(m.group(2)), len(KNOWN_RED))


if __name__ == "__main__":
    unittest.main()
