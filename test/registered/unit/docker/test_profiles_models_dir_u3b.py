"""U3b: the release profiles name no rig root, and ${FLLIPER_MODELS_DIR:-/models} expands as intended.

Release profiles (docker/**/profiles*/*.env) are SOURCED by bash (entrypoint, profile_json.dump_env), so a model
path is written ${FLLIPER_MODELS_DIR:-/models}/<folder>.  Pinned here without GPU, container or server:
  * no profile file names a directory of one machine: what it names lies in the image or is a placeholder;
  * every such token expands to /models/<folder> with the env unset and to <dir>/<folder> with it set;
  * the PROFILE_MODEL line of 27b-base.env, evaluated by bash, gives the same.
"""
import os
import re
import subprocess
import unittest
from pathlib import Path

_TOP = {"dev", "opt", "tmp", "var", "models", "mnt", "srv", "pdflip", "weg2"}      # .. of the image and of docker run; /mnt and /srv stand for the reader's own; the last two are routes
_PATH = re.compile(r"(?<![\w.}$)\]/-])/([a-z][\w-]*)/[\w.$-]")
_TOKEN = re.compile(r"\$\{FLLIPER_MODELS_DIR:-/models\}(/[A-Za-z0-9_.+\-]+)?")


def _root():
    for a in Path(__file__).resolve().parents:
        if (a / "docker" / "flliper" / "profiles_release").is_dir():
            return a
    return None


ROOT = _root()


def _profiles():
    out = []
    for d in sorted((ROOT / "docker").glob("**/profiles*")):
        if d.is_dir():
            out += sorted(p for p in d.iterdir() if p.is_file() and (p.name.endswith(".env") or p.name.endswith(".env.alt")))
    return out


def _bash(expr, env_dir):
    env = {k: v for k, v in os.environ.items() if k != "FLLIPER_MODELS_DIR"}
    if env_dir is not None:
        env["FLLIPER_MODELS_DIR"] = env_dir
    return subprocess.run(["bash", "-c", 'printf %s "' + expr + '"'], env=env, capture_output=True, text=True, check=True).stdout


@unittest.skipIf(ROOT is None, "no docker/flliper/profiles_release in this tree")
class ReleaseProfilesModelsDir(unittest.TestCase):
    def test_no_directory_of_one_machine_in_release_profiles(self):
        self.assertEqual(_PATH.findall("A=/raid/models/x B=${D:-/models}/x C=/opt/y http://h/v1/z"), ["raid", "opt"])
        bad = [(str(p.relative_to(ROOT)), top) for p in _profiles() for top in _PATH.findall(p.read_text(encoding="utf-8", errors="replace")) if top not in _TOP]
        self.assertEqual(bad, [])

    def test_every_token_expands_with_env_set_and_unset(self):
        toks = set()
        for p in _profiles():
            toks.update(m.group(0) for m in _TOKEN.finditer(p.read_text(encoding="utf-8", errors="replace")))
        self.assertTrue(toks, "the release profiles must use the models-dir token")
        for t in sorted(toks):
            folder = _TOKEN.match(t).group(1) or ""
            self.assertEqual(_bash(t, None), "/models" + folder)
            self.assertEqual(_bash(t, "/mnt/m"), "/mnt/m" + folder)

    def test_profile_model_line_of_27b_base(self):
        f = ROOT / "docker" / "flliper" / "profiles_release" / "27b-base.env"
        if not f.exists():
            self.skipTest("27b-base.env not in this tree")
        line = next(l for l in f.read_text(encoding="utf-8").splitlines() if l.startswith("PROFILE_MODEL="))
        val = line.split("=", 1)[1]
        self.assertTrue(val.startswith("${FLLIPER_MODELS_DIR:-/models}/"))
        self.assertEqual(_bash(val, None), "/models/" + val.rsplit("/", 1)[1])
        self.assertEqual(_bash(val, "/x"), "/x/" + val.rsplit("/", 1)[1])


if __name__ == "__main__":
    unittest.main()
