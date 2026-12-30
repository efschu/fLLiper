# SPDX-License-Identifier: Apache-2.0
"""The 27B's start command from the quickstart page on a machine that is not the one its profile was measured on, but has the same cards.

Two files with measurements stood between it and any start: the rates of the cards were not in the image (W61, on every machine), and the census named its cards by UUID (W71, on every other machine). ``--force``
hid both, so nothing here is forced. And the command had no folder for the conversations (W57), which a dry run lets pass. The dry run is the launcher's own, with the profile and the files of the image, cards from a recording and checkpoints without their weights."""

from __future__ import annotations

import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
import uuid
from pathlib import Path
from unittest import mock

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=120, suite="stage-a-pdflip-unit")

ROOT = Path(__file__).resolve().parents[4]
PROFILES, DATA, ENTRY = ROOT / "docker" / "flliper" / "profiles_release", ROOT / "docker" / "flliper" / "profile_data", ROOT / "docker" / "pdflip-release" / "entrypoint.sh"
FIXTURES = Path(__file__).resolve().parent / "fixtures"
CARDS = FIXTURES / "xchg_launch_replay_0911" / "nvml_devices_1378.json"
CHECKPOINTS = [FIXTURES / "planer_1006" / "checkpoints" / n for n in ("Qwen3.8-27B-INT8-gdncov-vocabembed", "Qwen3.8-27B-DFlash2-W8-lued")]
IN_THE_IMAGE = "/opt/flliper/profiles/27b/"
QUICKSTART = ROOT / "docs" / "flliper" / "quickstart.md"


def seeded_home(folder: str, profile: str = "27b") -> dict:
    """The environment of a container whose entry has laid out what the profile brings along: the entry's own function, on the files that the image copies."""
    text = ENTRY.read_text(encoding="utf-8")
    function = re.search(r"^seed_profile_files\(\) \{\n.*?^\}\n", text, re.M | re.S)[0]
    script = f'''set -euo pipefail; say() {{ echo "$*"; }}; refuse() {{ echo "REFUSED $*"; exit 3; }}
EVIDENCE_DIR=$HOME/evidence; CACHE_DIR=$HOME/.cache/sglang; mkdir -p "$EVIDENCE_DIR"; source {PROFILES / (profile + ".env")} > /dev/null
PROFILE_SEED_FLLIPER_CACHE=("${{PROFILE_SEED_FLLIPER_CACHE[@]/#{IN_THE_IMAGE.replace("/", chr(92) + "/")}/{str(DATA).replace("/", chr(92) + "/")}/}}")
{function}
seed_profile_files'''
    env = {k: v for k, v in os.environ.items() if not k.startswith(("FLLIPER_", "SGLANG_", "HTSGLANG_"))}
    env.update(HOME=folder, CUDA_VISIBLE_DEVICES="", PYTHONPATH=str(ROOT / "python"), PYTHONDONTWRITEBYTECODE="1")
    out = subprocess.run(["bash", "-c", script], env=env, capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stdout + out.stderr
    return env


@unittest.skipUnless(ENTRY.is_file(), "docker/ is not here")
class TestWhatTheImageBrings(unittest.TestCase):
    def test_every_file_a_profile_names_is_copied_into_the_image(self):
        plan = (ROOT / "docker" / "Dockerfile").read_text(encoding="utf-8")
        copied = set(re.findall(r"\$d/flliper/profile_data/(\S+)", re.search(r"cp (?:\$d/flliper/profile_data/\S+ )+profiles/27b/;", plan)[0]))
        named = set()
        for f in PROFILES.glob("27b*.env"):
            named |= set(re.findall(re.escape(IN_THE_IMAGE) + r"([\w.-]+)", "\n".join(x for x in f.read_text(encoding="utf-8").splitlines() if not x.lstrip().startswith("#"))))
        self.assertIn("card_library.json", named)
        self.assertEqual(named, copied)
        self.assertEqual([n for n in named if not (DATA / n).is_file()], [])

    def test_the_rates_lie_where_the_server_looks_and_never_over_its_own(self):
        ask = "from flliper.srt.planner.card_rate_pass import load_measured_library as f; x = f(); print([[v.gemm_tflops for v in x.variants(n) if v.gemm_tflops] for n in ('NVIDIA GeForce RTX 5090', 'NVIDIA GeForce RTX 3080')])"
        with tempfile.TemporaryDirectory() as home:
            env = seeded_home(home)
            got = subprocess.run([sys.executable, "-W", "ignore", "-c", ask], env=env, capture_output=True, text=True, timeout=300)
            self.assertEqual(got.stdout.strip().splitlines()[-1:], ["[[203.42], [50.97]]"], got.stderr[-800:])
            own = Path(home) / ".cache" / "sglang" / "card_library.json"
            own.write_text("{}")
            seeded_home(home)
            self.assertEqual(own.read_text(), "{}")


@unittest.skipUnless((ROOT / "README.md").is_file(), "README.md is not here")
class TestTheCommandOfTheQuickstart(unittest.TestCase):
    """A dry run only warns about where the conversations would lie, a start is refused there: the command has to bring a folder for them, and the text the room they need."""

    @classmethod
    def setUpClass(cls):
        page = QUICKSTART.read_text(encoding="utf-8")
        blocks = [b for b in re.findall(r"```bash\n(.*?)```", page, re.S) if "MODE=pdflip" in b]
        assert len(blocks) == 1, blocks
        cls.text, cls.words = " ".join(page.split()), shlex.split(blocks[0].replace("\\\n", " "), comments=True)

    def test_the_conversations_have_a_folder_of_the_host(self):
        from flliper.srt.environ import envs

        root = re.search(r"FLLIPER_PDFLIP_STORE_ROOT=(\S+)", (ROOT / "docker" / "Dockerfile").read_text(encoding="utf-8"))[1]
        self.assertIn("overlay", envs.FLLIPER_PDFLIP_STORE_REFUSE_FS.get())            # the container's own layer, on most machines
        self.assertIn(root, [v.split(":")[1] for f, v in zip(self.words, self.words[1:]) if f == "-v"])

    def test_the_text_names_the_room_they_need(self):
        from flliper.srt.pdflip import launcher

        pot, more, less, most = map(int, re.search(r"All profiles together keep up to (\d+) GB of them, and what nobody has used for the longest time goes first\. (\d+) GB more stay free: [^`]*"
                                                   r"`-e FLLIPER_L3_POT_GB=(\d+)` makes it \3, and with `=0` each profile has a limit of its own \((\d+), `--store-max-gb`\)", self.text).groups())
        texts = [f.read_text(encoding="utf-8") for f in PROFILES.glob("27b*.env")]
        self.assertEqual({int(n) for s in texts for n in re.findall(r"^\s*--store-max-gb (\d+)", s, re.M)}, {most})
        self.assertEqual({int(n) for s in texts for n in re.findall(r"^\s*_form FLLIPER_L3_POT_GB (\d+)", s, re.M)}, {pot})
        self.assertLessEqual(launcher.STORE_DISK_MIN_FREE_GIB * 2**30, more * 1e9)
        self.assertGreater(less * 1e9, 302616 * 32768)                                 # what the prompt side holds at once goes through it: tokens x bytes of the accepted cut
        script = (ROOT / "scripts" / "pdflip" / "devtools" / "host_ledger_preflight.sh").read_text(encoding="utf-8")
        docker = int(re.search(r"(\d+) GB free where Docker keeps", self.text)[1])
        self.assertGreaterEqual(docker * 1e9, int(re.search(r'disk_g:-0\}" -lt (\d+)', script)[1]) * 2**30)

    def test_the_room_a_first_start_wants_is_what_the_launcher_asks_for(self):
        """The page's figures against the launcher's own look at the disk (W57): with so much free it starts, with a gigabyte less it is refused."""
        from flliper.srt.pdflip import launcher

        beside, first, small, its, pot = map(int, re.search(r"a start wants the whole of its own store free on that disk, and the (\d+) GB beside it: (\d+) GB the first time, .*?"
                                                            r"`\$IMAGE serve --store-max-gb (\d+)` wants (\d+) GB the first time, and `-e FLLIPER_L3_POT_GB=(\d+)` beside it", self.text).groups())
        most = int(re.search(r"\((\d+), `--store-max-gb`\)", self.text)[1])
        self.assertEqual((pot, beside), (small, launcher.STORE_DISK_MIN_FREE_GIB * 2**30 // 1e9 + 1))

        def start(store_gb, free_gb):
            disk = types.SimpleNamespace(f_frsize=1, f_bavail=free_gb * 10**9, f_blocks=4 * 10**12)
            with mock.patch.object(os, "statvfs", return_value=disk):
                return launcher.plan_store("t", 302616, (16,), 1 / 512, store_max_gb=store_gb, root=root)       # the accepted cut: 302 616 tokens of 32 768 bytes on the prompt side

        with tempfile.TemporaryDirectory() as root:
            for store, room in ((most, first), (small, its)):
                self.assertEqual(start(store, room).max_size_bytes, store * 10**9)
                with self.assertRaisesRegex(launcher.PdFlipStoreDiskRefused, "W57"):
                    start(store, room - 1)
            with self.assertRaisesRegex(launcher.PdFlipStoreDiskRefused, "--store-max-gb to at least 10 GB"):    # too small a value: the smallest that works is named
                start(9, first)
        # What stands behind ``serve`` reaches the launcher, behind the profile's own values, and the last one counts
        self.assertEqual(self.words[-1], "serve")
        self.assertRegex(ENTRY.read_text(encoding="utf-8"), r'(?m)^"\$PY" "\$\{LAUNCH\[@\]\}" "\$@"')
        self.assertEqual(launcher.build_parser().parse_args(["--tree", "t", "--tag", "t", "--store-max-gb", str(most), "--store-max-gb", str(small)]).store_max_gb, small)

    def test_nothing_is_forced(self):
        self.assertNotIn("FORCE", " ".join(self.words))


@unittest.skipUnless(all(p.exists() for p in [CARDS, *CHECKPOINTS]), "the recording and the checkpoints' stubs are not here")
class TestTheSameCardsElsewhere(unittest.TestCase):
    def test_it_starts_without_force_and_with_the_cut_it_was_accepted_with(self):
        cards = json.loads(CARDS.read_text(encoding="utf-8"))
        for i, card in enumerate(cards):
            card.update(uuid=f"GPU-{uuid.uuid5(uuid.NAMESPACE_DNS, f'another machine {i}')}", pcie_cur_width=16)
        with tempfile.TemporaryDirectory() as home:
            env = seeded_home(home)
            replay, plan = Path(home) / "cards.json", Path(home) / "plan.txt"
            replay.write_text(json.dumps(cards))
            run = subprocess.run([sys.executable, "-W", "ignore", "-m", "flliper.srt.pdflip.propose_oracle", "golden", "--tree", str(ROOT), "--profile", str(PROFILES / "27b.env"), "--replay", str(replay),
                                  *(x for c in CHECKPOINTS for x in ("--checkpoint-snapshot", str(c))), "--out", str(plan)], env=env, capture_output=True, text=True, timeout=900)
            self.assertTrue(plan.is_file(), (run.stdout + run.stderr)[-2000:])
            text = plan.read_text(encoding="utf-8")
        self.assertRegex(text, r"rc=0 exc=None", text[:1500])
        self.assertNotIn("FORCED-PAST", text)
        self.assertIn("PDFLIP-XCHG-CENSUS-SAME-CARDS", text)
        self.assertRegex(text, r"PP-CUT solver: objective=makespan layers=44,11,9 ")

    # propose_oracle's dry run with a computer of our own choosing: the container's memory cap and what the computer has free
    ON_A_HOST = """
import os, sys
from flliper.srt.pdflip import propose_oracle as o
cap, free = (float(x) * 2**30 for x in sys.argv.pop(1).split(","))
def host(tmp):
    cg = os.path.join(tmp, "cgroup"); os.makedirs(cg, exist_ok=True)
    text = {"memory.current": int(0.6 * 2**30), "memory.peak": int(0.6 * 2**30), "memory.max": int(cap), "memory.events": "low 0\\nhigh 0\\nmax 0\\noom 0\\noom_kill 0",
            "memory.stat": "anon 644245094\\nfile 0\\nshmem 0\\nunevictable 0\\nslab_reclaimable 0"}
    for n, x in text.items(): open(os.path.join(cg, n), "w").write(f"{x}\\n")
    open(os.path.join(tmp, "meminfo"), "w").write(f"MemTotal: {int(125.7 * 2**20)} kB\\nMemFree: {int(free / 1024)} kB\\nMemAvailable: {int(free / 1024)} kB\\nShmem: 0 kB\\nSwapTotal: 0 kB\\n")
    return os.path.join(tmp, "meminfo"), cg
o.write_quiet_host = host
sys.exit(o.main(sys.argv[1:]))
"""

    def plan(self, cap: float, free: float, **more) -> str:
        with tempfile.TemporaryDirectory() as home:
            env, plan, profiles = seeded_home(home), Path(home) / "plan.txt", Path(home) / "profiles"
            shutil.copytree(PROFILES, profiles)
            profile = profiles / "27b.env"
            with open(profile, "a", encoding="utf-8") as f:
                f.writelines(f"\nexport {k}={v}\n" for k, v in more.items())
            run = subprocess.run([sys.executable, "-W", "ignore", "-c", self.ON_A_HOST, f"{cap},{free}", "golden", "--tree", str(ROOT), "--profile", str(profile), "--replay", str(CARDS),
                                  *(x for c in CHECKPOINTS for x in ("--checkpoint-snapshot", str(c))), "--out", str(plan)], env=env, capture_output=True, text=True, timeout=900)
            self.assertTrue(plan.is_file(), (run.stdout + run.stderr)[-2000:])
            return plan.read_text(encoding="utf-8")

    def test_one_whole_session_fits_whether_the_cap_is_small_or_the_computer(self):
        """The cap of the start command on a computer with as much free memory as the README asks for, and a small cap on one with plenty. The arena is cut to one session, not below: with a cap of 76 GiB it was, and the start ended when
        everything had been loaded."""
        readme, page = (ROOT / "README.md").read_text(encoding="utf-8"), QUICKSTART.read_text(encoding="utf-8")
        cap, free = int(re.search(r"--memory (\d+)g --memory-swap \1g", page)[1]), int(re.search(r"(\d+) GB of free host RAM for the 27B", readme)[1]) * 1e9 / 2**30
        self.assertGreaterEqual(cap, 104)                                               # an upper limit: it must not be what ends the server
        for c, f in ((cap, free), (76, 105), (cap, 110)):
            with self.subTest(cap=c, free=f):
                text = self.plan(c, f)
                self.assertRegex(text, r"rc=0 exc=None", text[:1500])
                lent, session = map(int, re.search(r"P-COVERS-D-SESSION carrier_max=(\d+) D session=(\d+) ok \(planned", text).groups())
                self.assertGreaterEqual(lent, session)
                arena = re.search(r"re-priced with arena ([\d.]+) GiB", text)
                if (c, f) != (cap, 110):
                    self.assertEqual(float(arena[1]), 9.0)                                  # as small as one session allows
                elif arena:
                    self.assertGreater(float(arena[1]), 9.0)

    def test_an_arena_that_cannot_hold_a_session_is_refused_in_the_plan(self):
        text = self.plan(104, 110, FLLIPER_HICACHE_ARENA_GIB=8)
        self.assertRegex(text, r"rc=\S+ exc=PdFlipLaunchRefused")
        self.assertIn("carrier_max=235929 D session=262144 REFUSED", text)
        self.assertIn("Nothing was loaded. FLLIPER_HICACHE_ARENA_GIB has to be at least 9.00", text)


if __name__ == "__main__":
    unittest.main()
