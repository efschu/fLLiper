# SPDX-License-Identifier: Apache-2.0
"""docker/Dockerfile without a build: its packages are the ones python/pyproject.toml asks for, its folders the ones the start commands and the server look into, and what it compiles exists."""

from __future__ import annotations

import ast
import importlib
import importlib.util
import inspect
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import textwrap
import time
import tomllib
import unittest
from pathlib import Path

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

from flliper.srt import prebuild
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

ROOT = Path(__file__).resolve().parents[4]
PROFILES = ROOT / "docker" / "flliper" / "profiles_release"
#: must not be passed on (nvidia-cutlass-dsl), asks for the one that must not (its two users, cuDNN's Python package), or is under the GPL
NOT_IN_THE_IMAGE = {"nvidia-cutlass-dsl", "nvidia-cudnn-frontend", "flash-attn-4", "quack-kernels", "av", "chess", "cairosvg"}
LINUX = {"python_version": "3.12", "python_full_version": "3.12.3", "platform_machine": "x86_64", "sys_platform": "linux", "platform_system": "Linux", "extra": ""}

#: what a package is imported as, where that is not its name
IMPORTED_AS = {"PIL": "pillow", "cuda": "cuda-bindings", "cv2": "opencv-python-headless", "dateutil": "python-dateutil", "flashinfer": "flashinfer-python", "grpc": "grpcio", "grpc_health": "grpcio-health-checking",
               "grpc_reflection": "grpcio-reflection", "nvidia": "nvidia-cuda-runtime", "pynvml": "nvidia-ml-py", "sgl_kernel": "sglang-kernel",
               "triton_kernels": "sglang-kernel", "tvm_ffi": "apache-tvm-ffi", "yaml": "pyyaml", "zmq": "pyzmq"}
CUTE = "cutlass (nvidia-cutlass-dsl) and quack: must not be passed on; kernels for sm_100 cards, or by option"
#: modules that ask for more than the image has as soon as they are loaded, and why no model of the start commands loads them
NEEDS_MORE = {
    "srt/debug_utils/comparator/": "polars: two recordings compared, by hand", "srt/debug_utils/dump_loader.py": "the same", "srt/debug_utils/text_comparator.py": "the same",
    "srt/planner/quality_chess.py": "chess: a check of the planner, by hand", "srt/entrypoints/ollama/smart_router.py": "ollama: a front of its own, by hand",
    "srt/ray/": "ray: by option", "srt/disaggregation/mori/": "mori: by option", "srt/mem_cache/storage/aibrix_kvcache/": "by option", "srt/mem_cache/storage/eic/": "by option", "srt/model_executor/mindspore_runner.py": "by option",
    "srt/layers/attention/wave_ops/": "wave_lang: by option", "srt/layers/attention/dsv4/unified_kv_kernels/": "aiter: AMD cards", "srt/layers/quantization/rocm_mxfp4_utils.py": "AMD cards", "srt/layers/rocm_linear_utils.py": "AMD cards",
    "srt/layers/attention/cute_utils/": CUTE, "srt/layers/attention/linear/kernels/gdn_blackwell/": CUTE, "srt/layers/attention/linear/kernels/kda_blackwell/": CUTE, "srt/layers/quantization/nvfp4_gemm_swiglu_nvfp4_quant.py": CUTE,
    "srt/layers/attention/linear/kernels/gdn_cutedsl.py": CUTE, "srt/layers/attention/linear/kernels/kda_cutedsl.py": CUTE,
    "kernels/ops/gemm/dense_bf16_gemm_sm100_splitk_epilogue.py": CUTE, "jit_kernel/dsa/cutedsl_paged_mqa_logits.py": CUTE, "jit_kernel/diffusion/cutedsl/": CUTE, "jit_kernel/cutedsl_": CUTE + ", and on sm_120 the latent attention of DeepSeek V2 and V3",
    "jit_kernel/diffusion/flydsl/": "other cards", "jit_kernel/diffusion/triton/npu_fallback.py": "other cards",
}
ELSEWHERE = re.compile(r"TYPE_CHECKING|__main__|npu|hip|rocm|aiter|gfx|musa|hpu|xpu|mps|mlx|ENABLE_JIT_DEEPGEMM|is_\w+_available\(\)")


def loads(source: str):
    """(module, the names taken from it, line) a file asks for when it is loaded: not what a function asks for later, a try catches, or an if keeps for other cards and packages that were looked for before."""
    todo = list(ast.parse(source).body)
    while todo:
        n = todo.pop()
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            continue
        if isinstance(n, ast.Try) and n.handlers:
            todo += [*n.orelse, *n.finalbody, *(x for h in n.handlers for x in h.body)]
            continue
        if isinstance(n, ast.If) and ELSEWHERE.search(ast.unparse(n.test)):
            todo += n.orelse
            continue
        if isinstance(n, ast.Import):
            yield from ((a.name, [], n.lineno) for a in n.names)
        elif isinstance(n, ast.ImportFrom) and n.level == 0:
            yield n.module, [a.name for a in n.names], n.lineno
        elif isinstance(n, ast.Call) and getattr(n.func, "id", getattr(n.func, "attr", "")) in ("lazy_module", "import_module") and n.args and isinstance(n.args[0], ast.Constant) and not n.keywords:
            yield n.args[0].value, [], n.lineno
        todo += ast.iter_child_nodes(n)


def pins(name: str) -> dict:
    rows = [r for r in (ROOT / name).read_text().splitlines() if r and not r.startswith("#")]
    out = {canonicalize_name(r.split("==")[0]): r.split("==")[1] for r in rows}
    assert len(out) == len(rows) and list(out) == sorted(out), f"{name}: one package twice, or out of order"
    return out


@unittest.skipUnless((ROOT / "docker" / "Dockerfile").is_file(), "docker/ is not here")
class TestImagePlan(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan = (ROOT / "docker" / "Dockerfile").read_text()
        cls.both, cls.rtx, cls.v100 = (pins(f"docker/requirements{x}.txt") for x in ("", "-rtx", "-v100"))
        cls.pictures = pins("python/flliper/multimodal_gen/requirements-bild.txt")

    def test_the_packages_are_the_ones_the_server_asks_for(self):
        files = {canonicalize_name(n): v for n, v in re.findall(r"/(?:both|rtx)/([a-z_]+)-([0-9.]+)-\S+\.whl$", self.plan, re.M)}
        self.assertEqual(set(files), {"flashinfer-python", "sglang-kernel"})
        there = {**self.both, **self.rtx, **files}
        project = tomllib.loads((ROOT / "python" / "pyproject.toml").read_text())["project"]
        for want in map(Requirement, project["dependencies"]):
            if want.marker is None or want.marker.evaluate(LINUX):
                self.assertTrue(want.specifier.contains(there.get(canonicalize_name(want.name), "0"), prereleases=True), f"{want}: the image has {there.get(canonicalize_name(want.name))}")

    def test_no_package_is_in_two_lists_and_none_that_must_not_be_there(self):
        for one, two in ((self.both, self.rtx), (self.both, self.v100), (self.both, self.pictures), (self.rtx, self.pictures)):
            self.assertFalse(one.keys() & two.keys())
        self.assertFalse(NOT_IN_THE_IMAGE & (self.both.keys() | self.rtx.keys() | self.v100.keys() | self.pictures.keys()))
        self.assertFalse([p for p in self.both.keys() | self.rtx.keys() if p.endswith("-cu12")])     # CUDA 12 is the V100's
        self.assertFalse([p for p in self.both.keys() | self.v100.keys() if p.endswith("-cu13")])
        self.assertEqual((self.rtx["torch"], self.v100["torch"]), ("2.11.0", "2.10.0"))              # 2.10 is the last one that knows a V100

    def test_the_list_of_licences_is_the_one_of_these_packages(self):
        """licenses/image-packages.txt comes out of an image (docker/list_packages.py). A package that was added or moved to another version since is not in it."""
        there = (ROOT / "licenses/image-packages.txt").read_text()
        listed = {(canonicalize_name(n), v, m) for n, v, marks in re.findall(r"^  (\S+) (\S+) +([RVP]+) ", there, re.M) for m in marks}
        for mark, asked in (("R", {**self.both, **self.rtx}), ("V", {**self.both, **self.v100}), ("P", self.pictures)):
            self.assertEqual([f"{n} {v}" for n, v in sorted(asked.items()) if (n, str(v), mark) not in listed], [], mark)
        for file, marks in (("flashinfer-python", "RV"), ("sglang-kernel", "R"), ("1cat-vllm", "V")):      # (the ones that come as files)
            self.assertEqual({m for n, _v, m in listed if n == file}, set(marks), file)

    def test_the_licence_texts_that_the_notice_names_are_there(self):
        named = set(re.findall(r"(?<![\w/])licenses/[\w.-]+\.txt", (ROOT / "NOTICE").read_text()))
        self.assertTrue(len(named) > 20 and "licenses/image-packages.txt" in named)
        self.assertEqual([f for f in sorted(named) if not (ROOT / f).is_file()], [])

    def test_nothing_is_loaded_that_the_image_has_not(self):
        """The first image had no deep_gemm. dsa_backend.py asked for it when it was loaded, the drafters of the NemoChonk models load that file for a class they do not use: seven minutes into the start it was over."""
        code, there = ROOT / "python" / "flliper", {*self.both, *self.rtx, "flashinfer-python", "sglang-kernel"}
        known = lambda x: x in sys.stdlib_module_names or x == "flliper" or canonicalize_name(IMPORTED_AS.get(x, x)) in there  # noqa: E731
        why = lambda f: next((k for k in NEEDS_MORE if f.startswith(k)), None)  # noqa: E731
        absent, bad, used, files = re.compile("|".join(re.escape(k.removesuffix(".py").rstrip("/").replace("/", ".")) for k in NEEDS_MORE)), [], set(), 0
        for path in sorted([*code.glob("*.py"), *(p for d in ("srt", "jit_kernel", "kernels") for p in (code / d).rglob("*.py"))]):
            f = path.relative_to(code).as_posix()
            if re.search(r"(^|/)(tests?/|test_|unit_test)", f):
                continue
            files += 1
            text = path.read_text(encoding="utf-8")
            if all(known(x) for x in re.findall(r"""(?:^[ \t]*(?:import|from)[ \t]+|(?:lazy|import)_module\(["'])(\w+)""", text, re.M)) and not absent.search(text):
                continue                                                                        # (reading every file closely takes half a minute)
            for name, parts, line in loads(text):
                own = [x.removeprefix("flliper.").replace(".", "/") for x in (name, *(f"{name}.{y}" for y in parts)) if x.startswith("flliper.")]
                more = "docker/requirements*.txt have it not" if not known(name.split(".")[0]) else next((NEEDS_MORE[k] for x in own for k in (why(x + "/"), why(x + ".py")) if k), None)
                if more:
                    used.add(why(f))
                    if why(f) is None:
                        bad.append(f"{f}:{line} loads {name} ({more}): ask for it where it is used")
        self.assertGreater(files, 2000)
        self.assertFalse(bad, "\n".join(bad))
        self.assertEqual(NEEDS_MORE.keys() - used, set(), "nothing is missing there any more")

    def test_the_base_stands_in_one_place(self):
        self.assertEqual(re.findall(r"^FROM (\S+)", self.plan, re.M), ["${BASE}", "${BASE}"])
        self.assertEqual(len(re.findall(r"^ARG BASE=", self.plan, re.M)), 1)
        self.assertFalse([u for u in re.findall(r"^ADD (.*)$", self.plan, re.M) if "--checksum=sha256:" not in u])

    def test_the_folders_are_the_ones_the_server_looks_into(self):
        from flliper.srt import formhp_image_hands, formhp_v100_home

        serve = "".join(p.read_text() for p in sorted((ROOT / "scripts" / "serve").glob("*.sh")))
        self.assertEqual((formhp_v100_home.DEFAULT, formhp_image_hands.EXTRA_SITE_DEFAULT), ("/opt/flliper/v100", "/opt/flliper/pictures"))
        self.assertRegex(self.plan, r"uv venv .* v100;")
        self.assertRegex(self.plan, r"--target pictures ")
        for folder in ("exl3-ext", "tms"):
            self.assertIn(f"/opt/flliper/{folder}", serve)
        self.assertIn("COPY --from=files /out/exl3-ext /opt/flliper/exl3-ext", self.plan)
        self.assertIn("torch_memory_saver_hook_mode_preload_cu13_ring_current.so", serve)
        self.assertIn('/torch_memory_saver_hook_mode_preload_cu${1}_ring_current.so"', self.plan)
        inside = dict(re.findall(r"^ +(FLLIPER_FORMHP_[A-Z]+_LIB_DIR)=(\S+)", self.plan, re.M))
        self.assertEqual(len(inside), 4)
        self.assertNotRegex(self.plan, r"SGLANG_|[Hh][Tt]sglang")            # a name from before makes every process say that it is out of date
        for name, folder in re.findall(r"^env_ (FLLIPER_FORMHP_[A-Z]+_LIB_DIR)=(\S+)", serve, re.M):
            self.assertEqual(inside[name], folder)

    def taken(self) -> list:
        """What the image takes from the folder of the profiles, by the shell that builds it: a name without a file ends the build."""
        words = re.search(r"\(cd \$d/flliper/profiles_release; cp ([\w.*\[\] -]+) /opt/flliper/profiles/\);", self.plan)[1]
        said = subprocess.run(["sh", "-c", f"ls -d {words}"], cwd=PROFILES, capture_output=True, text=True)
        self.assertEqual(said.returncode, 0, said.stderr)
        return said.stdout.split()

    def test_the_27b_asks_for_torchs_libraries_where_they_were_compiled(self):
        """Its folder is a link to the one the image was built with. Under the link's name torch writes another command, and ninja compiles all the same once more."""
        entry = (ROOT / "docker" / "pdflip-release" / "entrypoint.sh").read_text(encoding="utf-8")
        (line,) = re.findall(r"^ *(\[ -n \"\$_TEXT_BY_CALLER\" \] .*)$", entry, re.M)
        self.assertIn("ln -s py312_cu130 /root/.cache/torch_extensions/py312_cu130-$line", self.plan)
        for link, caller, want in ((True, "", "py312_cu130"), (False, "", "py312_cu130-27b"), (True, "1", "")):          # a link, a folder of its own as older images have it, and a path that the caller has set
            with self.subTest((link, caller)), tempfile.TemporaryDirectory() as t:
                there = Path(t).resolve() / "root/.cache/torch_extensions"
                (there / "py312_cu130").mkdir(parents=True)
                (there / "py312_cu130-27b").symlink_to("py312_cu130") if link else (there / "py312_cu130-27b").mkdir()
                r = subprocess.run(["bash", "-euc", line.replace("/root/.cache", f"{there.parent}") + '; printf %s "${TORCH_EXTENSIONS_DIR:-}"'], env={"PATH": os.environ["PATH"], "STAND": "27b", "_TEXT_BY_CALLER": caller}, capture_output=True, text=True)
                self.assertEqual((r.returncode, r.stdout), (0, str(there / want) if want else ""), r.stderr)

    def test_the_profiles_are_the_ones_the_guide_names(self):
        """The image had all thirty of the 27B, the guide named five, and some of either did not start. Whoever reads of a profile has to find it, and what no page names is not there."""
        there = {n.removesuffix(".env") for n in self.taken() if n.endswith(".env")}
        pages = [ROOT / "README.md", ROOT / "docker" / "flliper" / "README.md", *sorted((ROOT / "docs" / "flliper").glob("*.md"))]
        named = {n for p in pages for n in re.findall(r"`(27b(?:-\w+)*)(?:\.env)?`", p.read_text(encoding="utf-8"))}
        self.assertEqual(named, there)
        self.assertEqual(there, {"27b", "27b-nvfp4", "27b-fp8", "27b-base"})            # (another one belongs here once it has been started)

    def test_a_profile_finds_everything_it_reads(self):
        """Read by bash in a folder that has what the image has, each says the same as in the folder it comes from."""
        def says(folder: Path, name: str) -> str:
            got = subprocess.run(["bash", "-c", 'set -euo pipefail; source "$1" >/dev/null; declare -p "${!PROFILE_@}"; declare -f', "-", str(folder / name)], capture_output=True, text=True,
                                 env={"PATH": os.environ["PATH"], "HOME": "/nonexistent"}, timeout=60)
            self.assertEqual((got.returncode, got.stderr), (0, ""), name)
            return got.stdout.replace(str(folder), "<here>")

        with tempfile.TemporaryDirectory() as image:
            for n in self.taken():
                shutil.copy(PROFILES / n, image)
            read = set()
            for n in self.taken():
                if n.endswith(".env"):
                    said = says(Path(image), n)
                    self.assertEqual(said, says(PROFILES, n), n)
                    read |= set(re.findall(r"<here>/([\w.-]+)", said))                    # (what the server reads later: the measured times)
            self.assertEqual({n for n in self.taken() if not n.endswith(".env")}, read)

    def test_the_guide_says_where_the_public_weights_are_and_what_starts_without_a_word(self):
        guide, models = ((ROOT / "docs" / "flliper" / f"{n}.md").read_text(encoding="utf-8") for n in ("quickstart", "models"))

        def says(name: str, *what: str) -> list:
            got = subprocess.run(["bash", "-c", 'source "$1" >/dev/null; shift; for x; do printf "%s\\n" "${!x}"; done', "-", str(PROFILES / f"{name}.env"), *what], capture_output=True, text=True,
                                 env={"PATH": os.environ["PATH"], "FLLIPER_MODELS_DIR": "/your/models"}, timeout=60)
            self.assertEqual(got.returncode, 0, got.stderr)
            return got.stdout.splitlines()

        # each into the folder its profile looks for, and by a revision: a branch moves on
        fetched = re.findall(r"^hf download \S+/Qwen3\.8-27B\S* --revision [0-9a-f]{40} --local-dir (/your/models/\S+)$", guide, re.M)
        self.assertEqual(fetched, [f for n in ("27b-nvfp4", "27b-fp8") for f in says(n, "PROFILE_MODEL", "PROFILE_DRAFT")])
        # who starts without being allowed to: the profile itself, both pages and the command say the same
        accepted = {n for n in (x.removesuffix(".env") for x in self.taken() if x.endswith(".env")) if says(n, "PROFILE_STATUS") == ["abgenommen"]}
        names = lambda text: set(re.findall(r"`(27b(?:-\w+)*)`", text))  # noqa: E731
        self.assertEqual(names(re.search(r"^\* `abgenommen` .*?(?=^\* )", models, re.M | re.S)[0]), accepted)
        self.assertEqual(names(re.search(r"^\* ([^*]*?) starts? just like that\.", guide, re.M)[1]), accepted)
        self.assertEqual({n for n, starts in re.findall(r"^\| `(27b[\w-]*)` \|(?:[^|]*\|){4} ([^|]*) \|", models, re.M) if starts.startswith("yes")}, accepted)
        command = next(b for b in re.findall(r"```bash\n(.*?)```", guide, re.S) if "MODE=pdflip" in b)
        self.assertEqual("FLLIPER_ALLOW_EXPERIMENTAL=1" in command, re.search(r"^PROFILE=(\S+)", command, re.M)[1] not in accepted)

    def test_every_command_of_the_guide_is_one_a_shell_can_read(self):
        """REV=<image revision> stood in the start command of the 27B: whoever pasted it got a syntax error. After `git clone <this repository> flliper` the shell looked for a file named this."""
        blocks = [(n, textwrap.dedent(b)) for n, text in self.guide().items() for _i, b in re.findall(r"^([ \t]*)```bash\n(.*?)^\1```", text, re.M | re.S)]
        self.assertGreater(len(blocks), 30)
        self.assertEqual([(n, said) for n, b in blocks if (said := subprocess.run(["bash", "-n", "-c", b], capture_output=True, text=True).stderr)], [])
        self.assertEqual([(n, gap) for n, b in blocks for gap in re.findall(r"<[A-Za-z][^<>\n]*>", b)], [])

    def test_the_guide_fetches_the_repository_that_the_package_names(self):
        """The address stands in every guide and in the Dockerfile. Whoever changes it begins with python/pyproject.toml, and this names the places that still have the other one."""
        home = tomllib.loads((ROOT / "python" / "pyproject.toml").read_text())["project"]["urls"]["Homepage"]
        clones = {n: re.findall(r"git clone (.*) flliper$", text, re.M) for n, text in self.guide().items()}
        self.assertEqual({n: c for n, c in clones.items() if c and c != [home + ".git"]}, {})
        self.assertEqual([n for n, text in self.guide().items() if "docker build " in text and not clones[n]], [])
        self.assertEqual(re.findall(r'(?:^ARG FILES=|image\.source=")(https://github\.com/[\w-]+/[\w-]+)', self.plan, re.M), [home, home])

    @staticmethod
    def guide():
        """{page: its text}: the README, the guide of the release, the page of each model that has a start script."""
        pages = [ROOT / "README.md", *sorted((ROOT / "docs" / "flliper").glob("*.md")),
                 *(ROOT / "docs" / "basic_usage" / f"{n}.md" for n in ("deepseek_v4_1_flash", "nemochonk_flash_422b", "nemochonk_nano_95b", "qwen3_8_flash_next"))]
        return {p.name: p.read_text(encoding="utf-8") for p in pages}

    def test_the_checksum_of_the_kernels_is_the_one_that_was_compared(self):
        from flliper.srt.utils import kernel_dist_guard as guard

        compared, name = re.search(r"^ADD --checksum=sha256:(\w+) \S+/(sglang_kernel-[0-9.]+)-\S+\.whl ", self.plan, re.M).groups()
        self.assertEqual(re.findall(r" wheel=(\w+);", self.plan), [compared])
        note, where = re.search(r"printf '(\{[^']+\})\\n' \$wheel > /opt/venv/lib/python3\.12/site-packages/(\S+)/direct_url\.json;", self.plan).groups()
        self.assertEqual(where, name + ".dist-info")
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / "direct_url.json").write_text(note % compared)
            self.assertEqual(guard._read_direct_url(Path(folder))[1], compared)

    def test_a_first_start_has_time_to_compile(self):
        """On cards the image brings no kernels for, a first start compiles for 25 minutes and more. The 27B was ended by its own launcher after 15, while it compiled: whoever tried again in a new container
        began from nothing. These limits are there for a start that hangs; a process that ends is noticed at once, whatever they say."""
        from flliper.srt.layers.moe import formhp_transport

        two_hours = 7200
        launcher = (ROOT / "python" / "flliper" / "srt" / "pdflip" / "launcher.py").read_text(encoding="utf-8")
        entry = (ROOT / "docker" / "pdflip-release" / "entrypoint.sh").read_text(encoding="utf-8")
        common = (ROOT / "scripts" / "serve" / "common.sh").read_text(encoding="utf-8")
        found = {
            "group ready": re.findall(r'"--ready-deadline-s", type=float, default=([0-9]+)', launcher), "boot gather": [formhp_transport.FORMHP_BOOT_GATHER_DEADLINE_S],
            "healthy": [n for f in ("Dockerfile", "flliper/Dockerfile.flliper") for n in re.findall(r"^HEALTHCHECK .*--start-period=([0-9]+)s", (ROOT / "docker" / f).read_text(encoding="utf-8"), re.M)],
            "build window": re.findall(r"^ +LAUNCH\+=\(--barlink-build-window-cap-s ([0-9]+)\)", entry, re.M), "P waits for D": re.findall(r"^ +export SGLANG_WEG2_BAR1_CONNECT_S=([0-9]+)$", entry, re.M),
            "build window of the scripts": re.findall(r"^kernels\(\) \{.*?FLLIPER_BARLINK_BUILD_WINDOW_CAP_S=([0-9]+)", common, re.S | re.M),
            "the slowest rank to load": re.findall(r"^UNBALANCED_MODEL_LOADING_TIMEOUT_S = ([0-9]+)", (ROOT / "python" / "flliper" / "srt" / "model_executor" / "model_runner.py").read_text(encoding="utf-8"), re.M),
            # a wait on a card: 60e9 cycles, at 2.6 GHz the shortest of them 23 s, times this
            "a wait on a card": [23 * int(n) for n in re.findall(r"^export FLLIPER_JIT_COLD_BUILD_TIMEOUT_MULT=\$\{FLLIPER_JIT_COLD_BUILD_TIMEOUT_MULT:-([0-9]+)\}", entry, re.M) + re.findall(r"^kernels\(\) \{.*?FLLIPER_JIT_COLD_BUILD_TIMEOUT_MULT=([0-9]+)", common, re.S | re.M)],
        }
        self.assertEqual({k: len(v) for k, v in found.items()}, {"group ready": 1, "boot gather": 1, "healthy": 2, "build window": 2, "P waits for D": 2, "build window of the scripts": 1, "the slowest rank to load": 1, "a wait on a card": 2})
        self.assertFalse({k: v for k, v in found.items() if min(map(float, v)) < two_hours})

    def add_kernels(self, t: Path, volumes: dict, *more, containers=None, guide=None, **env):
        """docker/add_kernels.sh on a computer named workshop-pc, with a docker that runs the script's own commands over folders. ``volumes`` = name -> {file: bytes, or a file to copy with its time}, ``more`` = the script's further
        arguments, ``containers`` = names of those that have used the volumes (every model's), ``guide`` = another text of docs/flliper/quickstart.md. What an image holds lies in t/images/<name>; while something runs in
        it, that is t/image. -> (the process, what went into the image, or None if a:2 did not get its name)"""
        tools, vol = t / "tools", t / "volumes"
        containers = self.ALL if containers is None else containers
        tools.mkdir()
        for name, files in volumes.items():
            for f, b in files.items():
                (vol / name / f).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(b, vol / name / f) if isinstance(b, Path) else (vol / name / f).write_bytes(b)
        tool = lambda name, text: ((tools / name).write_text("#!/bin/bash\n" + text), (tools / name).chmod(0o755))  # noqa: E731
        tool("uname", "echo workshop-pc\n")
        tool("nvidia-smi", "echo '    GPU UUID        : GPU-0a1b2c3d-1111-2222-3333-444455556666'; echo '    Serial Number   : N/A'\n")
        tool("docker", f"""case "$1 $2" in
  "image inspect") case "${{@: -1}}" in a:0) echo sha256:aaaaaaaaaaaaffff ;; *) echo sha256:0123456789abcdef ;; esac ;;
  "volume inspect") [ -d {vol}/"$3" ] ;;
  "volume ls") ls {vol} 2>/dev/null ;;
  "ps -a") for n in {" ".join(containers) or "''"}; do case "$4 $n" in volume=flliper-kernels-*\\ flliper-27b*) ;; volume=flliper-kernels-*\\ *) echo "$n" ;; volume=flliper-27b-*\\ flliper-27b*) [ "$6" = ancestor={env.get("STARTED", "a:1")} ] && echo "$n" ;; esac; done ;;
  "run --rm") root=$(mktemp -d {t}/root.XXXX); while [ $# -gt 0 ]; do case "$1" in -v) IFS=: read -r from to _ <<<"$2"; [ "${{from#/}}" != "$from" ] || from={vol}/$from; mkdir -p "$root$(dirname "$to")"; ln -s "$from" "$root$to"; shift ;; -c) script=$2 uid=$3 folders=$4 ;; --entrypoint) entry=$2 image=$3; shift 2; [ "$entry" = bash ] || {{ shift; break; }} ;; esac; shift; done
    if [ "$entry" = python3 ]; then                                   # docker/kernel_times.py: t/image is the image now, with what was added to it
      rm -rf {t}/image; from=$image; [ "$image" != sha256:made ] || from=a:1; mkdir -p {t}/images/$from; cp -a {t}/images/$from {t}/image; mkdir -p {t}/image/root
      [ "$image" != sha256:made ] || cp -a {t}/made/. {t}/image/root/
      a=(); for x; do case "$x" in /root/*) a+=("{t}/image$x") ;; /*) a+=("$root$x") ;; *) a+=("$x") ;; esac; done; exec {sys.executable} "${{a[@]}}"
    fi
    bash -c "$(sed "s# /\\(new\\|kernels\\|triton\\)\\b# $root/\\1#g" <<<"$script")" "$uid" "$folders" ;;
  build*) cp -a "${{@: -1}}" {t}/made; echo sha256:made ;;
  rmi*) rm -r {t}/made ;;
  "tag sha256:made") mv {t}/made {t}/built ;;
esac
""")
        root = ROOT
        if guide is not None:
            root = t / "tree"
            for x in ("docker/add_kernels.sh", "docker/kernel_times.py", *(f"scripts/serve/{f.name}" for f in (ROOT / "scripts/serve").glob("*.sh")), "docs/flliper/quickstart.md"):
                (root / x).parent.mkdir(parents=True, exist_ok=True)
                (root / x).write_text(guide if x.endswith(".md") else (ROOT / x).read_text(encoding="utf-8"), encoding="utf-8")
        r = subprocess.run(["bash", str(root / "docker" / "add_kernels.sh"), "a:1", "a:2", *more], env={**os.environ, **env, "PATH": f"{tools}:{os.environ['PATH']}", "HOME": "/home/workshop", "TMPDIR": str(t)}, capture_output=True, text=True)
        built = t / "built"
        self.assertFalse([p for p in t.iterdir() if p.name.startswith("tmp.")])                        # nothing is left lying about
        return r, {p.relative_to(built).as_posix(): p.read_bytes() for p in built.rglob("*") if p.is_file()} if built.exists() else None

    RECORD = b'{\n "build_hash": "b0", "host": "workshop-pc",\n "module": "m"}'
    MODULE = {"tvm-ffi/m/m.so": b"\x7fELF\0code\0", "tvm-ffi/m/.sgl_jit_complete": b"", "tvm-ffi/m/sgl_jit_provenance.json": RECORD}

    SHARED, TRITON = "flliper-kernels-0123456789ab", "flliper-triton-0123456789ab"
    ALL = ("flliper-nano-95b", "flliper-qwen", "flliper-422b", "flliper-deepseek", "flliper-27b")

    @staticmethod
    def of_27b(rev: str, files: dict) -> dict:
        """{volume: {file: bytes}} as the command in the guide starts the 27B: ``files`` by their place below /root, each in the volume that lies there."""
        its = {to: name.replace("$REV", rev) for name, to in re.findall(r"^ *-v (flliper-27b-\S*?):/root/(\S+)", (ROOT / "docs/flliper/quickstart.md").read_text(encoding="utf-8"), re.M)}
        volumes = {name: {".flliper-stand": b"27b"} for name in its.values()}
        for f, b in files.items():
            to = next(x for x in its if f.startswith(x + "/"))
            volumes[its[to]][f[len(to) + 1:]] = b
        return volumes

    def test_the_names_of_the_volumes_stand_in_one_place(self):
        """The scripts name them after the image, common.sh does it; those of the 27B are read out of the guide's command, and the script knows none of them by heart."""
        common, script = (ROOT / "scripts" / "serve" / "common.sh").read_text(encoding="utf-8"), (ROOT / "docker" / "add_kernels.sh").read_text(encoding="utf-8")
        self.assertEqual(sorted(re.findall(r'vol "(flliper-(?:kernels|triton)-\S+?):/root/', common)), ["flliper-kernels-${id:-new}", "flliper-triton-${id:-new}"])
        self.assertIn('"flliper-$k-$id', script)
        its = self.of_27b("x", {})
        self.assertGreaterEqual(len(its), 5)
        self.assertFalse([n for n in its if n[:-2] in script])
        self.assertEqual(set(self.ALL) - {"flliper-27b"}, {n for f in (ROOT / "scripts" / "serve").glob("*.sh") for n in re.findall(r"^NAME=\$\{NAME:-(.*)\}$", f.read_text(encoding="utf-8"), re.M)})

    def test_added_kernels_come_out_of_the_volumes_of_the_start_commands(self):
        both, c = "flashinfer/0.7.0/86/cached_ops/topk/", ".cache/"
        with tempfile.TemporaryDirectory() as t:
            r, files = self.add_kernels(Path(t), {
                self.SHARED: {**self.MODULE, both + "topk.so": b"one", both + ".ninja_log": b"one", "flashinfer/0.7.0/86/cached_ops/norm/norm.cuda.o": b"cut short", "tvm-ffi/half/half.so": b"cut short", "torch/x": b"not asked for", "torch/kernels/exp2": b"e", "triton-pictures/r0/p/p.cubin": b"p", "tilelang/0.1.11-x86_64/kernels/k/executable.so": b"t",
                              "torch_extensions/py312_cu130/barlink_bar1_dmabuf_ext/barlink_bar1_dmabuf_ext.so": b"another driver", "torch_extensions/py312_cu128/hash/hash.so": b"h", "flliper-formhp-graph-lib/zc/liba.so": b"a"},
                self.TRITON: {"r0/k/k.cubin": b"k"},
                **self.of_27b("7a1", {c + both + "topk.so": b"27b", c + both + ".ninja_log": b"27b", c + both + "more.o": b"27b", c + "tvm-ffi/n/n.so": b"n", c + "tvm-ffi/n/.sgl_jit_complete": b"", ".triton/r0/l/l.cubin": b"l"})}, containers=self.ALL)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertEqual(set(files), {c + "tvm-ffi/m/m.so", c + "tvm-ffi/m/.sgl_jit_complete", c + "tvm-ffi/m/sgl_jit_provenance.json", c + "tvm-ffi/n/n.so", c + "tvm-ffi/n/.sgl_jit_complete", c + "triton-pictures/r0/p/p.cubin", c + "tilelang/0.1.11-x86_64/kernels/k/executable.so", c + "torch/kernels/exp2", c + "flliper-formhp-graph-lib/zc/liba.so",
                                          c + "torch_extensions/py312_cu128/hash/hash.so", c + both + "topk.so", c + both + ".ninja_log", ".triton/r0/k/k.cubin", ".triton/r0/l/l.cubin"})
            self.assertEqual(files[c + both + "topk.so"], files[c + both + ".ninja_log"])              # a folder comes whole from one start
            self.assertIn("a:2 has 3 kernels of Triton", r.stdout)
            self.assertIn("those of the 27B from the set 7a1", r.stdout)
            self.assertNotIn("NOT", r.stderr)

    def test_a_model_without_kernels_is_named(self):
        """An image that lacks a model's kernels is not built without a word: the 27B's are missed before it is, a model of the scripts, which share their volumes, is named by the container it does not have."""
        shared, own = {self.SHARED: self.MODULE, self.TRITON: {"r0/k/k.cubin": b"k"}}, {".triton/r0/l/l.cubin": b"l"}
        others = ("deepseek-v4.1-flash", "nemochonk-flash-422b", "nemochonk-nano-95b", "qwen3.8-flash-next")
        for what, volumes, more, env, rc, says in (
                ("never started", shared, (), {}, 1, "NOTHING OF THE 27B"), ("left out", shared, (), {"WITHOUT": "27b"}, 0, "NOT IN IT, or not all of them: the kernels of 27b"), ("two sets", {**shared, **self.of_27b("old", own), **self.of_27b("new", own)}, (), {}, 1, "2 sets of kernels of the 27B: new old"),
                ("one of two", {**shared, **self.of_27b("old", own), **self.of_27b("new", own)}, ("new",), {}, 0, ""), ("a set there is not", {**shared, **self.of_27b("old", own)}, ("new",), {}, 1, "REV of the 27B can be: old"),
                ("the 27B alone", self.of_27b("old", own), (), {"WITHOUT": " ".join(others)}, 0, f"NOT IN IT, or not all of them: the kernels of {' '.join(others)}"), ("a name there is not", shared, (), {"WITHOUT": "27B"}, 2, "27B is no model. WITHOUT and SEEN take: 27b deepseek-v4.1-flash"),
                ("a start of the 27B that was refused", {**shared, **self.of_27b("old", {})}, (), {}, 1, "NOTHING OF THE 27B: the volumes are there and hold no kernel"), ("a refused start of the others", {self.SHARED: {".x": b""}, self.TRITON: {".x": b""}, **self.of_27b("old", own)}, (), {}, 1, "NOTHING OF THE MODELS OF scripts/serve"), ("nothing", {}, (), {}, 1, "nothing was started"), ("nothing, and without the 27B", {}, (), {"WITHOUT": "27b"}, 1, "nothing was started")):
            with self.subTest(what), tempfile.TemporaryDirectory() as t:
                r, files = self.add_kernels(Path(t), volumes, *more, **env)
                self.assertEqual((r.returncode, files is None), (rc, bool(rc)), r.stderr)
                self.assertIn(says, r.stderr)
        text = (ROOT / "docs/flliper/quickstart.md").read_text(encoding="utf-8")
        for what, old, new, says in (("a name that is not understood", "$REV-torchext:", "$REV-torch_ext:", "not understood here"), ("a folder that nobody copies", ":/root/.cache/torch_extensions", ":/root/.cache/something", "where no kernels are looked for")):
            with self.subTest(what), tempfile.TemporaryDirectory() as t:
                self.assertEqual(text.count(old), 1)
                r, files = self.add_kernels(Path(t), {**shared, **self.of_27b("old", own)}, guide=text.replace(old, new))
                self.assertEqual((r.returncode, files), (1, None), r.stderr)
                self.assertIn(says, r.stderr)
        # nobody has seen a start of it: nothing is built, until somebody says that there was one or that it does not matter
        both, two, missing = {**shared, **self.of_27b("old", own)}, ("flliper-nano-95b", "flliper-qwen"), "deepseek-v4.1-flash nemochonk-flash-422b 27b"
        for what, containers, env, says in (("all", self.ALL, {}, None), ("two of five", two, {}, f"NOT SEEN: {missing}. No container"), ("the others were removed", two, {"SEEN": missing}, None), ("one was removed", two, {"SEEN": "27b"}, "NOT SEEN: deepseek-v4.1-flash nemochonk-flash-422b. No"),
                                            ("not needed", two, {"WITHOUT": "deepseek-v4.1-flash", "SEEN": "nemochonk-flash-422b 27b"}, None)):
            with self.subTest(what), tempfile.TemporaryDirectory() as t:
                r, files = self.add_kernels(Path(t), both, containers=containers, **env)
                self.assertEqual((r.returncode, files is None), (int(bool(says)), bool(says)), r.stderr)
                self.assertIn(says, r.stderr) if says else self.assertNotIn("NOT SEEN", r.stderr)

    INC = "opt/venv/lib/python3.12/site-packages/flashinfer"
    TOPK, BAR1, HASH = "flashinfer/0.7.0/86/cached_ops/topk", "torch_extensions/py312_cu130/barlink", "flliper_v100/torch_ext/tm"

    def compiled(self, t: Path, name: str, image: str = "a:0") -> dict:
        """Module ``name``, compiled by ninja in ``image``, the way FlashInfer and torch write it down -> {its files, for a volume on /root/.cache}. Its library is its source and the two headers, one behind the other."""
        at, inc = t / "image" / "root/.cache" / name, t / "image" / self.INC / "data"
        shutil.rmtree(t / "image", ignore_errors=True)
        shutil.copytree(t / "images" / image, t / "image")
        at.mkdir(parents=True)
        (at / "build.ninja").write_text(f"""rule cuda_compile
  command = cat $in {inc}/a.h {inc}/b.h > $out && echo "$out: $in {inc}/a.h {inc}/b.h" > $out.d
  depfile = $out.d
  deps = gcc
rule link
  command = cat $in > $out
build {at}/m.o: cuda_compile {inc}/m.cu
build {at}/m.so: link {at}/m.o
""")
        subprocess.run(["ninja", "-C", str(at)], check=True, capture_output=True)
        kept = t / "kept" / image / name
        shutil.copytree(at, kept)
        return {f"{name}/{f.name}": f for f in kept.iterdir()}

    def images(self, t: Path, built: int = 60):
        """Two images with the same packages. As the real ones, each has its files' times from its own build: a:0 is an hour old, a:1 is built after the kernels of a:0, in ``built`` seconds from now."""
        for image, age in (("a:0", -3600), ("a:1", built)):
            for f, text in (("data/m.cu", "m"), ("data/a.h", "a"), ("data/b.h", "b"), ("jit/core.py", "FLAGS = '-O3'")):
                (t / "images" / image / self.INC / f).parent.mkdir(parents=True, exist_ok=True)
                self.write(t, image, f, text, age)

    def write(self, t: Path, image: str, f: str, text: str, age: int = 60):
        (t / "images" / image / self.INC / f).write_text(text)
        os.utime(t / "images" / image / self.INC / f, (time.time() + age,) * 2)

    def start(self, t: Path, name: str, *options) -> str:
        """What ninja says to module ``name`` in the image a:2."""
        shutil.rmtree(t / "image")
        shutil.copytree(t / "images" / "a:1", t / "image")
        shutil.copytree(t / "built", t / "image" / "root", dirs_exist_ok=True)
        return "".join(subprocess.run(["ninja", *options, "-C", str(t / "image" / "root/.cache" / name)], capture_output=True, text=True, check=True).stdout for _ in range(2))

    def test_a_kernel_from_before_holds_in_a_newer_image(self):
        """uv gives every file of a package the time of the image's build, and ninja wants a kernel younger than its sources: each new image would compile all of FlashInfer's kernels again. Real ninja, three folders that are its."""
        with tempfile.TemporaryDirectory() as folder:
            t = Path(folder)
            self.images(t)
            files = {f: p for name in (self.TOPK, self.BAR1, self.HASH) for f, p in self.compiled(t, name).items()}
            # without the script's step: into the image as they are
            for f, p in files.items():
                (t / "built" / ".cache" / f).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(p, t / "built" / ".cache" / f)
            for name in (self.TOPK, self.BAR1, self.HASH):
                said = self.start(t, name, "-n")
                self.assertNotIn("no work to do", said)
                self.assertIn("[2/2]", said)                                                     # the kernel and its library
            shutil.rmtree(t / "built")
            # with it. Asked twice, and for real: ninja would write if it did anything
            r, got = self.add_kernels(t, {"flliper-kernels-aaaaaaaaaaaa": files, "flliper-triton-aaaaaaaaaaaa": {"r0/k/k.cubin": b"k"}}, STARTED="a:0", WITHOUT="27b")
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn(f".cache/{self.TOPK}/m.so", got)
            for name in (self.TOPK, self.BAR1, self.HASH):
                before = (t / "built" / ".cache" / name / "m.so").stat().st_mtime_ns
                self.assertEqual(self.start(t, name).count("ninja: no work to do."), 2)
                self.assertEqual((t / "image" / "root/.cache" / name / "m.so").stat().st_mtime_ns, before)
            # Docker keeps the seconds of a file's time, not what is behind them
            for f in (t / "built").rglob("m.*"):
                os.utime(f, (int(f.stat().st_mtime),) * 2)
            self.assertEqual(self.start(t, self.TOPK).count("ninja: no work to do."), 2)

    def test_a_kernel_whose_sources_have_changed_stops_the_image(self):
        """The time says nothing about that any more, so the script has to: by the content of every file the kernel was compiled from, whatever its time, and by ninja's checksum of the command."""
        old = lambda t: self.write(t, "a:0", "data/b.h", "b", 30)  # noqa: E731
        for what, change, says in (
                ("the source", lambda t: self.write(t, "a:1", "data/m.cu", "other"), "data/m.cu is another one in the new image"),
                ("a header, and it looks old", lambda t: self.write(t, "a:1", "data/b.h", "other", -9999), "data/b.h is another one in the new image"),
                ("a header is gone", lambda t: (t / "images" / "a:1" / self.INC / "data/a.h").unlink(), "data/a.h is not there in the new image"),
                ("the code that writes the command", lambda t: self.write(t, "a:1", "jit/core.py", "FLAGS = '-O2'"), "site-packages/flashinfer/*.py is another one in the new image"),
                ("compiled before the image it is said to be from", old, "data/b.h is younger there"),
                ("another command", None, "command line changed")):
            with self.subTest(what), tempfile.TemporaryDirectory() as folder:
                t = Path(folder)
                self.images(t)
                files = self.compiled(t, self.TOPK)
                if change:
                    change(t)
                else:                                                                             # FlashInfer has written the command anew, with another option
                    rules = files[f"{self.TOPK}/build.ninja"]
                    rules.write_text(rules.read_text().replace("cat $in > $out", "cat -u $in > $out"))
                r, got = self.add_kernels(t, {"flliper-kernels-aaaaaaaaaaaa": {**files, **self.MODULE}}, STARTED="a:0", WITHOUT="27b")
                self.assertEqual((r.returncode, got), (1, None), r.stderr)
                self.assertRegex(r.stderr, re.escape(f"{self.TOPK}: ") + ".*" + re.escape(says))
                self.assertIn("a:2 is not made", r.stderr)
                self.assertFalse((t / "made").exists())

    def test_what_the_image_has_compiled_itself_stays(self):
        """Its own libraries are from its own sources: an older one out of a volume does not replace them, and is no reason to stop."""
        with tempfile.TemporaryDirectory() as folder:
            t = Path(folder)
            self.images(t, built=-60)                                                            # and it has compiled its own library since
            files = {**self.compiled(t, self.BAR1), **self.MODULE}
            self.write(t, "a:1", "data/m.cu", "other", -60)
            theirs, own = self.compiled(t, self.BAR1, "a:1"), t / "images" / "a:1" / "root/.cache" / self.BAR1
            own.mkdir(parents=True)
            for f, p in theirs.items():
                shutil.copy2(p, own / Path(f).name)
            r, got = self.add_kernels(t, {"flliper-kernels-aaaaaaaaaaaa": files}, STARTED="a:0", WITHOUT="27b")
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertFalse([f for f in got if self.BAR1 in f])
            self.assertIn(".cache/tvm-ffi/m/m.so", got)

    def test_of_a_triton_kernel_the_stages_stay_behind(self):
        k = lambda d: {f"{d}/k.{x}": x.encode() for x in ("json", "cubin", "source", "ttir", "ttgir", "llir", "ptx")} | {f"{d}/__grp__k.json": b"{}"}  # noqa: E731
        with tempfile.TemporaryDirectory() as t:
            r, files = self.add_kernels(Path(t), {self.SHARED: {**self.MODULE, **k("triton-pictures/r0/p")}, self.TRITON: {**k("r1/q"), "cache/s/launch.so": b"s"}}, WITHOUT="27b")
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertEqual({f for f in files if "triton" in f}, {f"{d}/{x}" for d in (".cache/triton-pictures/r0/p", ".triton/r1/q") for x in ("k.json", "k.cubin", "__grp__k.json")} | {".triton/cache/s/launch.so"})

    def test_triton_takes_a_kernel_without_its_stages(self):
        """What the test above leaves is a hit: the machine code comes out of it, nothing is compiled. For the RTX 5090, without a card."""
        for x in ("triton", "torch"):
            if importlib.util.find_spec(x) is None:
                self.skipTest(f"{x} is not installed")
        with tempfile.TemporaryDirectory() as t:
            (Path(t) / "one_kernel.py").write_text("""import triton, triton.language as tl
from triton import knobs
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource, compile
@triton.jit
def k(x, n):
    i = tl.arange(0, 64); m = i < n; tl.store(x + i, tl.load(x + i, mask=m, other=0.0) * 2.0, mask=m)
hits = []; knobs.compilation.listener = lambda **e: hits.append(e["cache_hit"])
c = compile(ASTSource(k, {"x": "*fp32", "n": "i32"}, None, None), target=GPUTarget("cuda", 120, 32), options={"num_warps": 4})
print(*hits, c.kernel[:4], len(c.kernel), sorted(c.asm))
""")
            run = lambda: subprocess.run([sys.executable, t + "/one_kernel.py"], env={**os.environ, "TRITON_CACHE_DIR": t + "/cache"}, capture_output=True, text=True, timeout=120)  # noqa: E731
            first = run()
            self.assertEqual(first.returncode, 0, first.stderr[-800:])
            self.assertTrue(first.stdout.startswith("False "), first.stdout)
            stages = [p for p in Path(t).rglob("*") if p.suffix in (".source", ".ttir", ".ttgir", ".llir", ".ptx")]
            self.assertEqual(len(stages), 5)
            [p.unlink() for p in stages]
            again = run()
            self.assertEqual(again.stdout.split("[")[0], first.stdout.split("[")[0].replace("False", "True"), again.stderr[-800:])
            self.assertIn("['cubin']", again.stdout)

    def test_added_kernels_say_nothing_about_the_computer(self):
        """The machine's name goes out of the records, and a file that names a card, the machine or the home folder keeps the image from being built."""
        for bad, where in ((b"", ""), (b"\x7fELF\0GPU-0a1b2c3d-1111-2222-3333-444455556666\0", "tvm-ffi/m/m.so"), (b"built on workshop-pc\n", "torch_extensions/notes.txt"), (b"/*/home/workshop/src/a.cu*/", "torch_extensions/a.cu")):
            with self.subTest(where), tempfile.TemporaryDirectory() as t:
                r, files = self.add_kernels(Path(t), {"flliper-kernels-0123456789ab": {**self.MODULE, "torch_extensions/x.log": b"", **({where: bad} if where else {})}, "flliper-triton-0123456789ab": {"r0/k/k.cubin": b"k"}}, WITHOUT="27b")
                if where:
                    self.assertEqual((r.returncode, files), (1, None), r.stderr)
                    self.assertIn(where, r.stderr)
                    continue
                self.assertEqual(r.returncode, 0, r.stderr)
                self.assertEqual(json.loads(files[".cache/tvm-ffi/m/sgl_jit_provenance.json"]), {"build_hash": "b0", "host": "", "module": "m"})
                self.assertFalse([f for f in files if f.endswith(".log")])

    def test_what_is_compiled_ahead_exists(self):
        for jobs in (prebuild.RTX, prebuild.V100):
            self.assertEqual(len({repr(j) for j in jobs}), len(jobs))
            for module, function, args in jobs:
                inspect.signature(getattr(importlib.import_module(module), function)).bind(**args)


class TestPrebuild(unittest.TestCase):
    def test_a_failure_is_named_and_the_others_are_built(self):
        said = []
        failed = prebuild.run((("json", "no_such_function", {}), ("os.path", "join", {"a": "/built"}), ("builtins", "print", {})), [], said.append)
        self.assertEqual(failed, 2)
        self.assertRegex(said[0], r"^FAILED +json\.no_such_function: AttributeError")
        self.assertRegex(said[1], r"^ +0\.0 s  /built$")
        self.assertRegex(said[2], r"^FAILED +builtins\.print: RuntimeError: nothing was built")
        self.assertEqual(said[3], "1 of 3 built")


if __name__ == "__main__":
    unittest.main()
