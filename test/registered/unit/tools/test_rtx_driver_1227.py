# SPDX-License-Identifier: Apache-2.0
"""tools/rtx_driver: the patch to NVIDIA's open kernel modules and the module dmabuf_holder. No driver, no card, no root: the machine is a folder.

What is held here: the server and the kernel module mean the same by the calls between them; the start commands, the server and the patch use the same registry key; the installer refuses modules of
another version than the driver's, leaves a folder it has not made alone, and takes back exactly what it has put in place."""

from __future__ import annotations

import os
import re
import struct
import subprocess
import tempfile
import unittest
from pathlib import Path

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="stage-a-test-cpu")

ROOT = Path(__file__).resolve().parents[4]
TOOLS = ROOT / "tools" / "rtx_driver"
BAR1 = (ROOT / "python/flliper/srt/distributed/device_communicators/barlink_bar1.py").read_text(encoding="utf-8")
V = "595.58.03"


class TestTheServerAndTheModule(unittest.TestCase):
    def test_both_mean_the_same_structs_and_calls(self):
        header = (TOOLS / "dmabuf_holder/dmabuf_holder.h").read_text(encoding="utf-8")
        code = {"__s32": "i", "__u32": "I", "__u8": "B", "__u64": "Q"}

        def fields(name):
            body = re.search(rf"struct {name} \{{(.*?)\n\}};", header, re.S)[1]
            return "=" + "".join(code[t] for t in re.findall(r"^\t(__[su]\d+)\s+\w+;", re.sub(r"/\*.*?\*/", "", body, flags=re.S), re.M))

        self.assertEqual(fields("dmabuf_holder_hold"), re.search(r'_HOLD_FMT = "([^"]+)"', BAR1)[1])
        self.assertEqual(fields("dmabuf_holder_release"), re.search(r'_REL_FMT = "([^"]+)"', BAR1)[1])
        self.assertEqual(struct.calcsize(fields("dmabuf_holder_hold")), struct.calcsize(fields("dmabuf_holder_hold").replace("=", "@")))      # no hidden padding for the C compiler
        self.assertEqual(re.search(r"IOC_MAGIC (\w+)", header)[1], re.search(r"_MAGIC = (\w+)", BAR1)[1])
        self.assertRegex(header, r"IOC_HOLD \\\n\t_IOWR\(DMABUF_HOLDER_IOC_MAGIC, 1, struct dmabuf_holder_hold\)")
        self.assertRegex(header, r"IOC_RELEASE \\\n\t_IOW\(DMABUF_HOLDER_IOC_MAGIC, 2, struct dmabuf_holder_release\)")
        self.assertIn("IOC_HOLD = _ioc(_IOC_READ | _IOC_WRITE, _MAGIC, 1, _HOLD_SIZE)", BAR1)
        self.assertIn("IOC_RELEASE = _ioc(_IOC_WRITE, _MAGIC, 2, _REL_SIZE)", BAR1)

    def test_one_registry_key_everywhere(self):
        key = "RMSmallBarP2PPeerBar1"
        self.assertIn(f'+#define NV_REG_STR_RM_SMALLBAR_P2P_PEER_BAR1 ', re.sub(r" +", " ", (TOOLS / "smallbar.patch").read_text(encoding="utf-8")))
        for f in (TOOLS / "smallbar.patch", TOOLS / "install.sh", TOOLS / "check.sh", ROOT / "scripts/serve/common.sh", ROOT / "docs/flliper/rtx_driver.md"):
            self.assertIn(key, f.read_text(encoding="utf-8"), f.name)
        self.assertIn(f'"{key}"', BAR1)

    def test_licences(self):
        self.assertTrue((TOOLS / "dmabuf_holder/dmabuf_holder.c").read_text().startswith("// SPDX-License-Identifier: GPL-2.0\n"))
        self.assertIn("GNU GENERAL PUBLIC LICENSE\n                       Version 2, June 1991", (TOOLS / "dmabuf_holder/COPYING").read_text())
        self.assertIn("SPDX-License-Identifier: MIT", (TOOLS / "smallbar.patch").read_text(encoding="utf-8").split("\n")[0])
        self.assertEqual(len(re.findall(r"^diff --git ", (TOOLS / "smallbar.patch").read_text(encoding="utf-8"), re.M)), 21)          # as its first lines and the page say


class TestTheBuildFolder(unittest.TestCase):
    """build.sh works in the folder it is given. The compiler is none here: every build fails as one does that does not compile."""

    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.top = Path(t.name)
        self.src, self.out, self.bin, self.headers = (self.top / n for n in ("driver", "out", "bin", "headers"))
        for d in (self.src / "kernel-open", self.out, self.bin, self.headers):
            d.mkdir(parents=True)
        (self.src / "version.mk").write_text(f"NVIDIA_VERSION = {V}\n")
        (self.headers / "Makefile").write_text("x")
        (self.out / "notes.txt").write_text("mine")
        for name, does in (("patch", "exit 0"), ("modinfo", "exit 0"), ("make", "echo 'error: no compiler'; exit 2")):
            (self.bin / name).write_text(f"#!/bin/bash\n{does}\n")
            (self.bin / name).chmod(0o755)

    def build(self):
        env = {"PATH": f"{self.bin}:{os.environ['PATH']}", "KERNEL_HEADERS": str(self.headers), "CC": "true"}
        return subprocess.run(["bash", str(TOOLS / "build.sh"), str(self.src), str(self.out), "6.1-x"], env=env, capture_output=True, text=True, timeout=60)

    def everything(self):
        return {str(p.relative_to(self.out)): p.read_text() if p.is_file() else None for p in sorted(self.out.rglob("*"))}

    def test_a_folder_of_the_same_name_that_is_somebody_elses_stays(self):
        for name in ("build-6.1-x", f"nvidia-open-{V}"):
            d = self.out / name
            (d / "kernel-open").mkdir(parents=True)
            (d / "kernel-open/changed.c").write_text("mine")
            before = self.everything()
            r = self.build()
            self.assertEqual(self.everything(), before, f"{name}: files are gone, or the script has begun to build")
            self.assertEqual(r.returncode, 1)
            self.assertIn(f"{name} is there already, and this script has not made it. Nothing was built", r.stderr)
            d.rename(self.top / f"moved-{name}")

    def test_what_a_build_that_failed_has_left_is_no_obstacle(self):
        for _ in range(2):
            r = self.build()
            self.assertEqual(r.returncode, 1)
            self.assertIn("it does not compile", r.stderr)
            self.assertTrue((self.out / "build-6.1-x/driver/version.mk").exists())
            self.assertFalse((self.out / "build-6.1-x/driver/stale").exists())
            (self.out / "build-6.1-x/driver/stale").write_text("x")
        self.assertEqual((self.out / "notes.txt").read_text(), "mine")


class TestInstallation(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.top = Path(t.name)
        self.built, self.root, self.bin = self.top / "built", self.top / "root", self.top / "bin"
        for d in (self.built / "modules/6.1-x", self.built / f"nvidia-open-{V}/kernel-open/common/inc", self.root / "lib/modules/6.1-x/updates/dkms", self.root / "etc/modprobe.d", self.bin):
            d.mkdir(parents=True)
        for m in ("nvidia", "nvidia-uvm", "nvidia-modeset", "nvidia-drm", "nvidia-peermem", "dmabuf_holder"):
            (self.built / f"modules/6.1-x/{m}.ko").write_text("patched")
        (self.built / f"nvidia-open-{V}/version.mk").write_text(f"NVIDIA_VERSION = {V}\n")
        self.own = self.root / "lib/modules/6.1-x/updates/dkms/nvidia.ko"
        self.own.write_text("the driver's own")
        self.installed(V)

    def installed(self, version):
        (self.bin / "modinfo").write_text(f"#!/bin/bash\necho {version}\n")
        (self.bin / "modinfo").chmod(0o755)

    def install(self, *args):
        return subprocess.run(["bash", str(TOOLS / "install.sh"), *map(str, args)], env={"PATH": f"{self.bin}:{os.environ['PATH']}", "DESTDIR": str(self.root)}, capture_output=True, text=True, timeout=60)

    def files(self):
        return sorted(str(p.relative_to(self.root)) for p in self.root.rglob("*") if p.is_file())

    def test_in_and_out(self):
        other = self.root / "usr/src/nvidia-open-somebody-elses"
        other.mkdir(parents=True)
        (other / "version.mk").write_text("x")
        before = self.files()
        r = self.install(self.built)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual((self.root / "lib/modules/6.1-x/updates/flliper/nvidia.ko").read_text(), "patched")
        order = (self.root / "etc/depmod.d/flliper.conf").read_text()
        for m in (self.built / "modules/6.1-x").iterdir():
            self.assertIn(f"override {m.stem} * updates/flliper\n", order)                              # every module that was built goes before the driver's own
        self.assertIn("\noptions nvidia NVreg_RegistryDwords=RMSmallBarP2PPeerBar1=1;PeerMappingOverride=1\n", (self.root / "etc/modprobe.d/flliper-nvidia.conf").read_text())
        self.assertEqual((self.root / "etc/modules-load.d/flliper.conf").read_text(), "dmabuf_holder\n")
        self.assertTrue((self.root / f"usr/src/flliper-nvidia-open-{V}/version.mk").exists())              # where scripts/serve/common.sh looks for the headers
        self.assertEqual(self.own.read_text(), "the driver's own")
        self.assertEqual(self.install("--uninstall").returncode, 0)
        self.assertEqual(self.files(), before)

    def test_another_driver_version_is_refused(self):
        """A module that does not fit the libraries leaves the machine without cards."""
        self.installed("599.01")
        before = self.files()
        r = self.install(self.built)
        self.assertEqual(r.returncode, 1)
        self.assertIn(f"the installed driver is 599.01, these modules are {V}", r.stderr)
        self.assertEqual(self.files(), before)
        self.own.unlink()
        self.assertIn("there is no NVIDIA driver for kernel 6.1-x", self.install(self.built).stderr)

    def test_nvidias_own_package_stays_and_is_no_obstacle(self):
        """kmod-nvidia-open-dkms keeps its source in /usr/src/nvidia-open-<version>. That is no obstacle, and it is as it was after the script is gone again."""
        dkms = self.root / f"usr/src/nvidia-open-{V}"
        (dkms / "src/src/common/sdk/nvidia/inc").mkdir(parents=True)
        for f in ("dkms.conf", "version.mk", "src/src/common/sdk/nvidia/inc/nvos.h"):
            (dkms / f).write_text("NVIDIA's")
        before = self.files()
        for _ in range(2):
            self.assertEqual(self.install(self.built).returncode, 0)
            self.assertEqual({(dkms / f).read_text() for f in ("dkms.conf", "version.mk", "src/src/common/sdk/nvidia/inc/nvos.h")}, {"NVIDIA's"})
        self.assertEqual(self.install("--uninstall").returncode, 0)
        self.assertEqual(self.files(), before)

    def test_what_this_script_has_put_there_under_the_name_before_goes_as_well(self):
        old, link = self.root / f"usr/src/nvidia-open-{V}", self.root / "usr/src/nvidia-open-link"
        outside = self.top / "outside"
        for d in (old, outside):
            d.mkdir(parents=True)
            (d / ".from-flliper").write_text("")
            (d / "version.mk").write_text("x")
        link.symlink_to(outside)                                                                            # (somebody's: neither it goes nor what it points to)
        self.assertEqual(self.install(self.built).returncode, 0)
        self.assertTrue((old / "version.mk").exists())
        self.assertEqual(self.install("--uninstall").returncode, 0)
        self.assertFalse(old.exists())
        self.assertTrue(link.is_symlink() and (outside / "version.mk").exists())

    def test_built_into_the_folder_the_headers_go_to(self):
        """build.sh <source> /usr/src, then install.sh /usr/src: the folder it takes from stays whole, also when the script is taken away again."""
        place = self.root / "usr/src"
        place.parent.mkdir(parents=True)
        self.built.rename(place)
        (place / f"nvidia-open-{V}/.built-by-flliper").write_text("")
        before = self.files()
        for _ in range(2):
            r = self.install(place)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertTrue((place / f"flliper-nvidia-open-{V}/version.mk").exists() and (place / f"nvidia-open-{V}/version.mk").exists())
        self.assertEqual(self.install("--uninstall").returncode, 0)
        self.assertEqual(self.files(), before)
        # and where the two are one folder after all, nothing begins
        (place / f"flliper-nvidia-open-{V}").symlink_to(f"nvidia-open-{V}")
        r = self.install(place)
        self.assertEqual(r.returncode, 1)
        self.assertIn("are the same folder", r.stderr)
        self.assertEqual(self.files(), before)

    def test_a_folder_of_the_same_name_that_is_somebody_elses_stays(self):
        there, beside, outside = self.root / f"usr/src/flliper-nvidia-open-{V}", self.root / "usr/src/notes.txt", self.top / "outside"
        for d in (there / "kernel-open", outside):
            d.mkdir(parents=True)
            (d / "changed.c").write_text("mine")
        beside.write_text("mine")
        for what in ("a folder", "a link"):
            before = self.files()
            r = self.install(self.built)
            self.assertEqual(self.files(), before, f"{what}: files are gone, or the script has begun to install")
            self.assertEqual(r.returncode, 1)
            self.assertIn(f"/flliper-nvidia-open-{V} is there already, and this script has not made it. Nothing was installed", r.stderr)
            self.assertEqual((outside / "changed.c").read_text(), "mine")
            if what == "a folder":
                there.rename(self.root / "usr/src/moved")
                (outside / ".from-flliper").write_text("")                                                 # (whatever the link points to)
                there.symlink_to(outside)
        there.unlink()
        before = self.files()
        self.assertEqual(self.install(self.built).returncode, 0)                                           # moved elsewhere, as the script asks
        self.assertEqual(self.install("--uninstall").returncode, 0)
        self.assertEqual(self.files(), before)

    def test_broken_off_while_it_copies_the_folder_is_still_known(self):
        (self.root / "usr/src/flliper-nvidia-open-somebody-elses").mkdir(parents=True)
        (self.root / "usr/src/flliper-nvidia-open-somebody-elses/version.mk").write_text("x")
        before, headers, cp = self.files(), self.root / f"usr/src/flliper-nvidia-open-{V}", self.bin / "cp"

        def broken_off(first):
            cp.write_text(f"#!/bin/bash\n{first}\nkill -9 $PPID\n")
            cp.chmod(0o755)
            self.assertEqual(self.install(self.built).returncode, -9)
            cp.unlink()

        broken_off('PATH=${PATH#*:} cp "$@"')
        self.assertTrue((headers / "version.mk").exists())
        self.assertEqual(self.install("--uninstall").returncode, 0)
        self.assertEqual(self.files(), before)
        broken_off(":")
        (headers / "of-an-older-build.h").write_text("x")
        self.assertEqual(self.install(self.built).returncode, 0)                                           # or it is started again
        self.assertTrue((headers / "version.mk").exists() and not (headers / "of-an-older-build.h").exists())

    def test_a_second_place_for_the_registry_words_is_named(self):
        (self.root / "etc/modprobe.d/mine.conf").write_text("options nvidia NVreg_RegistryDwords=Something=1\n")
        r = self.install(self.built)
        self.assertEqual(r.returncode, 0)
        self.assertIn("mine.conf sets NVreg_RegistryDwords as well", r.stderr)

    def test_nothing_of_one_machine_is_in_the_folder(self):
        for p in sorted(x for x in TOOLS.rglob("*") if x.is_file()):
            text = p.read_text(encoding="utf-8")
            for what in (r"0000:1[0-9]:00", r"GPU-[0-9a-f]{8}", r"efschu"):
                self.assertIsNone(re.search(what, text), f"{p.name}: {what}")


if __name__ == "__main__":
    unittest.main()
