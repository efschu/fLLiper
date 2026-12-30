# SPDX-License-Identifier: Apache-2.0
"""The start commands in scripts/serve: run by the real bash against a machine that does not exist (a /sys, /proc and /dev of its own, an nvidia-smi and a docker that only write down what they
are asked). No card, no container.

What is held here: the cards are found wherever they sit, and in the order the server wants them; what is missing is said in words, all at once, and then nothing is started; every argument is one
the server knows and every variable one its code reads; nothing in a script belongs to the machine it was written on."""

from __future__ import annotations

import asyncio
import http.server
import importlib.util
import json
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=40, suite="stage-a-test-cpu")

ROOT = Path(__file__).resolve().parents[4]
SERVE = ROOT / "scripts" / "serve"
SRT = ROOT / "python" / "flliper" / "srt"
QWEN, NANO, FLASH, DEEPSEEK = "qwen3.8-flash-next.sh", "nemochonk-nano-95b.sh", "nemochonk-flash-422b.sh", "deepseek-v4.1-flash.sh"
#: those that keep the conversations in the one folder of all models
WITH_CONVERSATIONS = (NANO, FLASH, QWEN, DEEPSEEK)
HUGE = "sys/kernel/mm/transparent_hugepage/shmem_enabled"
#: where the image is fetched from: one name in the scripts and on every page
BUILD = "docker build -f docker/Dockerfile --build-arg REVISION=$(git rev-parse HEAD) -t flliper:0.1 ."
V = "600.11.02"

#: a machine unlike the one the scripts were written on: the 5090 is the last card, the 3080s have links of their own, the V100s hang elsewhere, a card nobody asked for stands between them
#: address -> (nvidia-smi's name and MiB, or None for a V100), PCI device id, lanes now, the card's speed, the slot's speed
CARDS = {
    "0000:03:00.0": (("NVIDIA GeForce RTX 3080", 20480), "0x2206", 8, 16.0, 16.0),
    "0000:21:00.0": (None, "0x1db4", 4, 8.0, 16.0),
    "0000:41:00.0": (("NVIDIA GeForce GT 1030", 2048), "0x1d01", 4, 8.0, 16.0),
    "0000:61:00.0": (None, "0x1db1", 16, 8.0, 16.0),
    "0000:81:00.0": (("NVIDIA GeForce RTX 3080", 20480), "0x2206", 16, 16.0, 8.0),
    "0000:c1:00.0": (("NVIDIA GeForce RTX 5090", 32607), "0x2b85", 16, 32.0, 32.0),
}
UUID = {a: f"GPU-{a[5:7]}" for a in CARDS}


class Machine:
    def __init__(self, top: Path, cards=None, smi_extra=()):
        self.top, self.root, self.bin, self.log = top, top / "root", top / "bin", top / "docker.log"
        self.cards = dict(CARDS if cards is None else cards)
        for d in (self.root / "sys/bus/pci/devices", self.root / "proc/driver/nvidia", self.root / "proc/driver/nvidia_v", self.root / "dev/nvidia_v-caps", self.bin):
            d.mkdir(parents=True)
        for i, (a, (_smi, dev, lanes, speed, slot)) in enumerate(self.cards.items()):
            port = self.root / f"sys/devices/pci0000:00/0000:00:{i + 1:02x}.0"
            card = port / a
            card.mkdir(parents=True)
            for f, v in (("vendor", "0x10de"), ("device", dev), ("current_link_width", lanes), ("max_link_speed", f"{speed} GT/s PCIe")):
                (card / f).write_text(f"{v}\n")
            (port / "max_link_speed").write_text(f"{slot} GT/s PCIe\n")
            (self.root / "sys/bus/pci/devices" / a).symlink_to(card)
            if _smi is None:
                driver = self.root / "sys/bus/pci/drivers/nvidia_v"
                driver.mkdir(parents=True, exist_ok=True)
                (card / "driver").symlink_to(driver)
        self.put("proc/driver/nvidia/version", f"NVRM version: NVIDIA UNIX Open Kernel Module for x86_64  {V}  Release Build\nGCC version:  gcc 14\n")
        self.put("proc/driver/nvidia/params", 'EnableMSI: 1\nRegistryDwords: "RMSmallBarP2PPeerBar1=1;PeerMappingOverride=1"\n')
        self.put("proc/driver/nvidia_v/version", "NVRM version: NVIDIA UNIX x86_64 Kernel Module  580.196.07  Release Build\n")
        self.put("proc/meminfo", "MemTotal:       131802108 kB\nMemFree: 1 kB\nSwapTotal:      16777216 kB\n")
        self.put(HUGE, "always within_size advise [never] deny force\n")
        for f in ("dmabuf_holder", "nvidia_v0", "nvidia_v1", "nvidia_vctl", "nvidia_v-uvm", "nvidia_v-uvm-tools", "nvidia_v-caps/nvidia-cap1", "nvidia_v-caps/nvidia-cap2"):
            self.put(f"dev/{f}", "")
        lines = [f"0000{a}, {UUID[a]}, {smi[1]}, 12, {smi[0]}" for a, (smi, *_rest) in self.cards.items() if smi] + list(smi_extra)
        self.tool("nvidia-smi", "cat <<'E'\n" + "\n".join(lines) + "\nE\n")
        self.tool("nvidia-container-cli", "exit 0\n")
        self.tool("systemctl", "exit 0\n")
        # docker knows the image, no container, and writes down every `run`: one argument a line, a blank line behind each command
        self.tool("docker", f"""case "$1 $2" in "container inspect") [ -s {self.top}/running ] && cat {self.top}/running || exit 1 ;; "logs --tail") echo "the last words" ;; "image inspect") echo sha256:0123456789abcdef0123 ;; "run "*) printf '%s\\n' "$@" "" >> {self.log} ;; esac\nexit 0\n""")
        self.disk("nvme 0")
        self.source, self.model, self.draft, self.engram, self.data, self.v100 = (top / n for n in ("driver-source", "model", "draft", "engram", "data", "v100-driver"))
        for d in ("kernel-open/common/inc", "src/common/sdk/nvidia/inc", "src/nvidia/arch/nvalloc/unix/include"):
            (self.source / d).mkdir(parents=True)
        (self.source / "version.mk").write_text(f"NVIDIA_VERSION = {V}\n")
        (self.v100 / "libv").mkdir(parents=True)
        (self.v100 / "NVIDIA-Linux-x86_64-580.196.07").mkdir()
        (self.v100 / "libv/libcuda.so.1").symlink_to("/root/nvidia-v580/NVIDIA-Linux-x86_64-580.196.07/libcuda.so.580.196.07")      # where it lies in the container: dangling here
        (self.model / ".formcache").mkdir(parents=True)
        self.draft.mkdir()
        for f in ("config.json", "params.json", ".formcache/marlin-nvfp4-v1.bin", ".formcache/1cat-nvfp4-i0-v1.bin", ".formcache/payload-exl3-v1.bin",
                  ".formcache/marlin-grouped-fp4-e2m1_4b_g32_float8_e8m0fnu_none_ct-pack-quantized-v1.bin"):
            (self.model / f).write_text("x")
        (self.draft / "model.safetensors").write_text("x")
        self.engram.mkdir()
        for f in ("model.safetensors.index.json", "model-00047-of-00048.safetensors", "model-00048-of-00048.safetensors"):
            (self.engram / f).write_text("x")
        self.data.mkdir()
        for f in ("vision.safetensors", "mtp-experts-175.safetensors"):
            (self.data / f).write_text("x")

    def disk(self, *rows, name="/dev/xyz"):
        """What the folders lie on, as lsblk says it: bus and whether it turns, a line a layer (a partition or a RAID has no bus)."""
        self.tool("findmnt", f"echo {name}\n")
        self.tool("lsblk", f"""[ "${{!#}}" = /dev/xyz ] || exit 32\nprintf '%s\\n' {" ".join(repr(r) for r in rows)}\n""")

    def put(self, name, text):
        p = self.root / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)

    def tool(self, name, body):
        p = self.bin / name
        p.write_text("#!/bin/bash\n" + body)
        p.chmod(0o755)

    def run(self, script, *args, cwd=None, **env):
        e = {"PATH": f"{self.bin}:/usr/bin:/bin", "HOME": str(self.top), "HOST_ROOT": str(self.root), "MODEL_DIR": str(self.model), "DRAFT_DIR": str(self.draft), "ENGRAM_DIR": str(self.engram), "DATA_DIR": str(self.data),
             "NV_SOURCE": str(self.source), "V100_DRIVER": str(self.v100), "PORT": "1", "WAIT_S": "0"}                        # (nothing listens on port 1, and nobody waits for it)
        e.update({k: str(v) for k, v in env.items()})
        return subprocess.run(["bash", str(SERVE / script), *args], env={k: v for k, v in e.items() if v != "-"}, cwd=cwd, capture_output=True, text=True, timeout=120)

    def started(self):
        """Every command docker was asked to run, as lists of arguments."""
        return [c.split("\n") for c in self.log.read_text().rstrip("\n").split("\n\n")] if self.log.exists() else []


class Command:
    """A docker command taken apart: the variables, the volumes, the server's own arguments."""

    def __init__(self, argv):
        self.argv = argv
        at = argv.index("flliper.launch_server")
        self.docker, self.server = argv[:at - 1], argv[at + 1:]
        pairs = list(zip(self.docker, self.docker[1:]))
        self.env = dict(b.split("=", 1) for a, b in pairs if a == "-e")
        self.volumes = [b for a, b in pairs if a == "-v"]
        self.devices = [b for a, b in pairs if a == "--device"]

    def after(self, option):
        both = self.docker + self.server
        return both[both.index(option) + 1]


class _Case(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.top = Path(t.name)

    def machine(self, **kw):
        return Machine(self.top / f"m{len(list(self.top.iterdir()))}", **kw)

    def dry(self, script, m=None, **env):
        r = (m or self.machine()).run(script, DRY=1, **env)
        self.assertEqual(r.returncode, 0, r.stderr)
        return Command(r.stdout.rstrip("\n").split("\n"))


class TestTheCardsAreFound(_Case):
    def test_the_5090_is_rank_0_wherever_it_sits_and_nothing_else_is_in_the_container(self):
        for script in (NANO, QWEN, FLASH, DEEPSEEK):
            c = self.dry(script)
            self.assertEqual(c.env["CUDA_VISIBLE_DEVICES"], "GPU-c1,GPU-03,GPU-81", script)
            self.assertEqual(c.after("--gpus"), '"device=GPU-c1,GPU-03,GPU-81"')

    def test_the_link_of_a_card_is_what_card_and_slot_can_do_at_the_lanes_it_has(self):
        """8 lanes at 16 GT/s are 15.75 GB/s, and so are 16 lanes at 8 GT/s (a card of 16 in a slot of 8); 65 % of it reach a copy between the cards."""
        self.assertEqual(self.dry(NANO).env["FLLIPER_FORMHP_PEER_CARDS"], "name=3080a,link=10.24,prefill=1;name=3080b,link=10.24,prefill=1")
        cards = dict(CARDS)
        cards["0000:03:00.0"] = (("NVIDIA GeForce RTX 3080", 20480), "0x2206", 16, 16.0, 16.0)
        self.assertIn("name=3080a,link=20.48,", self.dry(NANO, self.machine(cards=cards)).env["FLLIPER_FORMHP_PEER_CARDS"])

    def test_the_models_with_v100_name_them_alike(self):
        a = self.dry(QWEN)
        for b in (self.dry(FLASH), self.dry(DEEPSEEK)):
            for k in ("FLLIPER_FORMHP_PEER_CARDS", "FLLIPER_FOREIGN_RANKS"):
                self.assertEqual(a.env[k], b.env[k])
            self.assertEqual(a.devices, b.devices)

    def test_v100a_is_the_v100_with_the_faster_link(self):
        c = self.dry(QWEN)
        self.assertEqual(json.loads(c.env["FLLIPER_FOREIGN_RANKS"]), [{"tp_rank": 3, "bdf": "0000:61:00.0"}, {"tp_rank": 4, "bdf": "0000:21:00.0"}])
        from flliper.srt.formhp_topology import parse_peer_cards

        cards = parse_peer_cards(c.env["FLLIPER_FORMHP_PEER_CARDS"], 4)                              # what the server makes of it
        self.assertEqual([(x.name, x.link_gbs, x.bdf) for x in cards],
                         [("3080a", 10.24, ""), ("3080b", 10.24, ""), ("v100a", 12.6, "0000:61:00.0"), ("v100b", 3.15, "0000:21:00.0")])
        self.assertTrue(all(x.prefill for x in cards))
        self.assertEqual(c.env["FLLIPER_FORMHP_CLASS_COST_STEP"], "0.5")                              # the one behind four lanes may hand on half of its experts
        for f in ("nvidia_v0", "nvidia_v1", "nvidia_vctl", "nvidia_v-uvm", "nvidia_v-uvm-tools", "nvidia_v-caps/nvidia-cap1", "nvidia_v-caps/nvidia-cap2", "dmabuf_holder"):
            self.assertIn(f"/dev/{f}", c.devices)

    def test_two_v100_on_equal_links_share_by_the_default(self):
        """With 0.5 between equals one of them was planned full to its last place (4 326 of 4 326): the exchange passes over a card without a free row."""
        for lanes, want in ((16, False), (8, False), (2, True)):
            cards = dict(CARDS)
            cards["0000:21:00.0"] = (None, "0x1db4", lanes, 8.0, 16.0)
            self.assertEqual("FLLIPER_FORMHP_CLASS_COST_STEP" in self.dry(QWEN, self.machine(cards=cards)).env, want, lanes)

    def test_the_order_of_the_v100_can_be_said(self):
        far, near = "0000:21:00.0", "0000:61:00.0"
        c = self.dry(FLASH, V100_A=far, V100_B=near)
        self.assertEqual([x["bdf"] for x in json.loads(c.env["FLLIPER_FOREIGN_RANKS"])], [far, near])
        self.assertRegex(c.env["FLLIPER_FORMHP_PEER_CARDS"], rf"name=v100a,.*link=3\.15,.*bdf={far};name=v100b,.*link=12\.60,.*bdf={near}$")
        for wrong in ({"V100_A": near}, {"V100_A": near, "V100_B": "0000:14:00.0"}):
            r = self.machine().run(FLASH, DRY=1, **wrong)
            self.assertEqual(r.returncode, 2)
            self.assertIn(f"these have to be the two V100s there are ({near} {far})", r.stderr)

    def test_the_ranks_run_with_a_driver_of_another_version_too(self):
        m = self.machine()
        (m.v100 / "NVIDIA-Linux-x86_64-580.196.07").rename(m.v100 / "NVIDIA-Linux-x86_64-580.200.01")
        m.put("proc/driver/nvidia_v/version", "NVRM version: NVIDIA UNIX x86_64 Kernel Module  580.200.01  Release Build\n")
        c, there = self.dry(QWEN, m), "/root/nvidia-v580/NVIDIA-Linux-x86_64-580.200.01"
        self.assertEqual(c.env["NVV_C_PKG"], there)                                                  # the server's own look at the cards
        self.assertEqual([r["env"] for r in json.loads(c.env["FLLIPER_FOREIGN_RANKS"])], [{"NVV_C_PKG": there}] * 2)      # a rank gets an environment of its own

    def test_a_third_3080_stays_free_and_can_be_named(self):
        cards = dict(CARDS)
        cards["0000:91:00.0"] = (("NVIDIA GeForce RTX 3080", 20480), "0x2206", 16, 16.0, 16.0)
        UUID["0000:91:00.0"] = "GPU-91"
        self.addCleanup(UUID.pop, "0000:91:00.0")
        m = self.machine(cards=cards)
        r = m.run(NANO, DRY=1)
        self.assertIn("0000:91:00.0 stays free", r.stderr)
        self.assertEqual(self.dry(NANO, m, GPUS="0000:c1:00.0,GPU-81,0000:91:00.0").env["CUDA_VISIBLE_DEVICES"], "GPU-c1,GPU-81,GPU-91")

    def test_a_3080_with_10_gb_is_no_3080_with_20(self):
        cards = dict(CARDS)
        cards["0000:03:00.0"] = (("NVIDIA GeForce RTX 3080", 10240), "0x2206", 16, 16.0, 16.0)
        r = self.machine(cards=cards).run(NANO, DRY=1)
        self.assertEqual(r.returncode, 2)
        self.assertIn("needs 2 x RTX 3080 with 20 GB and found 1; the one at 0000:03:00.0 has 10240 MiB", r.stderr)


class TestWhatIsMissingIsSaid(_Case):
    def refused(self, m, script, *words, **env):
        r = m.run(script, **env)
        self.assertEqual(r.returncode, 2, r.stderr)
        for w in words:
            self.assertIn(w, r.stderr)
        self.assertEqual(m.started(), [])
        return r

    def test_all_of_it_at_once_and_nothing_starts(self):
        m = self.machine()
        (m.root / "dev/nvidia_vctl").unlink()
        (m.model / ".formcache/marlin-nvfp4-v1.bin").unlink()
        r = self.refused(m, QWEN, "/dev/nvidia_vctl is missing", "marlin-nvfp4-v1.bin (scripts/serve/qwen3.8-flash-next.sh prepare)", "DRAFT_DIR is not set",
                         "How it is set up: docs/basic_usage/qwen3_8_flash_next.md", DRAFT_DIR="-")
        self.assertEqual(r.stderr.count("  - "), 3, r.stderr)
        self.assertFalse((m.data / "state").exists())

    def test_without_direct_copies_it_starts_all_the_same(self):
        """The server has a way through host memory beside every direct one. The script says so, gives the container nothing half, and starts."""
        def without_patch(m):
            m.put("proc/driver/nvidia/params", 'RegistryDwords: ""\n')

        def closed(m):
            m.put("proc/driver/nvidia/version", f"NVRM version: NVIDIA UNIX x86_64 Kernel Module  {V}  Release Build\n")

        def no_holder(m):
            (m.root / "dev/dmabuf_holder").unlink()

        for spoil, word, env in ((without_patch, "runs without RMSmallBarP2PPeerBar1=1", {}), (closed, "closed kernel module", {}), (no_holder, "/dev/dmabuf_holder is missing", {}),
                                 (lambda m: None, f"the headers of driver {V} are not here", {"NV_SOURCE": "-"})):
            m = self.machine()
            spoil(m)
            r = m.run(NANO, DRY=1, **env)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn("goes through host memory and the server is slower (docs/flliper/rtx_driver.md)", r.stderr)
            self.assertIn(word, r.stderr)
            c = Command(r.stdout.rstrip("\n").split("\n"))
            self.assertNotIn("/dev/dmabuf_holder", c.devices)
            self.assertEqual([v for v in c.volumes if "nvidia-open" in v or v.startswith("/sys/")], [])
        self.assertNotIn("host memory", self.machine().run(NANO, DRY=1).stderr)

    def test_headers_of_another_driver_are_refused(self):
        m = self.machine()
        (m.source / "version.mk").write_text("NVIDIA_VERSION = 599.01\n")
        self.refused(m, NANO, f"NV_SOURCE is the source of driver 599.01, {V} is running")

    def test_the_source_of_the_running_driver_is_found_where_it_usually_lies(self):
        m = self.machine()
        there = m.root / f"usr/src/nvidia-open-{V}"
        there.parent.mkdir(parents=True)
        m.source.rename(there)
        self.assertIn(f"{there}:/opt/nvidia-open-595:ro", self.dry(NANO, m, NV_SOURCE="-").volumes)
        # what tools/rtx_driver/install.sh has put there counts before all others
        ours = there.parent / f"flliper-nvidia-open-{V}"
        shutil.copytree(there, ours)
        shutil.copytree(there, m.root / f"opt/open-gpu-kernel-modules-{V}")
        self.assertIn(f"{ours}:/opt/nvidia-open-595:ro", self.dry(NANO, m, NV_SOURCE="-").volumes)

    def test_nvidias_dkms_package_is_not_taken_for_the_headers(self):
        """kmod-nvidia-open-dkms has its source where the headers could lie as well, one folder deeper than the server looks."""
        m = self.machine()
        dkms = m.root / f"usr/src/nvidia-open-{V}"
        shutil.copytree(m.source, dkms / "src")
        (dkms / "version.mk").write_text(f"NVIDIA_VERSION = {V}\n")
        r = m.run(NANO, DRY=1, NV_SOURCE="-")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn(f"the headers of driver {V} are not here", r.stderr)
        own = m.root / f"opt/nvidia-open-{V}"
        shutil.copytree(m.source, own)
        self.assertIn(f"{own}:/opt/nvidia-open-595:ro", self.dry(NANO, m, NV_SOURCE="-").volumes)

    def test_the_v100_cards(self):
        m = self.machine()
        m.put("proc/driver/nvidia_v/version", "NVRM version: NVIDIA UNIX x86_64 Kernel Module  580.200.01  Release Build\n")
        self.refused(m, QWEN, "is 580.196.07, the loaded module is 580.200.01")
        m = self.machine()
        (m.root / "sys/bus/pci/devices/0000:61:00.0/driver").unlink()
        self.refused(m, QWEN, "the V100 at 0000:61:00.0 runs under the driver 'none'")
        self.refused(self.machine(cards={a: c for a, c in CARDS.items() if a != "0000:21:00.0"}), QWEN, "needs 2 x Tesla V100 and found 1")

    def test_a_container_or_a_port_in_the_way(self):
        import socket

        m = self.machine()
        m.tool("docker", "exit 0\n")
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            s.listen()
            self.refused(m, NANO, "a container named flliper-nano-95b already", f"port {s.getsockname()[1]} is taken", PORT=s.getsockname()[1])
        m.tool("docker", '[ "$1 $2" != "image inspect" ]\n')
        self.refused(m, NANO, "the image flliper:0.1 is not on this machine", BUILD, "docs/flliper/build_image.md", "IMAGE=")

    def test_little_memory_is_a_note_never_a_refusal(self):
        m = self.machine()
        m.put("proc/meminfo", "MemTotal: 65800000 kB\nSwapTotal: 0 kB\n")
        r = m.run(QWEN, DRY=1)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("measured with 128 GB of memory, here are 63 GB", r.stderr)
        self.assertIn("there is no swap", r.stderr)
        self.assertEqual(Command(r.stdout.rstrip("\n").split("\n")).after("--memory"), "55g")

    def test_a_folder_that_takes_no_direct_writes(self):
        m = self.machine()
        m.tool("dd", "exit 1\n")
        for script in (NANO, DEEPSEEK):
            self.refused(m, script, "takes no direct writes")

    def test_the_disk_of_the_engram_tables(self):
        """Tens of thousands of small reads a second while a prompt is read: a hard disk cannot serve that, another SSD does it slower. Where it cannot be told it is said, never refused."""
        for rows, word in (((" 0", "nvme 0"), None), (("nvme 0", " 0", "nvme 0"), None),              # a partition; a RAID over two
                           ((" 0", "sata 0"), "an SSD that is no NVMe disk (/dev/xyz, sata)"), (("nvme 0", "usb 0"), "(/dev/xyz, usb)"),
                           (("virtio 1",), "cannot be told"), ((" 1",), "cannot be told")):            # a virtual machine calls every disk a turning one
            m = self.machine()
            m.disk(*rows)
            r = m.run(DEEPSEEK, DRY=1)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn(word, r.stderr) if word else self.assertNotIn("NVMe", r.stderr)
        m = self.machine()
        m.disk(name="tank/models")                                                                    # ZFS, a network: no block device
        self.assertIn(f"it cannot be told what kind of disk {m.engram} lies on (tank/models)", m.run(DEEPSEEK, DRY=1).stderr)
        m = self.machine()
        m.disk(" 1", "sata 1")
        self.refused(m, DEEPSEEK, f"{m.engram} lies on a hard disk (/dev/xyz), it has to be an NVMe disk")

    def test_the_token_embedding_lies_beside_the_engram_tables(self):
        m = self.machine()
        self.assertEqual(m.run(DEEPSEEK).returncode, 0)
        c = Command(["docker", *m.started()[0]])
        self.assertIn(f"{m.engram}/.formcache:{c.env['FLLIPER_DS41_EMBED_DIR']}", c.volumes)            # written there: no ":ro"
        self.assertIn(f"{m.engram}:{c.env['FLLIPER_DS41_ENGRAM_DIR']}:ro", c.volumes)
        self.assertTrue((m.engram / ".formcache").is_dir())

    def test_deepseek_keeps_the_conversations(self):
        c = self.dry(DEEPSEEK)
        self.assertNotIn("--disable-radix-cache", c.server)
        self.assertNotIn("--page-size", c.server)                                                     # the model says it: a page is a whole group of its compressed rows (arg_groups/overrides)
        self.assertEqual(c.after("--max-running-requests"), "8")

    def test_every_deepseek_answer_has_the_whole_context(self):
        """The runtime counts the tokens of all requests together: there have to be as many as all of them may have."""
        for n in (1, 2, 4, 5, 8):
            c = self.dry(DEEPSEEK, SEATS=n)
            self.assertEqual((c.after("--max-running-requests"), c.after("--max-total-tokens"), c.after("--context-length")), (str(n), str(n * 1048576), "1048576"))
        self.assertEqual(self.dry(DEEPSEEK, SEATS=4, CONTEXT=65536).after("--max-total-tokens"), "262144")
        for given, said in (({"SEATS": 0}, "1 to 8 answers"), ({"SEATS": 9}, "1 to 8 answers"), ({"REQUESTS": 2}, "REQUESTS is called SEATS here")):
            for dry in ({}, {"DRY": 1}):
                m = self.machine()
                r = m.run(DEEPSEEK, **given, **dry)
                self.assertEqual((r.returncode, m.started()), (2, []), given)
                self.assertIn(said, r.stderr)

    def test_deepseek_s_experts_from_a_second_folder(self):
        """GGUF_DIR: the routed experts of UD-IQ1_S, everything else from MODEL_DIR. Not named: nothing of it. A part that is missing, or a name mistyped, ends the start."""
        m = self.machine()
        part = "DeepSeek-V4.1-Flash-1214-UD-IQ1_S-0000{}-of-00005.gguf"
        g = m.root / "gguf"
        g.mkdir()
        for n in (1, 2, 3):
            (g / part.format(n)).write_text("x")
        self.refused(m, DEEPSEEK, f"missing: {g / part.format(4)} (download UD-IQ1_S from unsloth/DeepSeek-V4.1-Flash-1214-GGUF", GGUF_DIR=g)
        (g / part.format(4)).write_text("x")
        c, without = self.dry(DEEPSEEK, m=m, GGUF_DIR=g), self.dry(DEEPSEEK)
        self.assertEqual((c.env["FLLIPER_DS41_EXPERTS_GGUF"], c.env["FLLIPER_FORMHP_COLD_PAGED_GIB"]), ("/g", "0"))
        self.assertEqual((c.env["FLLIPER_FORMHP_PEER_SIDE_MIB"], without.env["FLLIPER_FORMHP_PEER_SIDE_MIB"]), ("peer:-260,v100:-1325", "peer:0,v100:-640"))
        self.assertIn(f"{g}:/g:ro", c.volumes)
        self.assertNotIn("FLLIPER_DS41_EMBED_DIR", c.env)                      # (there is room for the token embedding in memory, where the card fetches its rows by itself)
        self.assertIn("FLLIPER_DS41_EMBED_DIR", without.env)
        self.assertFalse([v for v in c.volumes if ".formcache" in v])
        self.assertEqual(c.server, without.server)
        self.assertNotIn("FLLIPER_DS41_EXPERTS_GGUF", without.env)
        self.assertEqual(without.env["FLLIPER_FORMHP_COLD_PAGED_GIB"], "6")
        self.assertEqual(c.env["FLLIPER_FORMHP_PD_PLACES"], "2")
        self.assertNotIn("FLLIPER_FORMHP_PD_PLACES", without.env)              # (EXL3 experts: one was faster)
        self.assertNotIn("FLLIPER_FORMHP_PD_LINE", c.env)                      # (the server's own default: where it reckons the way through all cards faster)
        self.assertEqual((c.env["FLLIPER_FORMHP_COLD_PIN_V100"], without.env["FLLIPER_FORMHP_COLD_PIN_V100"]), ("1", "0"))      # (88 GiB of the EXL3 experts and the other cards' memory are more than a V100's driver takes)

    def test_deepseek_reads_a_long_prompt_in_wide_pieces(self):
        """What the fast starts were given: wider pieces than the scheduler's own, no probe of the gate on the 5090, and where the learned width begins."""
        from flliper.srt import formhp_piece
        from flliper.srt.layers.moe import formhp_copy_gate

        c = self.dry(DEEPSEEK)
        with mock.patch.dict(os.environ, {k: v for k, v in c.env.items() if k.startswith("FLLIPER_FORMHP_")}):
            self.assertEqual(formhp_piece.asked(), 16384)
            self.assertGreater(formhp_piece.asked(), int(c.after("--chunked-prefill-size")))          # (not above it = the switch does nothing)
            self.assertEqual(formhp_copy_gate.setting(), "event")
        self.assertEqual(c.env["FLLIPER_FORMHP_COLD_STREAM_ALL_FRAC"], "0.7")

    def test_the_experts_in_host_memory_ask_for_no_large_pages(self):
        said = "makes large pages for shared memory"
        for text, note in (("always within_size advise [never] deny force\n", False), ("always within_size advise never [deny] force\n", False), ("", False),
                           ("always within_size [advise] never deny force\n", True), ("[always] within_size advise never deny force\n", True)):
            m = self.machine()
            m.put(HUGE, text) if text else (m.root / HUGE).unlink()
            r = m.run(DEEPSEEK, DRY=1)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertNotRegex(r.stdout, "huge=|COLD_SHARE_DIR|type=volume")
            (self.assertIn if note else self.assertNotIn)(said, r.stderr)                              # there the server's own way asks for them (formhp_peer_cold: MADV_HUGEPAGE)

    def test_a_folder_that_was_not_named_is_asked_for_and_nothing_else_happens(self):
        """Whoever starts a script: with ENGRAM_DIR unset the DeepSeek's ended in "unbound variable" for everybody who may not write to /."""
        for script, names in ((DEEPSEEK, ("MODEL_DIR", "ENGRAM_DIR", "DATA_DIR")), (NANO, ("MODEL_DIR", "DATA_DIR")), (QWEN, ("MODEL_DIR", "DRAFT_DIR", "DATA_DIR")), (FLASH, ("MODEL_DIR", "DATA_DIR"))):
            for gone in (*((n,) for n in names), names):
                for dry in ({}, {"DRY": 1}):
                    with self.subTest(script=script, gone=gone, **dry):
                        r = self.refused(self.machine(), script, *(f"{n} is not set: " for n in gone), **dict.fromkeys(gone, "-"), **dry)
                        self.assertNotRegex(r.stderr, "unbound variable|line [0-9]+:")

    def test_the_engram_tables_are_asked_for(self):
        self.refused(self.machine(), DEEPSEEK, "ENGRAM_DIR is not set: the Engram tables, shards 47 and 48", ENGRAM_DIR="-")
        m = self.machine()
        (m.engram / "model-00048-of-00048.safetensors").unlink()
        self.refused(m, DEEPSEEK, "model-00048-of-00048.safetensors (download it from deepseek-ai/DeepSeek-V4.1-Flash-1214)")

    def test_a_host_that_keeps_docker_to_some_of_its_cores(self):
        """Without a word from outside every model has all the cores there are, in one slice for all of them, and one line says so and why. Whoever gets fewer is told."""
        all_, docker, some = "sys/fs/cgroup/cpuset.cpus.effective", "sys/fs/cgroup/system.slice/cpuset.cpus.effective", "0-7,16-23"
        fewer = f"the server gets the cores {some} of 0-31"
        for script in (DEEPSEEK, QWEN, NANO):
            m = self.machine()
            self.assertNotIn("--cgroup-parent", m.run(script, DRY=1).stdout, script)                   # a machine that does not say which cores it has
            m.put(all_, "0-31\n")
            m.put(docker, "0-31\n")
            r = m.run(script, DRY=1)
            self.assertNotIn("cores", r.stderr, script)
            self.assertNotIn("--cgroup-parent", r.stdout, script)
            m.put(docker, some + "\n")
            r = m.run(script, DRY=1)
            self.assertEqual(r.returncode, 0, r.stderr)
            said = [line for line in r.stderr.splitlines() if "cores" in line]
            self.assertEqual(len(said), 1, said)
            self.assertIn("--cgroup-parent\nflliper.slice\n", r.stdout, script)
            self.assertTrue(all(w in said[0] for w in ("a slice of its own, flliper.slice,", f"to {some} of 0-31, and the server needs every core", "CGROUP=none")), said)
            for word in ("none", ""):
                r = m.run(script, DRY=1, CGROUP=word)
                self.assertNotIn("--cgroup-parent", r.stdout, script)
                self.assertIn(fewer, r.stderr, script)
            r = m.run(script, DRY=1, CGROUP="mine.slice")
            self.assertIn("--cgroup-parent\nmine.slice\n", r.stdout, script)
            self.assertNotIn("cores", r.stderr, script)
            m.put("sys/fs/cgroup/mine.slice/cpuset.cpus.effective", some + "\n")
            self.assertIn(fewer, m.run(script, DRY=1, CGROUP="mine.slice").stderr, script)

    def test_a_machine_with_other_cores_and_less_memory(self):
        """The 422B's processor computes experts: it asks for all the cores there are. Docker refuses cores a machine does not have, and a protected part larger than the whole."""
        m = self.machine()
        m.put("sys/fs/cgroup/cpuset.cpus.effective", "0-15\n")
        m.put("proc/meminfo", "MemTotal: 98900000 kB\nSwapTotal: 8 kB\n")
        c = self.dry(FLASH, m)
        self.assertEqual([c.after(o) for o in ("--cpuset-cpus", "--memory", "--memory-reservation", "--cgroup-parent")], ["0-15", "90g", "80g", "flliper.slice"])
        self.assertEqual(self.dry(FLASH, m, CPUS="0-3").after("--cpuset-cpus"), "0-3")
        self.assertFalse({"--cgroup-parent", "--memory-reservation"} & set(self.dry(FLASH, CGROUP="none").docker))
        docker = self.dry(FLASH, CGROUP="").docker                                                    # and a machine that does not say which cores it has
        self.assertFalse({"--cpuset-cpus", "--cgroup-parent", "--memory-reservation"} & set(docker))

    def test_without_the_module_for_direct_copies_every_model_starts(self):
        """Docker refuses a device that is not there."""
        for script in (NANO, QWEN, FLASH, DEEPSEEK):
            m = self.machine()
            (m.root / "dev/dmabuf_holder").unlink()
            r = m.run(script, DRY=1)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertNotIn("dmabuf_holder", r.stdout)
            self.assertIn("/dev/dmabuf_holder is missing", r.stderr)

    def test_the_422bs_two_extra_files(self):
        m = self.machine()
        for f in ("vision.safetensors", "mtp-experts-175.safetensors"):
            (m.data / f).unlink()
        self.refused(m, FLASH, f"missing: {m.data}/vision.safetensors (tools/nemochonk_flash/fetch_parts.py vision;", f"missing: {m.data}/mtp-experts-175.safetensors (tools/nemochonk_flash/fetch_parts.py mtp;")
        c = self.dry(FLASH, m, VISION_FILE="", MTP_FILE="")
        self.assertFalse({"FLLIPER_ML5_VISION_FILE", "FLLIPER_ML5_MTP_EXL3"} & set(c.env))

    def test_the_422bs_memory_is_protected_when_the_start_is_certain(self):
        m = self.machine()
        m.tool("systemctl", f'echo "$*" >> {m.top}/systemctl.log\n')
        self.refused(m, FLASH, "MODEL_DIR is not set", MODEL_DIR="-")
        self.assertFalse((m.top / "systemctl.log").exists())
        self.assertEqual(m.run(FLASH).returncode, 0)
        self.assertEqual((m.top / "systemctl.log").read_text().splitlines(), ["start flliper.slice", "set-property --runtime flliper.slice MemoryLow=112G"])
        m.tool("systemctl", "exit 1\n")
        r = m.run(FLASH)
        self.assertEqual(r.returncode, 0)
        self.assertIn("the slice flliper.slice has no memory protection", r.stderr)

    def test_the_next_model_does_not_keep_the_422bs_protection(self):
        """The slice is the same for all, and its value stands until the host starts again: every start sets its own."""
        for script in (DEEPSEEK, QWEN, NANO):
            m = self.machine()
            m.put("sys/fs/cgroup/cpuset.cpus.effective", "0-31\n")
            m.put("sys/fs/cgroup/system.slice/cpuset.cpus.effective", "0-7,16-23\n")
            log = m.top / "systemctl.log"
            m.tool("systemctl", f'echo "$*" >> {log}\n')
            self.assertEqual(m.run(script, DRY=1).returncode, 0)
            self.assertFalse(log.exists(), script)
            self.assertEqual(m.run(script).returncode, 0)
            self.assertEqual(log.read_text().splitlines(), ["start flliper.slice", "set-property --runtime flliper.slice MemoryLow=0"], script)
            log.unlink()
            self.assertEqual([m.run(script, CGROUP=c).returncode for c in ("none", "mine.slice")], [0, 0])
            self.assertFalse(log.exists(), "somebody else's slice is left as it is")
            m.tool("systemctl", "exit 1\n")
            self.assertNotIn("memory protection", m.run(script).stderr)                               # (it asked for none)


class TestTheStart(_Case):
    def test_the_command_docker_gets(self):
        for script, name in ((NANO, "flliper-nano-95b"), (QWEN, "flliper-qwen"), (FLASH, "flliper-422b"), (DEEPSEEK, "flliper-deepseek")):
            m = self.machine()
            r = m.run(script, "--log-level", "debug", EXTRA_ENV="A=1 B=2", EXTRA_VOLUMES="/a:/b")
            self.assertEqual(r.returncode, 0, r.stderr)
            (argv,) = m.started()
            c = Command(["docker", *argv])
            self.assertEqual((c.after("--name"), c.after("--memory"), c.after("--stop-timeout")), (name, "122g" if script == FLASH else "118g", "100"))
            self.assertEqual((c.env["A"], c.env["B"], c.server[-2:]), ("1", "2", ["--log-level", "debug"]))
            self.assertIn("/a:/b", c.volumes)
            for v in c.volumes:                                                                       # docker would make a missing folder itself, as root and without a word
                self.assertTrue(v == "/a:/b" or v.startswith(("/sys/", "flliper-")) or Path(v.split(":")[0]).exists(), v)

    def test_the_first_start_goes_by_the_count_of_the_release(self):
        """The server writes the file itself, and told of one that is not there it ended before it was ready. So the first start lays the one beside the scripts there, a later one takes what this machine
        has counted. Dry, nothing is written."""
        from flliper.srt.layers.moe.formhp_swap_cascade import DECODE_FILE

        for script in (NANO, QWEN, FLASH, DEEPSEEK):
            m = self.machine()
            ours, own = SERVE / "counts" / script.replace(".sh", ".json"), m.data / "state" / DECODE_FILE
            c = self.dry(script, m)
            self.assertFalse(own.exists(), script)
            self.assertEqual(m.run(script).returncode, 0)
            self.assertEqual(Command(["docker", *m.started()[0]]).env, c.env, script)
            self.assertEqual(c.env["FLLIPER_FORMHP_HEAT_PRIOR"], f"/var/lib/htsglang/evidence/{DECODE_FILE}")
            self.assertIn(f"{m.data}/state:/var/lib/htsglang/evidence", c.volumes)
            self.assertEqual((own.read_text(), Path(f"{own}.meta.json").read_text()), (ours.read_text(), Path(f"{ours}.meta.json").read_text()), script)
            own.parent.mkdir(exist_ok=True)
            own.write_text('{"0": [1.0]}')                                                             # what this machine has counted stays
            self.assertEqual(m.run(script).returncode, 0)
            self.assertEqual(own.read_text(), '{"0": [1.0]}', script)
            self.assertEqual(Command(["docker", *m.started()[1]]).env["FLLIPER_FORMHP_HEAT_PRIOR"], f"/var/lib/htsglang/evidence/{DECODE_FILE}")

    def test_the_server_keeps_the_count_it_was_given_until_it_has_one_as_large(self):
        """A first session is short. Its own count of a few hundred tokens is no reason to throw the other one away: the next start would place the experts by it. MUTANT: only the file the start is told of."""
        from flliper.srt.layers.moe import formhp_swap_cascade as SC

        m = self.machine()
        self.assertEqual(m.run(NANO).returncode, 0)
        state, given = m.data / "state", (SERVE / "counts" / NANO.replace(".sh", ".json")).read_text()
        self.assertEqual(os.path.basename(SC.default_heat_dump_path()), "formhp-heat-live.json")
        rec = SC.HeatRecorder(28, 512, path=str(state / "formhp-heat-live.json"), prior_path=str(state / SC.DECODE_FILE))
        for l in range(28):
            rec.add(l, [1.0] * 512)
        self.assertEqual((rec.dump(), (state / SC.DECODE_FILE).read_text()), ("", given))
        for l in range(28):
            rec.add(l, [1000.0] * 512)
        self.assertNotEqual((rec.dump(), (state / SC.DECODE_FILE).read_text()), ("", given))                    # and now it has

    def test_the_counts_of_the_release_fit_the_models(self):
        """What the server asks of the file: every layer, as many experts in each, enough lookups to rank them, and the sum its meta names. More than counts is not in it."""
        import json

        from flliper.srt.formhp_placement import HEAT_ENOUGH_PER_CELL, heat_from_ranking_json, heat_lookups, usable_heat_prior

        shape = {"nemochonk-nano-95b": (28, 512), "nemochonk-flash-422b": (36, 512), "qwen3.8-flash-next": (48, 512), "deepseek-v4.1-flash": (40, 384)}
        files = sorted((SERVE / "counts").glob("*.json"))
        files = [f for f in files if not f.name.endswith(".meta.json")]
        # a script that asks for a count has one. Without it nothing fails: the experts are dealt out evenly, and the 422B fetched half as many again from host RAM in every round of its first start
        asked = {n for f in SERVE.glob("*.sh") if f.name != "common.sh" for n in re.findall(r"^\s*counted_experts\s+(\S+)", f.read_text(encoding="utf-8"), re.M)}
        self.assertEqual((asked, len(asked)), ({f.stem for f in files}, 4))
        for f in files:
            heat, meta = heat_from_ranking_json(str(f)), json.loads(Path(f"{f}.meta.json").read_text())
            self.assertEqual(heat.shape, shape[f.stem])
            self.assertEqual((meta["layers"], meta["experts"], meta["decode_lookups"]), (*heat.shape, heat.sum()))
            self.assertEqual(heat_lookups(str(f)), heat.sum())
            self.assertGreater(heat.sum(), HEAT_ENOUGH_PER_CELL * heat.size)
            self.assertEqual(usable_heat_prior(str(f)), (str(f), ""))
            self.assertEqual(set(meta), {"schema", "layers", "experts", "decode_lookups", "prefill_lookups"})

    #: what a script names and the server makes itself when it is not there -> the module that does (the volume of the compiled kernels, the stores of the conversations)
    MADE = {"/root/.cache/flliper-formhp-graph-lib": "layers/moe/formhp_graph_ops.py", "/root/.cache/flliper-formhp-graph-lib/cpu": "formhp_cpu_lib_cache.py",
            "/root/.cache/flliper-formhp-graph-lib/door": "layers/moe/formhp_door_runtime.py", "/root/.cache/flliper-formhp-graph-lib/zc": "layers/moe/formhp_zc.py",
            "/var/lib/htsglang/l3/conversations": "mem_cache/hicache_storage.py", "/var/lib/htsglang/l3/nc422b": "formhp_l3d.py", "/var/lib/htsglang/l3/deepseek-v4.1": "formhp_l3d.py", "/dev/shm/flliper-arena": "mem_cache/hicache_storage.py"}
    #: ... and what a package makes itself: its module, and the line that does
    THEIRS = {"/root/.cache/tilelang": ("tilelang", "cache/kernel_cache.py", "os.makedirs(env.TILELANG_CACHE_DIR, exist_ok=True)")}

    def test_whatever_a_script_names_is_there_at_the_first_start(self):
        """With an empty DATA_DIR and new volumes: every path in a variable or an argument lies in the image or in a folder that is there, or the server makes it. Whoever names a new file here has to
        look up what the server does without it."""
        for script in (NANO, QWEN, FLASH, DEEPSEEK):
            m = self.machine()
            self.assertEqual(m.run(script).returncode, 0)
            c = Command(["docker", *m.started()[0]])
            at = {v.split(":")[1]: v.split(":")[0] for v in c.volumes}
            looked = 0
            for name, value in [*c.env.items(), *(("an argument", x) for x in c.server)]:
                for path in re.findall(r"""(?:^|[=,;"' ])(/[\w./+-]+)""", value):
                    looked += 1
                    if path in self.MADE:
                        self.assertIn("makedirs", (SRT / self.MADE[path]).read_text(encoding="utf-8"))
                        continue
                    if path in self.THEIRS:
                        package, module, line = self.THEIRS[path]
                        spec = importlib.util.find_spec(package)                                      # (not everywhere the tests run)
                        if spec is not None:
                            self.assertIn(line, (Path(spec.submodule_search_locations[0]) / module).read_text(encoding="utf-8"))
                        continue
                    mount = max((d for d in at if path == d or path.startswith(d + "/")), key=len, default=None)
                    there = path.startswith(("/opt/flliper/", "/dev/shm/")) if mount is None else Path(at[mount] + path[len(mount):]).exists()
                    self.assertTrue(there, f"{script}: {name} names {path}, and at the first start it is not there")
            self.assertGreater(looked, 6, script)

    def test_what_the_server_learns_outlives_the_container(self):
        """The counts of the experts, what a pass took, the book of the cards' memory: written to the folder of FLLIPER_PDFLIP_EVIDENCE_DIR. The image names one of its own, for the 27B; where a script does not
        name the kept one, all of it is gone with the container, and every start is a first one."""
        for script in (NANO, QWEN, FLASH, DEEPSEEK):
            m = self.machine()
            self.assertEqual(m.run(script).returncode, 0)
            c = Command(["docker", *m.started()[0]])
            at = {v.split(":")[1]: v.split(":")[0] for v in c.volumes}
            self.assertTrue(at.get(c.env.get("FLLIPER_PDFLIP_EVIDENCE_DIR", ""), "").endswith("/state"), script)

    def test_flash_next_starts_with_a_memory_saver_and_nobody_to_flip_to(self):
        """The saver's lock at launch refuses quantized weights that a wake would have to load again. Behind the launcher the exchange brings them back; here nobody puts them to sleep, and a release that names
        them is refused in its place. The first start of this script ended at that lock, after twenty minutes."""
        from flliper.srt.managers import pdflip_memory_saver as saver
        from flliper.srt.managers.tokenizer_control_mixin import TokenizerControlMixin

        m = self.machine()
        self.assertEqual(m.run(QWEN).returncode, 0)
        c = Command(["docker", *m.started()[0]])
        self.assertIn("--enable-memory-saver", c.server)
        self.assertNotIn("--enable-weights-cpu-backup", c.server)
        lock = lambda: saver.assert_backup_off_wake_refill_is_defined(quantization="modelopt_mixed", context="launch", exchange_owns_wake_refill=saver.exchange_owns_wake_refill())  # noqa: E731
        with mock.patch.dict(os.environ, c.env, clear=True):
            lock()
            self.assertTrue(saver.weights_are_kept())
            self.assertFalse(saver.weights_resident_armed())                              # the pools' trade needs them in the saver's pool
            for call in (TokenizerControlMixin.release_memory_occupation, TokenizerControlMixin.resume_memory_occupation):       # (/hibernate goes through the first one)
                with self.assertRaisesRegex(ValueError, "does not put its memory to sleep"):
                    asyncio.run(call(mock.Mock(), mock.Mock(tags=["weights"]), None))
        with mock.patch.dict(os.environ, {**c.env, "FLLIPER_PDFLIP_WEIGHT_SOURCE": "exchange", "FLLIPER_PDFLIP_XCHG_INJECT": "authoritative"}, clear=True):
            lock()
            self.assertIsNone(saver.weights_are_kept())                                   # the launcher's start: as before
            asked = mock.Mock(release_memory_occupation_communicator=mock.AsyncMock(return_value=[]))
            asyncio.run(TokenizerControlMixin.release_memory_occupation(asked, mock.Mock(tags=["weights"]), None))
            asked.release_memory_occupation_communicator.assert_awaited_once()
        with mock.patch.dict(os.environ, {}, clear=True), self.assertRaises(saver.PdFlipWakeRefused):
            lock()

    def test_flash_next_adds_the_experts_parts_the_way_it_was_run(self):
        """The runs this model passed had the switch at 0. That is the default since 27.12.2026 (before, the RTX 5090 alone added them atomically); the script says it all the same."""
        self.assertEqual(self.dry(QWEN).env["FLLIPER_MOE_MARLIN_ATOMIC_ADD"], "0")

    def test_the_422b_records_its_rounds_the_way_it_was_run(self):
        """The model's own default says 0 (the experts first on the card); the runs it passed on 27.12.2026 had both orders recorded."""
        self.assertEqual(self.dry(FLASH).env["FLLIPER_ML5_WINDOW_RANK"], "ab")

    def test_the_422b_takes_no_more_answers_than_a_round_has_room_for(self):
        """The limit follows from the server's own rule for the experts' kernel (ten experts a token) and the script's rows of one answer."""
        from flliper.srt.expfmt.kernel_impl import exl3_cuda

        rows = int(re.search(r"^ROWS=(\d+)", (ROOT / "scripts" / "serve" / FLASH).read_text(encoding="utf-8"), re.M)[1])
        most = (exl3_cuda.grouped_min_rows(exl3_cuda.rows_per_launch(10)) - 1) // rows
        self.assertGreaterEqual(most, 2)
        for n in (2, most):
            self.assertEqual(self.dry(FLASH, SEATS=n).after("--max-running-requests"), str(n))
        for n in (most + 1, 13):
            for dry in ({}, {"DRY": 1}):
                m = self.machine()
                r = m.run(FLASH, SEATS=n, **dry)
                self.assertEqual((r.returncode, m.started()), (2, []))
                self.assertIn(f"at most {most} answers", r.stderr)

    def test_the_seats_grow_up_to_a_limit(self):
        """Mistral's models: so many answers at a time, a recording for each number of them; one seat for good is a word away. The state pool is the plan's: a size on the command line has no plan, and no pages that go
        with the seats (formhp_seat_pages)."""
        for script, most in ((NANO, 8), (FLASH, 4)):
            for given, n in (({}, most), ({"SEATS": 1}, 1), ({"SEATS": 3}, 3)):
                c = self.dry(script, **given)
                at = c.argv.index("--cuda-graph-bs-decode") + 1
                self.assertEqual(c.after("--max-running-requests"), str(n))
                self.assertEqual(c.argv[at: at + n + 1], [str(k) for k in range(1, n + 1)] + ["--cuda-graph-backend-decode=full"])
                self.assertNotIn("--max-mamba-cache-size", (ROOT / "scripts" / "serve" / script).read_text(encoding="utf-8"))

    def test_no_script_skips_the_first_prompt_of_the_warm_up(self):
        """The first pass of a server is then one of its own, not one of the first question."""
        for script in (NANO, QWEN, FLASH, DEEPSEEK):
            env = self.dry(script).env
            self.assertEqual([k for k in ("FLLIPER_FORMHP_CXXWARM", "FLLIPER_FORMHP_CXXWARM_PREWARM") if env.get(k, "1") == "0"], [], script)

    def test_the_compiled_kernels_of_the_image_are_not_hidden(self):
        """Docker fills a volume with a name from the image when it is new; a folder of the host in the same place would leave the server nothing of what the image brings. Named after the image:
        an old volume would hide what a newer one brings."""
        for script in (NANO, QWEN, DEEPSEEK, FLASH):
            m = self.machine()
            c = self.dry(script, m)
            there = {v.split(":")[1]: v.split(":")[0] for v in c.volumes}
            self.assertEqual((there["/root/.cache"], there["/root/.triton"]), ("flliper-kernels-0123456789ab", "flliper-triton-0123456789ab"), script)
            self.assertEqual([p for p in there if p.startswith(("/root/.cache/", "/root/.triton/"))], [], script)
            for v in ("FLLIPER_FORMHP_GRAPH_LIB_DIR", "FLLIPER_FORMHP_CPU_LIB_DIR"):
                self.assertTrue(c.env[v].startswith("/root/.cache/"), script)
            m.tool("docker", "exit 1\n")                                                               # DRY=1 on a machine without Docker
            self.assertIn("flliper-kernels-new:/root/.cache", self.dry(script, m).volumes)

    def test_how_many_conversations_calculate_at_the_same_time(self):
        """``SEATS``; ``REQUESTS``, the name of before, is read where it is not set. The recordings and the states in host memory follow it."""
        for env, n in (({}, 8), ({"SEATS": 1}, 1), ({"SEATS": 3}, 3), ({"REQUESTS": 5}, 5), ({"SEATS": 2, "REQUESTS": 5}, 2)):
            c = self.dry(QWEN, **env)
            self.assertEqual(c.after("--max-running-requests"), str(n))
            at = c.argv.index("--cuda-graph-bs-decode")
            self.assertEqual(c.argv[at + 1: at + 1 + n], [str(b) for b in range(1, n + 1)])
            self.assertTrue(c.argv[at + 1 + n].startswith("--"))
            self.assertEqual(c.env["FLLIPER_FORMHP_STATECACHE_ANCHOR_TOKENS"], str(n * 12 * 16384))

    def test_the_name_of_before_is_read_by_all_who_had_it(self):
        """``REQUESTS`` was what they were told by. RED before for two of them: the start went on without a word, with their own number."""
        for script, own in ((NANO, 8), (FLASH, 4), (QWEN, 8)):
            for env, n in (({}, own), ({"REQUESTS": 1}, 1), ({"REQUESTS": 3}, 3), ({"SEATS": 2, "REQUESTS": 3}, 2)):
                self.assertEqual(self.dry(script, **env).after("--max-running-requests"), str(n), (script, env))

    def test_settings(self):
        (self.top / "manifest.json").write_text("{}")
        c = self.dry(QWEN, SEATS=4, CONTEXT=262144, TOKENS=500000, DISK_GIB=20, RESERVE_MIB=3000, MAX_PIXELS=1000000, PROJECTION_DIR=self.top, HOST="0.0.0.0", PORT=8000)
        at = c.server.index("--cuda-graph-bs-decode")
        self.assertEqual(c.server[at + 1:at + 6], ["1", "2", "3", "4", "--cuda-graph-backend-decode=full"])
        self.assertEqual([c.after(o) for o in ("--max-running-requests", "--context-length", "--max-kv-per-request", "--max-total-tokens", "--rank-user-reserve-mib", "-p")],
                         ["4", "262144", "262144", "500000", "3000,0,0,0,0", "0.0.0.0:8000:8000"])
        self.assertEqual(json.loads(c.after("--hicache-storage-backend-extra-config"))["max_size"], str(20 << 30))
        self.assertEqual((c.env["FLLIPER_FORMHP_STATECACHE_ANCHOR_TOKENS"], c.env["FLLIPER_MM_IMAGE_MAX_PIXELS"], c.env["FLLIPER_PROJECTION_MANIFEST"]), ("786432", "1000000", "/proj/manifest.json"))
        self.assertEqual(self.dry(NANO, RESERVE_MIB=3000).after("--rank-user-reserve-mib"), "3000,0,0")
        self.assertNotIn("--rank-user-reserve-mib", self.dry(NANO).server)
        self.assertEqual(self.dry(FLASH, RESERVE_MIB=3000).after("--rank-user-reserve-mib"), "3000,0,0,0,0")
        self.assertNotIn("--rank-user-reserve-mib", self.dry(FLASH).server)
        (self.top / "manifest.json").write_text("{}")
        c = self.dry(DEEPSEEK, RESERVE_MIB=3000, CONTEXT=262144, PROJECTION_DIR=self.top)
        self.assertIn(f"{self.top}:/proj:ro", c.volumes)
        self.assertEqual(c.env["FLLIPER_PROJECTION_MANIFEST"], "/proj/manifest.json")
        self.assertEqual(c.env["FLLIPER_FORMHP_COLD_PAGED_GIB"], "6")                                 # with none left out the driver of the 5090 refuses the whole store, and only the log says so
        self.assertEqual([c.after(o) for o in ("--rank-user-reserve-mib", "--context-length", "--max-total-tokens", "--max-running-requests")], ["3000,0,0,0,0", "262144", "2097152", "8"])

    def test_pictures_only_with_their_weights(self):
        self.assertEqual(self.dry(QWEN).env["FLLIPER_FORMHP_IMAGE_PHASE"], "0")
        m, p = self.machine(), self.top / "pictures"
        r = m.run(QWEN, PICTURES_DIR=p)
        self.assertEqual((r.returncode, r.stderr.count("  - ")), (2, 3), r.stderr)
        for f in ("Qwen-Image-2.1-Turbo/model_index.json", "Comfy-Qwen-Image-2.1/diffusion_models/qwen_image_2.1_turbo_int8_convrot.safetensors",
                  "Comfy-Qwen-Image-2.1/text_encoders/qwen3vl_8b_int8_convrot.safetensors"):
            (p / f).parent.mkdir(parents=True, exist_ok=True)
            (p / f).write_text("x")
        c = self.dry(QWEN, m, PICTURES_DIR=p)
        self.assertNotIn("FLLIPER_FORMHP_IMAGE_PHASE", c.env)
        for k in ("MODEL_PATH", "TRANSFORMER_WEIGHTS", "TEXT_ENCODER_WEIGHTS"):
            self.assertTrue((p / c.env[f"FLLIPER_IMAGE_{k}"].removeprefix("/pictures/")).exists(), k)

    def test_prepare_writes_what_is_missing_and_nothing_else(self):
        m = self.machine()
        self.assertIn("nothing to do", m.run(QWEN, "prepare").stdout)
        self.assertIn("nothing to do", m.run(NANO, "prepare").stdout)
        self.assertEqual(m.started(), [])
        for f in (m.model / ".formcache").iterdir():
            f.unlink()
        m.tool("df", "echo x; echo x 1 1 999999999 1 /\n")
        for script in (NANO, QWEN):
            r = m.run(script, "prepare", DATA_DIR="-", DRAFT_DIR="-")                                  # neither is asked for
            self.assertEqual(r.returncode, 0, r.stderr)
        nano, rtx, v100 = m.started()
        for argv in (nano, rtx):
            self.assertEqual(argv[-8:], ["--entrypoint", "python", "flliper:0.1", "-m", "flliper.srt.layers.moe.formhp_formstore_build", "/m", "--form", "marlin"])
            self.assertEqual(argv[argv.index("--gpus") + 1], '"device=GPU-c1"')
        self.assertEqual(v100[-6:], ["v100_run.sh", "-m", "flliper.srt.layers.moe.formhp_formstore_build", "/m", "--form", "1cat"])
        self.assertIn("/dev/nvidia_v1", v100)
        self.assertIn(f"{m.v100}:/root/nvidia-v580:ro", v100)
        for argv in (nano, rtx, v100):
            self.assertIn(f"{m.model}:/m", argv)                                                       # not read-only

    def test_the_file_of_the_v100_is_written_beside_the_first_drivers_device_files(self):
        """nvv_c.sh lays the V100's /dev/nvidia_vctl over /dev/nvidiactl, which is in a container only where --gpus put it: without, `prepare` ended there."""
        m = self.machine()
        for f in (m.model / ".formcache").iterdir():
            f.unlink()
        m.tool("df", "echo x; echo x 1 1 999999999 1 /\n")
        given = {}
        for script in (QWEN, DEEPSEEK, FLASH):
            r = m.run(script, "prepare", DRY=1)
            self.assertEqual(r.returncode, 0, r.stderr)
            for command in ("\n" + r.stdout.rstrip("\n")).split("\ndocker\nrun\n")[1:]:
                argv = command.split("\n")
                given[script, argv[argv.index("--form") + 1]] = [b for a, b in zip(argv, argv[1:]) if a == "--gpus"]
        self.assertEqual(given, {(QWEN, "marlin"): ['"device=GPU-c1"'], (QWEN, "1cat"): ['"device=GPU-c1"'], (DEEPSEEK, "exl3"): [], (FLASH, "exl3"): []})
        self.assertEqual(m.started(), [])

    def test_an_index_needs_no_card(self):
        for script in (DEEPSEEK, FLASH):
            m = self.machine(cards={})
            self.assertIn("nothing to do", m.run(script, "prepare").stdout)
            (m.model / ".formcache/payload-exl3-v1.bin").unlink()
            self.assertIn(f"payload-exl3-v1.bin (scripts/serve/{script} prepare)", m.run(script).stderr)
            self.assertEqual(m.started(), [])
            r = m.run(script, "prepare", DATA_DIR="-", ENGRAM_DIR="-")
            self.assertEqual(r.returncode, 0, r.stderr)
            (argv,) = m.started()
            self.assertEqual(argv[-9:], ["--entrypoint", "python", "flliper:0.1", "-m", "flliper.srt.layers.moe.formhp_formstore_build", "/m", "--form", "exl3", "--index"])
            self.assertNotIn("--gpus", argv)

    def test_prepare_looks_at_everything_before_it_writes_the_first_file(self):
        m = self.machine()
        for f in (m.model / ".formcache").iterdir():
            f.unlink()
        m.tool("df", "echo x; echo x 1 1 999999999 1 /\n")
        r = m.run(QWEN, "prepare", V100_DRIVER="-")
        self.assertEqual((r.returncode, m.started()), (2, []))
        self.assertIn("V100_DRIVER=/usr/local/lib/nvidia-v is not there: the folder of the second driver (docs/flliper/v100_driver.md)", r.stderr)
        m.tool("df", "echo x; echo x 1 1 100000000 1 /\n")
        self.assertIn("MODEL_DIR has 102 GB free, the expert files take 138 GB", m.run(QWEN, "prepare").stderr)


class TestTheServerKnowsWhatItIsTold(_Case):
    def commands(self):
        return {s: self.dry(s) for s in (NANO, QWEN, FLASH, DEEPSEEK)}

    def test_every_argument(self):
        import argparse

        from flliper.srt.server_args import ServerArgs

        for script, c in self.commands().items():
            p = argparse.ArgumentParser(exit_on_error=False)
            ServerArgs.add_cli_args(p)
            got, unknown = p.parse_known_args(c.server)
            self.assertEqual(unknown, [], script)
            self.assertEqual(got.model_path, "/m")

    def test_one_folder_for_the_conversations_of_all_models(self):
        for script in WITH_CONVERSATIONS:
            m = self.machine()
            beside = m.top / "flliper-conversations"
            c = self.dry(script, m)
            self.assertEqual((self.kept_in(c), c.env["FLLIPER_L3_POT_GB"], beside.exists()), ([str(beside)], "280", False), script)
            r = m.run(script)                                                                         # (nobody has to ask for it)
            self.assertEqual((r.returncode, Command(["docker", *m.started()[-1]]).argv), (0, c.argv), r.stderr)
            self.assertTrue(beside.is_dir())
            self.assertNotIn("join_pot", r.stderr)
            self.assertNotIn("DISK_GIB", r.stderr)
            r = m.run(script, POT_DIR=str(m.top / "pot"), POT_GB="500")
            c = Command(["docker", *m.started()[-1]])
            self.assertEqual((r.returncode, self.kept_in(c), c.env["FLLIPER_L3_POT_GB"], (m.top / "pot").is_dir()), (0, [str(m.top / "pot")], "500", True), r.stderr)
            r = m.run(script, POT_DIR="")                                                             # (each model for itself)
            c = Command(["docker", *m.started()[-1]])
            self.assertEqual((r.returncode, self.kept_in(c)), (0, [str(m.data / "l3")]), r.stderr)
            self.assertNotIn("FLLIPER_L3_POT_GB", c.env)

    def test_conversations_of_an_earlier_version_stay_until_somebody_brings_them_there(self):
        """Nothing is moved behind anybody's back, and nothing gets lost. The note names a command that does it, and that is called here as it stands there."""
        for script in WITH_CONVERSATIONS:
            m = self.machine()
            old, beside = m.data / "l3", m.top / "flliper-conversations"
            for name in ("l3-one", "l3-two", "l3-one.replaced-1766000000", "l3-one.revoked"):
                (old / name / "kv").mkdir(parents=True)
                (old / name / "L3_IDENTITY.json").write_text('{"model_path": "/m"}')
            r = m.run(script)
            c = Command(["docker", *m.started()[-1]])
            self.assertEqual((r.returncode, self.kept_in(c), beside.exists()), (0, [str(old)], False), r.stderr)
            self.assertNotIn("FLLIPER_L3_POT_GB", c.env)
            call = re.search(r"call, once: sudo (python3 .*)", r.stderr)[1].split()
            self.assertEqual(call[2:], ["--join", str(beside), str(old)])
            m.put("proc/2/comm", "kthreadd\n")
            m.put("proc/2/cmdline", "")
            done = subprocess.run(call, env={"PATH": os.environ["PATH"], "HOST_ROOT": str(m.root)}, capture_output=True, text=True)
            self.assertEqual((done.returncode, sorted(p.name for p in beside.iterdir()), sorted(p.name for p in old.iterdir())), (0, ["l3-one", "l3-two"], ["l3-one.replaced-1766000000", "l3-one.revoked"]), done.stdout + done.stderr)
            r = m.run(script)
            self.assertEqual((r.returncode, self.kept_in(Command(["docker", *m.started()[-1]]))), (0, [str(beside)]))
            self.assertNotIn("join_pot", r.stderr)
            (beside / "l3-two" / "L3_HELD").unlink()                                                  # (put there by hand)
            r = m.run(script)
            self.assertEqual(r.returncode, 0)
            self.assertIn(f"{beside} has conversations of a build before (models: 1)", r.stderr)
            self.assertEqual(re.search(r"call, once: sudo (python3 .*)", r.stderr)[1].split(), [*call[:3], str(beside)])

    def test_where_no_folder_can_be_made_beside_the_model_s_own_it_starts_all_the_same(self):
        for wrong in ("a file of this name", "another disk"):
            m = self.machine()
            if wrong == "another disk":
                m.tool("stat", f'case "$*" in "-c %d {m.data}") echo 77 ;; *) exec /usr/bin/stat "$@" ;; esac\n')
            else:
                (m.top / "flliper-conversations").write_text("")
            r = m.run(NANO)
            c = Command(["docker", *m.started()[-1]])
            self.assertEqual((r.returncode, self.kept_in(c)), (0, [str(m.data / "l3")]), r.stderr)
            self.assertNotIn("FLLIPER_L3_POT_GB", c.env)
            self.assertIn("flliper-conversations cannot be made or written, or DATA_DIR is a disk of its own", r.stderr)
            self.assertFalse((m.top / "flliper-conversations").is_dir())

    @staticmethod
    def kept_in(c):
        return [v.split(":")[0] for v in c.volumes if v.split(":")[1] == "/var/lib/htsglang/l3"]

    def test_every_variable_is_read_somewhere(self):
        text = "\n".join(p.read_text(encoding="utf-8", errors="replace") for p in (ROOT / "python" / "flliper").rglob("*") if p.suffix in (".py", ".sh", ".cpp", ".cu", ".h") and p.name != "environ.py")
        names = set(re.findall(r"(?:FLLIPER|NVV)_[A-Z0-9_]+", text))
        put_together = [n for n in names if n.endswith("_")]                                         # a name the code joins from two parts: PREFIX = "FLLIPER_FORMHP_L3D_", then PREFIX + "GIB"

        def known(k):
            return k in names or any(k.startswith(n) and f'"{k[len(n):]}"' in text for n in put_together)

        for script, c in self.commands().items():
            nobody = sorted(k for k in c.env if k.startswith("FLLIPER_") and not known(k))
            self.assertEqual(nobody, [], script)

    def test_the_v100_tools_run_under_the_interpreter_of_the_v100_ranks(self):
        text = (SRT / "layers/moe/formhp_v100_container/v100_run.sh").read_text(encoding="utf-8")
        with tempfile.TemporaryDirectory() as t:
            tree = Path(t) / "python/flliper/srt/layers/moe/formhp_v100_container"
            tree.mkdir(parents=True)
            (tree / "v100_run.sh").write_text(text)
            (tree / "nvv_c.sh").write_text('#!/bin/bash\nenv; printf "%s\\n" "$@"\n')
            (tree / "nvv_c.sh").chmod(0o755)
            out = subprocess.run(["bash", str(tree / "v100_run.sh"), "-m", "x", "a b"], capture_output=True, text=True, check=True,
                                 env={"PATH": "/usr/bin:/bin", "LD_LIBRARY_PATH": "/other/driver", "FLLIPER_A": "1 2", "FLLIPER_V100_SCHED_PYTHON": "/v/python"}).stdout.split("\n")
            self.assertEqual(out[-5:-1], ["/v/python", "-m", "x", "a b"])
            self.assertIn(f"PYTHONPATH={t}/python", out)
            self.assertIn("FLLIPER_A=1 2", out)
            self.assertFalse([z for z in out if z.startswith("LD_LIBRARY_PATH")])


class TestTheServerIsThere(_Case):
    """A start ends when the server answers at its port, or says that it does not: "the container runs" is neither."""

    def server(self, ready_at=0.0):
        """A server that listens at once and is ready later. -> its port"""
        t0 = time.monotonic()

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                there = time.monotonic() - t0 >= ready_at
                body = json.dumps({"object": "list", "data": [{"id": "the-model", "object": "model"}]}).encode() if self.path == "/v1/models" else b""
                self.send_response(200 if there else 503)
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *_a):
                pass

        s = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=s.serve_forever, daemon=True).start()
        self.addCleanup(s.server_close), self.addCleanup(s.shutdown)
        return s.server_address[1]

    def start(self, script, port, running="true", **env):
        """The port is free when the script looks, as on a real start: the look at it is another test's."""
        m = self.machine()
        (m.top / "running").write_text("")
        run = 'printf \'%s\\n\' "$@" "" >> '
        docker = m.bin / "docker"
        docker.write_text(docker.read_text().replace(run, f"echo {running} > {m.top}/running; " + run))
        text = {p: p.read_text() for p in (SERVE / "common.sh", SERVE / script)}
        serve = m.top / "serve"
        serve.mkdir()
        for p, t in text.items():
            (serve / p.name).write_text(t.replace("look_at_port\n", "") if p.name == script else t)
        e = {"PATH": f"{m.bin}:/usr/bin:/bin", "HOME": str(m.top), "HOST_ROOT": str(m.root), "MODEL_DIR": str(m.model), "DRAFT_DIR": str(m.draft), "ENGRAM_DIR": str(m.engram), "DATA_DIR": str(m.data),
             "NV_SOURCE": str(m.source), "V100_DRIVER": str(m.v100), "PORT": str(port), "WAIT_STEP_S": "0.1", **env}
        return m, subprocess.run(["bash", str(serve / script)], env=e, capture_output=True, text=True, timeout=120)

    def test_every_model_says_where_it_answers(self):
        for script in (DEEPSEEK, QWEN, NANO, FLASH):
            port = self.server(ready_at=0.5)
            m, r = self.start(script, port)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertRegex(r.stdout.splitlines()[-1], rf"^server answers at http://127\.0\.0\.1:{port} \(the-model, after \d+ s\)$")
            self.assertEqual(len(m.started()), 1)
        _m, r = self.start(NANO, self.server(), HOST="0.0.0.0")                                       # open to others: asked from here all the same
        self.assertIn("server answers at http://127.0.0.1:", r.stdout)

    def test_a_server_that_ends_or_never_answers_is_an_error(self):
        _m, r = self.start(NANO, 1, running="false")
        self.assertEqual(r.returncode, 1)
        self.assertIn("ERROR: the server has ended and never answered at http://127.0.0.1:1", r.stderr)
        self.assertIn("the last words", r.stderr)
        _m, r = self.start(NANO, self.server(ready_at=60.0), WAIT_S="1")                              # it listens, and is not ready
        self.assertEqual(r.returncode, 1)
        self.assertIn("ERROR: no answer at http://127.0.0.1:", r.stderr)
        self.assertNotIn("still starting", r.stdout)                                                  # (one line in half a minute)
        self.assertNotIn("server answers", r.stdout)

    def test_a_docker_that_does_not_answer_once_is_no_server_that_has_ended(self):
        text = (SERVE / "common.sh").read_text()
        body = text[text.index("wait_for_answer() {"):text.index("# keep_slice:")]
        for says, there in (("true '' true true true", True), ("true '' true '' true", True), ("true '' ''", False), ("true false", False)):
            sh = (f"NAME=n HOST=127.0.0.1 PORT=1 WAIT_S=100 says=({says}) n=0; answer() {{ ((SECONDS < 25)) || printf 'HTTP/1.1 200 OK\\n{{\"id\": \"m\"}}\\n'; }}\n"
                  "docker() { [ \"$1\" = logs ] && { echo last; return; }; local s; s=$(sed -n \"$((SECONDS / 5 + 1))p\" <(printf '%s\\n' \"${says[@]}\")); [ -n \"$s\" ] && echo \"$s\"; }\n"
                  "sleep() { SECONDS=$((SECONDS + 5)); }\n" + body + "\nwait_for_answer")
            r = subprocess.run(["bash", "-c", sh], capture_output=True, text=True, timeout=60)
            self.assertEqual((r.returncode == 0, "the server has ended" in r.stderr), (there, not there), says + r.stdout + r.stderr)

    def test_it_says_now_and_then_that_it_still_waits(self):
        text = (SERVE / "common.sh").read_text()
        body = text[text.index("wait_for_answer() {"):text.index("# keep_slice:")]
        sh = ("NAME=n HOST=127.0.0.1 PORT=1 WAIT_S=100; answer() { ((SECONDS < 95)) || printf 'HTTP/1.1 200 OK\\n{\"id\": \"m\"}\\n'; }; docker() { echo true; }; sleep() { SECONDS=$((SECONDS + 5)); }\n"
              + body + "\nwait_for_answer")
        r = subprocess.run(["bash", "-c", sh], capture_output=True, text=True, timeout=60)
        said = [line for line in r.stdout.splitlines() if line.startswith("still starting")]
        self.assertEqual((r.returncode, len(said)), (0, 3), r.stdout + r.stderr)
        self.assertTrue(r.stdout.splitlines()[-1].startswith("server answers at http://127.0.0.1:1 (m, after "))

    def test_all_have_one_port_and_it_can_be_another(self):
        for script in (DEEPSEEK, QWEN, NANO, FLASH):
            c = self.dry(script, PORT="-")
            self.assertEqual((c.after("--port"), c.env["PORT"]), ("31030", "31030"), script)
            self.assertEqual(self.dry(script, PORT="4711").after("--port"), "4711", script)


class TestFoldersAreGivenAsOneLikes(_Case):
    #: what a script takes from outside and hands to docker as a volume -> where the machine of the tests has it
    FOLDERS = {"MODEL_DIR": "model", "DRAFT_DIR": "draft", "ENGRAM_DIR": "engram", "GGUF_DIR": "gguf", "DATA_DIR": "data", "POT_DIR": "pot", "PROJECTION_DIR": "proj", "PICTURES_DIR": "pictures", "VISION_FILE": "data/vision.safetensors", "MTP_FILE": "data/mtp-experts-175.safetensors",
               "V100_DRIVER": "v100-driver", "NV_SOURCE": "driver-source"}

    def test_without_a_leading_slash_it_is_below_the_folder_one_is_in(self):
        """Docker takes "models/x" for the name of a volume and refuses it; "x" it takes as well, and the server gets an empty folder."""
        m = self.machine()
        (m.top / "elsewhere").mkdir()
        (m.top / "proj").mkdir()
        (m.top / "proj/manifest.json").write_text("{}")
        (m.top / "gguf").mkdir()
        for n in (1, 2, 3, 4):
            (m.top / f"gguf/DeepSeek-V4.1-Flash-1214-UD-IQ1_S-0000{n}-of-00005.gguf").write_text("x")
        for f in ("Qwen-Image-2.1-Turbo/model_index.json", "Comfy-Qwen-Image-2.1/diffusion_models/qwen_image_2.1_turbo_int8_convrot.safetensors", "Comfy-Qwen-Image-2.1/text_encoders/qwen3vl_8b_int8_convrot.safetensors"):
            (m.top / "pictures" / f).parent.mkdir(parents=True, exist_ok=True)
            (m.top / "pictures" / f).write_text("x")
        for script in (NANO, QWEN, FLASH, DEEPSEEK):
            whole = m.run(script, DRY=1, **{k: m.top / v for k, v in self.FOLDERS.items()})
            self.assertEqual(whole.returncode, 0, whole.stderr)
            for cwd, how in ((m.top, "{}"), (m.top, "./{}/"), (m.top / "elsewhere", "../{}")):
                r = m.run(script, DRY=1, cwd=cwd, **{k: how.format(v) if "." not in v else how.format(v).rstrip("/") for k, v in self.FOLDERS.items()})
                self.assertEqual((r.returncode, r.stdout), (0, whole.stdout), f"{script} {how}: {r.stderr}")
            volumes = Command(whole.stdout.rstrip("\n").split("\n")).volumes
            self.assertTrue(all(v.startswith("/") or v.startswith("flliper-") for v in volumes), volumes)

    def test_the_folder_of_the_second_model_holds_its_manifest(self):
        m = self.machine()
        (m.top / "proj").mkdir()
        for script in (NANO, QWEN, FLASH, DEEPSEEK):
            alone = self.dry(script, m)
            self.assertNotIn("/proj", " ".join(alone.docker))
            self.assertEqual(self.dry(script, m, PROJECTION_DIR="").argv, alone.argv)
            for wrong in (m.top / "prooj", m.top / "proj"):                                           # (a slip of the finger, and a folder without it)
                r = m.run(script, DRY=1, PROJECTION_DIR=wrong)
                self.assertEqual(r.returncode, 2, script)
                self.assertIn(f"missing: {wrong}/manifest.json (PROJECTION_DIR is the folder it lies in", r.stderr)
        (m.top / "proj/manifest.json").write_text("{}")
        for script in (NANO, QWEN, FLASH, DEEPSEEK):
            c = self.dry(script, m, PROJECTION_DIR=m.top / "proj")
            self.assertIn(f"{m.top}/proj:/proj:ro", c.volumes)
            self.assertEqual(c.env["FLLIPER_PROJECTION_MANIFEST"], "/proj/manifest.json")

    def test_every_folder_from_outside_is_among_them(self):
        """A new one that is handed to docker has to be named in common.sh, too."""
        named = set(re.search(r"^absolute (.*)$", (SERVE / "common.sh").read_text(encoding="utf-8"), re.M)[1].split())
        self.assertEqual(named, set(self.FOLDERS))
        for script in (NANO, QWEN, FLASH, DEEPSEEK):
            text = (SERVE / script).read_text(encoding="utf-8")
            used = set(re.findall(r'\bvol "\$\{?([A-Z][A-Z0-9_]+)', text)) | set(re.findall(r"^need ([A-Z][A-Z0-9_]+) ", text, re.M))
            self.assertEqual(used - named, set(), script)

    def test_a_folder_that_is_not_there_is_named_in_full(self):
        m = self.machine()
        r = m.run(NANO, DRY=1, cwd=m.top, MODEL_DIR="models/nano")
        self.assertEqual(r.returncode, 2)
        self.assertIn(f"missing: {m.top}/models/nano/params.json (download the checkpoint)", r.stderr)


class TestNothingBelongsToOneMachine(unittest.TestCase):
    def test_no_path_no_address_no_card_of_the_reference_machine(self):
        for f in (SERVE / "common.sh", SERVE / NANO, SERVE / QWEN, SERVE / FLASH, SERVE / DEEPSEEK,
                  *(ROOT / f"docs/basic_usage/{n}.md" for n in ("nemochonk_nano_95b", "qwen3_8_flash_next", "nemochonk_flash_422b", "deepseek_v4_1_flash"))):
            text = f.read_text(encoding="utf-8")
            for what in (r"192\.168\.", r"0000:1[0-9]:00", r"GPU-[0-9a-f]{8}", r"\b595\.58"):
                self.assertIsNone(re.search(what, text), f"{f.name}: {what}")

    def test_every_setting_is_in_the_page(self):
        """A variable a script takes from outside is one its page explains."""
        for script, page in ((NANO, "nemochonk_nano_95b.md"), (QWEN, "qwen3_8_flash_next.md"), (FLASH, "nemochonk_flash_422b.md"), (DEEPSEEK, "deepseek_v4_1_flash.md")):
            text = (SERVE / script).read_text(encoding="utf-8")
            doc = (ROOT / "docs/basic_usage" / page).read_text(encoding="utf-8")
            names = set(re.findall(r"^([A-Z][A-Z0-9_]+)=\$\{\1:?-", text, re.M)) | set(re.findall(r"^need ([A-Z][A-Z0-9_]+) ", text, re.M)) | {"NV_SOURCE", "MEMORY", "GPUS", "DRY", "EXTRA_ENV"}
            self.assertGreater(len(names), 12)
            self.assertEqual(sorted(n for n in names if not re.search(rf"`{n}[=`]", doc)), [], page)

    def test_a_page_says_where_the_scripts_and_the_image_come_from_before_it_uses_them(self):
        """Somebody with an empty machine reads from the top. Nobody hands out the image, so no page may send its reader to fetch one: every page has the one command that builds it, under the name the scripts look for."""
        pages = {"README.md": NANO, "docs/flliper/quickstart.md": NANO, "docs/basic_usage/nemochonk_nano_95b.md": NANO, "docs/basic_usage/qwen3_8_flash_next.md": QWEN,
                 "docs/basic_usage/nemochonk_flash_422b.md": FLASH, "docs/basic_usage/deepseek_v4_1_flash.md": DEEPSEEK}
        for page, script in pages.items():
            text = (ROOT / page).read_text(encoding="utf-8")
            steps = [re.search(p, text, re.M) for p in (r"^ *git clone \S", rf"^ *{re.escape(BUILD)}(?: |$)", rf"^ *(?:[A-Z_]+=\S+ )*scripts/serve/{re.escape(script)}")]
            self.assertNotIn(None, steps, page)
            self.assertEqual([m.start() for m in steps], sorted(m.start() for m in steps), page)
            self.assertIn("IMAGE=${IMAGE:-flliper:0.1}\n", (SERVE / script).read_text(encoding="utf-8"))
            self.assertIn("build_image.md", text, page)
        for f in (*pages, "docs/flliper/build_image.md", "scripts/serve/common.sh", "docs/flliper/RELEASE_NOTES.md"):
            text = (ROOT / f).read_text(encoding="utf-8")
            self.assertNotRegex(text, r"ghcr\.io/efschu/flliper|docker pull", f)
            self.assertNotRegex(text, r"[Tt]he image brings (?:the kernels|most of them)", f)
        self.assertIn(BUILD, (ROOT / "docs/flliper/build_image.md").read_text(encoding="utf-8"))

    def test_a_page_never_uses_a_folder_it_has_not_named(self):
        """A `$NAME` in a command of a page is one the same page has set in a command above it: an unset one makes `"$DATA_DIR/x"` a file in the root folder."""
        for page in ("nemochonk_nano_95b", "qwen3_8_flash_next", "nemochonk_flash_422b", "deepseek_v4_1_flash"):
            code = "\n".join(re.findall(r"^ *```bash\n(.*?)^ *```", (ROOT / f"docs/basic_usage/{page}.md").read_text(encoding="utf-8"), re.M | re.S))
            for m in re.finditer(r"\$\{?([A-Z][A-Z0-9_]+)", code):
                self.assertRegex(code[: m.start()], rf"(?m)^ *export (?:\S+=\S+ )*{m[1]}=", f"{page}: ${m[1]}")


if __name__ == "__main__":
    unittest.main()
