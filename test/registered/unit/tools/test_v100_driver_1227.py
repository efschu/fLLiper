# SPDX-License-Identifier: Apache-2.0
"""tools/v100_driver: the second NVIDIA driver for Tesla V100 cards. No driver, no card, no root: the source tree is made up (NVIDIA's own is not in this repository; what the patch needs of it is
read back from the patch), the machine is a folder, and the tools that would load something only write down what they are asked.

What is held here: every name the kernel sees gets a second one, or the script ends; NVIDIA's closed part stays as it is; the loader leaves other people's cards and numbers alone, and does not take
the machine down twice."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="stage-a-test-cpu")

ROOT = Path(__file__).resolve().parents[4]
TOOLS = ROOT / "tools" / "v100_driver"
SYMBOLS = [f"nvUvmInterfaceNumber{i}" for i in range(60)] + ["nvidia_p2p_get_pages", "nv_vma_start_write"]

#: file -> the lines rename.sh looks for
SOURCE = {
    "Kbuild": ["ccflags-y += -I$(src)/common/inc", 'ccflags-y += -DNV_VERSION_STRING=\\"580.196.07\\"'],
    "nvidia/nvidia.Kbuild": ["obj-m += nvidia.o", "nvidia-y := $(NVIDIA_OBJECTS)", "nvidia-y += $(NVIDIA_BINARY_OBJECT_O)"],
    "nvidia-uvm/nvidia-uvm.Kbuild": ["obj-m += nvidia-uvm.o", "nvidia-uvm-y := $(NVIDIA_UVM_OBJECTS)"],
    "common/inc/nv-linux.h": ['#define MODULE_BASE_NAME "nvidia"'],
    "common/inc/nv-chardev-numbers.h": ["#define NV_MAJOR_DEVICE_NUMBER  195"],
    "nvidia/nv.c": ['  &nv_linux_devices_cdev, "nvidia", &nvidia_fops);', '  &nv_linux_control_device_cdev, "nvidiactl", &nvidia_fops);'],
    "nvidia/nv-caps.c": ['{"/driver/nvidia/capabilities/mig/config"},', '{"/driver/nvidia-nvlink/capabilities/fabric-mgmt"}', '#define NV_CAP_PROCFS_DIR "driver/nvidia-caps"', '  "nvidia-caps");'],
    "nvidia/nv-caps-imex.c": ['  "nvidia-caps-imex-channels");'],
    "nvidia/nvlink_linux.c": ['#define NVLINK_PROCFS_DIR "driver/nvidia-nvlink"'],
    "nvidia/nvlink_linux.h": ['#define NVLINK_DEVICE_NAME "nvidia-nvlink"'],
    "nvidia/procfs_nvswitch.c": ['#define NVSWITCH_PROCFS_DIR "driver/nvidia-nvswitch"'],
    "nvidia/export_nvswitch.h": ['#define NVSWITCH_DRIVER_NAME "nvidia-nvswitch"'],
    "nvidia-uvm/uvm.c": ['#define NVIDIA_UVM_DEVICE_NAME "nvidia-uvm"'],
    "nvidia-uvm/uvm_procfs.c": ['#define UVM_PROC_DIR_NAME "driver/nvidia-uvm"'],
    "nvidia-uvm/uvm_linux.h": ['#define NVIDIA_UVM_PRETTY_PRINTING_PREFIX "nvidia-uvm: "'],
    "nvidia-uvm/uvm_va_space.c": ['cache = NV_KMEM_CACHE_CREATE("uvm_service_block_context_t", x);'],
    "nvidia-uvm/uvm_va_block.c": ['cache = NV_KMEM_CACHE_CREATE("uvm_va_block_t", x);'],
    "nvidia-uvm/uvm_pmm_gpu.c": ['  "uvm_gpu_chunk_t");', '  "uvm_gpu_chunk_%u", level);', '  "pma_address_batch");'],
    "nvidia/nv-pci-table.c": ["struct pci_device_id nv_pci_table[] = {", "    { .device = PCI_ANY_ID, },", "    { }", "};", "MODULE_DEVICE_TABLE(pci, nv_module_device_table);"],
    "nvidia/nv_uvm_interface.c": [f"EXPORT_SYMBOL({s});" for s in SYMBOLS],
    "nvidia-drm/nvidia-drm.c": ["not needed"],
}


def _patched_files():
    """What barlink.patch expects to find: file -> {line number: line}."""
    out, name, at = {}, None, 0
    for z in (TOOLS / "barlink.patch").read_text(encoding="utf-8").split("\n"):
        if z.startswith("--- "):
            name = None if z.endswith("/dev/null") else z[6:]
        elif m := re.match(r"@@ -(\d+)", z):
            at = int(m[1])
        elif name and at and z[:1] in (" ", "-"):
            out.setdefault(name, {})[at] = z[1:]
            at += 1
    return out


def _tree(top: Path, without=()):
    files = {f: dict() for f in SOURCE}
    files.update({f: dict(z) for f, z in _patched_files().items()})
    for f, lines in SOURCE.items():
        at = max(files[f], default=0) + 1
        files[f].update({at + i: z for i, z in enumerate(lines) if z not in without})
    for f, lines in files.items():
        p = top / f
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("\n".join(lines.get(i, "") for i in range(1, max(lines, default=1) + 1)) + "\n", encoding="utf-8")
    (top / "nvidia/nv-kernel.o_binary").write_bytes(b"\x7fELF nvidia closed\n")
    return top


class _Case(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.top = Path(t.name)

    def script(self, name, *args, **env):
        return subprocess.run(["bash", str(TOOLS / name), *map(str, args)], env={"PATH": os.environ["PATH"], "HOME": str(self.top), **{k: str(v) for k, v in env.items()}}, capture_output=True, text=True, timeout=120)


class TestTheSecondNames(_Case):
    def renamed(self):
        old, new = _tree(self.top / "kernel"), self.top / "new"
        r = self.script("rename.sh", old, new)
        self.assertEqual(r.returncode, 0, r.stderr)
        return old, new

    def test_every_name_the_kernel_sees_gets_a_second_one(self):
        old, new = self.renamed()
        text = {f: (new / f).read_text(encoding="utf-8") for f in SOURCE if not f.startswith("nvidia-drm")}
        left = [(f, w) for f, t in text.items() for w in re.findall(r'"/?(?:driver/)?nvidia(?:ctl|-(?:uvm|caps|nvlink|nvswitch)[^"]*)?(?:/[^"]*)?"', t)]
        self.assertEqual(left, [])
        self.assertIn("obj-m += nvidia_v.o\nnvidia_v-y := $(NVIDIA_OBJECTS)\nnvidia_v-y += ", text["nvidia/nvidia.Kbuild"])
        self.assertIn("obj-m += nvidia_v-uvm.o\nnvidia_v-uvm-y := ", text["nvidia-uvm/nvidia-uvm.Kbuild"])
        self.assertIn("NV_MAJOR_DEVICE_NUMBER  196\n", text["common/inc/nv-chardev-numbers.h"])
        for f in ("uvm_va_space.c", "uvm_va_block.c", "uvm_pmm_gpu.c"):
            self.assertNotRegex(text[f"nvidia-uvm/{f}"], r'"(uvm|pma)_')
        header = (new / "common/inc/nvv_rename.h").read_text()
        self.assertEqual(sorted(re.findall(r"#define (\w+) nvv_\1\n", header)), sorted(SYMBOLS + ["nvidia_p2p_put_rsync_registers"]))      # (this one stands beside the change in nv-p2p.c)
        self.assertIn("ccflags-y += -I$(src)/common/inc\nccflags-y += -include $(src)/common/inc/nvv_rename.h\n", text["Kbuild"])
        self.assertFalse((new / "nvidia-drm").exists())

    def test_the_v100_and_no_other_card(self):
        _old, new = self.renamed()
        t = (new / "nvidia/nv-pci-table.c").read_text()
        self.assertEqual(re.findall(r"PCI_DEVICE\(PCI_VENDOR_ID_NVIDIA, (\w+)\)", t), ["0x1db1", "0x1db4", "0x1db5", "0x1db6"])
        self.assertNotIn("PCI_ANY_ID", t)
        self.assertNotIn("MODULE_DEVICE_TABLE(", t)                                                    # nothing calls this module in by itself

    def test_a_changed_file_says_so_and_keeps_its_line_numbers(self):
        """NVIDIA's licence, 2.5. The first line carries the notice; only the patch adds lines."""
        old, new = self.renamed()
        patched = set(_patched_files())
        for p in sorted(x for x in new.rglob("*") if x.is_file()):
            f = str(p.relative_to(new))
            if not (old / f).exists() or p.read_bytes() == (old / f).read_bytes():
                continue
            now, was = p.read_text(encoding="utf-8").split("\n"), (old / f).read_text(encoding="utf-8").split("\n")
            self.assertIn("Not an original NVIDIA file.", now[0], f)
            if f.endswith((".c", ".h")) and f not in patched and f != "nvidia/nv-pci-table.c":
                self.assertEqual(len(now), len(was), f)
        self.assertEqual((new / "nvidia/nv-kernel.o_binary").read_bytes(), (old / "nvidia/nv-kernel.o_binary").read_bytes())
        self.assertIn("nvv_bar1_pin(nvlfp, params)", (new / "nvidia/nv.c").read_text())

    def test_one_missing_line_ends_it(self):
        for i, (f, line) in enumerate((("nvidia/nv-caps.c", SOURCE["nvidia/nv-caps.c"][0]), ("common/inc/nv-linux.h", SOURCE["common/inc/nv-linux.h"][0]), ("nvidia-uvm/uvm.c", SOURCE["nvidia-uvm/uvm.c"][0]))):
            r = self.script("rename.sh", _tree(self.top / f"k{i}", without=(line,)), self.top / f"n{i}")
            self.assertEqual(r.returncode, 1, f)
            self.assertIn(f, r.stderr)

    def test_the_open_driver_is_not_taken_for_the_closed_one(self):
        old = _tree(self.top / "kernel-open")
        (old / "nvidia/nv-kernel.o_binary").unlink()
        self.assertIn("not the source part of the closed driver", self.script("rename.sh", old, self.top / "new").stderr)


#: what the lines of barlink.patch in nvidia/os-mlock.c need of the kernel, made up: 75 PCI devices, one mapping, and counters for the walks through the list of devices and the lines in the kernel's log
KERNEL = r"""
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
typedef unsigned long long NvU64; typedef unsigned int NvU32; typedef long long s64; typedef unsigned long long resource_size_t; typedef struct { s64 v; } atomic64_t; typedef struct { int v; } atomic_t;
enum { NV_DBG_ERRORS = 4, PAGE_SHIFT = 12, PCI_STD_NUM_BARS = 6 };
#define PAGE_SIZE 4096UL
#define VM_IO 0x4000UL
#define VM_PFNMAP 0x400UL
#define IORESOURCE_MEM 0x200UL
#define ATOMIC64_INIT(x) { x }
#define ATOMIC_INIT(x) { x }
#define PCI_DEVFN(s, f) ((((s) & 0x1f) << 3) | ((f) & 7))
#define module_param(a, b, c) struct nothing
#define MODULE_PARM_DESC(a, b) struct nothing
#define pci_resource_flags(d, b) ((d)->flags[b])
#define pci_resource_start(d, b) ((d)->start[b])
#define pci_resource_len(d, b) ((d)->len[b])
struct dentry { struct { const char *name; } d_name; struct dentry *up; };
struct file { struct { struct dentry *dentry; } f_path; };
struct vm_area_struct { unsigned long vm_start, vm_end, vm_pgoff, vm_flags; struct file *vm_file; };
struct pci_dev { unsigned domain, bus, devfn; resource_size_t start[6], len[6]; unsigned long flags[6]; };
static struct pci_dev devices[75];
static long walks, lines, held;
static s64 atomic64_inc_return(atomic64_t *a) { return a->v = (s64)((NvU64)a->v + 1); }
static struct dentry *dget_parent(struct dentry *d) { held++; return d->up; }
static void dput(struct dentry *d) { held -= d != NULL; }
static struct pci_dev *pci_get_domain_bus_and_slot(unsigned domain, unsigned bus, unsigned devfn)
{ walks++; for (int i = 0; i < 75; i++) if (devices[i].domain == domain && devices[i].bus == bus && devices[i].devfn == devfn) { held++; return &devices[i]; } return NULL; }
static void pci_dev_put(struct pci_dev *d) { held -= d != NULL; }
static void nv_printf(NvU32 level, const char *format, ...) { lines += level != 0 && format != NULL; }
"""

REGISTER = r"""
static unsigned long long state = 88172645463325252ULL;
static unsigned long any(unsigned long n) { state ^= state << 13; state ^= state >> 7; state ^= state << 17; return state % n; }
int main(int argc, char **argv)
{
    const char *files[] = {"resource1_wc", "resource1", "resource0", "resource3_wc", "resource1_wcx", "resource9", "rom"}, *cards[] = {"0000:18:00.0", "0000:19:00.0", "0000:77:00.0", "nothing"};
    long taken = 0, refused = 0, different = 0, looks = 0; int cases = atoi(argv[1]);
    nvv_barlink_io_registrations.v = argc > 2 ? atoll(argv[2]) : 0;
    for (int i = 0; i < 75; i++) {
        devices[i].bus = i;
        for (int b = 0; b < 6; b++) { devices[i].start[b] = 0x3800000000ULL + 0x1000000000ULL * i + 0x10000000ULL * b; devices[i].len[b] = b == 4 ? 0 : 0x4000000; devices[i].flags[b] = b == 0 && i % 7 == 0 ? 0 : IORESOURCE_MEM; } }
    for (int c = 0; c < cases; c++) {
        const char *f = files[any(20) < 16 ? any(3) : any(7)]; int bar = f[8] >= '0' && f[8] <= '5' ? f[8] - '0' : 1, bus = 0x18 + (int)any(2);
        struct dentry up = {{cards[any(20) ? bus - 0x18 : (int)any(4)]}, NULL}, d = {{f}, &up}; struct file file = {{&d}};
        unsigned long pages = 1 + any(300), at = any(2) ? any(0x4000) : 0x4000 - any(pages + 5) % 0x4000, skip = any(3) ? 0 : any(pages), count = any(8) ? pages - skip : any(pages + 3), first = 0, one = 0, i;
        struct vm_area_struct v = {0x700000000000UL + any(1000) * PAGE_SIZE, 0, (devices[bus].start[bar] >> PAGE_SHIFT) + at - (any(30) ? 0 : any(3 * pages)), any(40) ? VM_IO | VM_PFNMAP : VM_IO, any(40) ? &file : NULL};
        v.vm_end = v.vm_start + pages * PAGE_SIZE; nvv_barlink_io_pfn = any(50) != 0;
        long before = walks; int got = nvv_pci_sysfs_resource_run(&v, v.vm_start + skip * PAGE_SIZE, count, &first), want = count ? 0 : -1;
        if (walks - before > looks) looks = walks - before;
        for (i = 0; i < count && want == 0; i++) { want = nvv_pci_sysfs_resource_pfn(&v, v.vm_start + (skip + i) * PAGE_SIZE, &one); if (want == 0 && got == 0 && one != first + i) different++; }
        if (got != want) different++;
        if (got == 0) taken++; else refused++;
    }
    printf("%ld taken, %ld refused, %ld different, at most %ld walks, %ld lines, %ld held\n", taken, refused, different, looks, lines, held);
    return 0;
}
"""


@unittest.skipUnless(shutil.which("gcc"), "no C compiler")
class TestAnotherCardsWindow(_Case):
    """A V100 registers another card's memory window: its pages' addresses are found out here, in the lines barlink.patch brings along. Compiled as they stand there, against a kernel that is made up.

    What each case would find: a window that ends in the middle of the registration, taken for a whole one -> ``same``; a walk through the list of all PCI devices for every page (it took 14 s for 18 GiB) -> ``same``;
    a line for every page once a counter of 32 bits has run over, which it did after 115 starts of a server -> ``lines``; the look at the window, but nobody asks for it -> ``asked``."""

    def added(self):
        text = (TOOLS / "barlink.patch").read_text(encoding="utf-8")
        return [z[1:] for z in text[text.index("+++ b/nvidia/os-mlock.c"):].split("\n") if z[:1] == "+" and z[:3] != "+++"]

    def register(self, *args):
        z = self.added()
        own = z[z.index("static int nvv_barlink_io_pfn = 1;"):z.index("    return nvv_pci_sysfs_resource_pfn(vma, address, pfn);")]
        c = self.top / "window.c"
        c.write_text(KERNEL + "\n".join(own) + REGISTER, encoding="utf-8")
        r = subprocess.run(["gcc", "-std=gnu11", "-O1", "-Wall", "-Werror", "-o", str(self.top / "window"), str(c)], capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr)
        r = subprocess.run([str(self.top / "window"), *map(str, args)], capture_output=True, text=True, timeout=60)
        return [int(x) for x in re.findall(r"-?\d+", r.stdout)]

    def test_the_same_as_a_look_at_every_page(self):
        taken, refused, different, walks, _lines, held = self.register(20000)
        self.assertGreater(min(taken, refused), 3000)
        self.assertEqual((different, walks, held), (0, 2, 0))

    def test_lines_are_for_registrations_and_do_not_come_in_a_flood(self):
        for before in (0, 2**31 - 5000, 2**31, 2**32):
            taken, _r, _d, _w, lines, _h = self.register(20000, before)
            self.assertLessEqual(lines, 4 + taken // 1024 + 1, before)

    def test_every_registration_asks_for_it(self):
        z = self.added()
        i = z.index("    if ((nvv_pci_sysfs_resource_run(vma, start, page_count, &pfn) == 0) &&")
        self.assertEqual(z[i + 1:i + 3], ["        !nv_pfn_has_page_backing(pfn) &&", "        !nv_pfn_has_page_backing(pfn + (page_count - 1)))"])
        self.assertIn("            pte_array[i] = (NvU64 *)((pfn + i) << PAGE_SHIFT);", z[i:])


class Machine:
    """A /sys, /proc and /dev of its own. insmod does what the driver would: it takes the cards that are its own and shows itself in /proc."""

    def __init__(self, top: Path, cards, kernel="6.1-x"):
        self.top, self.bin, self.log, self.lib = top, top / "bin", top / "log", top / "usr/local/lib/nvidia-v"
        for d in (self.bin, top / "dev", top / "proc/driver", self.lib / "modules" / kernel, top / "sys/bus/pci/devices"):
            d.mkdir(parents=True, exist_ok=True)
        for m in ("nvidia_v.ko", "nvidia_v-uvm.ko"):
            (self.lib / "modules" / kernel / m).write_text("x")
        self.put("proc/modules", "nvidia 1 0 - Live 0x0\n")
        self.put("proc/devices", "Character devices:\n195 nvidia\n195 nvidiactl\n\nBlock devices:\n196 other\n")
        for a, (device, driver) in cards.items():
            d = top / "sys/bus/pci/devices" / a
            d.mkdir()
            for f, v in (("vendor", "0x10de"), ("device", device), ("driver_override", "(null)")):
                (d / f).write_text(v + "\n")
            if driver:
                (top / "drivers" / driver).mkdir(parents=True, exist_ok=True)
                (d / "driver").symlink_to(top / "drivers" / driver)
        self.tool("uname", "echo 6.1-x")
        self.tool("modinfo", "echo")
        self.tool("mknod", f'echo "mknod $*" >> {self.log}; : > "$3"')
        self.tool("insmod", rf"""echo "insmod ${{1##*/}} ${{*:2}}" >> {self.log}
[ ! -e {top}/crash ] || kill -9 $PPID
case $1 in
  */nvidia_v.ko) echo "nvidia_v 1 0 - Live 0x0" >> {top}/proc/modules
    printf 'Character devices:\n195 nvidia\n196 nvidia_v\n196 nvidia_vctl\n503 nvidia_v-caps\n499 nvidia_v-uvm\n\nBlock devices:\n' > {top}/proc/devices
    mkdir -p {top}/proc/driver/nvidia_v/capabilities/mig
    printf 'DeviceFileMinor: 1\nDeviceFileMode: 256\n' > {top}/proc/driver/nvidia_v/capabilities/mig/config
    printf 'DeviceFileMinor: 2\nDeviceFileMode: 292\n' > {top}/proc/driver/nvidia_v/capabilities/mig/monitor
    n=0; for d in {top}/sys/bus/pci/devices/*; do
      grep -q nvidia_v "$d/driver_override" || continue
      mkdir -p "{top}/proc/driver/nvidia_v/gpus/${{d##*/}}"; printf 'Model: \t Tesla V100\nDevice Minor: \t %s\n' "$n" > "{top}/proc/driver/nvidia_v/gpus/${{d##*/}}/information"; n=$((n + 1)); done ;;
  *) echo "nvidia_v_uvm 1 0 - Live 0x0" >> {top}/proc/modules ;;
esac""")

    def put(self, name, text):
        (self.top / name).write_text(text)

    def tool(self, name, body):
        (self.bin / name).write_text(f"#!/bin/bash\n{body}\n")
        (self.bin / name).chmod(0o755)

    def load(self):
        return subprocess.run(["bash", str(TOOLS / "nvidia-v-load.sh")], env={"PATH": f"{self.bin}:/usr/bin:/bin", "HOST_ROOT": str(self.top)}, capture_output=True, text=True, timeout=60)

    def did(self):
        return self.log.read_text().replace(f"{self.top}/dev/", "").split("\n")[:-1] if self.log.exists() else []


class TestTheLoader(_Case):
    TWO = {"0000:21:00.0": ("0x1db4", None), "0000:41:00.0": ("0x2b85", "nvidia"), "0000:61:00.0": ("0x1db1", None)}

    def test_two_cards(self):
        m = Machine(self.top / "m", self.TWO)
        r = m.load()
        self.assertEqual(r.returncode, 0, r.stderr + r.stdout)
        self.assertEqual(m.did()[:2], ["insmod nvidia_v.ko NVreg_ModifyDeviceFiles=0 NVreg_RegistryDwords=PeerMappingOverride=1", "insmod nvidia_v-uvm.ko "])
        self.assertEqual(m.did()[2:], ["mknod -m 666 nvidia_v0 c 196 0", "mknod -m 666 nvidia_v1 c 196 1", "mknod -m 666 nvidia_vctl c 196 255", "mknod -m 666 nvidia_v-uvm c 499 0",
                                       "mknod -m 666 nvidia_v-uvm-tools c 499 1", "mknod -m 400 nvidia_v-caps/nvidia-cap1 c 503 1", "mknod -m 444 nvidia_v-caps/nvidia-cap2 c 503 2"])
        self.assertEqual([(self.top / "m/sys/bus/pci/devices" / a / "driver_override").read_text().strip() for a in self.TWO], ["nvidia_v", "(null)", "nvidia_v"])
        self.assertIn("0000:61:00.0 is /dev/nvidia_v1", r.stdout)
        self.assertFalse((self.top / "m/var/lib/nvidia-v/loading").exists())

    def test_without_a_v100_nothing_happens(self):
        m = Machine(self.top / "m", {"0000:41:00.0": ("0x2b85", "nvidia")})
        self.assertEqual((m.load().returncode, m.did()), (0, []))

    def test_a_second_run_loads_nothing_again(self):
        m = Machine(self.top / "m", self.TWO)
        m.load()
        m.log.unlink()
        self.assertEqual(m.load().returncode, 0)
        self.assertFalse([z for z in m.did() if z.startswith("insmod")])

    def test_a_card_somebody_else_holds_stays_there(self):
        m = Machine(self.top / "m", {**self.TWO, "0000:61:00.0": ("0x1db1", "vfio-pci")})
        r = m.load()
        self.assertEqual(r.returncode, 0)
        self.assertIn("the V100 at 0000:61:00.0 is held by vfio-pci, it stays there", r.stdout)
        self.assertEqual((self.top / "m/sys/bus/pci/devices/0000:61:00.0/driver_override").read_text().strip(), "(null)")
        self.assertIn("1 of 2 V100 ready", r.stdout)

    def test_it_does_not_load(self):
        """...over a number that is taken, for another kernel, or a second time after the machine went down."""
        m = Machine(self.top / "a", self.TWO)
        m.put("proc/devices", "Character devices:\n195 nvidia\n196 dahdi\n\nBlock devices:\n")
        r = m.load()
        self.assertEqual((r.returncode, m.did()), (1, []))
        self.assertIn("the major number 196 belongs to dahdi already", r.stderr)
        m = Machine(self.top / "b", self.TWO, kernel="5.0-old")
        self.assertIn("there are no modules for kernel 6.1-x", m.load().stderr)
        self.assertEqual(m.did(), [])
        m = Machine(self.top / "c", self.TWO)
        m.put("crash", "")                                                                             # the machine goes down in the middle of the first insmod
        self.assertNotEqual(m.load().returncode, 0)
        (self.top / "c/crash").unlink()
        m.log.unlink()
        r = m.load()
        self.assertEqual((r.returncode, m.did()), (1, []))
        self.assertIn("It stays out until", r.stderr)


class TestInstallation(_Case):
    def test_in_and_out(self):
        built, to = self.top / "built", self.top / "root"
        part = "NVIDIA-Linux-x86_64-580.196.07"
        for d in (built / part, built / "libv", built / "modules/6.1-x"):
            d.mkdir(parents=True)
        (built / part / "libcuda.so.580.196.07").write_text("x")
        (built / "libv/libcuda.so.1").symlink_to(f"../{part}/libcuda.so.580.196.07")
        (built / "modules/6.1-x/nvidia_v.ko").write_text("x")
        self.assertEqual(self.script("install.sh", self.top, DESTDIR=to).returncode, 1)                  # not what build.sh makes
        r = self.script("install.sh", built, DESTDIR=to)
        self.assertEqual(r.returncode, 0, r.stderr)
        lib = to / "usr/local/lib/nvidia-v"
        self.assertTrue((lib / "libv/libcuda.so.1").resolve().is_file())                                 # the links lead somewhere on the host and in a container alike
        self.assertTrue(os.access(lib / "nvidia-v-load.sh", os.X_OK) and os.access(lib / "nvv_c.sh", os.X_OK))
        unit = (to / "etc/systemd/system/nvidia-v.service").read_text()
        self.assertIn("ExecStart=/usr/local/lib/nvidia-v/nvidia-v-load.sh\n", unit)
        nvv = (to / "usr/local/bin/nvv").read_text()
        self.assertIn(f'NVV_C_PKG=/usr/local/lib/nvidia-v/{part} exec /usr/local/lib/nvidia-v/nvv_c.sh "$@"\n', nvv)
        ids = re.search(r'ATTR\{device\}=="([^"]+)"', (to / "etc/udev/rules.d/71-nvidia-v.rules").read_text())[1].split("|")
        self.assertEqual(ids, re.findall(r"0x1db\d", re.search(r'split\("([^"]+)"', (TOOLS / "rename.sh").read_text())[1]))
        self.assertEqual(self.script("install.sh", "--uninstall", DESTDIR=to).returncode, 0)
        self.assertEqual([str(p) for p in to.rglob("*") if p.is_file() or p.is_symlink()], [])

    def test_nothing_of_nvidias_and_nothing_of_one_machine_is_in_the_folder(self):
        for p in sorted(TOOLS.iterdir()):
            text = p.read_text(encoding="utf-8")                                                        # no binary
            for what in (r"/root/nvidia", r"0000:\d\d:00", r"\b595\b", r"GPU-[0-9a-f]{8}"):
                self.assertIsNone(re.search(what, text), f"{p.name}: {what}")


if __name__ == "__main__":
    unittest.main()
