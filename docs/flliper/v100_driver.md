# A second driver for the Tesla V100

[← README](../../README.md)

Tesla V100 cards can compute experts beside RTX cards. For that two NVIDIA drivers have to run on one Linux at the same time:

| | needs | why |
|---|---|---|
| RTX 50 | the open kernel modules | NVIDIA's closed ones do not support these cards |
| Tesla V100 | the closed kernel modules, 580 | the open ones do not know Volta, and 580 is the last branch that does |

Both build a module named `nvidia`, take the same device numbers and the same names below `/proc` and `/dev`. So the second one gets names of its own. The scripts in `tools/v100_driver/` do this with the driver you download from NVIDIA. This
repository holds nothing of NVIDIA's except the few lines around the changes in `barlink.patch`, which are under the MIT licence.

If all your cards run with 580, you need none of this.

## Build and install

You need the headers of your kernel, the compiler it was built with, `make`, `patch`, `tar`, `binutils` and `modinfo` (package `kmod`). Secure Boot has to be off, the modules are not signed.

1. Download the driver from NVIDIA (397 MB): [NVIDIA-Linux-x86_64-580.196.07.run](https://download.nvidia.com/XFree86/Linux-x86_64/580.196.07/NVIDIA-Linux-x86_64-580.196.07.run). Do not install it.
2. Build. No root is needed, nothing is loaded. It takes about a minute on ten cores:

   ```bash
   tools/v100_driver/build.sh NVIDIA-Linux-x86_64-580.196.07.run ~/v100-driver
   ```

   At the end `check.sh` looks at the modules: none of the old names may be left, and no symbol in common with the driver that is installed.
3. Install, then start the machine anew:

   ```bash
   sudo tools/v100_driver/install.sh ~/v100-driver
   sudo reboot
   ```

4. Look at the cards:

   ```bash
   nvidia-smi             # the RTX cards, as before
   sudo nvv nvidia-smi    # the V100 cards
   ```

The start commands in `scripts/serve/` find the driver in `/usr/local/lib/nvidia-v`. If it lies elsewhere, name the folder in `V100_DRIVER`.

**After a kernel update** steps 2 and 3 are needed again, into the same folder. Until then the machine starts without the V100 cards.

**To take it away:** `sudo tools/v100_driver/install.sh --uninstall`, then start the machine anew.

**If the machine no longer starts:** `nvidia_v=off` on the kernel's command line leaves the second driver out. If it goes down while the driver is being loaded, the next start leaves the driver out by itself, until you remove
`/var/lib/nvidia-v/loading`.

## What is different in this driver

| | first driver | second driver |
|---|---|---|
| modules | `nvidia`, `nvidia-uvm` | `nvidia_v`, `nvidia_v-uvm` |
| device files | `/dev/nvidia0`, `/dev/nvidiactl`, ... (195) | `/dev/nvidia_v0`, `/dev/nvidia_vctl`, ... (196) |
| `/proc/driver` | `nvidia`, `nvidia-uvm`, ... | `nvidia_v`, `nvidia_v-uvm`, ... |
| exported symbols | `nvUvmInterface...`, `nvidia_p2p_...` | the same with `nvv_` in front |
| cards | all but the V100 | Tesla V100 only: `10de:1db1`, `1db4`, `1db5`, `1db6` |

- `nvidia-modeset` and `nvidia-drm` are not built. These cards have no display output, computing does not need them.
- **Programs do not know about the new names.** CUDA opens `/dev/nvidia0` and reads `/proc/driver/nvidia`. `nvv` starts a program in a mount namespace of its own in which the second driver's files lie in these places; for all other
  programs nothing changes. The server does the same for its V100 processes (`nvv_c.sh`).
- **The cards of both drivers copy straight into each other's memory.** `barlink.patch` adds what the closed driver lacks for this. It says in its first lines what it does. From one V100 to the other it does not work this way: the closed
  part refuses the memory window of a card of its own.
- A udev rule reserves the V100 cards for the second driver before the first one looks at them. If your first driver is loaded from the initramfs, the rule has to be in there too.

## What NVIDIA's licence says

This is how we read the licence that comes with 580.196.07 (February 25, 2025). It is not legal advice; read `LICENSE` in the driver yourself.

- **Changing the source part is allowed** (1.1 b: "Modify and create derivative works of any portion of the SOFTWARE delivered by NVIDIA in source code format"). The 27 source files changed here carry the MIT licence
  themselves, the three build files (`Kbuild`) carry none. Every changed file gets a notice, as 2.5 asks.
- **The closed part must not be changed** (2.3). It is not: `check.sh` compares it with the original.
- **Do not pass on what you have built.** The modules contain the closed part, and only unmodified binaries may be distributed (1.1 d); changed header files may not be distributed either (2.4). For your own machines you may use them (1.1 a, c).
- **Not clear to us:** 2.6 forbids circumventing "any technical limitation". The scripts switch off no check. But NVIDIA does not intend two drivers on one machine, and `barlink.patch` opens a way between cards of different drivers that NVIDIA
  does not offer. We know of no statement by NVIDIA on this.

## Tested, and not tested

The modules have run since November 2026 on **one** machine: two V100 SXM2 16 GB on PCIe adapters, one RTX 5090 and two RTX 3080 with the open driver 595.58.03, Linux 6.17.2 (host VE), gcc 14.2. They were changed by hand then. What
`build.sh` makes for the same kernel has the same machine code, byte for byte, but for one function, and names in messages. That function finds out the address of another card's memory window (`nvidia/os-mlock.c`): it looks once a
registration now, where it looked at every page. A V100 registers the 18 GiB of an RTX 3080 in 0.9 s with it, and took 15 s before. `install.sh` and `nvidia-v-load.sh` are written after that machine's own scripts and have not yet run at the start of a machine.

Not tested: another kernel or 580 version, V100 cards with a PCIe connector of their own, 32 GB cards, more than two V100, suspend, Secure Boot.

**Seen on that machine. We do not know whether it is the board, the adapters or the cards:**

- **Two V100 that go to full load at the same moment can both vanish from the PCIe bus.** It happened twice (`Xid 79`, "fallen off the bus", and `Xid 154`), both times when a large piece of work started on both together. Our guess is
  their power supply, which the two adapters share; it is not proven. The temperature was not the reason. Since then the cards are limited to 250 W (`sudo nvv nvidia-smi -pl 250`, after every start of the machine), and large pieces do not start on
  both at once.
- **When a V100 has vanished, only a restart of the machine helped.** The processes that used it hung in the driver, could not be ended and kept their memory. The RTX cards worked on. We did not try a reset of the slot while the machine was running,
  so we cannot say whether it would help. The slots did not see the cards any more: if a restart does not bring them back, cut the power for a while.
- **The width of the PCIe link changed from one start to the next**, once x2, once x4, now x16, for the same card. A narrow link makes the server slower, not wrong. The server measures it at every start (`FORMHP-PEER-LINK` in its log);
  `sudo nvv nvidia-smi --query-gpu=pci.bus_id,pcie.link.width.current --format=csv` shows it.
- **`nvidia-smi` without `nvv` does not show the V100 cards**, and neither do programs that watch temperatures through it. These cards have no fan of their own: they need moving air, and something that watches them.

## When it does not work

| What you see | What it means |
|---|---|
| `insmod: ... Key was rejected by service` | Secure Boot is on |
| `there are no modules for kernel ...` in `journalctl -u nvidia-v` | the kernel was updated: `build.sh` and `install.sh` once more |
| `the major number 196 belongs to ... already` | another driver has this number, telephony cards (DAHDI) for example. There is no setting for it: change 196 in `rename.sh`, `nvidia-v-load.sh` and build again |
| `the V100 at ... is held by vfio-pci` | the card is meant for a virtual machine; take it out of that configuration |
| `GPU access blocked by the operating system` | the files below `/dev/nvidia_v-caps` are missing, or a container did not get them |
| `API mismatch` in `dmesg`, or `Driver/library version mismatch` | the program uses libraries of the first driver: start it with `nvv` |

## Thanks

[nvidia-p40-dual-driver](https://github.com/sapeurpac/nvidia-p40-dual-driver) (MIT) does the same for one Tesla P40. From it come the notice in every changed file, the second names for memory caches, the rule that a missing line ends the script, and
the file that keeps a driver from being loaded again after a crash. What it does not have, and this has: more than one card, copies between the cards of both drivers, a container. [gdrcopy](https://github.com/NVIDIA/gdrcopy) (MIT) showed how a pinned
window has to end. [nvdriver](https://github.com/nvdriver/nvdriver) (MIT) follows another way: one free driver for all these cards. It is young, and we have not tried it.
