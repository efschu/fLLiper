# Direct copies between the RTX cards

[← README](../../README.md)

The cards share the work on every token, so they send each other data all the time. NVIDIA's driver does not let GeForce cards write into each other's memory; everything takes the detour through host memory. With one patch to NVIDIA's open
kernel modules and a small module beside it (`tools/rtx_driver/`) the server writes straight from card to card over PCIe.

## Without it

**The server starts and works without any of this, only slower.** What the cards send each other for every token then goes through host memory. The log says which way it took and why (`FORMHP-TRANSPORT`, `FORMHP-WAY`); the start commands in
`scripts/serve/` say it beforehand.

**With Mistral 5 Nano 95B and Qwen3.8-Flash-Next no expert moves from one RTX card to another then: each stays where the start put it.** With direct copies those a conversation asks for most move to the RTX 5090 while the server runs. The first start
goes by a count that comes with the scripts, taken from the questions a release is tested with. The server counts all the same which ones your conversations ask for. Once it has counted as much as that one holds, some tens of thousands of tokens of
answers, it writes its own count to `DATA_DIR/state`, and the next start places the experts by it. We have read this in the code and not measured it yet.

- Mixture-of-experts models: we have not measured how much slower they are with this version.
- V100 cards have a direct way to the RTX cards as well. It needs what this page installs, too. Without it they take the detour: on Qwen3.8-Flash-Next they go on exchanging experts with the RTX cards, through host memory.
- Mistral 5 Flash 422B and DeepSeek-V4.1-Flash have experts in host memory anyway. Theirs go on moving, through host memory.
- The profiles of Qwen3.8-27B take the detour only when you ask for it with `FLLIPER_TRANSPORT=nccl`; decoding is then about 13 to 15 % slower ([known issue](KNOWN_ISSUES.md#nccl-transport-is-slower-than-barlink)). Conversations the other group has no room for take it in any case ([how much room there is](features.md#features-in-detail)).

## Build and install

You need

- NVIDIA's driver **595.58.03** on the machine, installed with the open kernel modules. The patched modules take the place of its own ones; libraries and modules have to be the same version. The patch was written for this version and not tried
  with another one,
- the headers of your kernel, the compiler it was built with, `make`, `patch`, `tar` and `modinfo` (package `kmod`). Secure Boot has to be off, the modules are not signed,
- an IOMMU that does not translate: `iommu=pt` on the kernel's command line. With translation the addresses the cards need are not visible.

1. Get the source of the driver:

   ```bash
   git clone --depth 1 -b 595.58.03 https://github.com/NVIDIA/open-gpu-kernel-modules
   ```

2. Build. No root is needed, nothing is loaded. It takes about a minute on twelve cores:

   ```bash
   tools/rtx_driver/build.sh open-gpu-kernel-modules ~/rtx-driver
   ```

3. Install, then start the machine anew:

   ```bash
   sudo tools/rtx_driver/install.sh ~/rtx-driver
   sudo reboot
   ```

   If your initramfs holds the `nvidia` module, make it anew before the restart (`update-initramfs -u`, `dracut -f`).

**After a kernel update** steps 2 and 3 are needed again, into the same folder. Until then the driver's own modules are used and the server takes the detour.

**Before a driver update** take the modules away: `sudo tools/rtx_driver/install.sh --uninstall`. Otherwise the old modules stay in front of the new driver, and nothing that uses a card starts.

**To take it away:** the same command, then start the machine anew. None of the driver's own files are changed.

## Is it on?

| Look at | It should say |
|---|---|
| `cat /proc/driver/nvidia/version` | `Open Kernel Module`, 595.58.03 |
| `grep RegistryDwords: /proc/driver/nvidia/params` | `RMSmallBarP2PPeerBar1=1;PeerMappingOverride=1` |
| `ls /dev/dmabuf_holder` | the file |
| `nvidia-smi -q \| grep -A 2 BAR1` | the window of each card. 256 MiB are enough for the server's own exchange; with Resizable BAR it can move experts straight to the other card as well |
| `sudo lspci -vvv \| grep ACSCtl` | `ReqRedir-` at the ports above the cards. With `ReqRedir+` the data go up to the processor and back; many boards can switch ACS off in the BIOS |
| the server's log | `FORMHP-TRANSPORT chosen=bar1 to_peers=bar1` |

The server compiles a small part of its own with the driver's headers. `install.sh` puts them into `/usr/src/flliper-nvidia-open-595.58.03`, where the start commands find them (`NV_SOURCE`). The name is one of its own because NVIDIA's package `kmod-nvidia-open-dkms` keeps its source in `/usr/src/nvidia-open-595.58.03`. If a folder with our name is there already and `install.sh` has not made it, the script stops before it installs anything: move that folder elsewhere first.

## What it does

- **`smallbar.patch`** changes 21 files of NVIDIA's open modules. The one change that matters most: a card may register a memory window of *another* card, which NVIDIA refuses, and then write into it. It is off until
  `RMSmallBarP2PPeerBar1=1` is set. The rest maps a window on cards with a small BAR1 and mends a memory leak NVIDIA has mended in later versions. The patch says it in its first lines.
- **`dmabuf_holder`** is a small kernel module. NVIDIA's driver opens a card's window for a buffer only when some other device attaches to it, normally a network card with RDMA. This module attaches in its place, and lets go when the
  program ends.

**A word on the risk.** NVIDIA refuses such windows because of a fault in its hardware or driver (bug 1571948): two cards writing into each other's window at full speed at the same time could block each other for good. We have not seen it, neither in more
than a million checked rounds nor since then in daily use. If a machine freezes under load with the patch, this is the first thing to suspect.

## Where it comes from

- `smallbar.patch` was written for this project, against files that NVIDIA publishes under the MIT licence. It is under the MIT licence too. The modules you build from it are under MIT and GPL-2.0, like NVIDIA's (`COPYING`).
- `dmabuf_holder` was written for this project. It is under the GPL-2.0, which the kernel asks of modules that use these functions; the licence lies beside it. The server is not linked with it, it only opens its device file.
- One idea comes from [tinygrad's driver](https://github.com/tinygrad/open-gpu-kernel-modules), without any of its code.

Other projects open CUDA's own peer-to-peer on GeForce cards: [aikitoria's modules](https://github.com/aikitoria/open-gpu-kernel-modules), [geforce-dynbar1-p2p](https://github.com/noon-at-cgn/geforce-dynbar1-p2p). For cards of different generations, such as an
RTX 5090 with an RTX 3080, NVIDIA's closed `libcuda` refuses it whatever the driver does, and a patch to that library is not covered by its licence. This one needs nothing from `libcuda` but `cudaHostRegister`.

## Tested

On one machine: an RTX 5090 and two RTX 3080 20 GB, Linux 6.17.2 (host VE), gcc 14.2, in daily use since the end of July 2026, first with BAR1 windows of 256 MiB on the RTX 3080, since October with 32 GB. What `build.sh` makes for the same kernel is the
same as what runs there: the same source checksum and the same machine code in all five modules of the driver, and the same machine code in `dmabuf_holder`, whose messages are in English now. `install.sh` has only run in tests, not at the start of a machine.
