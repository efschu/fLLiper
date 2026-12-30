# Hardware requirements

[← README](../../README.md)

The shipped profiles are measurements of one reference machine and are checked against it at start.
Everything below that is a number was measured on that machine unless it says otherwise.

* **GPUs of the reference machine: 1× RTX 5090 (32 GB, sm_120) and 2× RTX 3080 (20 GB, sm_86).**
  The entrypoint compares the NVML inventory with the profile and refuses a different one.
  Another machine with the same three cards starts as it is, and a line in the log says where the
  measurements come from. With `FLLIPER_EXPECT_GPUS=0` another number of cards, or cards
  without a measurement, are only a warning, at your own risk: reserves and calibration will then not match them.
  Cards of another architecture stay refused.
* **Architectures.** The architecture gate admits compute capability 8.6, 8.9 and 12.0. Measured
  calibration exists only for the RTX 5090 (12.0) and the 20 GB RTX 3080 (8.6). A card of
  compute capability 8.9 is admitted (the 8.6 binaries run on it and the JIT parts build for 8.9),
  but it has no calibration and no measurement; it takes a named uncalibrated path. Other
  architectures are refused by name.
* **Tesla V100 as expert cards.** With `python -m flliper.launch_server`, V100 cards (compute capability
  7.0) can hold and compute experts of a mixture-of-experts model. They run in a separate process with a
  CUDA 12 environment and need the R580 driver next to the current one:
  [how to build it](v100_driver.md). The container profiles do not use them.
* **Card count.** The flip topology is defined for 2 to 8 cards (the BAR1 collectives address at most
  8 ranks). Only 3 cards have been proven on a real machine; for any other count the launch is refused
  by name with the list of what still assumes three ranks.
* **PCIe, no NVLink, no GPUDirect P2P.** Reference topology: all card pairs `PHB` (through the CPU host
  bridge); the 5090 at x8, one 3080 at x8, one 3080 at x4. barlink provides the card-to-card path that
  GPUDirect P2P would otherwise provide.
* **BAR1 for barlink.** Reference BAR1 apertures: 5090 32,768 MiB, each 3080 256 MiB. The 3080s run
  without Resizable BAR; the patched driver makes the small window usable for peer access.
  Whether Resizable BAR is required on any card, and the smallest BAR1 size barlink has been tested
  with (256 MiB), are not established beyond that reference configuration.
* **Host chain for barlink:**
  * NVIDIA's open driver `595.58.03` with this project's patch, and the `dmabuf_holder` kernel module
    (`/dev/dmabuf_holder`): [how to build both](rtx_driver.md);
  * the module options `NVreg_RegistryDwords="RMSmallBarP2PPeerBar1=1;PeerMappingOverride=1"`;
  * the cards' `resource1_wc` writable from the container (`-v /sys/devices:/sys/devices`,
    `--security-opt apparmor=unconfined`);
  * the source headers of the running driver, mounted read-only or built into the image;
  * all ranks in one container.

  Without this chain the profiles need `FLLIPER_TRANSPORT=nccl` (slower, see the
  [known issue](KNOWN_ISSUES.md#nccl-transport-is-slower-than-barlink)). The start commands of the
  mixture-of-experts models need no switch: the server goes through host memory by itself.
* **Power limits of the reference machine: 5090 400 W, 3080 230 W.** All figures were measured at
  these limits. The prefill stage cut depends on them
  ([known issue](KNOWN_ISSUES.md#prefill-stage-cut-depends-on-the-power-limit)).
* **Host RAM.** Container memory cap, free host memory before start, and the measured peak:

  | Profile family | `--memory` = `--memory-swap` | Host `MemAvailable` (acceptance) | Entrypoint warns below | Measured peak (`anon+shmem`) |
  |---|---|---|---|---|
  | `27b*` | 104g | ≥ 80 GiB | 78 GiB | 60.0–63.8 GiB (five boots, with a cap of 76g) |

  "Acceptance" is the threshold the acceptance runs enforced (peak plus headroom). "Entrypoint warns
  below" is the threshold in the profile file; override it with `FLLIPER_MEMAVAIL_MIN_GIB`. It is the
  largest measured drop of host `MemAvailable` during a container boot plus 4 GiB. For `27b*` the cap
  only ends a runaway: how much of the conversations stays in RAM follows the cap or what the host
  has free, whichever is less, and never goes below one whole conversation (9 GiB). The cap counts
  cached files too, which the kernel gives back first: with a cap of 104g `memory.peak` read 82.9
  GiB, `anon+shmem` 51.5 GiB. The two thresholds do not agree yet.
* **Image:** CUDA 13 (`cu130`), torch cu130, sgl-kernel `0.4.4` built for compute capabilities
  `86;120a`, FlashInfer `0.7.0`, CuTe DSL `4.7.1`, NCCL `2.28.9+cuda13.0`.
