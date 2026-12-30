# ExLlamaV3 -- CPU MoE kernels (vendored, unmodified)

Source: https://github.com/turboderp-org/exllamav3, tag v1.6.7 (commit 8c593e4), `exllamav3/exllamav3_ext/cpu/moe_mul1.{cpp,h}`.
License: MIT (see LICENSE, Copyright (c) 2025 Turboderp).

The two files are byte-identical copies. flliper compiles them as part of ONE translation unit,
`../../formhp_exl3_cpu_fast.cpp`, which includes `cpu/moe_mul1.cpp` to reach its kernels (input preparation with int8
activations, the tile GEMVs per ISA, the output transform) and puts them behind the tier engine's external-row contract.
Nothing in here is edited: an update is a fresh copy of the two files.
