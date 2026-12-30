# NVFP4 natives Byte-Layout: Vertrag (Backlog #38, N4B, 25.09.2026)

Tree: `desk/27b-nvfp4-native-0925`, base `bb086e1120` (RC7b). Row specs in §0-§5 apply to the base bb086e1120 (before the skeleton commits that shift modelopt_quant.py from :1687 by ~30 rows).
Purpose: ONE layout that the 5090 (sm_120, FP4 tensor cores) computes directly and that the 3080 kernel W4A8 (N4A)
reads directly. At the flip nothing is reshaped.

Evidence tools: devindex `where weight_scale_interleaved` (sole reader: `ModelOptFp4LinearMethod.apply`,
modelopt_quant.py:1785 at the pin), `symbol_profile alias_or_bind_derived_param` (4 callers, all modelopt).
Checkpoint values come from the safetensors headers (script in the report).

## 0. What NVFP4 actually is in the RadixArk checkpoint

`hf_quant_config.json`: `quant_algo=MIXED_PRECISION`. Klasse `ModelOptMixedPrecisionConfig`,
Selection per prefix in modelopt_quant.py:962-982.

| Linear (per layer) | Algo | Count | Method |
|---|---|---|---|
| mlp.gate_proj / up_proj / down_proj | NVFP4 g16 | 64 x 3 | `ModelOptFp4LinearMethod` |
| lm_head | NVFP4 g16 | 1 | `ModelOptFp4LinearMethod` (ParallelLMHead, qwen3_vl.py:1349) |
| self_attn q/k/v/o (16 layers), linear_attn in_proj_qkv / in_proj_z / out_proj (48) | FP8 per-tensor W8A8 static | 208 | `ModelOptFp8LinearMethod` |
| mtp.* | BF16 (exclude) | – | – |

**Consequence:** NVFP4 covers only the MLP and the lm_head, about 70 % of the linear FLOPs without lm_head
(MLP 17,1 G parameters against 7,2 G FP8). The FP8 shares currently run under `--fp8-uniform-marlin` on all cards
than Marlin-W8A16. They do NOT belong to this contract (see §7, open point).

# Checkpoint tensors per NVFP4-Linear (header, checked against layers.0/3 and lm_head):

| Name | dtype | Shape | Bedeutung |
|---|---|---|---|
| `weight` | U8 | [N, K/2] | E2M1, 2 Werte je Byte |
| `weight_scale` | F8_E4M3 | [N, K/16] | Block scale per 16 K elements, row-wise, NOT swizzled |
| `weight_scale_2` | F32 | [] | globale Gewichtsskala |
| `input_scale` | F32 | [] | global static activation scale |

Checked across all 64 layers: `gate_proj` and `up_proj` have the same values for `weight_scale_2` and `input_scale`.
This makes the `max()` in modelopt_quant.py:1673-1674 exact for the fused `gate_up_proj`, not an approximation.

## 1. Tensors after `create_weights` (modelopt_quant.py:1595-1670)

Je Rang gilt `N = output_size_per_partition = sum(output_partition_sizes)` und `K = input_size_per_partition`
(check K % 16 == 0 in :1620).

| Parameter | Zeile | dtype | Shape | Loader-Attribute |
|---|---|---|---|---|
| `weight` | :1633-1643 | uint8 | [N, K/2] | ModelWeightParameter, output_dim=0, input_dim=1 |
| `input_scale` | :1645-1650 | fp32 | [n_parts] | PerTensorScaleParameter, needs_scalar_to_array |
| `weight_scale_2` | :1652-1657 | fp32 | [n_parts] | PerTensorScaleParameter, needs_scalar_to_array |
| `weight_scale` | :1659-1670 | float8_e4m3fn | [N, K/16] | ModelWeightParameter, output_dim=0, input_dim=1 |

`n_parts = len(output_partition_sizes)`: 2 for gate_up, 1 for down and lm_head.

## 2. Tensors after `process_weights_after_loading`, path sm_120 native (backend `cutlass`)

Flow in modelopt_quant.py:1672-1860. `auto` resolves to sm_120 `cutlass` (the fork's own CUTLASS-sm_120a,
fp4_utils.py:199-222). On sm_86 `auto` resolves to `marlin` (fp4_utils.py:223-229). The 27B launcher today forces
`--fp4-gemm-backend marlin` for all ranks (weg2/launcher.py:9247-9261).

1. **Skalare** (:1673-1685):
   - `alpha = max(input_scale) * max(weight_scale_2)`: fp32, **0-dim**, neuer `Parameter` (copy_or_rebind_param, layers/utils/common.py:58-71).
   - `input_scale_inv = 1 / max(input_scale)`: fp32, 0-dim, likewise a new `Parameter`.
   - `input_scale` [n_parts] and `weight_scale_2` [n_parts] remain as parameters, unchanged.
2. **Gewicht** (:1775-1777, `pad_nvfp4_weight` :238-285):
   - N is padded to a multiple of 32, K to a multiple of 32 elements (= 16 bytes).
   - `weights_padding_cols` (byte) becomes a layer attribute.
   - `output_size_per_partition` is set to `weight.shape[0]` BEFORE padding (:1687), `apply` crops the output back down (:1922).
   - If there is nothing to pad, `copy_or_rebind_param` keeps the parameter identity, and all loader attributes are preserved.
3. **Skalen-Swizzle** (:1779-1813):
   - `weight_scale` [N, K/16] is zero-padded to [M_pad = ceil128(N), K_pad = ceil4(K/16)] (:1786-1790).
   - After that comes `reshape(1, M_pad/128, 4, 32, K_pad/4, 4).permute(0,1,4,3,2,5)` (:1802-1803). That is the
     CUTLASS/TRT-LLM layout "128x4". Kernel counterpart: `cvt_quant_to_fp4_get_sf_out_offset`,
     jit_kernel/csrc/gemm/nvfp4/nvfp4_quant.cuh:107-146.
   - The byte address of the scale for row m and scale column kb (kb = k/16) is:

     ```
     off(m, kb) = (m // 128) * (K_pad * 128)          # row tile, contiguous
                + (kb // 4)  * 512                    # K tile (4 scales = 64 K elements)
                + (m % 32)   * 16
                + ((m % 128) // 32) * 4
                + (kb % 4)
     ```
   - Bindung (:1810): `alias_or_bind_derived_param(layer, "weight_scale", "weight_scale_interleaved", ...)`,
     layers/utils/common.py:74-106.
     - **Without padding** (shape and dtype equal) the swizzled bytes are written INTO the memory of `weight_scale`
       written. `weight_scale_interleaved` is then the same parameter object.
       `named_parameters()` deduplicates it and returns it ONCE under the name **`weight_scale`**.
       The name `weight_scale` thus carries the swizzled bytes.
     - **With padding** a separate parameter `weight_scale_interleaved` [M_pad, K_pad] is created.
       The raw `weight_scale` stays lying around as a dead byte packet: no kernel reads it, but the swap sees it.
4. **Swiglu side channel** (:1814-1858): only for `_interleave_for_swiglu_fusion`. Not set for Qwen3.5,
#    hence not part of the contract.

**Final state, native path** (parameters in `named_parameters` order):
`weight` u8 [N_p32, K_p32/2], `input_scale` f32 [n_parts], `weight_scale_2` f32 [n_parts],
`weight_scale` (= interleaved) e4m3 [ceil128(N), ceil4(K/16)] geswizzelt, `alpha` f32 [], `input_scale_inv` f32 [].
For this, the non-tensor attributes `weights_padding_cols` and `output_size_per_partition`.

**For ALL 27B shapes applies: no padding.** All shards are multiples of 128, because the uneven-TP block
[128, 128] is (see §4).

| Tensor | P (5090, whole layer) | D-Shard (example 73/32/31 units of 128) |
|---|---|---|
| gate_up.weight | u8 [34816, 2560] | u8 [2·9344 / 2·4096 / 2·3968, 2560] |
| gate_up.weight_scale | e4m3 [34816, 320] swz | [18688 / 8192 / 7936, 320] swz |
| down.weight | u8 [5120, 8704] | u8 [5120, 4672 / 2048 / 1984] |
| down.weight_scale | e4m3 [5120, 1088] swz | [5120, 584 / 256 / 248] swz |
| lm_head.weight | u8 [248320, 2560] | u8 [82816, 2560] per rank (vocabulary evenly distributed, 128 pad rows on the last rank) |
| lm_head.weight_scale | e4m3 [248320, 320] swz | [82816, 320] swz (82816 = 647·128) |

## 3. Compute contract (what every kernel must compute from these bytes)

- **E2M1 nibble order:** byte j of a row carries element 2j in the LOWER nibble and 2j+1 in the UPPER.
  Evidence: `cvt.rn.satfinite.e2m1x2.f32 byte0, %2, %1` with %1 = array[0], nvfp4_quant.cuh:41. PTX places the first
  Quelloperanden ins obere Nibble.
  Encoding: bit 3 is the sign, bits 0-2 yield {0, 0.5, 1, 1.5, 2, 3, 4, 6}. Times 2 gives that
  {0, 1, 2, 3, 4, 6, 8, 12}, exakt in INT8.
- **Gewicht:** `W[n,k] = e2m1(n,k) * e4m3(ws[n, k//16]) * weight_scale_2`.
- **5090, W4A4** (`apply`, :1885-1926):
  - Quantisierung: `x_fp4, x_sf = fp4_quantize(x, input_scale_inv)` (Blockskala je 16, 128x4-geswizzelt).
  - GEMM: `out = alpha * sum_k e2m1(x)*sf_x * e2m1(w)*sf_w`.
  - Kernel: `fp4_gemm` → `cutlass_scaled_fp4_mm(x_fp4, weight, x_sf, weight_scale_interleaved, alpha)`, modelopt_quant.py:144-160.
- **3080, W4A8 (N4A):**
  - `out[m,n] = s_x[m] * weight_scale_2 * sum_b ( e4m3(ws[n,b]) * sum_{k in b} (2·e2m1(w)) * q8(x) ) / 2`.
  - Needed: `weight`, `weight_scale` (swizzled, address formula above) and `weight_scale_2` (scalar, `max()` over n_parts).
  - NOT needed: `alpha` and `input_scale_inv`, because those belong to the FP4 activation.
  - `weight_scale_2` is present as a [n_parts] parameter. The kernel takes `weight_scale_2.max()`; for gate_up this is exact, see §0.

## 4. Aufteilungsvertrag (uneven TP, PP)

- **Block.** `ModelOptMixedPrecisionConfig.weight_block_size` results for RadixArk in **[128, 128]**
  (modelopt_quant.py:741-770 → `modelopt_fp4_uneven_tp_block(16)` = lcm(32, 128, 16), :185-231).
  `Qwen2MoeMLP` coarsens the MLP units once and gives the same units for gate_up and down (qwen2_moe.py:177-275).
  From this it follows: intermediate 17408 = 136 units of 128, and every rank boundary lies on 128 elements.
- **Zeilenschnitt** (column-parallel gate_up, lm_head-Vokabular):
  - Rank and component limits are multiples of 128, so whole scale row tiles.
  - Tile t lies in BOTH layouts (raw and swizzled) on bytes [t·128·K_pad, (t+1)·128·K_pad).
  - A row cut on 128er boundaries is therefore **layout-neutral**: same bytes as today with the INT8 row cut.
  - The fused components [gate_r | up_r] are each 128-aligned, so no tile crosses the gate/up boundary.
- **Spaltenschnitt** (row-parallel down, K-Achse):
  - Raw weight [N, K/2]: ordinary column cut, K limit at 128 elements = 64 bytes.
  - Swizzled scale: **NOT an ordinary column slice.** In the **tile view** `view(N/128, K_pad·128)` (bytes)
    IT IS one: rank r gets the columns [kb0·128, (kb0+K_pad_r)·128).
  - Condition: kb0 and K_pad_r are multiples of 4, so K boundaries at 64 elements. With units of 128 this always holds
    K_pad_r = 8·Einheiten.
  - The shard of a rank is then byte-identical to the native swizzle of its own [N, K_r/16] shard. Derivation:
    The formula in §2 is local within the tile. The row-tile stride K_pad·128 is the only size that depends on the
    depends on the full K.
- **PP (P-split 42/11/11):** P holds whole layers, no split, no condition.
- **Scalars** (`input_scale`, `weight_scale_2`, `alpha`, `input_scale_inv`): REPLICATED, identical on all ranks of a layer.
- **Padding forbidden** in native swap mode. Every rank shard must satisfy N % 128 == 0 and (K/16) % 4 == 0,
  otherwise the double scale (§2.3) and deviating shapes arise. For 27B this is satisfied by the block.
  For the desk check: see `native_mixed.check_shard_alignment` in the skeleton.

## 5. What the Marlin path makes of the same bytes (why it doesn't play along in the flip)

`prepare_nvfp4_layer_for_marlin` (marlin_utils_fp4.py:127-221) formt um:
- `weight` → int32 [K/16, 2N] (gptq_marlin_repack);
- `weight_scale` → Marlin-permutiert, fp8 [K/16, N];
- `weight_global_scale` (bf16, processed) and `workspace` are newly added.

That is a different byte layout. A rank on Marlin cannot read native bytes from the swap directly: fallback
Marlin = reshaping at the flip (repack per layer after arrival plus transient). This confirms the profile line in
docker/profiles/27b-nvfp4.env ("the layouts don't fit together when swapped").

## 6. The native-mixed mode (skeleton in this tree)

`--fp4-gemm-backend native-mixed` is OFF by default. With OFF, `auto` and `marlin` are byte-identical, which is proven by the
Test `test_default_paths_unchanged`.

- **Auswahl je Rang** (fp4_utils.initialize_fp4_gemm_config → nvfp4_native_mixed.resolve_this_rank):
  - sm_12x → `cutlass`;
  - sm_10x → `flashinfer_cutedsl`;
  - sm_8x → `w4a8_int8`, if the N4A kernel is registered (registry seam `register_w4a8_kernel`; autoload of the module
    `sglang.srt.layers.quantization.nvfp4_w4a8_int8`, falls vorhanden);
  - otherwise: a hard, named error.
  - Marlin only exists with `SGLANG_FP4_NATIVE_MIXED_ALLOW_MARLIN=1`. The rank is then marked as "leaves the shared
    Layout“ markiert (`is_fp4_native_mixed_shared_layout() == False`).
- **Laden:**
  - A shard that the native path would have to pad is refused (`check_shard_alignment`, also for fused
    Komponenten).
  - `weight_global_scale` (fp32, 0-dim) is bound on EVERY rank, so that the parameter set is the same on all ranks.
  - The swizzled scale gets a stamp: `nvfp4_sf_layout="128x4"`. With row-parallel layers,
    `nvfp4_sf_tile_view=True` dazu.
  - The Blackwell constraint only drops for `w4a8_int8`.
- **apply:** `w4a8_int8` → `nvfp4_native_mixed.apply_w4a8` → the registered kernel.
  The signature stands in the module head: (x, weight, weight_scale_swizzled, weight_global_scale, out_features).

## 7. Swap descriptors: gap list (as of fee61349c3 + tile view commit)

The 27B flip runs via `--weg2-weight-source exchange` (docker/profiles/27b.env:64).

| # | Location | What breaks | Proposal | Effort | Status |
|---|---|---|---|---|---|
| L1 | weg2/xchg_manifest.py:665-843 `_axis_of` + weg2/weight_exchange.py `StorageGeom.of` | down_proj.weight_scale (swizzled) is read as an ordinary COLS slice in the P→D join. This produces **wrong bytes without error**, shown in the test: `test_plain_column_slice_is_wrong`. | Tile view (N/128, K_pad·128) for stamped row-parallel scales in `StorageGeom.of`. All four callers run through this one spot: ParamGeom.of, drift check xchg_manifest.py:1279, flat tables weight_exchange.py:1882/2155. | S | **built**, gated by the stamp |
| L2 | weg2/weight_exchange_shadow.py:2950 `_qkv_component_rows` | Declared components of a tile-view scale must be counted in tiles. | `_in_nvfp4_sf_tiles`: division by 128; a non-whole tile yields `()`, the join then refuses. | S | **built** (today affects no class, because row-parallel is not fused) |
| L3 | row cuts gate_up / lm_head | no breach: 128er boundaries are layout-neutral. lm_head D: 82816 = 647 tiles, the vocabulary pad (128 rows) is exactly 1 tile and gets ZEROFILL (scale 0). | keep element view, so the vocabulary pad arithmetic (`_padded`, :800-812) keeps counting in rows. | – | test `test_fused_row_shard_is_layout_neutral` |
| L4 | weight_exchange_shadow.py:755-775 `tensor_class` | `weight_scale_2`, `input_scale_inv`, `alpha`, `weight_global_scale`, `weight_scale_interleaved` are missing from the `leafs` and are counted as their own class. Rotation and manifest class names are therefore grouped incorrectly, but the bytes are correct. | The names (plus `weight_global_scale_w4a16`, §13) as leaves, ONLY under the boot-uniform env `SGLANG_FP4_NATIVE_MIXED_BOOT=1` (launcher sets it for itself and both groups). The current Marlin profile keeps its class names. | S | **built** (N4C), test `TestExchangeClassesL4` |
| L5 | modelopt_quant.py:1775-1813 padding | An N or K/16 padding produces two scale tensors (raw + interleaved) with deviating shape. | Refused in the mode (`check_shard_alignment`). Never needed for 27B (block [128,128]). | S | **built** |
| L6 | weg2/launcher.py:9247-9296 `uniform_marlin_argv` | `--fp8-uniform-marlin` + modelopt forces `--fp4-gemm-backend marlin` for both groups. A launcher path to `native-mixed` is missing. | Launcher flag (e.g. `--fp4-native-mixed`) that outputs the form `native-mixed` instead of `marlin`, FP8 stays Marlin for now. Also need to follow up argv_gate counting P/D. | S | **built**: launcher flag `--fp4-native-mixed` (only with `--fp8-uniform-marlin` on ModelOpt, otherwise W160), default byte-identical |
| L7 | uneven_perf.py:736-760, 2005-2030 | The planner lanes know `nvfp4_native` (5090) and `nvfp4_marlin`, but no `nvfp4_w4a8` lane for sm_86. P-split and D-ratio would be planned with Marlin rates from the 3080. | N4C: path (b), hence no W4A8 lane. The lanes `nvfp4_native` (5090) / `nvfp4_marlin` (3080) get measured values under native-mixed from the evidence register `planner/nvfp4_lane_record.py` (zcx7pv, M=512, with power limit), only where the rig profile itself has not measured anything. Default boot reads the profile unchanged. | M | **built** (N4C), test `TestPlannerLanesL7` |
| L8 | Marlin fallback (marlin_utils_fp4.py:127-221) | A different layout on the same parameter name: P-whole and D-part have different shapes, int32 [K/16, 2N] against u8 [N, K/2], the join responds with W68. | N4C: NO copy. The parameters keep the native shape; only the CONTENT is permuted in place and block-wise (N-bands), back to native before going to sleep, to Marlin after waking up (§13). | M | **built** (N4C), tests `test_nvfp4_marlin_inplace.py` |
# | L9 | Scalars `alpha`, `input_scale_inv`, `weight_global_scale` (0-dim), `input_scale`/`weight_scale_2` [n_parts] | no break: `StorageGeom.of` describes 0-dim as 1×1 (weight_exchange.py, branch `len(shape)==0`), the join reads REPLICATED. | – | – | – |
| L10 | Parameter aliases | `weight_scale_interleaved` IS `weight_scale`; `named_parameters` sees it once. The stamp is put on the object, the stamp applies to both names. | No code needed. Do not go via `.data`: that loses the stamp. | – | – |
| L11 | Load path after flip entry | The swap writes bytes into existing parameter storages; `process_weights_after_loading` does not run again. | No break: swizzle and scalars are state of the bytes, not of loading. | – | – |
| L12 | P split 42/11/11 | no cut in P (whole layers) | – | – | – |
| L13 | split D 58/25/25 | The MLP runs in units of 128 (136 units). Only rank boundaries on 128 are allowed, otherwise L5 refuses. Today the block enforces this. | Planner rounding to 128er units (exists). | – | – |

## 8. FP8 share (Attention/GDN, ~30 % of the linear FLOPs), the mandate 25.09.

- **Today:** ModelOptFp8LinearMethod with `SGLANG_FORCE_FP8_MARLIN` on all ranks (launcher.py:9247-9255):
  W8A16 Marlin, Layout Marlin-FP8 (repacked).
- **5090 nativ:**
  - W8A8-FP8 static per-tensor. The checkpoint's `input_scale` is the calibrated activation scale, that is the
    mode intended by the exporter.
  - Path: `apply_fp8_linear` (fp8_utils.py:2203) → CUTLASS/`_scaled_mm` on the FP8 cores.
  - The layout after loading is `weight` e4m3 [K, N] as a `.t()` view on [N, K] storage; the per-channel scale comes
    aus `convert_to_channelwise` (modelopt_quant.py:661-668).
  - Earlier measurement (INTEGRATION_R3_VALIDATION.md:15960-15970, 31.07., M=2048):
    - fp8_native 529-568 TFLOPS gegen fp8_marlin 204-216;
    - nvfp4_native 1147-1386 gegen nvfp4_marlin 223-233.
- **3080** (kein FP8-Tensorpfad):
  - (a) Marlin W8A16 is the benchmark today: 54-61 TFLOPS at M=2048 (same source).
  - (b) Dequant to FP16 plus FP16-MMA with FP16 accumulator: computationally 119 TF, but FP16 accumulation over K=5120/6144
    costs precision. Not without a quality measurement.
  - (c) INT8: E4M3 → INT8 is NOT lossless (3 mantissa bits at 4 exponent bits dynamic range).
     Only where it demonstrably costs no intelligence. Never silent.
  - **Physically fastest lossless path:** W8A16 (bf16-MMA with FP32 accumulator, 59,5 TF peak). It is at large M
#    compute-bound and during decode bandwidth-bound, the kernel is secondary for that.
- **ONE layout for FP8:**
  - The native [N, K]-e4m3 storage plus scalar scale is trivially sliceable (row and column slices without swizzle).
  - The 3080 would then need a W8A16 kernel that reads [N, K] K-contiguous (CUTLASS-2.x mixed-input or
    Triton dequant GEMM), instead of the Marlin repack.
  - The decode GEMV on [N, K] rows is simple and bandwidth-appropriate.
  - Effort: M to L (new sm_86 kernel + swap like INT8 today).
  - **Lever P:** only the 5090 stage wins (FP8 share 0,54 → 0,20 ms per layer and 512er chunk). The 3080 stage
    stays the same for the FP8 part.

## 9. The "other" of the P stages (desk from #PGAP)

**Measurement.** Source: #PGAP `gpu_fwd_ms` per 512er chunk, per rank linear over the chunk start position p (k tokens,
p ≤ 64k) fitted. Boot weg2rc4 (INT8), split 42/11/11, attention 10/3/3. Parser:
# benchmark/nvfp4_native/pgap_fit.py (the row shape appears in logindex only as raw_shape, hence a dedicated parser).

| Rank | Card | Layers (Attn/GDN) | gpu_fwd(p) INT8 | gpu_fwd(p) NVFP4-Marlin (weg2rc4n4) |
|---|---|---|---|---|
| PP0 | 5090 | 42 (10/32) | 48,6 + 0,894·p ms | 94,6 + 1,133·p ms |
| PP1 | 3080 | 11 (3/8) | 38,1 + 1,083·p ms | 93,8 + 1,113·p ms |
| PP2 | 3080 | 11 (3/8) | 42,1 + 1,111·p ms | 94,3 + 1,116·p ms |

The backlog values 1,8 / 6,1 ms per layer are **medians over the whole boot** (contexts up to 148k). For 8k a
mean p of 3,75k.

**Decomposition per layer and 512er chunk.** Rows 1 and 2 are measured, rows 3 to 5 derived or estimated,
as indicated in the "Source" column.

| Share | 5090 | 3080 | Source |
|---|---|---|---|
| Attention, context-dependent | 0,089 ms per Attn layer per 1k context (~144 TFLOPS, 69 % of the BF16/FP32 accumulator peak) | 0,361 ms (~35,7 TFLOPS, 60 % of 59,5) | slope of the fits |
| GDN (linear attention, fla/triton) | ~0,11 ms per GDN layer | ~0,31–0,39 ms | NF-Boots fnFL2x16x–x178, fnNV4f*, `ATTN-TIMING-PREFILL`, same GDN dims (16/48 × 128), 8k/16k chunks. At 512 rather more. |
| non-GEMM constant total | 0,58 ms per layer | 1,30 ms (PP1), 1,67 ms (PP2, last stage) | Fit(p=0) minus INT8-GEMM at the lane rate for M=2048; **upper bound** |
| of which norm/activation/quant/residual | ~0,12 ms (bandwidth ~1,5 TB/s) | ~0,28 ms (~180 MB at ~650 GB/s) | computation |
| unexplained remainder | ~0,3 ms | ~0,6 ms | presumably INT8-GEMM at M=512 slower than at M=2048; measurement in window zcx7pv |

**Model sample:** (16 + 2) × max stage at p = 3.75k. INT8 8760 tok/s vs. measured 8905, NVFP4-Marlin 4468 vs. 4246.
The 3080 Marlin rate at M=512 results from the NVFP4 fit as 53,8 TFLOPS (lane value at M=2048: 63/60).

**Physics (extrapolation):**
- Attention on sm_86 already runs at ~60 % of the FP16-MMA peak (FP32 accumulator). The only big lever is INT8-QK after
  Sage type (INT8 238 TOPS).
- GDN is latency-bound at T=512: many small Triton kernels. The lever would be a fused chunk kernel, scope unknown.
- The P layout 42/11/11 places 10 of 16 attention layers on the 5090 (there 4× faster per FLOP). The 3080 stages
  each contribute 3 attention layers: this is the context term 1,08 ms/k.

## 10. Projection P8k and D (benchmark/nvfp4_native/projection.py)

**PROJECTION, not a measurement.** Context-aware model from §9, calibrated on both boots.

| 3080 W4A8 (TOPS at M=512) | 5090 FP4 + FP8 native | 5090 FP4 native, FP8 Marlin |
|---|---|---|
| 100 | Schnitt 49/8/7, **8,2–8,8k tok/s** | 45/10/9, 6,7–7,2k |
| 120 | 48/8/8, **8,2–8,8k** | 45/10/9, 6,8–7,3k |
| 155 | 47/9/8, **8,5–9,1k** | 43/11/10, 7,0–7,5k |

Measured today: NVFP4-Marlin 4246, INT8 8905 tok/s.
- New: the **5090 stage** now ties in with its non-GEMM constant (0,58 ms per layer at 47–49 layers).
# - 10k tok/s would need less "other" on the 5090 or the attention/GDN levers from §9. GEMMs alone are not enough.
- **Open:** The 5090 VRAM for 47–49 P layers. Compared to 42, ~1,6 GB weights are added, plus the P-KV or.
  Mamba state of the additional layers. The planner must refit (P split is flag + measurement).

## 12. Measurement window zcx7pv (25.09., cards 1+2, raw data $FLLIPER_RIG_ROOT/evidence-665-f1/n4b_bench_0925_1239/)

**MEASUREMENT.** µs per call, CUDA graph, weights rotated over >L2. 5090 at 400 W. `apply_nat` contains the
FP4-Aktivierungs-Quantisierung.

| 5090, M=512 | NVFP4 nativ (apply_nat) | INT8 W8A8 (q+mm) | NVFP4 Marlin | BF16 |
|---|---|---|---|---|
| gate_up 34816×5120 | 220,6 (828 TF) | 391 (470 T) | 874 (209 TF) | 970 |
| down 5120×17408 | 119,4 (764 TF) | 192 (500 T) | 415 (220 TF) | 498 |
| M=4096 gate_up | 1575 (927 TF; mm allein 1344 = 1086 TF) | 2739 (535 T) | 7546 (194 TF) | 7714 |

| 5090, M=512, FP8 projections | FP8 native cuBLASLt (`_scaled_mm` + quant) | FP8 Marlin | INT8 q+mm |
|---|---|---|---|
| qkvz 16384×5120 | 260,6 (330 TF) | 417,2 | 218,8 |
| qkv 14336×5120 | 207,6 (362 TF) | 366,4 | 165,0 |
| o 5120×6144 | 107,2 (301 TF) | 161,6 | 77,7 |

The `sgl_kernel` FP8-CUTLASS on sm_120 aborts: „Arch conditional MMA instruction used without targeting appropriate
compute capability", the kernel is not built for sm_120a. flashinfer-b12x requires CUDA 13, on the rig it's nvcc 12.9.

**Decode, kleines M, 5090:**
- gate_up M=1: nativ 96 µs (1135 GB/s), Marlin **64 µs (1565 GB/s)**.
- M=16: 91 gegen 68 µs.
- M=48: 87 gegen 95 µs.
- **Marlin is faster up to M≈32.**

**Rest-Kerne, T=512:**

| Kern | 5090 | 3080 |
|---|---|---|
| GDN-Chunk | 70 µs | 272 µs |
| Attention (SDPA) prefix 4k | 332 µs (155 TF) | 1056 µs (49 TF) |
| Attention Diagonale | 42 µs | 115 µs |
| RMSNorm | 3,8 µs | 15,9 µs |
| silu_mul | 13,5 µs | 79,7 µs |
| Quant int8 (h/i) | 2,8 / 10,1 µs | 12,5 / 44,4 µs |

**Layer sum** (measurement per kernel, sum computed) vs. #PGAP at 8k:
- **5090:** INT8 kernels 1,025 ms against 1,237 ms measured, unexplained 0,21 ms (17 %); GEMM share 0,87 ms = 70 %.
  NVFP4 native + FP8 native: 0,853 + 0,21 = **1,06 ms**. Marlin today 2,01 + 0,21 = 2,22 ms. Native is therefore **2,1×
  faster than today**, but only 1,17× faster than INT8.
# - **3080:** INT8 kernels 3,59 ms measured against 3,83 ms, unexplained 0,24 ms (6 %); GEMM share 2,99 ms = 78 %;
  Non-GEMM measured 0,61 ms per layer.
  - GDN: 0,27 ms × 8/11 Schichten.
  - Attention: 3 layers × (0,97 + 0,11) ms, distributed over 11 layers.
  - Norm und silu: 0,11 ms.

**INT4:**
- 3080: `mma.m16n8k64.s4` 471 TOPS = 2,00× INT8 (235). Nativ, SASS IMMA.16864.S4.S4.
- 5090: s4 is emulated (CALL, ~180 ALU ops + 2× IMMA.16832.S8). Measured 92–101 TOPS, so 0,1× INT8
  (1007–1010 TOPS mma.sync).

**PROJECTION** (projection.py `--window`: kernel times measured, composition, split and W4A8 rate
assumed, plus the measured unexplained remainder per card):

| 3080 W4A8 | 5090 NVFP4 native + FP8 native | 5090 NVFP4 native + FP8 Marlin |
|---|---|---|
| ≤117 TOPS (N4A, synthetic upper limit) | split 47/9/8, P8k **8,9k** (calibrated 7,9–9,1k) | 45/10/9, 7,9k (7,0–8,0k) |
| 150 TOPS | 47/9/8, **9,1k** (8,0–9,3k) | 43/11/10, 8,1k (7,1–8,2k) |

- It binds the 5090 (47 layers at ~1,06 ms each). That's why W4A8 117 → 150 barely helps.
- 5090 VRAM in P at 47 layers: weights 14,5 GiB, Mamba 1,32, graph/reserve 1,2. ~13,5 GiB remain for KV
  (~443k tokens, cell 32 KiB), 262k context fits.
- **D (projection from measured kernels), GEMM share of the 5090 rank per verify round:**
  - M ≤ 16: Marlin 6,3–6,6 ms against native 8,3–9,0 ms, so **+2 ms at bs1**.
  - M = 48: 9,8 gegen 8,5 ms.
  - On the 3080 at M=48, Marlin is compute-bound (47 TF). W4A8 saves ~4–5 ms per round there.
  - Sequence: bs6 under load ~+15 %, bs1 without an FP4-GEMV for small M on the native layout tends toward −10 %.

## 11. Offen

- NVFP4-DFlash2-Draft: goes through the same method, hence the same contract. Shapes not checked.
- Microbench numbers from this run: see report (GPU window after the NF post-acceptance).

## 13. N4C (25.09.): 3080 = Marlin W4A16 on the shared layout (path b)

**Decision.** FlashInfer `mm_bf16_fp4(backend="cute-dsl-native")` (Squash 2f3bc5a, 23.09.) reads the
native layout directly, but is gated on SM120/121 (`@supported_compute_capability([120, 121])`). The dequant is
Inline PTX `cvt.rn.bf16x2.e2m1x2` / `cvt.rn.bf16x2.e4m3x2` (only Blackwell resp. sm_90+). On sm_86 there are no such
Instructions not; that is an architecture limit, not an upgrade risk. Release 0.7.0 (22.09.) does not contain it.
The `cute-dsl` backend in 0.6.14 is sm_100+ (TMA, cluster) and repacks. So path (b).
For the **5090 in decode** cute-dsl-native is on the other hand exactly right (W4A16 native, upstream: down M=1 1,25× against
Marlin). That depends on the FlashInfer upgrade (thread F); F's kernel choice is hooked in (below).

**Dispatch** (`nvfp4_native_mixed.resolve_rank_backend`), the option's default stays OFF:
- sm_12x → `cutlass` (W4A4). For small M strand Fs `nvfp4_sm12x_w4a16.maybe_apply_sm12x_w4a16` (FlashInfer
  cute-dsl-native W4A16 on the same native bytes, `SGLANG_FP4_SM12X_W4A16_MAX_M`, default OFF), ONE call in
  `ModelOptFp4LinearMethod.apply` after the sm_8x branches; `None` → W4A4. alpha = `weight_global_scale`, on each
  bound to native-mixed rank. Needs FlashInfer after 0.7.0 (2f3bc5a) plus CuTe DSL 4.7.1 (F's branch).
# - sm_8x → `marlin_native_inplace` (default) or `w4a8_int8` with `SGLANG_FP4_NATIVE_MIXED_SM8X=w4a8` (N4A seam stays).
- The earlier env `SGLANG_FP4_NATIVE_MIXED_ALLOW_MARLIN` (Marlin with its own layout) is dropped.

**In-place-Umformung** (`nvfp4_marlin_inplace.py`):
- Gleiche Bytezahl: `weight` u8 [N,K/2] ↔ int32 [K/16,2R] je Band; `weight_scale` e4m3 [N,K/16] (128x4) ↔ fp8 [K/16,R].
  Parameter objects, shapes, dtypes and storages stay; swap, join, CUDA graphs and coverage see the native set.
- N bands: R multiple of 128, band ≤ 24 MiB (`SGLANG_FP4_NATIVE_MIXED_BAND_MIB`), K steps ≤ 1 MiB
  (`..._CHUNK_MIB`). Working set per step ≤ band + 6 steps = 30 MiB, measured ≤ 27,3 MiB. NO reserve.
  (16/2 cost +22 % Marlin time at the metal for P.gate_up M=512: Marlin efficiency depends on bandwidth N; 24 MiB gives
  P.gate_up 4 bands of 8704 rows each, +1,5 %.)
- GEMM per band (`apply_fp4_marlin_linear`), outputs concatenated along N (exact, no reduction over N).
- Scales: `nvfp4_marlin_process_scales` is lossless and reversible for E4M3 ≥ 0; negative scales become
  verweigert.
- Global Marlin scale: parameter `weight_global_scale_w4a16` (bf16 [1]) on EACH native-mixed rank (replicated
  value, uniform parameter set). Workspace = local scratch (gets zeroed on wake-up, as today).
- Stamp `nvfp4_content` per parameter object makes every transformation idempotent.
- Hooks (`weight_updater`): sleep side `_weg2_nvfp4_marlin_to_native` BEFORE the seam digest and the first deposit;
  Wake side `_weg2_nvfp4_marlin_after_wake` AFTER the seam digest-after, before every forward. Did the swap hold
  (`CARRIER_EXCHANGE`), the content is considered native, regardless of what the stamp says.
- Log lines: `NVFP4-MARLIN-INPLACE to_native layers=.. bytes=..MiB ms=..` and `... to_marlin ... delivered_native=..`.

**Cost (COMPUTATION, not measured).** Per 3080 D ~2,5 GB (64 × 35 MB MLP chunk + lm_head chunk 238 MB), P 1,35–1,9 GB (8–9 layers of 150 MB each, last stage + lm_head 716 MB) NVFP4; traffic ~8–10× at ~600 GB/s plus
~10k kernel starts: ~40–80 ms per direction and card, both 3080 in parallel, so ~+2–4 % on 3,1–4,0 s flip.
Band concatenation in P-Forward: ~0,14 ms per 3080 layer (gate_up [512,34816] bf16 read+write).

**Projection P8k** (`projection.py --window`, kernels measured, composition computed; 3080 = measured Marlin):

| 3080 | 5090 | cut | P8k (calibrated) | 5090 VRAM P (fixed / KV 262k / free for KV) |
|---|---|---|---|---|
| Marlin W4A16 | NVFP4 native + FP8 Marlin (today) | **50/7/7** | 7,1k (6,3–7,2k) | 17,8 / 8,5 / 12,7 GiB = 391k token |
| Marlin W4A16 | NVFP4 native + FP8 native (sgl-kernel 120a open) | **52/6/6** | 8,2k (7,2–8,3k) | 18,4 / 9,0 / 12,2 GiB = 354k Token |
| W4A8 117 TOPS (for comparison) | + FP8 native | 47/9/8 | 8,9k (7,9–9,1k) | 17,0 / 8,0 / 13,5 GiB |

KV cell computed with 5 draft layers (N4Bs model). Without draft pages on P (`--dflash-produce-on-p off`) it is
smaller, 262k fits then all the more. The difference W4A16 vs W4A8 in P is ~9–10 %, not "barely".

**FP8 share.** 5090 native FP8 awaits the sgl-kernel rebuild `86;120a` (CUTLASS FP8 fails today on sm_120).
Until then FP8 stays on all cards Marlin W8A16 (`--fp8-uniform-marlin`): **OPEN**. If the 5090 becomes FP8-native,
the 3080 presumably needs the same in-place treatment for its FP8-Marlin weights (FP8-Marlin is likely also expected to have a
must be a permutation of equal byte count; NOT checked, separate task).

### 13a. GPU-Mikrotest hcfd7c (25.09., RC8 0f98d61095, venv-fi-next, 3080 = NVML 0, 5090 = NVML 1)

MEASUREMENT. Raw data $FLLIPER_RIG_ROOT/evidence-665-f1/n4c_micro_0925/ (micro_3080.json, micro_5090.json, band_sweep_3080.json,
b24c1_3080.jsonl), Skript benchmark/nvfp4_native/n4c_micro.py.
- Round trip native→Marlin→native byte-identical on all 8 27B shapes, both cards; `gptq_marlin_repack` byte-identical to the
  torch reference (each band); scales full E4M3 range byte-identical.
- Band apply against unsplit: NOT bit-identical as soon as >1 band (Marlin partitions the K reduction by N), deviation
  ≤ 1 bf16-ulp (max 0,0156–0,0625 bei |y| 4–9); 1 Band bitgleich.
- 3080, Band 24 / Schritt 1 (Default): to_marlin / to_native ms — D.gate_up 1,81/2,83, D.down 0,93/1,66, D.lm_head
  14,9/28,3, P.gate_up 6,44/12,2, P.down 3,31/6,20, P.lm_head 45,3/89,0; Spitze ≤ 27,3 MiB. Apply M=512: P.gate_up 3280 µs
  (unzerteilt 3231), P.down 1613 (1655), D.gate_up 794 (810).
- Per 3080 and flip accordingly (computation from the core times): D side to_marlin ~190 ms, to_native ~320 ms; P side (7 layers)
  ~70/130 ms, last stage + lm_head ~115/220 ms. A flip costs ~0,3–0,4 s additionally (+8–12 % on 3,1–4,0 s).
  Lever: fused return-path kernel (to_native is pure torch and twice as expensive as to_marlin).
- 5090, F's hook (cute-dsl-native W4A16) against W4A4, CUDA graph: D.gate_up M=1 24,7 against 53,3 µs, M=8 28,7 against 59,4;
  D.down M=1 12,6 against 32,9, M=8 14,5 against 32,9. Error against fp32-Dequant-Reference: W4A16 0,17 %, W4A4 9,6 %
  (activation FP4). Undivided Marlin on the 5090 for comparison: D.gate_up M=1 18,5 µs, D.down 12,5 µs.

## 14. N4D (25.09.): W4A8 decode GEMV on the native layout (sm_86, small M)

Core `jit_kernel/csrc/gemm/nvfp4_w4a8_decode_sm86.cuh` + `jit_kernel/nvfp4_w4a8_decode.py`. It reads the same
Bytes like N4A (§3), computes the same arithmetic and is bit-identical on the 3080 to N4A (sample lm_head M=1/4/16,
max|Δ| = 0). N4As kernel is cherry-picked into the branch and continues to run for M > 48.

**Upstream checked, all with their own layout, so another transformation on the flip:**
- vLLM Marlin W4A8-INT8 (#24722): Marlin repack, NVFP4 not supported according to PR.
- Humming (sglang #23754 = vllm-project/humming 0.1.4): `transform()` ins Humming-Format.
- QQQ and QServe: g128, own layouts.
- llama.cpp #20644/#21074: NVFP4 as AoS block; mmvq via dp4a, mmq via q8_0_16-mma.

Only the principle is adopted (INT8 block sum per 16 plus block scale).

**Why N4A achieves ~230 GB/s in decode:** per k-tile it fetches 32 B per row via shared memory, so one sector per
Row at 2–8,7 KB row spacing.

**Bauweise:**
- 128-bit loads of the row segments (64 B) directly into the register, L1 no-allocate, L2 evict-first.
- u segments per step, the next step is already underway.
- kw warps split K of a 16-row tile; reduction in shared memory in fixed order, deterministic, no
  Zweitkernel.
- Row layout: lane rows rA and rA+32 share a swizzle granule, ONE 8-byte load fetches both scales.
- Mode diag (M ≤ 4): m16n8k32, columns = the 8 blocks of a segment, B masked block-diagonal. No data swap.
- Mode xpose (M ≤ 48): quad transposition in the register (4 PRMT + 4 SHFL per row), m16n8k16 per block, activation
#   in the segment-permuted layout of the quantizer.
- Configuration per (M, N, K) from the sweep (`n4d_sweep.py`, rules in `config_for`).

**Hook-in:** `nvfp4_w4a8_int8_apply` (N4B seam) routes 0 < M ≤ `SGLANG_W4A8_DECODE_MAX_M` (default 48) to the
decode GEMV, otherwise N4A. The whole thing only runs with `SGLANG_FP4_NATIVE_MIXED_SM8X=w4a8`; the default boot is untouched.

**MEASUREMENT** (3080 = NVML 0, gpuq wgbsqk/sch2gr, 25.09., CUDA graph, weights >48 MB rotated).
Rohdaten `$FLLIPER_RIG_ROOT/evidence-665-f1/n4d_decode_0925/` (q*.json Bench, s1/s2.json Sweep).
- µs per GEMM, in brackets GB/s (weight + scales).
- "new" = GEMM alone in the sweep-best configuration (= rule). The activation quantization costs +2,2–2,5 µs.

| Shape | M=1 Marlin / N4A / neu | M=4 | M=8 | M=16 | M=32 | M=48 |
|---|---|---|---|---|---|---|
| D.gate_up 8192×5120 | 39,1 / 92,4 / 39,8 (592) | 39,2 / 92,6 / 42,0 | 39,5 / 94,3 / 44,2 | 41,0 / 101 / 48,4 | 66,5 / 113 / 67,8 | 96,9 / 111 / 85,9 |
| D.down 5120×4096 | 21,9 / 42,8 / 20,5 (575) | 22,0 / 43,3 / 22,1 | 22,3 / 44,4 / 22,5 | 24,1 / 49,1 / 27,6 | 38,9 / 56,1 / 38,4 | 57,4 / 59,4 / 59,4 |
| P.down 5120×17408 | 77,3 / 232 / 81,9 (612) | 77,6 / 233 / 86,2 | 78,5 / 234 / – | 82,3 / 249 / 105 | 117 / 268 / – | 184 / 261 / 225 |
| D.lm_head 82816×5120 | 350 / 1017 / 348 (686) | 354 / 1021 / 363 | 357 / 1021 / – | 370 / 1010 / 401 | 629 / 1020 / – | 933 / 1059 / 845 |
| P.gate_up 34816×5120 | 154 / 421 / – | 154 / 423 / – | 155 / 434 / 170 | 162 / 449 / – | 248 / 429 / 225 | 342 / 448 / – |

- "–": not swept. Earlier full-path runs with older configurations (q4/q8) are beside it.
- M=512: N4A D.gate_up 701 µs (61 TOPS) against Marlin 849 µs (51 TF); P.gate_up 2749 (66 TOPS) against 3231 (57 TF).
- **Error against the fp32-W4A16 reference** (x_bf16 @ dequant(W)ᵀ): W4A8 (new = N4A) rel. Frobenius 0,85–0,91 %, Marlin
  W4A16 0,25 %. Against the exact W4A8 emulation: 0,165 %, that is the bf16 output rounding.
- **Measurement trap lm_head:** The pure GEMM loop with idle activation scatters 340–1100 µs. The full path
  (quantizer direct before it) is stable at 349–363 µs for M=4–16, so at Marlin level. For lm_head
  hence the full path.
- **Offen:**
  - M=8–16 auf den D-MLP-Shards ist 14–18 % langsamer als Marlin. Ursache: Aktivierungsverkehr aus L2. Je n-Tile
    and segment a warp reads 1 KB activation against 1 KB weight; countermeasures are rw>1 with L1 hits (since the
    stagger per CTA possible) or activation in shared memory.
  - P.down (K=17408) is 6–28 % behind Marlin.
  - The full-path measurement with the rule configurations is still missing (window after acceptance).

## 15. RC9: sm_8x always W4A8, sm_12x always W4A4, main model and draft




- **Auswahl je Rang** (`resolve_rank_backend`, Env `SGLANG_FP4_NATIVE_MIXED_SM8X`):
  - The default for sm_8x is now `w4a8`: N4D decode GEMV for M ≤ 48, above that N4As GEMM.
  - If the kernel is missing, that is a hard, named error. There is no silent fallback to Marlin.
  - `marlin_native_inplace` only still exists with `SGLANG_FP4_NATIVE_MIXED_SM8X=marlin`.
# - **Flip:** A W4A8 rank loads without `prepare_layer`. No layer carries the Marlin flag, so the hooks
  `_weg2_nvfp4_marlin_to_native` and `_after_wake` nothing. Evidence: test `TestW4A8RankHasNoFlipReshape`.
- **Draft (DFlash2-NVFP4-RTNcal):**
  - The config is modelopt NVFP4 g16, so `ModelOptFp4Config`. The linears get the same
    `ModelOptFp4LinearMethod` like the target MLP.
  - The backend is process-wide and is resolved once per scheduler. There is no special draft path.
  - Beleg: `TestNvfp4DraftTakesTheSameBackend`.
- **Planner:** new lane `nvfp4_w4a8`. Record: 3080 W4A8 62,7 TOPS at M=512, measured in window wgbsqk at 230 W.
  The lane only kicks in in native-mixed boots and drops away with `SM8X=marlin`.
- **Image prebuild:** `python -m sglang.jit_kernel.prebuild_nvfp4_w4a8 --arch 8.6` builds both tvm-ffi modules without
  GPU and without libcuda. Checked with masked libcuda.so.1: .so and provenance are then in place.
