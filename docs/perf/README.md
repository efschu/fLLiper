# Performance charts

Charts and data behind the performance figures of fLLiper. Everything here was **measured** on the
reference machine (1x RTX 5090 + 2x RTX 3080, PCIe, no P2P), with release-candidate builds, in
September-October 2026. There are no projections. A cell or point that is missing was not measured.

Runs are identified by neutral ids (`run-01` ...) and builds by `build-01` ...; the same ids are used in
the chart footers and in the JSON files.

## Files

| File | Content |
|---|---|
| `perf_data.json` | All numbers of the five table charts: per cell the median `v`, the sample count `n`, the instrument, the profile, the build, and the raw samples per run. |
| `x_curves_data.json` | The curves of the two X-curve charts. |
| `render_perf_tables.py` | Draws the five table SVGs from `perf_data.json` (`python3 render_perf_tables.py [--png]`). Footers are generated from the JSON. |
| `render_x_curves.py` | Draws the two X-curve SVGs from `x_curves_data.json` (`python3 render_x_curves.py [--png]`). |

Both scripts read the JSON next to them, need only the Python standard library (`--png` additionally
needs ImageMagick `convert`), and write the SVGs next to the JSON. The line charts listed below are
shipped as finished SVGs only; they are static figures without a renderer in this directory.

## Charts

**Tables, one per model and format, by context depth** (`qwen38-27b-int8`, `qwen38-27b-nvfp4`,
`qwen38-27b-gguf`, `qwen38-27b-fp8`, `qwen38-flash-next-int4`; `.svg` and `.png`). Columns: prefill on the
P group, prefill on the D group (D-direct), decode tokens/s for batch sizes bs1 to bs6, and the wall time of
a P to D and D to P flip. The small tag in a cell is `<run letters> n<samples>`: the runs the median
comes from (letters are defined in the footer) and the number of samples behind it. Rows are the nearest
depth bin on a log scale.

**X curves** (`x-curve-qwen38-27b-int8-x-curve`, `x-curve-qwen38-flash-next-int4-x-curve`; `.svg` and
`.png`). X is the number of new (uncached) tokens above which flipping to P pays off compared with extending
the prompt on D, plotted over the cached depth, one line per k (k = requests that ride one flip). The flip
price used is the measured D to P plus P to D time. A dashed line marks the ceiling at which X is capped.

**Prefill throughput over context depth**: `prefill-27b-int8-flip`, `prefill-27b-nvfp4-flip`,
`prefill-27b-nvfp4-dual`, `prefill-nf-int4-flip`. GPU compute rate of the P group (new tokens per GPU
millisecond of the slowest pipeline stage per chunk), and where available the D-direct prefill, with and
without concurrent decode on D.

**Decode throughput and round time**: `decode-27b-int8-flip`, `decode-27b-nvfp4-flip`, `decode-nf-int4-flip`
(round time and throughput over depth and batch size), and per text type (code, prose, thinking)
`decode-nf-int4-flip-<type>` (server-log throughput), `decode-client-nf-int4-flip-<type>` (client-side
throughput) and `round-time-nf-int4-flip-<type>` (GPU time of one speculative round). Cold means the first
generation of a text, warm the identical repeat.

**Draft accept length**: `accept-27b-int8-flip` and `accept-nf-int4-flip-<type>`. Mean number of tokens
accepted per speculative round, by batch size, cache state and depth.

## Measurement method

* **Prefill P / Prefill D and Decode are GPU compute rates**: tokens/s computed from the logged GPU time per
  chunk or per decode round of the slowest stage or rank, times the speculative accept length for decode.
  They exclude pipeline fill, host gaps and queueing, so the rates a client sees are lower.
* **Client rates** are completion tokens over the span the client observed (charts named `decode-client-*`).
  They include ramp-up, flips and seats that finish early, and are lower than the GPU rate of the same
  cell (median ratio about 0.75 in the measured cells, see the chart footers).
* **Prefill tokens/s** at the front is prompt tokens / (time to first token minus flip time); the flip that
  brought the KV cache back to D is given separately. A flip is never folded into a throughput figure.
* **Flip times** are wall times at the front in seconds, keyed by the largest P prompt of the epoch. The
  first flip of each direction in a run is a one-off cold cost and is listed in the footer, not in the rows.
* **Decode tokens/s** are summed over the batch. They scatter by about 3 to 10 % between runs of the same
  probe, because decode over the barlink transport is not bitwise deterministic and the speculative
  acceptance rate varies.
* Each cell is the **median** of its samples; `n` is the sample count. Samples are pooled only within one
  build and profile, and a newer run replaces a cell only when instrument and profile match.
* Reference machine: RTX 5090 at 400 W, 2x RTX 3080 at 230 W, container, barlink transport.
