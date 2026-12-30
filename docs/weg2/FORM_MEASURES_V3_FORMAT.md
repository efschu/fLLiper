# Form measurement matrix v3: format of the calibration input (mandatory for 27B and Next Flash)

Stand 29.09. (27B-FORM-MESSMATRIX). Code: `python/sglang/srt/weg2/form_measures.py`.
NF converts `nf_decode_matrix.py` to this format (agreement 29.09.); there is no second importer.

## 1. One calibration run = one directory

Per arm (one shape, one boat, D-only per M1 rule):

| File | Content | Required |
|---|---|---|
| `<arm>_ladder.jsonl` | one JSON line per stream and per group (below) | yes |
| `<arm>_server.log` | Server log of the arm; only the round row is read `Decode rank batch … gpu-ms: X (compute C, wait W)` and `Decode batch … accept len: A` | yes (round time) |
| `moe_heat/moe_heat_<group>_tp<r>_*.json` | heat records (`SGLANG_DEBUG_MOE_HEAT`), NF | NF only |

The mapping arm -> (identity, shape of the profile record `FORM_MATRIX_AXES`) is provided by the caller as
`--identity-map` (JSON `{arm: {identity: {...}, form: "<name>"}}`).

## 2. `<arm>_ladder.jsonl`

`role: "stream"` (one row per request):

| Field | Type | Meaning |
|---|---|---|
| `point` | str | `<text>@<depth>`, z.B. `code@32k`; text ∈ code/prose/thinking, depth ein Tiefenpunkt |
| `kind` | str | text (redundant to point; wins when set) |
| `target_tokens` | int | Context depth in tokens (bucketed UPWARD to the depth point) |
| `bs` | int | concurrent requests of the group |
| `temp` | str | `kalt` / `warm` |
| `rep` | int | Repetition (group key with point/bs/temp) |
| `t_send`, `t_end` | float | Unix seconds; the window [min t_send, max t_end] of the group selects the round rows |
| `completion_tokens` | int | generated tokens; < 95 % of the run maximum = EOS short -> group rejected |
| `short` | bool | optional, set by the driver (ignore_eos ladder) |
| `error` | str/null | set -> group rejected |

`role: "group"` (one row per group): `point`, `bs`, `temp`, `rep`, `streams_short` (int; > 0 -> group rejected).

The drivers must send `ignore_eos` (27B `decode_ladder_cw.py` since 29.09.). A group with a short stream does not measure its bs.

## 3. Cell value (what the import writes)

- `round_ms_median`, `n`, `p10`, `p90`: round = slowest rank of the round (what the round waits on).
- `compute_ms[r]`, `wait_ms[r]`: median per rank, only if each round row carries the split (`SGLANG_DEBUG_COLLECTIVE_CLOCK_GRAPH_NODES=1`).
- `accept_len`: median of the `accept len` in the window.
- Below `min_rounds` (5) rounds: `ungemessen` with reason. An empty run never overwrites `gemessen` or `unmoeglich:*`.

## 4. Next-flash misses: ONLY from records, never from log lines

- `misses_per_seat[r]`: source is the heat record (`pool_heat.py`, kind `moe_heat` v1):
  - `not_local` = Lanes to experts that the rank does not own.
  - `steps` = captured steps.
  - `form_measures.heat_misses()` sums per rank and returns `misses_per_step`.
  - **Limit:** The record arises per PHASE (D-sleep), not per cell. It can only be assigned to a cell if the arm measures exactly one cell per phase. Otherwise the field stays empty (= unmeasured).
  - Cell-exact needs a counter snapshot per ladder group: NF instrument (e.g. `flush` on request or a counter state in state.json).
- `miss_cost_ms[card]`: source is expected to be the round decomposition `DECODE-ROUND-COST` (H23) with worker attention.
  - **Today this is only a log line** (`wake_round_census.py`), not a record. That's why the import doesn't read it.
  - What's needed is a record producer: DECODE-ROUND-COST as a JSON record or event in `events.jsonl`, per rank with `gpu_ms/compute_ms/miss_ms`. That's what NF provides.
- Both fields remain empty until then. The planner seed (0,1/0,2 ms) is never recorded as a measurement.

## 5. Compatibility with the occupancy plan (VRAM-VERTRAG-0929)

A form of the record `FORM_MATRIX_AXES` is an occupancy form: the same axes `roles/weights/tokens/moe_ratio/owned_cut/fr_d/scratch_rows/kv_stage/precision/spec/transport`.
The occupancy plan should keep its shape under the same name and the same axes, then the cell of the time table can be directly assigned to the plan shape.
`capacity[form][depth] = max bs` in the record is the slot the occupancy plan provides for the form; cells above it are `unmoeglich:kapazitaet`.
