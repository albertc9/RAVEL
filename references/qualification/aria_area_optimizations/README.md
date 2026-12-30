# Area optimization qualification

Implementation: `07304ea` (digit sharing), `8979dc3` (packed Dense products, finished values, interleaved engines)
and `e51edc7` (engine for short Dense inputs) on `devel`. The `area2_*` projects were made at `e51edc7`. No release or publication was performed. All vendor runs use Vitis HLS/Vivado 2023.2, KU5P
`xcku5p-ffvb676-2-e`, 5 ns, external P8/D4, `TargetII` 90, ordinary automatic selection, one core.

This work belongs to Aria 1.9.0. The manifests of these projects record Aria 1.8.2 with schema 10, the identity of
`devel` when they were made; Aria 1.8.2 itself (`429f8aa`) does not contain it. Aria 1.9.0 generates the same firmware
files for `area2_m17_t90` and `area2_n01_t90`.

## Routed cores

HLS supplies II and latency. Resources and WNS are routed out-of-context results. Capacities are 216,960 LUT,
433,920 FF, 1,824 DSP and 480 BRAM tiles.

| Project | Model | Predicted | HLS II | Latency | LUT | FF | DSP | BRAM tiles | Routed WNS |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `final4_m17_t90` (Aria 1.8.0 record) | Package model 17, before | 70 | 68 | 81 | 53,027 (24.44%) | 35,677 (8.22%) | 275 (15.08%) | 40 | +0.297 ns |
| `area2_m17_t90` | Package model 17 | 70 | 68 | 77 | 34,057 (15.70%) | 30,228 (6.97%) | 275 (15.08%) | 40 | +0.351 ns |
| `cmp_narrow_dsp` | Narrow model of 2026-11-30, before (`70b0b2f`) | 80 | 68 | 81 | 51,496 (23.74%) | 33,235 (7.66%) | 128 (7.02%) | 15 | +0.281 ns |
| `area2_n01_t90` | Narrow model of 2026-11-30 | 70 | 68 | 77 | 28,963 (13.35%) | 24,764 (5.71%) | 148 (8.11%) | 22 | +0.496 ns |

The LUT fall by 35.8% (model 17) and 43.8% (narrow model) of the earlier core. Every project passed C verification
at all owned boundaries with the 1,000 supplied windows, RTL CoSim and the RTL protocol test. `final.json` records
manifest, source-closure and file hashes, the selected stages and the predictions of the commit that made the project.

LUT by stage, from `utilization_hierarchical.rpt`:

| Stage | Model 17 before | Model 17 | Narrow model |
|---|---:|---:|---:|
| First stage | 15,150 | 12,077 | 12,553 |
| Depthwise convolution | 9,664 | 5,738 | 6,437 |
| 1x1 convolution | 9,357 | 7,650 | 4,489 |
| Dense 32 | 9,695 | 3,738 | 2,550 |
| Stream buffers | 6,563 | 4,081 | 2,053 |

## Multipliers of the packed Dense engine

`dense_binding.json` holds the planned and built multipliers of 119 operand combinations, from HLS synthesis only
(16 input lanes, 8 outputs per step). HLS moves some multipliers with inputs of up to four bits to logic against
their binding. They are built when the input is unsigned, two products are added in one function of their own, and
the input and stored weight widths add up to six or more. Inputs of five or more bits were built in every case. The
planner offers a packing only where this rule holds, and the qualification record compares planned and built
multipliers of every project.

## Resource estimate, version 2

The estimate must cover the routed core because it enforces resource limits. Version 1 predicted 29,342 LUT for
the final model 17 core, below the routed 34,057. Version 2 counts one LUT per adder bit (0.7 before), the input selection of
reused engines, and the weight memories of the Dense stage.

| Project | Predicted LUT | Routed LUT | Predicted 18-Kib blocks | Routed 18-Kib blocks |
|---|---:|---:|---:|---:|
| `area2_m17_t90` | 39,396 | 34,057 | 128 | 80 |
| `area2_n01_t90` | 37,070 | 28,963 | 72 | 44 |

The table gives the current estimate; `final.json` keeps 37,838 LUT for `area2_n01_t90`, from the commit that made it.
The recalibrated planner selects the same stages for both models and generates the same firmware files.
