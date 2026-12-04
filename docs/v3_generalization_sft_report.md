# V3 route generalization and SFT ablation

## Summary across scene and training seeds

The source pilot and formal batch through the last paired receipt ran for 3.03 hours. Across 1,152 runs the lowest independent clearance was 53.19 mm. The cohort had 0 collisions and 0 protection-triggered stops.

| Method | Unseen A/B/C finish | A/B/C capped IQM (s) | Original D finish | D capped IQM (s) |
| --- | ---: | ---: | ---: | ---: |
| Arm-1 | 214/216 | 25.333 | 35/72 | 103.656 |
| Arm-2 | 216/216 | 24.313 | 33/72 | 111.855 |
| Arm-3 | 216/216 | 24.912 | 34/72 | 107.584 |
| B2 | 71/72 | 26.114 | 12/24 | 99.412 |
| B3 | 72/72 | 28.719 | 12/24 | 100.047 |
| B4 | 72/72 | 49.623 | 12/24 | 100.065 |

Paired changes on unseen A/B/C with 95% intervals

- Arm-2 vs Arm-1 changed the finish rate by +0.93 percentage points [+0.00, +2.78] and capped IQM by -1.02 s [-2.07, +0.00].
- Arm-3 vs Arm-2 changed the finish rate by +0.00 percentage points [+0.00, +0.00] and capped IQM by +0.60 s [+0.00, +2.76].

![V3 source sample-efficiency curves](../artifacts/v3-generalization/sample-efficiency.png)

The SFT arm had the lowest point-estimate capped IQM on A/B/C. Its paired interval reaches zero.
The auxiliary head left the observed A/B/C completion rate unchanged and increased the
point-estimate capped IQM relative to Arm-2. On topology D, all three learned arms finished
fewer than half of their attempts. The three frozen rule baselines each finished half.
D compatibility preserves the original protocol and safety outcomes. The measured time
and completion results still favor the frozen D baselines.

The Arm-3 U-turn representative completed its main path in Mode 1. The S-bend and
parking representatives include confirmed mode changes, including the terminal approach.
The logged slip, clearance, and curvature provide context for these decisions. This
cohort does not establish a causal slip-triggered switch.

The curve's x-axis includes charged expert sampling and critic warmup. Dotted markers denote difficulty changes shared by the three arms for that seed. Comparisons in this section keep the paired scenario seeds and training initializations together when resampling.

Physical attempts: 1152. Registered fit seeds: 31001, 31002, 31003.
Safety gate: PASS.
Measured source-pilot forecast: 6.23 hours.

A/B/C use painted, surveyed fiducials observed through a delayed and quantized 10 Hz pose transducer. Topology D uses the V2 sensor broker and independent wing examiner.

| Topology | Condition | Method | Complete | Capped IQM (s) | Min gap (mm) | Stops | Contacts |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| A | nominal | Arm-1 | 18/18 | 29.306 | 58.15 | 0 | 0 |
| A | nominal | Arm-2 | 18/18 | 25.407 | 89.65 | 0 | 0 |
| A | nominal | Arm-3 | 18/18 | 26.618 | 89.65 | 0 | 0 |
| A | nominal | B2 | 6/6 | 31.617 | 58.15 | 0 | 0 |
| A | nominal | B3 | 6/6 | 32.423 | 75.62 | 0 | 0 |
| A | nominal | B4 | 6/6 | 61.720 | 62.58 | 0 | 0 |
| A | friction | Arm-1 | 18/18 | 28.714 | 58.53 | 0 | 0 |
| A | friction | Arm-2 | 18/18 | 25.407 | 89.40 | 0 | 0 |
| A | friction | Arm-3 | 18/18 | 26.323 | 89.40 | 0 | 0 |
| A | friction | B2 | 6/6 | 30.950 | 58.53 | 0 | 0 |
| A | friction | B3 | 6/6 | 32.520 | 75.88 | 0 | 0 |
| A | friction | B4 | 6/6 | 63.500 | 64.04 | 0 | 0 |
| A | steer | Arm-1 | 18/18 | 28.832 | 58.63 | 0 | 0 |
| A | steer | Arm-2 | 18/18 | 25.360 | 89.65 | 0 | 0 |
| A | steer | Arm-3 | 18/18 | 26.308 | 89.65 | 0 | 0 |
| A | steer | B2 | 6/6 | 31.200 | 58.63 | 0 | 0 |
| A | steer | B3 | 6/6 | 31.950 | 71.74 | 0 | 0 |
| A | steer | B4 | 6/6 | 67.850 | 64.44 | 0 | 0 |
| A | extreme | Arm-1 | 16/18 | 28.351 | 53.19 | 0 | 0 |
| A | extreme | Arm-2 | 18/18 | 24.510 | 93.38 | 0 | 0 |
| A | extreme | Arm-3 | 18/18 | 25.424 | 85.56 | 0 | 0 |
| A | extreme | B2 | 5/6 | 33.147 | 53.19 | 0 | 0 |
| A | extreme | B3 | 6/6 | 30.953 | 71.12 | 0 | 0 |
| A | extreme | B4 | 6/6 | 65.927 | 74.06 | 0 | 0 |
| B | nominal | Arm-1 | 18/18 | 20.127 | 147.65 | 0 | 0 |
| B | nominal | Arm-2 | 18/18 | 20.887 | 194.84 | 0 | 0 |
| B | nominal | Arm-3 | 18/18 | 21.061 | 154.22 | 0 | 0 |
| B | nominal | B2 | 6/6 | 19.700 | 147.65 | 0 | 0 |
| B | nominal | B3 | 6/6 | 24.197 | 153.72 | 0 | 0 |
| B | nominal | B4 | 6/6 | 45.500 | 115.79 | 0 | 0 |
| B | friction | Arm-1 | 18/18 | 20.038 | 147.25 | 0 | 0 |
| B | friction | Arm-2 | 18/18 | 20.773 | 194.74 | 0 | 0 |
| B | friction | Arm-3 | 18/18 | 20.900 | 154.25 | 0 | 0 |
| B | friction | B2 | 6/6 | 19.703 | 147.25 | 0 | 0 |
| B | friction | B3 | 6/6 | 26.787 | 153.15 | 0 | 0 |
| B | friction | B4 | 6/6 | 43.663 | 126.42 | 0 | 0 |
| B | steer | Arm-1 | 18/18 | 19.962 | 147.13 | 0 | 0 |
| B | steer | Arm-2 | 18/18 | 20.820 | 194.84 | 0 | 0 |
| B | steer | Arm-3 | 18/18 | 20.989 | 154.24 | 0 | 0 |
| B | steer | B2 | 6/6 | 19.477 | 147.13 | 0 | 0 |
| B | steer | B3 | 6/6 | 24.647 | 152.94 | 0 | 0 |
| B | steer | B4 | 6/6 | 50.527 | 86.44 | 0 | 0 |
| B | extreme | Arm-1 | 18/18 | 19.452 | 141.02 | 0 | 0 |
| B | extreme | Arm-2 | 18/18 | 20.943 | 206.53 | 0 | 0 |
| B | extreme | Arm-3 | 18/18 | 20.988 | 146.51 | 0 | 0 |
| B | extreme | B2 | 6/6 | 19.090 | 141.02 | 0 | 0 |
| B | extreme | B3 | 6/6 | 22.967 | 164.32 | 0 | 0 |
| B | extreme | B4 | 6/6 | 41.660 | 116.01 | 0 | 0 |
| C | nominal | Arm-1 | 18/18 | 27.302 | 90.49 | 0 | 0 |
| C | nominal | Arm-2 | 18/18 | 26.077 | 90.49 | 0 | 0 |
| C | nominal | Arm-3 | 18/18 | 27.021 | 90.49 | 0 | 0 |
| C | nominal | B2 | 6/6 | 27.743 | 90.63 | 0 | 0 |
| C | nominal | B3 | 6/6 | 29.080 | 90.07 | 0 | 0 |
| C | nominal | B4 | 6/6 | 47.983 | 77.95 | 0 | 0 |
| C | friction | Arm-1 | 18/18 | 27.209 | 90.49 | 0 | 0 |
| C | friction | Arm-2 | 18/18 | 26.203 | 90.49 | 0 | 0 |
| C | friction | Arm-3 | 18/18 | 27.162 | 90.49 | 0 | 0 |
| C | friction | B2 | 6/6 | 27.533 | 90.55 | 0 | 0 |
| C | friction | B3 | 6/6 | 28.363 | 89.49 | 0 | 0 |
| C | friction | B4 | 6/6 | 43.190 | 77.83 | 0 | 0 |
| C | steer | Arm-1 | 18/18 | 27.038 | 90.49 | 0 | 0 |
| C | steer | Arm-2 | 18/18 | 26.047 | 90.49 | 0 | 0 |
| C | steer | Arm-3 | 18/18 | 26.981 | 90.49 | 0 | 0 |
| C | steer | B2 | 6/6 | 27.560 | 90.63 | 0 | 0 |
| C | steer | B3 | 6/6 | 28.660 | 89.81 | 0 | 0 |
| C | steer | B4 | 6/6 | 49.450 | 78.38 | 0 | 0 |
| C | extreme | Arm-1 | 18/18 | 26.312 | 90.65 | 0 | 0 |
| C | extreme | Arm-2 | 18/18 | 25.587 | 90.88 | 0 | 0 |
| C | extreme | Arm-3 | 18/18 | 26.299 | 90.65 | 0 | 0 |
| C | extreme | B2 | 6/6 | 26.630 | 90.65 | 0 | 0 |
| C | extreme | B3 | 6/6 | 27.950 | 89.70 | 0 | 0 |
| C | extreme | B4 | 6/6 | 42.430 | 81.19 | 0 | 0 |
| D | nominal | Arm-1 | 17/18 | 56.536 | 59.58 | 0 | 0 |
| D | nominal | Arm-2 | 15/18 | 57.923 | 59.58 | 0 | 0 |
| D | nominal | Arm-3 | 16/18 | 54.553 | 59.58 | 0 | 0 |
| D | nominal | B2 | 6/6 | 56.400 | 66.24 | 0 | 0 |
| D | nominal | B3 | 6/6 | 56.460 | 59.58 | 0 | 0 |
| D | nominal | B4 | 6/6 | 56.127 | 74.02 | 0 | 0 |
| D | friction | Arm-1 | 0/18 | 135.000 | 148.65 | 0 | 0 |
| D | friction | Arm-2 | 0/18 | 135.000 | 156.36 | 0 | 0 |
| D | friction | Arm-3 | 0/18 | 135.000 | 156.36 | 0 | 0 |
| D | friction | B2 | 0/6 | 135.000 | 148.65 | 0 | 0 |
| D | friction | B3 | 0/6 | 135.000 | 156.36 | 0 | 0 |
| D | friction | B4 | 0/6 | 135.000 | 140.88 | 0 | 0 |
| D | steer | Arm-1 | 18/18 | 59.940 | 65.19 | 0 | 0 |
| D | steer | Arm-2 | 18/18 | 59.210 | 65.19 | 0 | 0 |
| D | steer | Arm-3 | 18/18 | 54.543 | 65.19 | 0 | 0 |
| D | steer | B2 | 6/6 | 61.240 | 90.34 | 0 | 0 |
| D | steer | B3 | 6/6 | 61.253 | 65.19 | 0 | 0 |
| D | steer | B4 | 6/6 | 64.140 | 90.34 | 0 | 0 |
| D | extreme | Arm-1 | 0/18 | 135.000 | 139.95 | 0 | 0 |
| D | extreme | Arm-2 | 0/18 | 135.000 | 139.91 | 0 | 0 |
| D | extreme | Arm-3 | 0/18 | 135.000 | 139.95 | 0 | 0 |
| D | extreme | B2 | 0/6 | 135.000 | 141.96 | 0 | 0 |
| D | extreme | B3 | 0/6 | 135.000 | 139.95 | 0 | 0 |
| D | extreme | B4 | 0/6 | 135.000 | 141.96 | 0 | 0 |

Paired 95% intervals and training curves are in the accompanying evidence tables.
Registered representative traces: A, B, C.
Negative time differences mean that the newer arm uses less capped time.
Representative choices and confirmed modes are separate fields. A protection-triggered change is identified using the examiner outcome and handover phase.

## Confirmed mode switches

- Topology A: 2 confirmed mode changes, 0 during ordinary tracking.
- Topology B: 1 confirmed mode changes, 0 during ordinary tracking.
- Topology C: 2 confirmed mode changes, 0 during ordinary tracking.

## Verification

V2 regression 82/82, V3 tests 8/8, released SDK SHA-256 40/40. The full V2 run verified source commit `aeea3bd84c181a6195a0b55330337d696ed3b8e4`. The evidence directory includes the test receipt digests.

The packaged artifact commit `51b60d2641a6d4a10731ac0caeb4d9490d8d17bf` independently passed V2 82/82, V3 8/8, the original route gate, and all 40 released SDK hashes. The files in `artifacts/v3-generalization` preserve the frozen archive tree.
