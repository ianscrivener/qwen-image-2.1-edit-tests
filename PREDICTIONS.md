# Predictions (written 2026-12-20, before any run)

Guesses, not findings. Confidence in brackets. If they turn out wrong, that is the interesting result.

## Pose

- `ctrl` beats `ref` on structure score by a wide margin. [medium-high]
- `ref` with a bare prompt often ignores the skeleton or paints it into the image (leakage). [medium]
- `ref_instr` closes part of the gap on single-person cases, but the two-person case stays clearly worse than `ctrl`. [medium]
- `ctrl` costs a little prompt adherence on style-heavy prompts such as the oil painting. [low-medium]

## Other pathways (provisional, to revisit before running them)

- Scribble: close to a tie on simple scenes; `ctrl` pulls ahead on dense scribbles. [low]
- Depth: `ctrl` wins; a reference-only model is unlikely to read a depth map as depth. [low-medium]
- Grayscale: near tie, since edit models already colourise well. [medium]
- Canny / HED / Lineart / MLSD: `ctrl` wins on edge fidelity; `ref` redraws lines loosely. [low]

## What would change the plan

- If `ref_instr` roughly matches `ctrl` on pose, a ControlNet port is hard to justify for pose.
- If `ctrl` clearly hurts prompt adherence, the trade-off needs its own writeup.
