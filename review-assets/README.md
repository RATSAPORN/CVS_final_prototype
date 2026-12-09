# Before / After: comments 1–4

All images, inputs and result records on this page are committed files. No running app,
private cache, local filesystem path or original benchmark video is needed to view them.

**Scope:** controlled synthetic detections and a supplied numeric test answer, not detector
or VLM accuracy. Before results were executed against upstream commit
[`786681d`](https://github.com/kan15051/CVS_final_prototype/commit/786681d5d42d9c1ddc49ba9157b08222f3f2d8aa).
After results use this PR's product code with identical boxes/questions/priors. Screenshots
render the actual corresponding app revision; the review fixture supplies the inputs and
answer instead of invoking a detector/VLM. Displayed `0.00 s` is a fixture value, not a latency measurement.

Inputs: [cases.json](cases.json). Recorded results: [before](before-results.json), [after](after-results.json).
The regression tests are self-contained and run using the command in the main README.

| Comment / controlled case | Before | After | Interpretation |
|---|---|---|---|
| 1: visible calculation | 400 cm with no structured measurement evidence | 400 cm with source/annotated frames, selected boxes and `80 px × 0.05 m/px = 4 m` | Auditability improved; no accuracy change claimed. |
| 2: clipped reference | 3.6 m using the clipped reference | 1.8 m using the interior full reference | Hand-derived controlled value: 1.8 m. |
| 2: separate instances | 3 m diagnostic fallback | 4 m measured between distinct instances | Hand-derived controlled value: 4 m. The old fallback was not a measurement. |
| 2: different radial depths | 4 m | 3.831305 m | Hand-derived projection: `4 / sqrt(1.09) = 3.831305 m`. This is the executed old solver result, not a hypothetical flat-scale baseline. |
| 3: equivalent units | Model 0.099 m, GT displayed as 9.9, MRA 0 | GT displayed as 9.9 cm, MRA 1 after conversion | 0.099 m equals 9.9 cm; the visible caption explains MRA. |
| 4: empty prior | 0.94 m diagnostic fallback displayed as the answer | 1.7 m explicitly labeled Estimated answer | Uses the unverified 1.7 m person-height assumption; no real GT is provided. |
| 4: repeated preparation | 2 preparations, 2 generations | 1 preparation, 2 generations | Controlled backend contract; no GPU/VLM latency improvement is claimed. |

## Comment 1 — visible evidence

| Before | After |
|---|---|
| ![Original result without measurement evidence](comment1-before.png) | ![Result with equation and explicit depth assumption](comment1-after.png) |

The actual product rendering of the selected boxes:

| Original controlled input | Annotated with selected boxes |
|---|---|
| ![Original synthetic scene](comment1-input.png) | ![Measured target and reference boxes](comment1-annotated.png) |

[Recorded measurement](comment1-evidence.json). Related checks: [test_evidence.py](../tests/test_evidence.py),
[test_evidence_ui.py](../tests/test_evidence_ui.py), [test_frame_geometry.py](../tests/test_frame_geometry.py).

## Comment 2 — reliable reference and depth

| Before | After |
|---|---|
| ![Old clipped-reference result 3.6 m](comment2-before.png) | ![New full-reference result 1.8 m](comment2-after.png) |

![Selected full reference and rejected edge candidate](clipped-reference-annotated.png)

Recorded measurements: [clipped reference](clipped-reference-evidence.json),
[paired instances](paired-instances-evidence.json), [separate depths](separate-depths-evidence.json).
Related checks: [test_reliable_calibration.py](../tests/test_reliable_calibration.py) and
[test_comparison.py](../tests/test_comparison.py). Temporal tests verify supported intervals,
gap rejection and motion calibration; the unavailable original sign clip is not benchmarked.

## Comment 3 — MRA and unit safety

| Before | After |
|---|---|
| ![Unitless GT and incorrect MRA for equivalent units](comment3-before.png) | ![GT unit, converted comparison and visible MRA description](comment3-after.png) |

Related checks: [test_evaluation.py](../tests/test_evaluation.py) and
[test_evaluation_ui.py](../tests/test_evaluation_ui.py), including preservation of the GT's
original unit when the editable question changes.

## Comment 4 — explanation and assumed automatic reference

| Before | After |
|---|---|
| ![Empty-prior fallback displayed as an answer](comment4-before.png) | ![Explicitly assumed estimate with explanation](comment4-after.png) |

![Boxes used for the assumed automatic reference](comment4-annotated.png)

[Recorded automatic-reference evidence](comment4-evidence.json). The shape gate does not
verify actual height/pose or object identity. No metric depth map is inferred. Missing or
ambiguous references remain unavailable, and a measured prior takes precedence.

Preparation contract records: [before](preparation-before.json), [after](preparation-after.json).
These execute two requests with a controlled backend: both generations still run, while
prepared frames can be reused. They are not timing measurements. Related checks:
[test_automatic_reference.py](../tests/test_automatic_reference.py),
[test_result_explanation.py](../tests/test_result_explanation.py),
[test_prepared_cache.py](../tests/test_prepared_cache.py),
[test_qp_preparation.py](../tests/test_qp_preparation.py).

## Validation boundary

Original wood/sign clips and real QP weights are not available for this validation. These
results do not demonstrate improved benchmark accuracy against GT 9.9 cm or 4.77 m, and
GPU inference latency has not been measured. The CUDA detector and worker are unchanged.
