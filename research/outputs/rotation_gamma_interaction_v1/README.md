# Rotation × gamma score interaction: fixed development screen

This adaptive hypothesis asks whether a non-additive response across the already encoded 4×3 rotation/gamma views carries information beyond the mean and the separate rotation and brightness effects. It reuses sealed image scores only; no new model, image, mask or GPU work. Sixteen SHA-selected normal calibration images fit robust score scales and the remaining sixteen set each arm's threshold; original full-32 calibration is a separate strong baseline.

| Closest evidence | Existing idea | Narrow difference under test |
|---|---|---|
| [TTA-AD](https://arxiv.org/abs/2206.02345) | Augmented-prediction consistency for OOD detection | Double-centered interaction of two explicitly crossed transformations, with normal-only scaling and separate one-factor dispersion controls |
| [M2AD](https://www.sciencedirect.com/science/article/pii/S003132032600631X) | Physical viewpoint and illumination interplay | Digital gamma and quarter-turns applied to one image, not a physical relighting benchmark |
| [Our conditional residual fusion](../conditional_score_residual_v1/README.md) | Normal-fit score fusion of two heads; fixed version failed | Factorial interaction among twelve views from one detector rather than two head scores |

The fixed control circularly permutes brightness labels independently by rotation while preserving each row's view-score distribution. It can itself generate interaction from a purely additive brightness effect; it is a diagnostic control, not a randomization proof. The fixed screen also compares rotation-only, full-32 normal calibration, twelve-view averaging, each one-factor dispersion, simple maximum and interaction alone. This is a narrow exploratory idea with unproven novelty, no physical-light-angle, localization or independent-confirmation claim.

## Attempt 01: INTERACTION_SCREEN_CRITERIA_NOT_MET

The fixed CPU-only screen scored 672 matrices and 6,720 arm rows from the previously sealed views in 0.42 s; it decoded no images and used zero new encoder forwards or training. The original view-generation cost was 3,064 forwards and remains part of this comparison. All normal scale fits were above the preset floor.

| Arm | FP / 48 | FN / 48 | Macro image AUROC | Macro image AP |
|---|---:|---:|---:|---:|
| Rotation, 16 calibration normals | 3.67 | 13.00 | 0.92361 | 0.92405 |
| Rotation, original 32 calibration normals | 3.00 | 13.67 | 0.92361 | 0.92405 |
| Twelve-view simple mean, 16 calibration normals | 3.67 | 13.00 | 0.92650 | 0.92570 |
| **Rotation plus fixed interaction** | **3.67** | **15.67** | **0.90278** | **0.90882** |
| Shuffled interaction control | 4.33 | 13.33 | 0.90683 | 0.91568 |
| Simple maximum | 3.00 | 15.00 | 0.89873 | 0.90744 |
| Interaction alone | 2.67 | 42.00 | 0.60127 | 0.63470 |

The candidate increased FN by 2.67/48 relative to the matched rotation baseline, missed the frozen improvement over the relation-shuffle control, and reduced image AUROC and AP. Seven of thirteen fixed gates failed; only one of four classes had lower total FN over the three shared-query seeds. Stop this fixed version without changing the weight or threshold. The rotation-dispersion control had 12.00 FN and 4.33 FP, but its AUROC was lower than rotation; this post-observation result is not an automatically qualified candidate.

All twelve original 32-normal rotation metrics replayed exactly. Independent reconstruction checked 8,064 saved views, 672 interaction matrices, 12 normal-fit groups, 6,720 scores, 120 metric groups and 13 gates, with zero reported numerical difference. Seven copied result files matched remote SHA-256. The reconstruction uses the same NumPy/sklearn libraries and prior view scores; it does not re-encode images, redo nearest-neighbor searches or verify labels. This is adaptive development evidence on the same historically exposed cohort, not physical relighting, localization, novelty or independent confirmation.
