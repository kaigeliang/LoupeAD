# Rotation × gamma score interaction: fixed development screen

This adaptive hypothesis asks whether a non-additive response across the already encoded 4×3 rotation/gamma views carries information beyond the mean and the separate rotation and brightness effects. It reuses sealed image scores only; no new model, image, mask or GPU work. Sixteen SHA-selected normal calibration images fit robust score scales and the remaining sixteen set each arm's threshold; original full-32 calibration is a separate strong baseline.

| Closest evidence | Existing idea | Narrow difference under test |
|---|---|---|
| [TTA-AD](https://arxiv.org/abs/2206.02345) | Augmented-prediction consistency for OOD detection | Double-centered interaction of two explicitly crossed transformations, with normal-only scaling and separate one-factor dispersion controls |
| [M2AD](https://www.sciencedirect.com/science/article/pii/S003132032600631X) | Physical viewpoint and illumination interplay | Digital gamma and quarter-turns applied to one image, not a physical relighting benchmark |
| [Our conditional residual fusion](../conditional_score_residual_v1/README.md) | Normal-fit score fusion of two heads; fixed version failed | Factorial interaction among twelve views from one detector rather than two head scores |

The fixed control circularly permutes brightness labels independently by rotation while preserving each row's view-score distribution. It can itself generate interaction from a purely additive brightness effect; it is a diagnostic control, not a randomization proof. The fixed screen also compares rotation-only, full-32 normal calibration, twelve-view averaging, each one-factor dispersion, simple maximum and interaction alone. This is a narrow exploratory idea with unproven novelty, no physical-light-angle, localization or independent-confirmation claim.
