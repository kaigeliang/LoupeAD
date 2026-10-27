# Nearest-reference source consistency across query rotations

The fixed candidate uses four inverse-aligned query rotations and the unchanged K4 reference bank. At each query patch it measures whether the nearest reference **file** is consistent across views, then multiplies the original patch distance by one plus the source-discordance fraction. A fixed spatially misaligned source control preserves each view's source-ID marginal while disrupting per-position cross-view association. Controls include original K4, simple aligned-map averaging, four-view score averaging, and discordance alone. This is not a calibrated identity of physical objects.

| Closest evidence | Existing operation | Narrow distinction to test |
|---|---|---|
| [VisionAD](https://arxiv.org/abs/2504.11895), [official code](https://github.com/Qiqigeww/VisionAD) | Support and query augmentation plus patch retrieval | Use nearest **source identity consistency** across aligned query views rather than score averaging alone |
| [SCoNE](https://ojs.aaai.org/index.php/AAAI/article/view/38643) | Cross-view consistent neighborhoods for multi-view anomaly detection | Measure K4 reference-file identity at each image patch under generated rotations; same conceptual family, novelty unproven |
| Our [source consensus screen](../source_consensus_screen_v1/README.md) | Median per-reference distances within a single query view; failed | Compare each query patch's nearest-reference file **across** four query views; old failure is not reinterpreted |

No learned weights or anomaly training labels are used. This fixed development screen is adaptive to extensive prior work on the same data and cannot establish independent confirmation, full localization or novelty.
