# Anchor-conditioned directed feature residual: fixed development screen

The proposed increment keeps the original nearest-center anchor and compares the query and matched reference's four directed neighbor-minus-center feature differences. The result adds a fixed 0.25-weight relation residual to the unchanged center distance, with no training and no extra encoder forwards. A same-size half-grid-shuffled reference-edge control breaks anchor/edge association; standalone relation, local-mean and four-query-view TTA are further controls. The fixed gate protects both FP and FN against all controls and requires nondecreasing macro AUROC and coarse grid AP.

| Nearest prior | Existing operation | Distinction under test |
|---|---|---|
| [PNI paper](https://arxiv.org/abs/2211.12634) / [official implementation](https://github.com/wogur110/PNI_anomaly_detection) | Position and neighborhood distributions, with optional learned refinement | Same already chosen center-only DINO reference anchor, directed feature differences, no learned model or absolute registration |
| [N-pad](https://arxiv.org/abs/2210.08768) | Includes neighboring pixel features in normal distribution modeling | Conditional comparison at center-retrieved reference, not distribution modeling of concatenated neighborhoods |
| Our [previous neighbor-pair screen](../neighborhood_pair_screen_v1/README.md) | Joint nearest-neighbor search over center and pooled neighborhood; failed fixed gate | Keep baseline center correspondence unchanged and test oriented neighbor-minus-center residuals against a broken-association control |

This is an exploratory development increment, not a validated novelty claim. Directional differences may be unstable under rotation, pooled query embeddings may encode global context, and selecting the nearest center may yield ambiguous anchors. The frozen protocol states all budgets, controls and gates. Previously exposed VisA images are development only; confirmatory data are not used for selection.
