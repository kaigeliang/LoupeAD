# Query–reference–query mutuality shortfall: fixed development screen

For each query patch, the fixed candidate keeps the original nearest normal reference token, then checks how much closer that same reference token is to its closest patch in the current query foreground. The nonnegative reverse-competition gap is added to the original distance. A half-grid shifted gap tests spatial association; a binary mutuality alternative and gap alone test simpler formulations. Four-view rotation TTA and original K4 are strong baselines. This is a transductive query-image operation; it never updates the reference bank or uses anomaly labels for training.

| Closest work | Existing operation | Narrow distinction and falsification |
|---|---|---|
| [FUN-AD](https://openaccess.thecvf.com/content/WACV2025/html/Im_FUN-AD_Fully_Unsupervised_Learning_for_Anomaly_Detection_with_Noisy_Training_WACV_2025_paper.html), [official code](https://github.com/HY-Vision-Lab/FUNAD) | Mutual nearest neighbors guide a learned smoothness loss and pseudo-label training | Direct fixed query-reference-query competition score with no training; must beat shifted and binary controls |
| Positive-unlabeled few-shot [cycle consistency](https://www.sciencedirect.com/science/article/pii/S0957417424017573) | Cycle-consistent normal/unlabeled feature selection for training | Reverse competition conditional on the original inference anchor; no learned classifier or unlabeled training pool |
| Our [self-match](../selfmatch_screen_v1/README.md) / [reverse coverage](../reference_coverage_screen_v1/README.md) | Query-query matching / aggregate reference-to-query coverage; both fixed versions failed | Reverse search only for each query's selected reference anchor, producing a query-aligned patch gap; old failures are unchanged |

This is a narrow exploratory candidate, not a verified novelty claim. Mutuality does not prove semantic correspondence; anomalies and repeated normal patterns both occur in the query. The shifted control can alter its foreground association, and three seeds reuse the same exposed development images.
