# Equal-token phase follow-up

This adaptive follow-up was defined after the preceding synthetic screen exposed a one-versus-four support-token confound. It reuses the same normal images, model and interventions; it is not independent replication. The frozen protocol compares a four-token window in every shift, including both the no-shift baseline and the full-patch translation negative control. It records four distances per window, replays the previous support statistics, and checks the intervention and retrieval numerics. A pass would be descriptive only; phase remains confounded by content, spatial position and context, and no actual defect performance is measured.

## Attempt 01: NO_SUPPORT

On 2026-10-27, the frozen follow-up completed 568 forwards in 64.72 s on shared kliang-server GPU 0 (RTX A6000), using the same development normals and references as the preceding screen. None of the three seeds met the fixed three-class requirement. For the four-token mean, shift 7 versus shift 0 was negative in all 12 class/seed groups (range -0.08851 to -0.00187); versus shift 14 it was negative in 11 of 12 (range -0.08581 to +0.00136). No group met both >0.005 margins.

All 576 earlier support statistics replayed exactly; all 32 locations matched. Twelve sampled GPU/FAISS checks had max absolute error 1.0133e-6. The 32 intervention checks found all 108 channel-pixels changed in each 6x6 region and maximum normalized absolute change outside support 2.39e-7. SHA-256 of the raw artifact is `8aaad284e8ac21d166d7e27808b030fff5f172ed8960c5769a14c1bb92a90fcc`. An independent arithmetic and recorded-geometry check covered 576 four-token windows, 288 clean/synthetic pairs, and 36 class/seed/shift mean responses; it did not independently re-encode features or reconstruct pixels.

**Decision:** stop this phase-as-mean-response candidate under its fixed gate. This is evidence about synthetic 6x6 perturbations on exposed normal-fit data only, not a conclusion about all defects, phase methods, or real-data performance. Existing prior art remains applicable. No anomaly images, labels, test masks, or confirmation images were consumed.
