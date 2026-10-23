# Independent pre-result review: crop6_v1

Status: DESIGN_REVIEW_PASS_WITH_EXPLICIT_REQUIREMENTS. Read-only review of prior frozen code and repository protocol; no real test labels, masks, model scoring, GPU launch, or result selection performed by this reviewer. This document is local and ignored. It is not a launch receipt or experiment outcome.

## Scope and unchanged scientific choices

- Old six classes only: candle, capsules, cashew, chewinggum, fryum, pipe_fryum. K=4, reference seeds 17/29/43. Four query conditions: clean, dim_070, bright_130, shift_12_m8.
- Retain prior primary HiFusion, whole-image same-readout control, HiCrop/LoCrop ablations, LoFusion detail-deprived control, and matched AD_P native-top1%/rendered-max control. No post-result replacement of the primary by a winning ablation.
- Preserve four corner boxes, round(4/7 source dimension), symmetric reference/query processing, eight reference rotations, uniform overlap mean, Gaussian sigma4, scale-only 0.5/0.5 fusion, fit50 median/IQR, threshold50 rank49 strict greater. No weight or crop-size sweep.
- Reference images and 50-fit/50-threshold calibration images remain clean. Each class/seed uses one set of normal-derived fusion scales, P statistics, image thresholds, and pixel thresholds across all four conditions. This measures robustness of a fixed clean-calibrated detector.
- Expected scoring records: 1,800 clean calibration records plus 11,520 test condition/seed records = 13,320. There are 960 unique test image IDs, not 11,520 independent images.

## Matched stress is required

Apply each perturbation once to original RGB, before any whole/crop view is derived. For original I, let S_c(I) be the condition-specific source. Whole is resize448(S_c(I)); high crops are crops of S_c(I); low crops are crops of restoreOriginalSize(resize448(S_c(I))). Derive all query views from this identical source. Low-detail reference images use the corresponding clean degradation. This controls source detail while preserving crop coordinates, forward count, reference count, and spatial matching procedure.

Brightness: float64 multiplication by 0.7 or 1.3, np.rint, clip to [0,255], then uint8, applied in original coordinates. Shift: dx=round(12*w/448), dy=round(-8*h/448); record exact per-image integers; OpenCV nearest-neighbor warp with REFLECT_101. Integer shifts avoid interpolation introducing a separate detail difference.

For shift localization, transform the original binary GT with the same integers, direction, nearest interpolation, and REFLECT_101 border, then PIL nearest resize to448. Other conditions use the pilot's original-GT to PIL-nearest448 geometry. This is synthetic reflected-canvas evaluation; reflected boundary defects are annotated. Record original, shifted, reflected/retained, and resized-positive counts. If any original-positive image becomes entirely empty after transform/resize, disclose it and do not issue an unqualified joint shift GO from original-label metrics. Freeze handling before seeing scores: retain paired original-label results as a robustness diagnostic, and either mark shift gate ineligible or report separately defined visible-label sensitivity. Do not silently exclude difficult images after results.

Historical A-F stress first operated on stored448 RGB and used reflect101 RGB but constant-zero GT. Therefore historical stressed AD_P numbers are not a matched primary control for this new operator. Fresh W and AD_P must use the new original-space stress. Existing historical scores may be labeled context only. This is an explicit input-protocol revision, not evidence that a former method changed performance.

## Foreground and baseline parity

For stressed query images compute whole448 features freshly and apply the pinned official PCA masking algorithm to raw unnormalized features, using the same fixed PCA seed0 and threshold10 as baseline. The exact query keep must be shared by whole, Hi, and Lo maps. Do not infer keep by testing whether anomaly distances are positive, and do not use GT to choose support. Reference banks remain frozen clean banks with the same support policy as the pilot.

Before the main run, require clean capsules/cashew seed17 parity with pilot W/native distance, keep, high/low maps or their frozen scalar readouts, normal fit parameters, and all strict-threshold decisions to numerical tolerance. Fresh whole-feature parity alone does not establish whole-map parity. Compare clean matched AD_P to existing baseline; do not reuse historical stressed maps to avoid a new whole forward.

## Detection and localization stability

Evaluate pixel metrics on all 72 class × seed × condition groups, not only clean. Five map arms yield 360 pixel rows; six image arms yield 432 image rows if no auxiliary contextual arm is counted. Report Pixel AP and AUPRO@0.05, plus Pixel AUROC, AUPRO@0.30, component coverage, small-component coverage, normal-image pixel FPR, and anomalous-background FPR. Keep the same common448 small-component definition (area<=196), not a claim about original-resolution sizes. Preserve histogram sensitivity checks at65536/131072 bins; a failed numerical sensitivity gate is not a method failure and cannot be ignored.

Suggested strict pre-result stability interpretation: for each of four conditions, class×seed macro HiFusion Recall/AUROC must not decrease and FPR must not increase versus both matched AD_P and W_same_readout, with at least one strict detection gain; HF Pixel AP/AUPRO@0.05 must not decrease versus W, with at least one strict localization gain. Also report the same joint criteria for each seed averaged across classes/conditions, all72 groups, and worst class. A weaker overall-only pass should be called an average gain rather than stable improvement. Record all per-class/per-seed regressions even if aggregate gates pass. A formal gate must be frozen before scoring, and its strictness cannot be relaxed after labels.

For paired image bootstrap, sample original image IDs within class × original label strata, and reuse each sampled ID's multiplicity across every seed, condition, and arm. Seeds and perturbation versions are correlated repeated measurements, not independent bootstrap units. Use paired deltas, conditional development confidence intervals, sign counts, and worst-group values. Intervals containing zero do not establish absence of harm. Per-pixel resampling would grossly overstate precision; do not do it.

The prior capsules/cashew seed17 clean pilot is a repeated subset. Report its reproduction separately and describe expansion results separately (new four classes and remaining seeds). All old-six results are development evidence, not an independent confirmation set. LowFusion may reveal that context/scale/mask/fusion rather than source detail drives gains. Even HiFusion>LoFusion alone does not fully isolate detail from all processing effects.

## Resource and evidence conditions

Estimate end-to-end scoring, reference banks, image preprocessing, raw-map storage, hashing and CPU pixel evaluation from the actual fixed matrix before launching. Streaming three raw448 float32 maps for13,320 records requires about32.08GB (29.88GiB), excluding headers, outputs and temporary copies. GPU forwards may be reduced through exact feature reuse, but all18 reference configurations and all72 evaluation groups remain represented. Explain whether reused clean W features/banks are counted as new or inherited work.

Use an independently idle GPU on TAI after live UUID/PID verification; do not contend with DPM's GPU, edit its source, or change its process. Bound CPU threads and memory; no automatic expansion or retry with changed scientific parameters. Freeze producer/evaluator source and input hashes before score generation; score producer must not open evaluation assets. Seal maps/scores/parameters before labels. Verify independent image metric reproduction and numerical map/readout checks. Keep originals, failures, receipts and all local artifacts; no commit or push.

## Sources inspected

- Prior cache/local_only/p3_next_directions/crop_v1/run.py: geometry, pixel construction, normal calibration, encoder and bank definitions.
- Prior crop_v1/evaluate.py: independent score reconstruction, pixel histogram/PRO, bootstrap, small-component definition and gate.
- Prior crop_v1/review/resources/pack_assets.py: original-GT PIL-nearest448 pilot geometry.
- research/course/p3_af.py and scripts/course/run_p3_af.py/evaluate_p3_af.py: historical448 stress order, mask construction and historical GT-border mismatch.
- AGENTS.md, TASKPLAN.md, docs/TEAM_WORKFLOW.md and docs/COURSE_REQUIREMENTS.md: old/new class identities, normal-budget separation, DPM ownership and evidence boundaries.
