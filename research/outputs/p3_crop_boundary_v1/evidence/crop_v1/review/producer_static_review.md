# Producer independent static review

Scope: run.py and input packer; no GPU execution, no candidate scores/GT read, no tracked edits. Static review initially at run.py SHA256 b5034763780109183a55e0d95931ab36b5bb6f60e0ff94b0d2a628de454ce7c5. Later source changes require a final hash note. Python AST syntax checked successfully.

## PASS observations

- 510 record order derives from frozen producer manifest; baseline arrays are written in the same order by pack_assets.py. No runtime evaluator/label loading in producer.
- Exact intended forward count: 8 refs ×8 rotations ×4 crops ×2 detail versions =512 reference forwards;510 query images ×8 crop views =4080; total4592.
- Two 131072×384 banks, all reference tokens, distinct high/low banks; normalized patch vectors then cosine NN distance; finite distance maps.
- Original/raw and low-detail resize448→original→samecrop are symmetric between reference/query. Reference crop-then-rotate preserves frozen order. Live read-only check of server pinned AnomalyDINO/src/utils.py confirmed official rotate_image uses centre shape/2, INTER_LINEAR, BORDER_DEFAULT, matching producer.
- Rounded crop footprint projection, uniform overlap mean, common whole keep applied before one sigma4 are consistently shared by high/low. Existing W is historical native32 render preserved. This is rounded raster geometry (subpixel endpoint approximation), not exact continuous inverse mapping.
- Scale-only fixed half-half map fusion is coherent; W_same_readout properly controls the change from historical native32 top1 to rendered448 top1. Both fit stages use the same50 fit normals only; separate50 threshold normals; rank49; consumer must apply strict greater.
- 4592forward cap, explicit one-GPU intention, start-of-job foreign PID check, allocation fraction, runtime cap and no automatic overwrite/rerun are present. DPM paths untouched.
- Cost benchmark uses real normals for encoder/parity and synthetic unit-vector bank only for shape-correct NN timing; this is compute timing rather than candidate efficacy. Extra forwards28 count correct (4 parity+3×8).
- Receipt seals rawmaps,index,protocol,parameters,scores,manifest hashes and source/bank hashes. Schema is coherent for independent evaluator: maps [510,3,448,448] corresponding W,H,L; scales perclass W/H/L; parameters.arms gives top/max fit and threshold; scores indexed aligned manifest.

## Pre-freeze fixes/checks sent to owner

1. Correct packaged model paths to assets/third_party/dinov2 and assets/weights/dinov2_vits14_pretrain.pth (owner had already identified).
2. Make selected GPU validation exact: reject comma/multiple UUIDs; require exact membership in parsed GPU table; process matching by UUID field equality. startswith alone accepts comma-separated CUDA_VISIBLE_DEVICES but then finds no foreign processes.
3. Add inexpensive CPU parity: nativeAD top equals packaged historical_ad, render_whole max equals historical_map_max. This validates common448 rendering and input ordering beyond encoder normal parity. Model parity remains required before test inference.
4. Enforce unit_receipt matching source hash before benchmark/score. Current unit function meaningful but its successful run is not mechanically required by freeze/benchmark.
5. Freeze explicit evaluator decision gate separately before label access. run.protocol only names HiFusion primary, not success criteria. Do not promote secondary HiCrop post hoc.

No mathematical blocker found in proposed method. Remaining acceptance is contingent on corrections, normal benchmark/parity, independent evaluator review, and sealed execution evidence. Local Python lacked cv2 so local runtime geometry tests were not claimed; owner runs source unit on execution environment.

## Final pre-run review

Producer re-reviewed at SHA256 `c3c3e5561da845d2847fb21a5b4371bd636cf2dff69ecdbaafada84dabb706d5`: correct asset paths, exact single GPU UUID/foreign PID matching, unit-receipt/source guard, and CPU native/render/historical-P parity checks are now present. Rotation equivalence verified from live pinned server source. No unresolved producer correctness blocker.

Evaluator reviewed at SHA256 `6e3956e4043d5ce7b2e73717e36ae491e8592379242bddb42556eb5742471e37`: independent refit/readout/threshold/decision checks match producer schema; tie-aware image AUROC/AP correct; 8-connected component equal-region weighting and AUPRO clipping coherent; histogram sensitivity checks and original-ID paired class/label bootstrap present. Primary HiFusion gate and detail-attribution flag explicitly separate; no secondary-arm promotion.

Independent CPU checks passed and saved in `independent_cpu_checks.json`: evaluator12 self checks;20 random producer/evaluator map fusion comparisons bitwise exact;100 tied-score cases versus independent pairwise imageAUROC/threshold-precision AP references, also matching pixelAUROC/AP; producer/evaluator normal fit exact. Fusion max absolute error0. No real candidate score/GT arrays read; no GPU execution by reviewer.

Evaluation input integrity is handled by the owner's outer verifier, preserving already-frozen evaluator bytes: before evaluate --run, verify sealed evaluation_package_receipt hash against the existing local pin and all3 label/mask/index files against its inventory, write `preeval_input_verification.json`, then compare final evaluator input hashes. Source evaluator itself records hashes after consumption but does not supply this prior authenticity check. Final acceptance requires that external receipt.

Verdict: APPROVED_FOR_BOUNDED_RUN after normal benchmark/cross-host parity passes; final result remains conditional on output sealing, evaluator execution, and outer input verification. No parameter/geometry changes suggested after test scores.
