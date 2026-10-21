# Reproducing the course Part 1/2 benchmark

The active experiment is defined by `research/course/protocol.json`, the frozen six-category manifest, official source-file hashes, and the runtime lock. The recorded six-class P1/P2 benchmark has passed model, metric and report-artifact verification; see research/outputs/course_p1p2/REPORT_READY.md and its requirement-level receipts. The earlier pilot and smoke checks remain separate evidence.

## Clean Linux CUDA installation

Use Python 3.11.14 and one CUDA GPU. From the repository root:

```bash
bash scripts/course/bootstrap_server.sh
export TASK_PYTHON="$HOME/venvs/aiaa3201-p1p2/bin/python"
"$TASK_PYTHON" scripts/course/setup_assets.py
bash scripts/course/run_pipeline.sh
```

The asset command retrieves pinned public official sources via sparse Git checkout, the official DINOv2/OpenAI CLIP weights, the official AnomalyCLIP MVTec-trained prompt checkpoint, and the official AWS VisA archive. Existing mismatched files are preserved and reported rather than overwritten. For an already prepared server use `setup_assets.py --verify-only`. Slow-network fallback: copy known caches into the same ignored paths and verify all hashes; secrets are never part of an asset bundle.

The committed protocol and manifest are authoritative; do not rerun `prepare.py freeze` over them. `prepare.py extract` verifies the transport archive and materializes only the six selected categories. Old pilot assets remain in their original separate paths. New scoring reads no anomaly masks; the evaluator joins official GT after prediction export.

## Configuration and information budgets

- Six course categories; official train/test split. From the normal training split, reserve 100/class for threshold calibration and 64/class for AE validation; remaining normal fits total 2261 images. Class counts and exact IDs are in the manifest.
- Template baseline: four fixed normal references (seed17), low-resolution nearest-template selection, Euclidean ECC registration, mean absolute RGB residual, Gaussian sigma4, top1% image readout; also evaluate no-alignment ablation. At the normal-only operating threshold apply fixed3x3 binary closing; retain raw masks, and evaluate all ranking curves on the unchanged continuous map. The separate operating-mask protocol is never tuned on test labels. Registration failures use identity; diagnostic warp metadata records attempted transforms.
- AE: independent compact convolutional model per class, latent8 channels after four downsampling stages, normal-only RGB MSE, Adam1e-3/weight decay1e-5, batch16, maximum150 epochs, minimum30, patience20 on the held-out normal validation MSE. Save the minimum-normal-validation checkpoint. Frozen feature backbones are never trained.
- AnomalyDINO: official DINOv2-S/14, agnostic reference rotations (eight views/original image), PCA query mask threshold10, unmasked reference bank, normalized cosine 1NN, masked full-grid native top1% image score. K=1/2/4/8, random nested reference selections at seeds17/29/43. Fixed sampling and PCA RNG are disclosed controlled differences from the authors' released consecutive-reference recipe; do not equate this benchmark to reproducing a published table digit-for-digit.
- AnomalyCLIP: official OpenAI ViT-L/14@336 backbone and MVTec-trained prompt checkpoint, DPAM20, layer24, independent global image probability. No target references or target adaptation for raw ranking; the threshold/FPR track adds 100 target normals/class.
- Primary preprocessing is the same bilinear square448 RGB frame, with necessary backbone-specific normalization. Additional native tracks preserve AD bicubic short-edge448/crop-to-patch14 and AC bicubic square518. Native tracks are not equal-resolution or equal-compute comparisons. AC tracks use fresh model processes because the official implementation mutates interpolated positional embeddings.

Reference, calibration, AE validation/training, auxiliary pretraining and source pool counts must all be disclosed separately. The labelled historical pilot remains development exposure; the complete official-test benchmark includes those images and is not an independent confirmation of a Part3 idea.

## Outputs and report artifacts

Raw maps, backbone caches, AE checkpoints, optimizer/RNG checkpoints, stage logs and full prediction metadata are under `runs/course_p1p2_v1/`. Large arrays and intermediate JSON do not go into Git. Portable summary tables, compressed per-image/component CSVs, figures, selected failures and provenance receipts go under `research/outputs/course_p1p2/`.

After full scoring/evaluation completes:

```bash
# Serial resource checks, independent pixel oracle, tables and galleries.
# Stops with pending human/agent visual review; it does not certify itself.
bash scripts/course/run_reporting_checks.sh
```

The equivalent individual stages, useful for resuming a failed reporting stage:

```bash
# One process at a time; inspect other GPU users before interpreting timing.
"$TASK_PYTHON" scripts/course/benchmark.py template
"$TASK_PYTHON" scripts/course/benchmark.py template_noalign
"$TASK_PYTHON" scripts/course/benchmark.py ae
"$TASK_PYTHON" scripts/course/benchmark.py ad
"$TASK_PYTHON" scripts/course/benchmark.py ad --track native_ad448
"$TASK_PYTHON" scripts/course/benchmark.py ac
"$TASK_PYTHON" scripts/course/benchmark.py ac --track native_ac518
"$TASK_PYTHON" scripts/course/p1_stress.py
"$TASK_PYTHON" scripts/course/pixel_oracle.py
"$TASK_PYTHON" scripts/course/report_tables.py
"$TASK_PYTHON" scripts/course/analysis_tables.py diagnostics
"$TASK_PYTHON" scripts/course/analysis_tables.py efficiency
"$TASK_PYTHON" scripts/course/failure_gallery.py select
"$TASK_PYTHON" scripts/course/failure_gallery.py reconstruct
"$TASK_PYTHON" scripts/course/failure_gallery.py render
"$TASK_PYTHON" scripts/course/collect_receipts.py
"$TASK_PYTHON" scripts/course/verify_results.py
# Only after specific visual review notes and a bound visual_review_receipt.json:
"$TASK_PYTHON" scripts/course/write_report.py
# After the complete report pack is reviewed:
"$TASK_PYTHON" scripts/course/verify_results.py --final
```

The full base audit hashes all45240 prediction arrays/metadata, independently recomputes image metrics and validates28080 nested-bank map/score comparisons. During a confirmed live full-audit process, its immutable inputs can optionally be pinned with `python -m research.course.audit_inventory --capture-base-pid PID`. After that full audit passes and the report is ready, `verify_results.py --report-only` checks the new report requirements while reusing the successful base audit only if all90510 input files retain their path, size, nanosecond mtime/ctime and inode. It preserves the base auditor source and snapshot. Any changed input rejects this reuse and requires another full audit. This avoids a second read of unchanged raw maps; it never replaces the initial content-hash audit.

Timing uses batch1, two warmup images, eight fixed evenly spaced test IDs per class/configuration, fresh image decode/preprocessing, synchronized encoding/scoring, and separately reported model/bank construction. It excludes benchmark-data lookup and artifact saving. Memory reports the configured bank and PyTorch peak allocations, not the resident union banks used to amortize the multi-seed experiment; other processes and CUDA context are excluded from those allocations and concurrent device load must be reported.

Image ranking is exact. Pixel metrics use 65536 bins with a 131072-bin sensitivity check (not a formal error bound); AUPRO is equal-weight 8-connected regions with normalized .05 and .30 FPR limits. The original-mask audit records components disappearing after nearest448 resize; supplementary original-resolution component sensitivity preserves those component identities. Normal-only thresholds use the ceil((n+1)(1-alpha)) order statistic and strict score>threshold, with observed test FPR/recall and Wilson intervals.

Do not rerun gallery selection over reviewed cases: the script preserves existing review notes and asks you to resume only the remaining reporting stages. The gallery selects 20 distinct FP/FN images for class/method coverage and large relative operating margins. Suggested categories are observations, not verified causal mechanisms. Inspect every example, record specific review notes, and retain ambiguous cases; these are explanatory examples rather than estimates of failure prevalence. The deterministic six-class comparison uses the first official anomaly ID per class. Synthetic lighting/translation stress is separately predeclared and never tunes the baseline or clean calibration thresholds.

## Citations and permissions

Use citations from the existing literature review: AnomalyDINO, DINOv2, AnomalyCLIP, OpenAI CLIP, VisA/SPot-the-Difference, and implementation dependencies such as FAISS/OpenCV/PyTorch. Source revisions and hashes are recorded. Selected figures derive from VisA (Zou et al., ECCV2022), CC BY4.0; keep this attribution when exporting figures. Full datasets, weights and third-party papers are not redistributed in Git. Existing report/Overleaf sources are preserved; report-ready tables/snippets are separate artifacts.
