# Fixed HiCrop-Route benchmark

The evaluation uses the same model, preprocessing, 1-NN bank, RGB guidance, and route on all three datasets. The query encoder uses a frozen DINOv3-B/16 (LVD-1689M) at 512 pixels per window. Early and late patch tokens are normalized, and cosine search runs in FP16 on CUDA. Reference rotations, window cropping, and RGB guidance use the shared inference implementation. Each label and file path comes from the frozen input manifests. All background weights are one.

- VisA uses the original 12-product 1-class splits and reference draws, 2,162 test images, K = 1/2/4/8, and seeds 0/1/2. Pass the extracted dataset root containing `candle/Data`, `pcb1/Data`, and the other category directories.
- MVTec AD uses the original 15-product splits and draws, 1,725 test images, K = 1/2/4/8, and seeds 0/1/2. Pass the extracted root containing `bottle/train`, `bottle/test`, and `bottle/ground_truth`.
- Real-IAD uses the official 1024 single-view split of audiojack, bottle_cap, button_battery, mounts, pcb, and zipper, 4,050 test images, K = 1/4, and one newly frozen draw (seed 0). Pass the root containing `realiad_1024/<category>.zip`. The manifest lists the exact reference and test member names. The earlier transfer run did not preserve its reference draw.

VisA and MVTec reserve 20 held-out normal calibration images per category for q95 and report RGB-guided Pixel AP and AUROC at 448 pixels. Real-IAD reports image-level metrics. Matched recall constrains test-normal false positives to `floor(N_normal / 20)` within each category. Average first across categories, then across seeds at each shot; the overall mean weights the reported shots equally. Shot-level standard deviations use the category-macro results from the distinct draws.

## Reproduce

Use the Meta DINOv3 model source at commit `6876159a11b4df116f30f667f8c9888617df0751` and the LVD-1689M ViT-B/16 checkpoint converted from Meta's released weights to that source's native `.pth` layout. SHA-256 of the exact benchmark checkpoint is `c0089e8b5c02c67223cf517cb80fe8459d4382b82b44b9edf6f5d01ab48b4998`. Obtain the model and data through their official access channels. The expectation is a CUDA GPU with sufficient memory for the union of all reference draws. The benchmark reuses image encodes across draws and reports metrics, so its runtime is not per-query deployment latency.

```bash
pip install -e '.[dev,hub]'
python scripts/eval_uniform.py --manifest benchmarks/splits/visa.json \
    --data-root /path/to/visa --dinov3-repo /path/to/dinov3 \
    --weights /path/to/dinov3_vitb16.pth --output-dir outputs/uniform/visa
python scripts/eval_uniform.py --manifest benchmarks/splits/mvtec.json \
    --data-root /path/to/mvtec --dinov3-repo /path/to/dinov3 \
    --weights /path/to/dinov3_vitb16.pth --output-dir outputs/uniform/mvtec
python scripts/eval_uniform.py --manifest benchmarks/splits/realiad.json \
    --data-root /path/to/realiad --dinov3-repo /path/to/dinov3 \
    --weights /path/to/dinov3_vitb16.pth --output-dir outputs/uniform/realiad
python scripts/summarize_uniform.py --receipts outputs/uniform --output benchmarks/unified_results.json --update-readme
python scripts/render_paper_results.py benchmarks/unified_results.json
```

The evaluator saves independent per-category receipts, supports category subsets via `--categories`, and resumes only when a saved receipt has the same model, sources, manifest, and runtime identity. The summary command verifies the test cohort and recomputes Image AUROC from the recorded scores before aggregating. The pixel metrics are computed from the corresponding fresh heatmaps. Historical development results use earlier preprocessing or variants and are kept in Git history.

The manuscript reads the [generated LaTeX rows](paper_results.tex). Both the manuscript table and the README use the same summary JSON.
