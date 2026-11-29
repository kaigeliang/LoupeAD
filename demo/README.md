# LoupeAD Interactive & Recorded Demo

This demo delivers real-time or offline-reproducible few-shot industrial anomaly inspection returning the calibrated **OK / NG verdict**, raw image score **$s(I)$**, 20-normal **$q_{95}$ threshold**, and **$448 \times 448$ RGB-guided defect heatmap**.

## 1. Instant Zero-Download Replay (Runs Anywhere on CPU)
Replays real measured VisA test samples (`cashew/000`, `pcb2/032`, `macaroni2/0208`, `macaroni2/051`), recomputes `s(I) = TopMean_31(M^(10))`, calibrates the 20-normal linear `q95` threshold, classifies `OK / NG`, and executes full-resolution $448^2$ `render_rgb_guided_map` filtering:

```bash
python demo/run_loupead_demo.py --sample-bundle demo/sample_visa_cases.npz --output-dir demo/out
```

Outputs in `demo/out/`:
- `demo_predictions.json` — `s_I`, `q95_threshold`, `verdict` (`OK`/`NG`), `heatmap_shape: [448, 448]`
- `00_cashew_000_NG.png`, `01_pcb2_032_NG.png`, `02_macaroni2_0208_OK.png`, `03_macaroni2_051_OK.png`
- `loupead_demo_summary.png`

## 2. Animated Walkthrough Video
- **Recorded Video**: open `demo/loupead_demo_walkthrough.mp4` (35-second, 1080p @ 30fps H.264 animated walkthrough covering four-window 4/7 loupe retrieval, 20-normal $q_{95}$ calibration on `cashew/000`, `56\times56` / bilinear vs. $448^2$ RGB-guided edge localization on `pcb2/032`, 1-shot false-alarm & hard-limit analysis on `macaroni2`, and CLI replay).

## 3. Live Inference on Your Own Images (RTX GPU or CPU)
```bash
python demo/run_loupead_demo.py \
    --references ref1.png ref2.png ref3.png ref4.png \
    --calibration-normals cal_01.png ... cal_20.png \
    --queries test_ok.png test_ng.png \
    --timm-name vit_base_patch16_dinov3.lvd1689m \
    --output-dir demo/out_live
```
