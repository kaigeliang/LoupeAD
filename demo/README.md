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

## 2. Recorded Walkthrough Video & Interactive Browser Viewer
- **Recorded Video**: open `demo/loupead_demo_walkthrough.mp4` (20-second H.264 walkthrough showing 4-window framing, q95 calibration, OK/NG verdicts, and RGB-guided edge localization).
- **Interactive HTML Viewer**: open `demo/loupead_demo_viewer.html` in any browser to inspect all 4 VisA cases, toggle RGB / $56\times56$ / $448^2$ RGB-Guided / GT contour overlays, and sweep the calibration threshold interactively.

## 3. Live Inference on Your Own Images (RTX GPU or CPU)
```bash
python demo/run_loupead_demo.py \
    --references ref1.png ref2.png ref3.png ref4.png \
    --calibration-normals cal_01.png ... cal_20.png \
    --queries test_ok.png test_ng.png \
    --timm-name vit_base_patch16_dinov3.lvd1689m \
    --output-dir demo/out_live
```
