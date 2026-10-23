# Crop v1 resource and asset audit

Audit date: 2026-10-23. Initial audit was read-only. A later delegated step prepared and transferred an isolated pilot package; details below. No GPU compute, existing environment mutation, existing-job change, commit, or push performed by this resource task.

## TAI runtime

- SSH alias `TAI`, user `kaigeliang`, UID 1014, home `/home/kaigeliang`.
- Usable existing interpreter: `/mnt/data/kaigeliang/aiaa4220-project2/env/bin/python`.
- Python 3.9.25; torch 2.1.0+cu121; torchvision 0.16.0+cu121; NumPy 1.26.4; SciPy 1.13.1; Pillow 11.3.0; opencv-python 4.10.0.84.
- CPU-only torch/torchvision imports passed with empty CUDA_VISIBLE_DEVICES. No forward pass or CUDA allocation was performed.
- scikit-learn, timm, xformers are absent in this environment. DINOv2's optional xformers fallback needs the normal smoke test. Do not install into this shared environment.
- Alternative `/mnt/data/kaigeliang/miniconda3/envs/mvp_validation_sprint/bin/python` is Python 3.11.15 with NumPy 2.4.6, SciPy 1.17.1, scikit-learn 1.9.0, Pillow 12.2.0, but no torch/torchvision.
- `/mnt/data/kaigeliang` free space observed: 9,975,425,830,912 bytes.
- Final nvidia-smi snapshot: four NVIDIA RTX A6000, each 49,140 MiB; GPU0/1/2 at 13 MiB, GPU3 at 12 MiB; all 0% utilization, no compute processes. This is a point-in-time snapshot and must be checked again immediately before launch.

## Existing assets

A narrow search of the user's model, pretrained, vendor, and torch cache paths on TAI did not locate VisA, DINOv2 vits14, or AnomalyDINO. This is a bounded search, not a whole-disk absence claim.

The following existing main-server assets were verified under `/data/disk1/home/kgliang033/projects/aiaa3201`:

| Asset | Path relative to main-server project | Observed size |
|---|---|---:|
| Frozen DINOv2 source | `third_party/dinov2` | 1.8 MiB disk use |
| Frozen AnomalyDINO source | `third_party/AnomalyDINO` | 164 KiB disk use |
| DINOv2 ViT-S/14 weight | `weights/dinov2_vits14_pretrain.pth` | 88,283,115 bytes |
| Materialized old-six VisA RGB/masks | `data/visa_course/raw` | 686 MiB disk use |
| Frozen sample manifest | `research/outputs/course_p1p2/manifest.json` | path verified through common.py |
| Data materialization record | `data/visa_course/materialization.json` | present |

Weight SHA-256 recomputed: `b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9`.

Dataset directory disk use: candle 125 MiB, capsules 166 MiB, cashew 177 MiB, chewinggum 82 MiB, fryum 83 MiB, pipe_fryum 55 MiB. A fixed pilot manifest subset should be transferred instead of all source data when practical.

Sample RGB headers verify native spatial dimensions exceed the 448 canonical input: candle 1284×1168, capsules 1500×1000, cashew 1274×1176, chewinggum 1342×1118, fryum 1500×1000, pipe_fryum 1300×1154. These are one header per class, not a full dimension distribution; no visual inspection, GT reading, or score calculation occurred.

Baseline main-server interpreter is `/data/disk1/home/kgliang033/venvs/aiaa3201-p1p2/bin/python`, Python 3.11.14, torch 2.5.1+cu121, torchvision 0.20.1+cu121, NumPy 1.26.4, SciPy 1.14.1, scikit-learn 1.5.2, Pillow 11.0.0. The TAI runtime differs: perform same-image baseline identity tests before relying on historical cached scores; record numerical tolerances and environment in receipts. A same-runtime rerun baseline is preferable for a bounded controlled comparison.

## Transport

- Existing local SSH aliases authenticate successfully to both `kliang-server` and `TAI`.
- TAI can connect to main server TCP `121.12.5.46:10084` in about 0.008 seconds.
- Direct TAI SSH was tested only with strict host checking and stopped because that host key is not in TAI's known_hosts. No key/trust/auth configuration was changed. Direct SSH authentication is therefore unverified.
- A safe default is streamed tar relay through the local Mac using existing authenticated SSH aliases. Export only an explicit frozen relative-path list from main-server project, and extract into a new TAI-owned isolated directory. Verify file count, byte count and SHA-256 at the destination before use; do not overwrite existing project/environment data.
- Transfer throughput was not benchmarked in this audit. Main-server raw read access and TAI disk capacity are verified; neither alone proves transfer completion.

## Static memory/cost facts

- Four crop views plus whole-image view means 5 encoder views per query, but matching against four pooled crop reference banks makes the similarity work roughly 17 times the whole-only baseline (4×4 +1), before foreground reductions.
- K=4, eight rotations, 1,024 native patches and 384 float32 features give 163,840 total reference patches, 251,658,240 bytes of bank features for whole+four crops.
- One unchunked crop-query 1,024×131,072 float32 similarity matrix alone is 536,870,912 bytes. Sequential crop scoring and reference/query chunks reduce peak memory; no need to occupy all four cards.
- No GPU seconds/throughput estimate is claimed from this static audit. Measure a bounded normal-only smoke benchmark on one currently idle A6000 before the selected pilot; scaling and budget should include controls and the 100-normal calibration cost per class.

Main-server DPM was not touched. No cleanup or source change performed.

## Authorized isolated pilot package

The parent requested capsules+cashew, seed17, K4, clean, complete310test+200calibration queries. The package contains518originalRGB,510baseline nativeAD/keep/AD_P records,4raw normal parity-feature arrays,197pinned DINOv2 files and the frozen weight. Query order is capsules fit50/threshold50/test160, then cashew fit50/threshold50/test150. Normal-fit and threshold budgets are disjoint; references are disjoint from all query roles.

Source package: `/data/disk1/home/kgliang033/projects/aiaa3201/cache/local_only/p3_native_crop_v1_assets/package.tar`. Destination: `/mnt/data/kaigeliang/p3_native_crop_v1_20261023`. Actual package242,309,120bytes, SHA256 `09158ee76a8d0b0009e003e2b5dda36d4676fcff11980a2af455edd8003f1ad0`; originalRGB144,480,607bytes; pack20.50CPUseconds. Producer inputs frozen before separate evaluator mask/label package creation; evaluator files are explicitly forbidden to scoring code before score freeze. Inputs retain old frozen image IDs (which may themselves contain Normal/Anomaly strings), but producer manifest has no explicit test-label or mask-path field.

Preparation and per-file input hashes: `resources/pack_assets.py`, `resources/package_receipt.json`, `resources/assets_input_freeze.json`, `resources/assets_inventory.json`, `resources/source_inventory.json`, `resources/evaluation_package_receipt.json`. Transfer is complete only when `resources/transfer_receipt.json` says `TRANSFER_AND_ALL_ASSETS_VERIFIED`; a partial tar is never accepted.

## Preferred Python 3.12 runtime discovered after import failure

The original Python3.9 runtime cannot evaluate pinned vendor `float | None` annotations. An additional narrow audit found `/mnt/data/kaigeliang/miniconda3/envs/football-asr/bin/python`: Python3.12.13, torch2.6.0+cu124, torchvision0.21.0+cu124, NumPy2.4.6, SciPy1.17.1, Pillow12.2.0, actualcv2import4.10.0, sklearn1.9.0. CPUimports and exactpinned `dinov2_vits14(pretrained=False)` constructor pass,22,056,576parameters onCPU; noGPUforward, no weightdownload, no environment/source mutation. Driver550.144.03 observed. Prefer thisexistingproperruntime over any annotation compatibilityshim; normalGPUparity remains required. Details: `resources/environment_audit.json`.
