# RotRef minimal v1 — stage 1

**Status: `STAGE1_COMPLETE / MECHANISM_NOT_ESTABLISHED` (`rotref-minimal-v1.2`, attempt 03).** This closes only the rotation-reference screen; the broader Luna research Goal remains active.

## Frozen question and arms

The `OUR_HYPOTHESIS` is that full eight-angle normal-reference augmentation may lower some development-anomaly patch distances by making orientation-transformed normal content available as a nearest neighbour. This diagnostic asks whether such changes require full rotation diversity or follow from a larger bank. It does not claim novelty: AnomalyDINO already reports rotation-informed and rotation-agnostic variants.

All arms use the same four preselected classes (`capsules`, `cashew`, `macaroni1`, `pcb1`), 3 reference seeds (17, 29, 43), K={1,4}, queries, PCA masks, score/readout, and GT-independent scoring. Every sample is marked development. The fixed arms are:

- `A0_rotation`: eight reference views at 0° through 315°; 8x bank rows.
- `A1_no_rotation`: 0° identity view only; 1x rows.
- `A2_duplicate_identity`: repeat the 0° view eight times; 8x rows. Its 1NN scores should equal A1 within numeric tolerance.
- `A3_random_single_rotation`: one deterministic SHA-selected angle per reference; same row count as A1.
- `A4_random_token_compression`: per reference, uniformly sample exactly one grid of tokens (1,024 here) without replacement from its full eight-angle token pool. This keeps K reference sources and makes total rows exactly equal to A1 while preserving random rotation-derived patch diversity.

The screen reports paired patch-distance/source-angle traces on the frozen development set and per-arm image AUROC/AP plus normal-calibration FPR/FNR. It is not a full localization evaluation or confirmation run.

## Frozen inputs and budget

The source selection contains 47 unique reference images, 128 disjoint calibration normals, and 96 development queries (12 normal + 12 anomaly per class), plus 48 development anomaly masks. The branch-reserved set contains 2,066 images and was not copied to the runner; a later project-history audit shows the IDs were historically decoded and they are not established as independent confirmation. See [exposure correction](../miss_atlas_diagnostic_v1/README.md#确认集资格更正). Expected encoder work is 376 reference-angle forwards + 224 unique query/calibration forwards = 600 images; hard limits are 608 images and 900 seconds, with no training, retry, sample replacement, seed expansion, or threshold change.

`protocol.json` is the machine-readable freeze (`rotref-minimal-v1.2`). It pins the task-branch source commit, runner hash, existing P1 manifest/config, selected input receipt, official AnomalyDINO/DINOv2 commits, and DINOv2 checkpoint SHA256. The remote preflight passed all pinned file and selected-data hash checks; the checkpoint SHA is `b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9`. The five arms, images, seeds, thresholds and forward budget are frozen. The runtime caches banks and computes normalized-L2/2 distances by CUDA matrix multiply; a first-query/class parity gate compares distinct arms against pinned CPU FAISS with absolute distance tolerance `2e-5` before scoring the rest of that class.

## Preserved attempt 01

Attempt 01 used repeated CPU FAISS index builds/searches. It was stopped at 178 seconds after observed progress (2 query rows in 30 seconds) projected a run beyond the frozen 900-second cap. It produced 5 query metadata files and 168 trace NPZs, but no sealed score table, completion receipt, or interpreted result. This is an operational runtime failure, not scientific evidence. Its files and interruption receipt remain at the original remote `source/runs/stage1/` and [local interruption receipt](attempt01_interruption.json); attempt 02 has a fresh output folder and does not overwrite or resume it.

Attempt 02 (`rotref-minimal-v1.1`) completed 600 forwards in 146.64 seconds and passed 72 GPU/FAISS distance checks (maximum absolute error `1.103e-6`; zero nearest-index disagreements). It suggested nonzero-angle nearest matches on development anomaly cells, but image-metric effects were small and heterogeneous. Its equal-row single-view arm did not isolate full rotation diversity from unique bank size, so it is not a mechanism conclusion.

Attempt 03 (`rotref-minimal-v1.2`) added the equal-cardinality random token subset, completed 600 forwards in 164.86 seconds, and emitted 6,720 score rows / 120 metric groups. The GPU/FAISS distance gate passed 96 checks (maximum absolute error `1.132e-6` vs `2e-5`); one nearest-index disagreement occurred in the `capsules`, seed 43, K1 A4 probe, so exact source provenance for that probe cell is numerically ambiguous. The 1,344 A1/A2 paired score rows matched exactly.

Across the 24 class×seed×K cells, A0 vs A1 image AUROC/AP signs split 11 positive, 11 negative, and 2 ties; mean differences were `-0.00029` AUROC and `-0.00221` AP. A0 beat the single frozen A4 token subset in 19/24 AUROC and 20/24 AP cells, but this does not separate extra unique token coverage from rotation semantics, and per-class effects remain heterogeneous. Of 4,740 annotated development cells, 2,950 had an A0 nearest match from a nonzero angle with strict distance reduction; that association does not establish a semantic false match or causal detection harm. No independent confirmation, bootstrap, pixel metric, complete localization evaluation, or method GO/NO_GO was performed. See [attempt03 summary](attempt03/summary.json), [full score rows](attempt03/scores.json), [trace audit](attempt03/analysis/patch_trace_summary.json), and [artifact hashes](attempt03/evidence_manifest.json).

## Live execution

- Host: `kliang-server` / account `kgliang033`, GPU-0 `GPU-33996de9-eec4-e94b-5ce9-97e14150f401` (RTX A6000).
- Start snapshot: 48,191 MiB free, 0% GPU utilization, one unrelated 352 MiB process; run is shared and does not interfere with that process.
- Remote isolated root: `/data/disk1/home/kgliang033/runs/luna_rotref_minimal_v1_20261027/`.
- Completed attempt PID: `1131841`; PID file: `launch_fullcontrols01.pid`; log: `logs/stage1_fullcontrols01.log`.
- Output directory: `source/runs/stage1_fullcontrols01/`.
- Fresh start snapshot: GPU-0 had 48,191 MiB free, 0% utilization, and one unrelated 352 MiB process; shared GPU execution was permitted by the task rules.
- Command:

```bash
CUDA_VISIBLE_DEVICES=0 /data/disk1/home/kgliang033/venvs/aiaa3201-p1p2/bin/python \
  scripts/p1/run_rotref_minimal.py --execute-gpu \
  --user-authorization-message "User authorized stage-1 rotation-reference diagnostic on kliang-server; frozen protocol rotref-minimal-v1.2; no confirmation data." \
  --output /data/disk1/home/kgliang033/runs/luna_rotref_minimal_v1_20261027/source/runs/stage1_fullcontrols01
```

All results remain development-only. This candidate has not established a usable method; preserve it as unresolved and continue the wider Goal with a different evidence-based direction. Do not expand or retune this candidate based only on these descriptive effects.

## 查询 mask 的事后网格核对

2026-10-27 基于 attempt03 保存的GT占用和A0查询mask进行[事后复核](posthoc_query_mask_audit.json)：48张开发异常图、288个seed/K配置中，mask跨配置一致，保存结果与原trace摘要一致。3/48张图有部分标注网格被遮住（capsules 2张共33/178个标注格，pcb1 1张共8/155个；cashew与macaroni1此样本为0），没有图的全部标注格被遮住。原GT占用和mask未从图像独立重建；一个正像素即可使网格标注为阳性，且网格面积不同于像素面积。该描述不评价撤去mask的得分或因果效果，也不能外推其他类别。这里没有足够证据将普遍取消查询mask作为下一主候选；不根据这3张图调阈值。复核器为 [audit_query_mask_coverage.py](../../../scripts/p1/audit_query_mask_coverage.py)，只读取已保存的开发网格，不访问确认集。

## identity-reference 最近邻位置的事后检查

[保存trace复核](posthoc_reference_displacement.json)只使用四类48张开发异常图、K4、三个seed的未旋转A1 bank，计算kept GT格与同图kept非GT格到各自1NN的**归一化 resized-grid 坐标欧氏距离**；GT/非GT的每图中位数先在seed间平均，再按类别平均。GT格/非GT格平均中位差分别为 capsules **0.133/0.092**、cashew **0.103/0.055**、macaroni1 **0.064/0.035**、pcb1 **0.140/0.051**；44/48张图的GT中位差高于同图非GT中位差。该分析基于看过结果的开发GT；非GT未认证全正常，参考图未证明严格配准、近邻位置不同不代表语义错误，也没有正常查询图或独立确认对照。复核器 [audit_reference_displacement.py](../../../scripts/p1/audit_reference_displacement.py)只读取既存GT网格和A1近邻trace，不重跑encoder或使用确认集。可作为冻结位置约束与等容量随机对照的线索，不可写成机制结论。

## 开发 GT 文件访问表述更正

`common.verify_selection()` 在preflight和执行开始时对319个已选文件做SHA核对，其中包括48份开发GT mask，因此**评分前确实读取过这些mask的文件字节以计算哈希**。源码未在评分计算中解码或使用mask像素；selection中的图像角色和标签在评分前加载，部分runner依据异常身份决定保存哪些trace，但评分公式不依赖标签。RotRef按类别完成评分后解码该类开发GT，随后继续固定的其他类别评分；后续各轮在全部分数封存后才解码开发GT。既有某些 `scoring_seal.json` 的 `gt_masks_read_before_seal: false` 作为“文件没有被读取”的字面断言不正确，应按本更正理解；原冻结runner、协议和原始回执保留，不改写实验结果。确认预留不在所选319份文件中。来源哈希和逐轮边界见[更正回执](gt_access_clarification.json)。
