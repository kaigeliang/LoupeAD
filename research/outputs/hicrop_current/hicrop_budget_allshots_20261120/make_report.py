"""Render the main paired table, shot comparisons and timing from the sealed CSVs."""
import csv
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent


def tab(name):
    with (HERE/name).open() as f:
        return list(csv.DictReader(f))


def pp(x):
    return f"{float(x):+.2f}"


def effect(r):
    return f'{pp(r["delta_pp"])} [{pp(r["lo"])}, {pp(r["hi"])}]'


def main():
    rec=json.loads((HERE/"receipt.json").read_text())
    assert rec["status"]=="COMPLETE"
    main_metric="pixel_ap"
    effects={(r["dataset"],int(r["k"]),r["metric"],r["effect"]):r for r in tab("paired_effects.csv")}
    compare={(r["dataset"],int(r["k"]),r["metric"],r["effect"]):r for r in tab("paired_vs_k4.csv")}
    lines=["# HiCrop 与 Whole‑840：四档参考预算",
           "",
           "VisA 12 类、MVTec AD 15 类，冻结三组嵌套参考（seed 0/1/2）。对比 DINOv2 末层下的余弦 1-NN 和中心化 99% PCA 残差。"
           "K=4 直接导入旧锚点，K=1/2/8 仅补缺失分支、复用 HiCrop 原生 NN 网格。每档每种方法在同一类和 seed 内配对。",
           "",
           "| 数据集 | K | ΔNN | ΔPCA | ΔPCA−ΔNN |",
           "|---|---:|---:|---:|---:|"]
    for ds in ("visa","mvtec"):
        for k in (1,2,4,8):
            cells=[effect(effects[ds,k,main_metric,a]) for a in ("nn","pca","pca_minus_nn")]
            lines.append(f"| {ds} | {k} | "+" | ".join(cells)+" |")
    lines += ["", "Δ 为 **HiCrop − Whole‑840** 的 Pixel AP（百分点）；方括号为按类先平均三个 seed，再做 10,000 次配对类别重采样的 95% 区间。", ""]
    for ds in ("visa","mvtec"):
        rr=[effects[ds,k,main_metric,"pca_minus_nn"] for k in (1,2,4,8)]
        neg=[str(r["k"]) for r in rr if float(r["delta_pp"])<0]
        interval=[str(r["k"]) for r in rr if float(r["hi"])<0]
        crosses=[str(r["k"]) for r in rr if float(r["lo"])<=0<=float(r["hi"])]
        lines.append(f"- {ds}：差中差均值为负的档位：{', '.join(neg) or '无'}；"
                     f"95% 区间完全在零以下：{', '.join(interval) or '无'}；"
                     f"区间跨零：{', '.join(crosses) or '无'}。")
    lines += ["", "比较不同 shot 需要直接配对相减；不能从一个区间跨零、另一个不跨零推断二者不同。",
              "", "| 数据集 | K | 差中差相对 K=4 的变化（百分点） |", "|---|---:|---:|"]
    for ds in ("visa","mvtec"):
        for k in (1,2,8):
            lines.append(f"| {ds} | {k} | {effect(compare[ds,k,main_metric,'pca_minus_nn'])} |")
    lines += ["", "次要指标 Image AUROC、Pixel AUROC、AUPRO@0.30、Tiny coverage（1–200 像素的区域等权覆盖率，1% Pixel FPR）"
              "保存在同一评分表。区间反映现有开发数据上的类别重采样。",
              "", "### 独立查询计时", "",
              "| 数据集 | K | 评分 | Whole‑840 中位 / P95 ms | HiCrop 中位 / P95 ms |",
              "|---|---:|---|---:|---:|"]
    t={(r["dataset"],int(r["k"]),r["rule"],r["geometry"]):r for r in tab("timing_summary.csv")}
    def pair(x):
        return f'{float(x["median_ms"]):.2f} / {float(x["p95_ms"]):.2f}'
    for ds in ("visa","mvtec"):
        for k in (1,2,8):
            for rule in ("nn","pca"):
                lines.append(f"| {ds} | {k} | {rule} | {pair(t[ds,k,rule,'w840'])} | {pair(t[ds,k,rule,'crop'])} |")
    lines += ["", "K=1/2/8 的计时是 kliang-server 同一共享 RTX A6000 上独立的 seed 0、batch=1、每类 20 张正常图的同步解码到分数，"
              "不含建库、模型初始化、2 张预热，也不使用共享查询生产时长。",
              "K=4 计时保留[旧实验的设备和协议边界](../hicrop_budget_study_20261120/RESULTS.md)，不与本次跨主机相减。",
              "", "K=4 VisA NN 的像素排名保留旧动态分箱，其余各档使用冻结 4-shot evaluator，"
              "逐行来源已标明。原 4-shot 结果及回执未改动。", "",
              "[协议](protocol.md) · [宏平均](macro_arms.csv) · [逐类逐 seed](class_seed_metrics.csv) · [类别配对](class_effects.csv) · "
              "[全部指标与区间](paired_effects.csv) · [shot 相对 K4 的变化](paired_vs_k4.csv) · "
              "[逐图独立计时](timing_raw.csv) · [核验回执](receipt.json)", ""]
    for ds,r in rec["resource_by_dataset"].items():
        lines += [f'- {ds} 生产段逐进程 GPU 采样：每 {r["step_seconds"]} 秒一次，{r["production_samples"]} 个时间点；'
                  f'其他计算进程报告的 SM 活跃度中位/P95/最大为 '
                  f'{r["other_compute_sm_pct_median"]:.1f}% / {r["other_compute_sm_pct_p95"]:.1f}% / {r["other_compute_sm_pct_max"]}%。']
    recovery=json.loads((HERE/"mask_recovery_receipt.json").read_text())
    n=sum(c["different_queries"] for c in recovery["classes"])
    elems=sum(c["different_elements"] for c in recovery["classes"])
    lines += ["", f'VisA 的最后两类评分统一读取封存前景掩码；重建在线掩码时共 {n} 张图、{elems} 个原生网格位置不同。'
                 "这个修复保持同一张原始掩码用于四臂，计时仍走在线掩码。"
                 "详见[恢复日志及哈希](mask_recovery_receipt.json)。", ""]
    (HERE/"README.md").write_text("\n".join(lines))


if __name__=="__main__":
    main()
