"""Render the checked macro scores and paired class directions."""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
read = lambda p: json.loads((ROOT/p).read_text())


def pct(x):
    return f"{100*x:.2f}%"


def pp(x):
    return f"{100*x:+.2f}"


def main():
    a = read("summary.json")
    r = read("receipt.json")
    assert a["status"] == r["status"] == "COMPLETE"
    table = {(q["metric"],q["contrast"]):q for q in a["macro"]}
    title = {"q0r0": "整图 → 整图库", "q0r1": "整图 → Lo 窗口库", "q1r0": "Lo 窗口 → 整图库",
             "q1r1": "Lo 窗口 → Lo 窗口库", "whole_effect": "整图查询换库：q0r1−q0r0",
             "window_effect": "窗口查询换库：q1r1−q1r0", "interaction": "差中差：窗口换库效应−整图换库效应"}
    order = tuple(title)
    metrics = ("pixel_ap","image_auroc")
    lines = ["# MVTec AD：DINOv2 单分支四格，K=4", "",
             "15 类、seed 0/1/2，固定 1,725 张测试图。只使用已有网格；四种组合各自生成热图和图像分数，去掉公共整图分支的 0.5 权重。Pixel AP 为主，Image AUROC 为次。每类先平均三个 seed，再对 15 类做 10,000 次配对重采样。", "",
             "| 组合或对照 | Pixel AP［95% 区间］ | Image AUROC［95% 区间］ |", "|---|---:|---:|"]
    for i,name in enumerate(order):
        fmt = pct if i < 4 else pp
        vals = []
        for metric in metrics:
            x = table[metric,name]
            vals.append(f'{fmt(x["mean"])} [{fmt(x["ci95_low"])}, {fmt(x["ci95_high"])}]')
        lines.append(f"| {title[name]} | {vals[0]} | {vals[1]} |")
    lines += ["", "四格为得分百分比，后三行是百分点。换库均指把整图库换成同容量 Lo 窗口库。", "",
              "| 逐类方向（用各类三 seed 平均） | Pixel AP | Image AUROC |", "|---|---:|---:|"]
    groups = {"both_positive":"两种查询均正", "both_negative":"两种查询均负",
              "same_sign":"同号合计", "expected_reversal":"真正反转：整图负、窗口正",
              "opposite_reversal":"相反反转：整图正、窗口负", "zero_in_at_least_one":"至少一项为零"}
    for k,label in groups.items():
        lines.append(f'| {label} | {a["class_directions"]["pixel_ap"][k]} | {a["class_directions"]["image_auroc"][k]} |')
    lines += ["", f'Pixel AP 差中差为正的类别：{table["pixel_ap","interaction"]["positive_classes"]}/15。',
              "正的差中差表示 Lo 库对窗口查询相对更有利；只有同一类别的两个换库效应符号相反，才算该类发生反转。", "",
              f'原融合四格核对 {r["fused_anchor_cells"]} 个类别×seed×组合，AP、AUROC 最大绝对差分别为 '
              f'{r["fused_anchor_max_abs_difference"]["pixel_ap"]:.3g}、{r["fused_anchor_max_abs_difference"]["image_auroc"]:.3g}。'
              f'独立 Whole 评估器核对 {r["whole_anchor_cells"]} 单元，最大差分别为 '
              f'{r["whole_anchor_max_abs_difference"]["pixel_ap"]:.3g}、{r["whole_anchor_max_abs_difference"]["image_auroc"]:.3g}。'
              f'AP 双分箱最大差 {r["max_ap_bin_difference"]:.3g}，超 0.001 的单元 {r["count_over_0_001"]} 个。',
              "独立整图锚点使用同一批网格和测试图，区间也仅反映这批类别的重采样。", "",
              "[协议](PROTOCOL.md) · [逐类逐 seed](class_seed.csv) · [逐类效应与符号](paired_classes.csv) · [宏平均及区间](paired_results.csv) · [回执](receipt.json) · [逐类原始回执](cells/production_receipt.json)", ""]
    (ROOT/"README.md").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
