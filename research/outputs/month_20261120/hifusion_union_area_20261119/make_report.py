"""Render the primary comparisons as Chinese Markdown from the audited CSVs."""
import csv
from pathlib import Path
from summarize import read, sha


HERE = Path(__file__).resolve().parent
RESULT = HERE / "results"
LABELS = {"tiny_le_0.1pct": "≤0.1%", "small_0.1_to_0.5pct": "0.1–0.5%",
          "medium_0.5_to_2pct": "0.5–2%", "large_gt_2pct": ">2%"}


def csvrows(name):
    with (RESULT / name).open() as f:
        return list(csv.DictReader(f))


def pp(x, sign=False):
    return format(100 * float(x), "+.2f" if sign else ".2f")


def effect(row, point="coverage_delta"):
    return f'{pp(row[point], True)} [{pp(row["ci95_low"], True)}, {pp(row["ci95_high"], True)}]'


def fmt(cols):
    return "| " + " | ".join(str(x) for x in cols) + " |"


def main():
    u = read(RESULT / "union_receipt.json")
    a = read(RESULT / "area_receipt.json")
    assert u["status"] == a["status"] == "COMPLETE"
    union = {(int(r["k"]), r["metric"]): r for r in csvrows("union_macro.csv")}
    src = {(int(r["k"]), r["query"]): r for r in csvrows("union_source_pooled.csv")}
    lines = [
        "# HiFusion：共享候选库与缺陷面积回放",
        "",
        "2026-11-19 完成。只复用封存的原始距离网格和热图；新增编码器前向次数为 0。",
        "[冻结协议](PROTOCOL.md) · [进度与来源](STATUS.md)",
        "",
        "## 同一批向量，改变索引可见性",
        "",
        "VisA 12 类，seed 0/1/2。每档 K 的两种方法各存 2×8192×K 个描述子。原始距离等权融合；混合库在拼接和平滑前逐查询取两个来源的最小距离。",
        "下面为类宏平均，得分为 %，差值为「混合库 − 同视图库」的百分点及配对类别 bootstrap 95% 区间。",
        "",
        "| K | 同视图库 Pixel AP | 混合库 Pixel AP | Pixel AP 差 | 同视图库图像 AUROC | 混合库图像 AUROC | 图像 AUROC 差 |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for k in (1,2,4,8):
        p, i = union[k,"pixel_ap"], union[k,"image_auroc"]
        lines.append(fmt([k,pp(p["matched"]),pp(p["union"]),effect(p,"union_minus_matched"),
                          pp(i["matched"]),pp(i["union"]),effect(i,"union_minus_matched")]))
    lines += ["", "严格最优来源（比例 %），并列不分摊；近并列包含严格并列。",
              "", "| K | 查询 | 整图库严格最优 | Lo 库严格最优 | 严格并列 | 相差≤2e-5 |",
              "|---:|---|---:|---:|---:|---:|"]
    for k in (1,2,4,8):
        for q,label in (("whole_queries","整图"),("lo_queries","低细节窗口")):
            r = src[k,q]
            lines.append(fmt([k,label,*[pp(r[f+"_fraction"]) for f in ("whole_only","lo_only","equal","within_2e_5")]]))
    lines += ["", f'同视图库复现原 q1r1 的 144 个配对单元，原 AP/AUROC 最大绝对差 {u["matched_original_q1r1_max_metric_abs"]:.2g}；'
              f'像素 AP 双分箱最大绝对差 {u["pixel_ap_bin_max_abs_delta"]:.2g}。',
              "[逐类逐 seed 对照](results/union_paired_classes.csv) · [逐类来源份额](results/union_source_by_class_seed.csv) · [回执](results/union_receipt.json)",
              "", "## 按 GT 连通域面积分层", "",
              "区域覆盖率（%）及配对百分点差，在分类别、seed、方法的相同测试像素 FPR=1% 处读取。每个 GT 连通域等权，seed 先平均。图像数按档去重，同一图可出现在多个面积档。",
              "", "| 数据集 | K | 面积 / 448² | 区域 / 图像 | Whole | HiCrop | HiFusion | HiFusion−Whole | HiFusion−HiCrop |",
              "|---|---:|---|---:|---:|---:|---:|---:|---:|"]
    mac = {(r["dataset"],int(r["k"]),r["area_bin"],r["arm"]):r for r in csvrows("area_macro.csv") if float(r["fpr"])==.01}
    dif = {(r["dataset"],int(r["k"]),r["area_bin"],r["arm_a"],r["arm_b"]):r for r in csvrows("area_paired.csv") if float(r["fpr"])==.01}
    for data, ks in (("visa",(1,2,4,8)),("mvtec",(4,))):
        for k in ks:
            for b,label in LABELS.items():
                q = data,k,b
                w,c,h = [mac[q+(x,)] for x in ("Whole","HiCrop","HiFusion")]
                lines.append(fmt([data,k,label,f'{w["components"]} / {w["images"]}',pp(w["coverage"]),pp(c["coverage"]),
                                  pp(h["coverage"]),effect(dif[q+("HiFusion","Whole")]),effect(dif[q+("HiFusion","HiCrop")])]))
    lines += ["", "VisA K=4 分辨率对照，固定像素 FPR=1%。差值及区间均为百分点。",
              "", "| 面积 / 448² | Whole-840 | Whole-840−Whole | HiFusion−Whole-840 |", "|---|---:|---:|---:|"]
    for b,label in LABELS.items():
        q = ("visa",4,b)
        lines.append(fmt([label,pp(mac[q+("Whole840",)]["coverage"]),effect(dif[q+("Whole840","Whole")]),effect(dif[q+("HiFusion","Whole840")])]))
    lines += ["", f'两种直方图分辨率下覆盖率最大绝对差 {100*a["coverage_double_bin_max_abs_delta"]:.4f} 个百分点，'
              f'边界 bin FPR 最大跨度 {100*a["boundary_fpr_bracket_max_width"]:.4f} 个百分点；边界按比例计入。',
              "区间按类别配对重采样，条件于现有测试图和三个参考选择；各面积档包含的类别构成可能不同。",
              "[三个 FPR 的完整配对表](results/area_paired.csv) · [逐类各 seed](results/area_class_seed.csv) · [逐类配对](results/area_paired_classes.csv) · [回执](results/area_receipt.json)",
              ""]
    (HERE/"README.md").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
