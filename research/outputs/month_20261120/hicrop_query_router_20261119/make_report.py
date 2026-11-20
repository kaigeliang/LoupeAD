"""Render the finished router analysis from audited output tables."""
import csv
import json
from pathlib import Path


ROOT=Path(__file__).resolve().parent


def rows(name):
    with (ROOT/name).open() as f:
        return list(csv.DictReader(f))


def pct(x):
    return f"{100*float(x):.2f}"


def pp(x):
    return f"{100*float(x):+.2f}"


def delta(r):
    return f'{pp(r["difference"])} [{pp(r["ci95_low"])}, {pp(r["ci95_high"])}]'


def main():
    macro=rows("macro.csv")
    effects={(r["dataset"],r["k"],r["metric"],r["comparison"]):r for r in rows("paired_effects.csv")}
    audit=json.loads((ROOT/"receipt.json").read_text())
    assert audit["status"]=="COMPLETE"
    s=["# HiCrop query router：冻结缓存回放", "",
       "在 VisA 12 类、MVTec AD 15 类恢复原 HiCrop 与等权 HiFusion，并评测每图路由与 128 次同频率随机切换。"
       "使用 K=1/2/4/8、seed 0/1/2 和固定正常校准图；零编码。",
       "", "**选图结论。** VisA 四档均低于同频随机均值，K=2/4 的类别配对区间完全为负。"
       "MVTec 四档高于随机均值，但配对区间均跨零，而且 Router 在两套数据集的八档都未超过固定 HiCrop 的 Pixel AP。"
       "这个规则没有提供可跨数据集复用的选图收益。图像 AUROC 则由固定 HiFusion 在两套数据集的八档中领先。",
       "", "四臂按相同图像分数和 pooled 像素 AP 评估。以下得分与触发率单位是 %，随机列为 128 次的实测均值。",
       ""]
    for metric,label in (("pixel_ap","Pixel AP"),("image_auroc","Image AUROC")):
        s += [f"## {label}", "", "| 数据集 | K | HiCrop | HiFusion | Router | Random | Router−HiCrop [95%] | Router−HiFusion [95%] | Router−Random [95%] | 触发率 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for r in macro:
            if r["metric"]!=metric:
                continue
            q=(r["dataset"],r["k"],metric)
            cells=[r["dataset"],r["k"],*[pct(r[a]) for a in ("HiCrop","HiFusion","Router","Random")],
                   *[delta(effects[q+("Router−"+a,)]) for a in ("HiCrop","HiFusion","Random")],pct(r["trigger_rate_class_macro"])]
            s.append("| "+" | ".join(cells)+" |")
        s.append("")
    s += ["差值均为百分点。区间是先平均三个参考 seed，再对类别做 10,000 次配对重采样的描述性区间。",
          "", "## 触发与随机分布", "",
          "各 cell 的随机分配与 Router 触发数完全相等，且不按标签分层。"
          "表内正常/异常触发率仅用于事后解释，按测试查询加权。",
          "", "| 数据集 | K | 正常触发率 % | 异常触发率 % | 空交叠（校准 / 测试） | Random 宏 AP 中间 95%（%） | 随机 AP ≥ Router 次数 |",
          "|---|---:|---:|---:|---:|---:|---:|"]
    for r in macro:
        if r["metric"]!="pixel_ap":
            continue
        s.append("| "+" | ".join([r["dataset"],r["k"],pct(r["normal_trigger_rate_query_weighted"]),
            pct(r["abnormal_trigger_rate_query_weighted"]),f'{r["empty_cal"]} / {r["empty_test"]}',
            f'{pct(r["Random_macro_draw_p025"])}–{pct(r["Random_macro_draw_p975"])}',
            f'{int(round(128*float(r["Random_macro_draw_fraction_ge_router"])))}/128'])+" |")
    s += ["", "随机分布描述固定测试集内、同触发次数的抽样波动；与类别配对区间含义不同。",
          "", "## 核验与数据", "",
          "固定臂的 AP 锚点最大差（HiCrop / HiFusion，原锚点可能使用不同分箱范围）："+
          " / ".join(f'{audit["fixed_arm_anchor_max_abs_delta"][x]:.6g}' for x in ("C_ap","F_ap"))+"；图像 AUROC 锚点最大差："+
          " / ".join(f'{audit["fixed_arm_anchor_max_abs_delta"][x]:.4g}' for x in ("C_auc","F_auc"))+"。",
          "双分箱 AP 最大绝对差（HiCrop / HiFusion / Router / Random）："+
          " / ".join(f'{v:.6g}' for v in audit["max_abs_ap_dual_bin_delta"].values())+"；≥0.001 的对应单元数："+
          " / ".join(str(v) for v in audit["ap_bin_review_count"].values())+"。",
          f'MVTec bottle 的原始 1,666 万像素精确排序核验（固定两臂、路由、首个随机分配），最大 AP 差 '
          f'{audit["exact_ap_audit_max_abs_error"]:.6g}。分歧投影通过 6 张校准图的独立逐像素核对。',
          "", "[协议](PROTOCOL.md) · [逐类逐 seed](class_seed.csv) · [逐类](class_summary.csv) · [分 seed 宏平均](seed_macro.csv) · "
          "[配对区间](paired_effects.csv) · [128 次宏分布](random_macro_draws.csv) · [宏平均分箱灵敏度](pixel_ap_bin_sensitivity.csv) · [回执](receipt.json)",
          "", "每个 cell 的两档 AP 全部抽样值、128 个随机查询子集、路由阈值及触发查询、输入指纹均在 `cells/`。", ""]
    (ROOT/"README.md").write_text("\n".join(s))


if __name__=="__main__":
    main()
