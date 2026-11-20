"""Write the comparable timing table with the original paired measurements."""
import json
from pathlib import Path

R=Path(__file__).resolve().parent
read=lambda p:json.loads((R/p).read_text())


def main():
    s=read("summary.json")
    r=read("receipt.json")
    out=s["summary"]
    assert s["status"]==r["status"]=="COMPLETE_SHARED_DEVICE"
    old="HiFusion"
    new="HiCrop"
    lines=["# HiCrop 与 HiFusion：同机配对计时", "",
           f'主机 {r["host"]}（TAI），{r["gpu_name"]}，GPU 0。VisA 12 类、K=4、seed 0，'
           "每类相同 4 张参考和 20 张正常查询，两个交叉顺序的轮次。每臂 24 次重建、480 次单图查询。",
           "", "| 指标 | HiCrop | HiFusion | HiCrop 节省 | 节省占 HiFusion |",
           "|---|---:|---:|---:|---:|"]
    for field,key,name,f in (("build_s","mean","建库均值（秒/类）",3),("build_s","median","建库中位数（秒/类）",3),
                            ("query_ms","median","单图延迟中位数（ms）",2),("query_ms","mean","单图延迟均值（ms）",2),
                            ("query_ms","p95","单图延迟 P95（ms）",2)):
        gain=out["saving"][field][key]
        lines.append(f'| {name} | {out[new][field][key]:.{f}f} | {out[old][field][key]:.{f}f} | '
                     f'{gain["absolute"]:.{f}f} | {gain["percent_of_HiFusion"]:.2f}% |')
    lines += ["", f'按同一轮、同一类别、同一张图一一相减，单图节省的中位数为 {out["paired_query_saving_ms"]["median"]:.2f} ms；'
              "和上表两个总体中位数之差是两个统计量。"
              "建库包括新解码、旋转、编码、归一化、拼接和 GPU 就绪；推理包括新解码到最终 448 热图与图像分数。"
              "模型加载、预热及对拍在计时之外。普通文件系统页缓存可能保留文件字节，像素仍每次重新解码。",
              "", "| 轮次 | HiCrop 建库均值 s | HiFusion 建库均值 s | HiCrop 查询中位数 ms | HiFusion 查询中位数 ms |",
              "|---|---:|---:|---:|---:|"]
    for k, a in s["rounds"].items():
        lines.append(f'| {k} | {a[new]["build_s"]["mean"]:.3f} | {a[old]["build_s"]["mean"]:.3f} | '
                     f'{a[new]["query_ms"]["median"]:.2f} | {a[old]["query_ms"]["median"]:.2f} |')
    bounds={}
    for a in (new,old):
        x=[v[a]["query_ms"]["median"] for v in s["classes"].values()]
        bounds[a]=(min(x),max(x))
    m=s["monitoring"]
    lines += ["", f'12 类的双轮合并中位延迟范围：HiCrop {bounds[new][0]:.2f}–{bounds[new][1]:.2f} ms，'
              f'HiFusion {bounds[old][0]:.2f}–{bounds[old][1]:.2f} ms。'
              "逐类、逐轮的建库和查询波动见 CSV。",
              "", "HiCrop：1 库、131,072 个裁块 token（192 MiB FP32 张量）；HiFusion：2 库、"
              "131,072 个裁块 + 32,768 个整图 token（240 MiB）。两臂每图都编码整图供 PCA 前景掩码，"
              "也都编码四个窗口。HiCrop 省掉整图库的建库、搜索与热图融合。",
              "", f'设备共享：{m["sample_seconds"]} 秒的逐进程遥测，其他计算进程 SM 用量的中位/P95/最大分别为 '
              f'{m["other_sm_pct"]["median"]:.1f}% / {m["other_sm_pct"]["p95"]:.1f}% / {m["other_sm_pct"]["maximum"]:.1f}%。'
              "没有调整、暂停其他作业，结论只比较本次同机结果。", "",
              "| 轮次 | HiCrop 区块其他作业 SM 中位 / P95 | HiFusion 区块其他作业 SM 中位 / P95 |",
              "|---|---:|---:|"]
    for rnum, arms in s["monitoring_by_round_and_arm"].items():
        def occupancy(arm):
            v=arms[arm]["other_sm_pct"]
            return f'{v["median"]:.1f}% / {v["p95"]:.1f}%'
        lines.append(f"| {rnum} | {occupancy(new)} | {occupancy(old)} |")
    lines += ["", "48 个类×轮次×臂各核验两张查询，共 96 项，与冻结缓存对拍。"
              f'最大热图差 {r["map_parity_max_abs"]["map"]:.3g}，最大图像分数差 {r["map_parity_max_abs"]["image_score"]:.3g}，'
              "掩码逐像素相同。两臂输出路径与原实现和缓存的烟测均通过。",
              "", "[协议](PROTOCOL.md) · [原始计时](timing_raw.json) · [逐类逐轮](class_round_arms.csv) · "
              "[配对差](paired_class_round.csv) · [完整汇总](summary.json) · [核验回执](receipt.json)", ""]
    (R/"README.md").write_text("\n".join(lines))


if __name__=="__main__":
    main()
