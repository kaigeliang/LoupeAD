"""Regenerate the measured tables and paired category-bootstrap intervals from verified studies."""
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
IMG = ("image_auroc", "image_ap", "image_f1_max", "matched_recall", "q95_recall", "q95_fpr")
PIX = ("pixel_auroc", "pixel_ap", "aupro_030", "pixel_f1_max")
SHOTS = (1,2,4,8)


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def load(kind, dataset, leaf, method):
    rows = []
    for folder in sorted((ROOT/"metrics").glob(kind+dataset+"_*")):
        if (folder/"verified.json").is_file() and (folder/leaf).is_file():
            rows.extend(r for r in read(folder/leaf) if r["method"] == method)
    return rows


def keyed(rows, fields):
    result = {tuple(r[f] for f in fields): r for r in rows}
    assert len(result)==len(rows)
    return result


def pct(v): return f"{100*float(v):.2f}"


def emit(header, rows):
    return "\n".join(["| "+" | ".join(header)+" |", "|"+"|".join(["---"]*len(header))+"|",
                     *["| "+" | ".join(map(str,row))+" |" for row in rows]])


def current(ds, leaf, fields):
    folder = ROOT/"metrics"/f"prominence_{ds}"
    if not (folder/"verified.json").is_file(): return {}
    images = keyed([r for r in read(folder/leaf) if r["method"]=="guided_prominence"],fields)
    pixels = keyed(load("boundary_",ds,leaf,"guided_product"),fields)
    for key in images.keys() & pixels.keys():
        for m in PIX:
            images[key][m]=pixels[key][m]
            if m+"_sd" in pixels[key]: images[key][m+"_sd"]=pixels[key][m+"_sd"]
    return {key:images[key] for key in images.keys() & pixels.keys()}


def paired(left,right,metric,tag,ds):
    pairs=[]
    for k in SHOTS:
        keys=sorted(key for key in left.keys() & right.keys() if key[0]==str(k))
        if not keys: continue
        fields={}
        for _,cat,s in keys:
            key=str(k),cat,s
            fields.setdefault(cat,[]).append(100*(float(left[key][metric])-float(right[key][metric])))
        assert all(len(v)==3 for v in fields.values()) and len(fields)==(12 if ds=="visa" else 15)
        samples=np.array([np.mean(v) for v in fields.values()])
        rng=np.random.default_rng(20261120)
        boot=rng.choice(samples,(10000,len(samples)),replace=True).mean(1)
        lo,hi=np.quantile(boot,[.025,.975])
        pairs.append(dict(dataset=ds,k=k,comparison=tag,metric=metric,delta_pp=samples.mean(),low95_pp=lo,
                          high95_pp=hi,categories_improved=int((samples>0).sum()),categories=len(fields)))
    return pairs


def external():
    home=ROOT.parent/"strong_baselines_20261118"
    ours=current("visa","per_seed.csv",("k","seed"))
    rows=[]
    for k in SHOTS:
        kr=str(k)
        base=ours[kr,"0"]
        sfile="visa_1-4" if k in (1,4) else "visa_2-8"
        controls=read(ROOT/"semantic"/sfile/"per_seed.csv")
        scores=("image_auroc","image_ap","pixel_auroc","pixel_ap","aupro_030","matched_recall")
        rows.append([k,"HiCrop",*[pct(base[f]) for f in scores]])
        for label,kind,root in (("GATE-AD","gate",home/"gatead"),("FoundAD","foundad",
                             home/"foundad"/("course_eval_seed0_k8_v1" if k==8 else "course_eval_seed0_k124_v1"))):
            result=json.loads((root/"results.json").read_text())
            assert result["seed"]==0
            row=result["summary"]["visa12"][kr].copy()
            check=next(v for v in controls if (v["k"],v["seed"],v["method"],v["comparison"])==(kr,"0",kind,kind))
            assert abs(float(check["matched_fpr"])-float(base["matched_fpr"]))<1e-12
            assert abs(float(check["image_auroc"])-row["image_auroc"])<1e-9
            row["matched_recall"]=check["matched_recall"]
            rows.append([k,label,*[pct(row[f]) for f in scores]])
    return rows


def independent_reference_results():
    root=ROOT/"public"
    coverage=root/"metrics/verified.json"
    if not coverage.is_file():return []
    metrics=read(root/"metrics/summary.csv")
    author=read(root/"author/per_seed.csv")
    fields=("image_auroc","image_ap","matched_recall","pixel_auroc","pixel_ap","aupro_030","pixel_f1_max")
    names={"hicrop":"HiCrop 视觉","hicrop_verdict":"HiCrop + 全部判断","whole_subspace":"SubspaceAD","whole_verdict":"SubspaceAD + VerdictAD"}
    table=[]
    for k in (1,2,4):
        for m in ("whole_subspace","whole_verdict","hicrop","hicrop_verdict"):
            row=next(x for x in metrics if x["method"]==m and x["k"]==str(k))
            table.append([k,names[m],*[pct(row[f]) for f in fields]])
        rows={r["method"]:r for r in metrics if r["k"]==str(k)}
        table.append([k,"HiCrop + 仅图像判断",*[pct(rows["hicrop_verdict" if f in fields[:3] else "hicrop"][f]) for f in fields]])
    original=[]
    for k in (1,2,4):
        for m,name in (("subspacead","SubspaceAD"),("dinov2l","DINOv2-L"),("anomalydino","AnomalyDINO"),("patchcore","PatchCore")):
            selected=[v for v in author if v["dataset"]=="visa" and v["k"]==str(k) and v["method"]==m and v["verdict"]=="1"]
            assert len(selected)==3
            original.append([k,name+" + VerdictAD",*[pct(np.mean([float(r[f]) for r in selected])) for f in ("image_auroc","image_ap","pixel_auroc","aupro_030")]])
    sections=["## 作者公布的 VisA 参考图",
            "12 类、2,162 张相同的测试图。1/2-shot 的三个公开 seed 为 42、43、44，4-shot 为 42、43、45。108 组正常参考均逐图匹配。完整判断使用作者发布的两种图像 logits 和 32 个窗口。仅图像判断只采用前两项，定位沿用 HiCrop。这个选择来自该批 VisA 数据上的窗口消融。标签用于评价，测试图在课程开发阶段已经观察过。[冻结协议](public_protocol.md) · [原始逐 seed](public/metrics/per_seed.csv) · [公开参考清单](public/manifest.json)",
            emit(["Shot","方法","图像 AUROC","图像 AP","同误报召回","像素 AUROC","像素 AP","AUPRO","像素 F1max"],table),
            "作者原始评估日志使用同一组参考图和其评估器。这里对公开三个 seed 的百分数重新求均值。上表使用项目的 448×448 评估器和该模型原有的增强随机序列。[作者逐 seed 日志](https://github.com/sgstq0811/VerdictAD-Jev-AD/tree/a0687b862a93512b53d1c547bfa01318a79201db/logs) · [提取出的数值](public/author/per_seed.csv)",
            emit(["Shot","作者日志中的方法","图像 AUROC","图像 AP","像素 AUROC","AUPRO"],original)]
    audit=root/"native_metrics"
    if (audit/"verified.json").is_file():
        measured=read(audit/"summary.csv")
        nrows=[]
        for k in (1,2,4):
            pairs={r["method"]:r for r in measured if r["k"]==str(k)}
            for m,label in (("hicrop","HiCrop 视觉"),("hicrop_verdict","HiCrop + 完整 VerdictAD"),("both","HiCrop + 仅图像判断")):
                x=pairs["hicrop_verdict"] if m=="both" else pairs[m]
                y=pairs["hicrop"] if m=="both" else x
                nrows.append([k,label,pct(x["image_auroc"]),pct(x["image_ap"]),pct(y["pixel_auroc"]),pct(y["aupro_030"])])
        sections+=["### 原作者 672 像素评估器",
                   "将 HiCrop 原生热图变换至作者评估画布，按其导出格式存为 float16。直接运行固定版本的 VerdictAD evaluate.py，计算精确 AUROC、AP 与原版 SubspaceAD 的 300 阈值 AUPRO。仅图像判断使用同一次复核中的决策图像分数和原 HiCrop 热图。这个组合是在观察 VisA 窗口消融后选定。[协议](public_native_protocol.md) · [作者原评估器](public/author/native/evaluate.py) · [108 组抽样复核](public/native_metrics/verified.json)",
                   emit(["Shot","方法","图像 AUROC","图像 AP","像素 AUROC","AUPRO"],nrows),
                   "同一评估器、同一组公开参考上，仅用图像判断的 HiCrop 在 12 个 shot 与指标组合中均超过作者日志的最高三 seed 均值。相对各档最高对照，1/2/4-shot 的图像 AUROC 优势为 0.85/0.70/0.51 个百分点，图像 AP 为 0.75/0.63/0.56，像素 AUROC 为 0.24/0.27/0.28，AUPRO 为 0.95/0.89/0.83。比较范围覆盖发布日志中四种检测器的原版和加判断器版。"]
    return sections


def candidate_results():
    folder=ROOT/"metrics/fallback"
    if not (folder/"verified.json").is_file():
        return []
    paired=read(folder/"summary.csv")
    scores=("image_auroc","image_ap","matched_recall","pixel_auroc","pixel_ap","aupro_030","pixel_f1_max")
    rows=[]
    for ds,title in (("visa","VisA12"),("mvtec","MVTec AD")):
        for k in SHOTS:
            r=next(x for x in paired if (x["dataset"],x["k"],x["method"])==(ds,str(k),"normal_fallback"))
            rows.append([title,k,*[pct(r[f]) for f in scores]])
    result=["## 可从 RGB 运行的视觉候选",
            "图像头使用固定半背景热图的峰值。定位头从 K 张正常图上估计前景和背景的颜色可分性以及掩码的边界覆盖。平均可靠度低于 0.25 时，裁块定位保留整幅图。阈值来自 1/4-shot 开发结果，在比较 2/8-shot 之前已固定。四档都使用同一规则。下面是 324 个类别、shot、seed 配置的实测值。[逐类指标](metrics/fallback/per_class_seed.csv) · [全部正常图的路由](metrics/fallback/routes.json) · [冻结规则](fallback_protocol.md)",
            emit(["数据集","Shot","图像 AUROC","图像 AP","同误报召回","像素 AUROC","像素 AP","AUPRO","像素 F1max"],rows),
            "60 个配置启用全图定位，来自 MVTec 的 carpet、grid、leather、tile、wood。MVTec 2/8-shot 相对原固定热图的像素 AP 改善 1.48 / 1.41 个百分点，AUPRO 改善 0.39 / 0.37 个百分点。VisA 课程 144 个配置全部保留固定热图。图像排名在两个数据集完全一致。"]
    if (ROOT/"public/fallback_routes.json").is_file():
        pub=json.loads((ROOT/"public/fallback_routes.json").read_bytes())
        assert pub["full_draws"]==0 and len(pub["draws"])==108
        result.append(f"独立计算 VerdictAD 公开 VisA 参考的 {pub['normal_images']} 张正常图后，108 次抽样全部使用固定热图，最低可靠度为 {min(v['mean_reliability'] for v in pub['draws']):.3f}。对应的视觉与决策结果列在作者公开参考一节。[公开参考路由回执](public/fallback_routes.json)")
    if (ROOT/"checks/fallback_rgb_visa_candle_k4_s1.json").is_file():
        result.append("从 RGB 重算的 12 张输入涵盖 MVTec wood 2-shot、grid 8-shot 以及 VisA candle 4-shot。对照每个图像分数和测试热图，并逐项核验运行入口的正常参考可靠度。[wood](checks/fallback_rgb_mvtec_wood_k2_s1.json) · [grid](checks/fallback_rgb_mvtec_grid_k8_s2.json) · [candle](checks/fallback_rgb_visa_candle_k4_s1.json)")
    result.append("```sh\nbash worker.sh GPU_UUID predict.py --reference normal1.png normal2.png --query query1.png --localization normal-fallback --output new_predictions\n```")
    native=ROOT/"checks/clef_raw_decisions.json"
    entry=ROOT/"checks/clef_rgb_entry.json"
    if native.is_file() and entry.is_file():
        exact=json.loads(native.read_bytes())
        e=json.loads(entry.read_bytes())
        draws=exact["examples"]
        err_free=max(abs(r["rgb_free"]-r["author_free"]) for r in draws)
        err_ref=max(abs(r["rgb_ref"]-r["author_ref"]) for r in draws)
        result+=["### 从原始 RGB 运行多模态判断器",
                 f"使用已校验的 Cloudflare/clef-flash 权重、作者提示和 896 像素查询，从 VisA 与 MVTec 的四张 RGB 重算整图判断。相对公开缓存，无参考 logit 的最大绝对偏差为 {err_free:.4f}，有参考 logit 为 {err_ref:.4f}。下面的完整入口在 VisA 两张图上从参考图一并生成分数与热图。热图相对 RMS 偏差最大为 {max(x['heatmap_relative_rms'] for x in e['examples']):.2e}，原生模型与发布 logit 导致的最终图像分数最大相对差为 {100*max(x['combined_relative'] for x in e['examples']):.2f}%。[权重校验](checks/clef_offline_snapshot.json) · [真实 RGB 判断](checks/clef_raw_decisions.json) · [端到端回执](checks/clef_rgb_entry.json)",
                 "```sh\npython predict_decision.py --gpu GPU_UUID --category candle --reference normal1.png --query query1.png --output new_predictions\n```"]
    return result


def main():
    out=ROOT/"metrics"
    report=["# HiCrop 少样本异常检测实验",
      "当前固定模型以四个重叠裁块检索正常纹理，用独立的整图正常子空间判断结构偏差。像素图先使用查询 RGB 引导裁块距离的插值，再与整图残差作 2∶1 的加权几何平均。图像分数在两个分支几何均值上乘以 √(引导热图的最高 1% 均值 / 该图均方根)。每个类别只用同一组 K 张正常参考，全部类别和 shot 共用参数。[双分支协议](protocol.md) · [定位协议](boundary_protocol.md) · [图像峰值协议](prominence_protocol.md) · [RGB 预测实现](predict.py)",
      "表内是每个 seed 先按类别宏平均后再对三个 seed 求均值，单位为百分数。Recall@FPR≤5% 对同类各方法匹配相同测试正常误报数。q95 来自另外 20 张正常图，只决定单独列出的报警点。最大 F1 由测试曲线给出。两个数据集均有开发暴露。"]
    report+=candidate_results()
    if (ROOT/"foundad_protocol/identity.json").is_file():
        report.append("已按类别、训练或测试划分、正常或异常和原始文件名逐项匹配 RealNet 的 VisA 清单：8,659 张训练图和 2,162 张测试图的身份完全一致。FoundAD 仓库自带的两张 chewinggum 示例也得到相同的 SHA-256。FoundAD 论文的参考抽样和经格式处理的整套掩码仍需核验，因此不能把论文分差归因于测试图片选择。[身份核验](foundad_protocol/identity.json) · [RealNet 官方清单](https://github.com/cnulab/RealNet/tree/09e60a2ec50aa11560382c5961f1711088ed713a/data/VisA/samples)")
    effects=[]
    for ds,title in (("visa","VisA12"),("mvtec","MVTec AD")):
        mean=current(ds,"summary.csv",("k",))
        report.append("## "+title+" 的固定半背景对照")
        if not mean:
            report.append("完整三 seed 的引导热图评估回执仍待生成。")
            continue
        table=[]
        for k in SHOTS:
            row=mean[str(k),]
            table.append([k,*[pct(row[f]) for f in (*IMG[:4],*PIX,*IMG[4:])]])
        report.append(emit(["Shot","图像 AUROC","图像 AP","图像 F1max","同误报召回","像素 AUROC","像素 AP","AUPRO@0.30","像素 F1max","q95 召回","q95 FPR"],table))
        fields=("k","category","seed")
        left=current(ds,"per_class_seed.csv",fields)
        old=keyed(load("",ds,"per_class_seed.csv","local_hard"),fields)
        first=keyed(load("",ds,"per_class_seed.csv","hicrop_global"),fields)
        for m in ("image_auroc","matched_recall"):
            effects+=paired(left,old,m,"third_last_local",ds)
        for m in ("image_auroc","matched_recall",*PIX):
            effects+=paired(left,first,m,"coarse_product",ds)
        ref=read(ROOT.parent/"hicrop_cross_encoder_20261119"/"support_per_class_seed.csv")
        half=keyed([r for r in ref if r["dataset"]==ds and r["encoder"]=="v3" and r["support"]=="soft"],fields)
        for m in ("pixel_ap","pixel_auroc","aupro_030"):
            effects+=paired(left,half,m,"previous_two_depth_half",ds)
        report.append("相对旧倒数第三层图像读出的差值，单位为百分点。括号为先在类别内平均三个 seed、再对类别配对重采样 10,000 次所得的描述性 95% 区间。")
        delta=[]
        for k in SHOTS:
            row=[k]
            for m in ("image_auroc","matched_recall"):
                e=next(x for x in effects if (x["dataset"],x["k"],x["metric"],x["comparison"])==(ds,k,m,"third_last_local"))
                row.append(f'{e["delta_pp"]:+.2f} [{e["low95_pp"]:+.2f}, {e["high95_pp"]:+.2f}]')
                row.append(f'{e["categories_improved"]}/{e["categories"]}')
            delta.append(row)
        report.append(emit(["Shot","Δ 图像 AUROC","改善类别","Δ 同误报召回","改善类别"],delta))
        whole_folder=out/("whole_"+ds)
        if (whole_folder/"verified.json").exists():
            whole_img=keyed(load("",ds,"summary.csv","whole_subspace"),("k",))
            whole_pix=keyed(read(whole_folder/"summary.csv"),("k",))
            items=[]
            for k in SHOTS:
                key=(str(k),)
                w=dict(whole_img[key],**{f:whole_pix[key][f] for f in PIX})
                items.append([k,*[f"{100*(float(mean[key][f])-float(w[f])):+.2f}"
                                 for f in ("image_auroc","matched_recall","pixel_auroc","pixel_ap","aupro_030","pixel_f1_max")]])
            report.append("同一 K 张正常图下，HiCrop 相对单独完整 SubspaceAD 分支的差值，单位为百分点。两者的图像排名使用同一误报预算，像素图使用同一掩码及两套直方图精度复核。[整图原始定位](metrics/whole_"+ds+"/summary.csv)")
            report.append(emit(["Shot","Δ 图像 AUROC","Δ 同误报召回","Δ 像素 AUROC","Δ 像素 AP","Δ AUPRO","Δ 像素 F1max"],items))
        cal_folder=out/("calibration_"+ds)
        if (cal_folder/"verified.json").exists():
            cal=keyed(read(cal_folder/"summary.csv"),("k","threshold_rule"))
            rows=[]
            for k in SHOTS:
                rows.append([k,*[pct(cal[(str(k),name)][f]) for name in ("linear_q95","split_conformal_5pct")
                                                 for f in ("recall","fpr")]])
            report.append("将阈值固定在每类另外 20 张正常图上，比较线性插值的 95% 分位和有限样本校正后的第 20 个顺序统计量。表内为这些阈值在测试集上实际产生的报警结果。[逐类计数](metrics/calibration_"+ds+"/per_class_seed.csv)")
            report.append(emit(["Shot","q95 召回","q95 FPR","正常图最大值阈值召回","正常图最大值阈值 FPR"],rows))
    report+=["## 同一批 VisA 正常参考的外部对照",
             "下表中的三种方法都取 seed 0，类别、参考、测试图及 448 像素的掩码评估对齐。FoundAD 在这组抽样上使用覆盖 12 类正常参考的联合训练结果。[GATE-AD 的 seed 0](../strong_baselines_20261118/gatead/results.json) · [FoundAD 复评](../strong_baselines_20261118/foundad/course_eval_seed0_k124_v1/results.json)",
             emit(["Shot","方法","图像 AUROC","图像 AP","像素 AUROC","像素 AP","AUPRO","同误报召回"],external()),
             "## 公开论文指标及适用范围",
             "VerdictAD 在 VisA 的 1/2/4-shot 图像 AUROC 最高分别为 95.9%、96.5%、96.9%，分别来自 SubspaceAD、DINOv2-L、DINOv2-L 加同一决策模块。Flownomaly 分别为 95.3%、96.1%、96.3%。其 4-shot VisA 像素 F1max 为 54.2%，该文未在此表报告像素 AP。两项论文采用各自的正常参考抽样和评估实现；课程协议上的数值与这些论文的差仅作量级参照。[VerdictAD 表 1](https://arxiv.org/html/2611.02654v1#S3.T1) · [Flownomaly 表 1](https://arxiv.org/html/2610.32964v1#S4.T1)",
             "FoundAD 报告 VisA 1-shot 像素 AUROC 99.7%、PRO 98.0%，均高于本次固定 HiCrop。FoundAD 的三次抽样列于原文附录表 6。Flownomaly 在 MVTec 的 1/2/4-shot 图像 AUROC 为 97.8%、98.4%、98.5%，AUPRO 为 95.5%、96.0%、96.2%。这两项公开结果均有高于本次模型的指标。各论文的正常参考、图像尺寸、评价实现和计算预算有差异。[FoundAD 附录](https://arxiv.org/html/2510.01934v1#A2.T6) · [Flownomaly 主表](https://arxiv.org/html/2610.32964v1#S4.T1)",
             "## 方法与复核",
             "局部分支为 DINOv3-B/16 的倒数第三层和末层，另用 DINOv2-S 的 PCA 前景。整图分支完整采用 SubspaceAD 的 DINOv2-G/14-registers、七个中间层、30 次参考旋转增强和 99% 正常子空间。新定位操作使用 448×448 的测试 RGB，半径 8 的三通道引导滤波。两个检测分支增加了模型、参考编码和推理成本。",
             "VisA 1/4-shot 的第一轮重组了已封存且身份相同的局部及整图输出。2/8-shot 从 RGB 补算了局部检索。RGB 入口另在 candle 4-shot、macaroni2 1-shot 上对同一批独立输入重算，包括校准与测试图，并比较图像分数及热图。[1-shot 核对](checks/prominence_rgb_visa_macaroni2_k1_s2.json) · [4-shot 核对](checks/prominence_rgb_visa_candle_k4_s1.json) · [MVTec 原作者代码数值核对](checks/global_transfer.json)",
             "输入任意 RGB 时，在配好项目权重的 TAI 环境下运行下列命令。每个查询输出图像异常分数和 448×448 引导热图。",
             "```sh\nbash worker.sh GPU_UUID predict.py --reference normal1.png normal2.png --query query1.png --output new_predictions\n```",
             "早期的跨尺度岭回归在 VisA 1/4-shot 的正确配对图像 AUROC 为 89.79% / 92.02%，打乱配对为 89.76% / 92.14%，同误报召回分别为 68.92% / 74.03% 和 66.47% / 72.53%。两者均低于原倒数第三层读出。另有 DINOv2-S、DINOv3-B、WideResNet-50-2 三骨架的旧局部模型对照。当前引导热图和整图子空间组合只验证了表中固定的骨架配置。[配对消融](../hicrop_cross_scale_visa_20261120/RESULTS.md) · [三骨架对照](../hicrop_cross_encoder_20261119/RESULTS.md)",
             "可定位操作点及单类波动见每个实验的 per_seed.csv 和 per_class_seed.csv。[四档图像读出对照](metrics/prominence_visa/summary.csv) · [1/4-shot 定位结果](metrics/boundary_visa_1-4/summary.csv) · [2/8-shot 定位结果](metrics/boundary_visa_2-8/summary.csv) · [定位与图像的配对差值](metrics/paired_effects.csv)",
             "## 未纳入当前模型的实验",
             "平衡最优输运在 VisA 四档的图像 AUROC 均高于相同 token、朝向与正常参考的双向最近邻对照，但在 1/4-shot 的图像 AUROC（94.73% / 96.51%）和同误报召回（79.00% / 84.61%）均低于双分支分数，因此按预设规则结束该版本。[结构消融](metrics/transport_visa/summary.csv)",
             "测试引导局部图单独作像素预测时，1/4-shot 像素 AP 可达 60.65% / 64.93%，AUPRO 为 95.26% / 96.39%。这里全文使用固定的整图融合热图。另两项实验分别将热图缩放到判别分数、引入公开的单图判断 logit，前者损失定位 AP，后者在 1-shot 帮助排名而在 4-shot 降低图像 AUROC。[热图缩放](metrics/shape_visa_1-4/summary.csv) · [单图判断](semantic/visa_1-4/summary.csv)"]
    if (ROOT/"metrics/detail_visa_1-4/verified.json").exists():
        report.append("把整图校正限制到一个 patch 以上的尺度，1/4-shot 像素 AP 为 60.58% / 63.86%，AUPRO 为 96.77% / 97.34%。主方法 AUPRO 为 96.81% / 97.36%，该方向没有达到两项同时提高的扩展条件。[细节传递消融](metrics/detail_visa_1-4/summary.csv)")
    if (ROOT/"checks/error_examples.json").exists():
        report.append("按同一误报数选出 HiCrop 与 GATE-AD 的相反判定。示例图有真实缺陷轮廓和两种热图。macaroni2 的正常弯口和 candle 的烛芯均可有高响应。在 8-shot 的 candle 类，seed 0 相同 5 个误报下 HiCrop 检出 78/100，GATE-AD 检出 91/100。示例按模型分歧挑选；热图单独显示相对强度。[macaroni2 图组](checks/errors_macaroni2_k1.jpg) · [candle 图组](checks/errors_candle_k8.jpg) · [选图规则和报警点](checks/error_examples.json)")
    if (ROOT/"checks/prominence_rgb_mvtec_transistor_k4_s1.json").is_file():
        files=[ROOT/"checks"/f"prominence_rgb_mvtec_{suffix}.json" for suffix in ("bottle_k1_s0","transistor_k4_s1")]
        checks=[v for file in files for v in json.loads(file.read_text())["checks"]]
        assert all(json.loads(file.read_text())["passed"] for file in files)
        report.append(f"MVTec 的独立 RGB 入口复核覆盖 bottle 和 transistor 各两张校准图、两张测试图。最大图像分数相对误差 {max(r['image_relative'] for r in checks):.2e}，测试引导图的最大相对 RMS 误差 {max(r.get('guided_relative_rms',0) for r in checks):.2e}。[bottle 回执](checks/prominence_rgb_mvtec_bottle_k1_s0.json) · [transistor 回执](checks/prominence_rgb_mvtec_transistor_k4_s1.json)")
    gate=ROOT/"gate/metrics"
    if (gate/"verified.json").exists():
        both=read(gate/"summary.csv")
        fields=("image_auroc","image_ap","matched_recall","pixel_auroc","pixel_ap","aupro_030","pixel_f1_max")
        rr=[[v["k"],v["method"],*[pct(v[f]) for f in fields]] for v in sorted(both,key=lambda x:(int(x["k"]),x["method"]))]
        detail=read(gate/"per_class_seed.csv")
        by_method={name:keyed([r for r in detail if r["method"]==name],("k","category","seed"))
                   for name in ("hicrop","gate")}
        for metric in (*fields,"image_f1_max"):
            effects+=paired(by_method["hicrop"],by_method["gate"],metric,"gate_ad","visa")
        report+=["## GATE-AD 的三 seed 对照","同一组 1/2/4/8-shot、同一分类别误报数和相同的独立校准图。训练条件为作者 GATE-AD 的 DINOv3-B 与最多 2,000 个 epoch。复用已有权重并从相同入口训练其余抽样，导出时逐张核验正常参考，并与先前 seed 0 的分数和热图比较。[每个 seed](gate/metrics/per_seed.csv) · [逐类误报和召回](gate/metrics/per_class_seed.csv)",
                 emit(["Shot","方法","图像 AUROC","图像 AP","同误报召回","像素 AUROC","像素 AP","AUPRO","像素 F1max"],rr),
                 "四档的三 seed 均值，HiCrop 在表中七项及图像 F1max 均超过 GATE-AD。同误报召回逐档提高 4.92、1.22、1.28、1.58 个百分点；12 组中 10 胜、1 平、1 负。seed 0 的 4-shot 两者相同，8-shot 落后 0.42 个百分点。每种方法每个 seed 允许 46 张正常图触发报警。"]
    report+=independent_reference_results()
    registration=ROOT/"metrics/registration_visa_1-4"
    if (registration/"verified.json").is_file():
        vals=read(registration/"summary.csv")
        fields=("pixel_auroc","pixel_ap","aupro_030","pixel_f1_max")
        report+=["## 正常部件的几何对应","用 SIFT 和 RANSAC 配准正常参考，以 DINOv2-S 检验相应位置附近能否解释查询部件。正确几何对应明显优于错位对照，但相对原热图，1/4-shot 的像素 AUROC 只提高 0.09/0.06 个百分点，像素 AP 下降 0.76/0.81，AUPRO 也下降。该定位头停在首轮。[几何协议](registration_protocol.md) · [逐类结果](metrics/registration_visa_1-4/per_class_seed.csv)",
                 emit(["Shot","方法","像素 AUROC","像素 AP","AUPRO","像素 F1max"],[[x["k"],x["method"],*[pct(x[f]) for f in fields]] for x in vals])]
    prior=ROOT/"public/image_prior_1-4"
    if (prior/"verified.json").is_file():
        vals=read(prior/"summary.csv")
        fields=("pixel_auroc","pixel_ap","aupro_030","pixel_f1_max")
        report+=["## 图像异常概率对定位的影响",
                 "对每张查询，将全部像素乘以两项图像判断给出的同一概率权重。正确匹配优于错配，但相比保留原热图，1/4-shot 的像素 AP 分别从 60.44/62.35 降至 39.80/42.39，AUPRO 也同时下降。候选模型继续使用独立的视觉定位头。[冻结对照](image_prior_protocol.md) · [72 个抽样](public/image_prior_1-4/verified.json)",
                 emit(["Shot","权重","像素 AUROC","像素 AP","AUPRO","像素 F1max"],[[x["k"],x["method"],*[pct(x[f]) for f in fields]] for x in vals])]
    cross=ROOT/"public_mvtec/metrics"
    if (cross/"verified.json").is_file():
        data=read(cross/"summary.csv")
        cols=("image_auroc","image_ap","matched_recall","pixel_auroc","pixel_ap","aupro_030","pixel_f1_max")
        report+=["## MVTec 公开参考上的方法转移",
                 "依据 VisA 开发结果选定图像判断和视觉定位，在 MVTec 的 135 次作者参考抽样上原样运行。整图 SubspaceAD 和 HiCrop 均复用作者在相同参考上生成的推理 logits。图像判断需要查询图和正常图的两种多模态输入。[迁移协议](public_mvtec_protocol.md) · [逐 seed 数据](public_mvtec/metrics/per_seed.csv)",
                 emit(["Shot","方法","图像 AUROC","图像 AP","同误报召回","像素 AUROC","像素 AP","AUPRO","像素 F1max"],[[x["k"],x["method"],*[pct(x[f]) for f in cols]] for x in data])]
        native=ROOT/"public_mvtec/native_metrics"
        author=read(ROOT/"public/author/per_seed.csv")
        original=[r for r in author if r["dataset"]=="mvtec"]
        table=[]
        matched_native=(native/"verified.json").is_file()
        fields=("image_auroc","image_ap","pixel_auroc","aupro_030") if matched_native else ("image_auroc","image_ap")
        source=read(native/"summary.csv") if matched_native else data
        for k in (1,2,4):
            row=next(r for r in source if r["k"]==str(k) and r["method"]=="hicrop_image_verdict")
            methods={(r["method"],r["verdict"]) for r in original if r["k"]==str(k)}
            assert len(methods)==8
            high=[]
            for metric in fields:
                means=[]
                for method,plugin in sorted(methods):
                    rr=[r for r in original if (r["k"],r["method"],r["verdict"])==(str(k),method,plugin)]
                    assert len(rr)==3
                    means.append((np.mean([float(r[metric]) for r in rr]),method+(" + VerdictAD" if plugin=="1" else "")))
                high.append(max(means))
            table.extend([[k,"HiCrop + 仅图像判断",*[pct(row[f]) for f in fields]],
                          [k,"作者各指标最高",*[f"{pct(v)} ({name})" for v,name in high]],
                          [k,"差值（百分点）",*[f"{100*(float(row[f])-v):+.2f}" for f,(v,_) in zip(fields,high,strict=True)]]])
        explanation="对同一批正常图分别比较四个公开检测器的原版与 VerdictAD 版。每项取八种配置中最高的三 seed 均值。"
        if matched_native:
            explanation+="本次在作者 672 像素原评估器内从封存热图重算了 135 组，复核同一组图像分数与原版 AUPRO。[复核记录](public_mvtec/native_metrics/verified.json) · [评估设置](public_mvtec_native.md) "
        else:
            explanation+="此处的图像指标直接从最终逐图分数计算。"
        headings={"image_auroc":"图像 AUROC","image_ap":"图像 AP","pixel_auroc":"像素 AUROC","aupro_030":"AUPRO"}
        report+=[explanation+"[作者逐 seed 日志](public/author/per_seed.csv)",
                 emit(["Shot","对照",*[headings[f] for f in fields]],table)]
    missing=ROOT/"metrics/missing_part_1-4"
    if (missing/"verified.json").is_file():
        evidence=json.loads((missing/"verified.json").read_bytes())
        assert evidence["cells"]==162
        vals=read(missing/"summary.csv")
        fields=("pixel_auroc","pixel_ap","aupro_030","pixel_f1_max")
        report+=["## 用正常掩码补回可能缺失的部件",
                 "固定参考掩码预测正常部件的位置，仅在查询前景漏掉该位置时补回部分响应。1/4-shot 的 MVTec 像素 AP 提高 0.37/0.32 个百分点，AUPRO 提高 0.19/0.12 个百分点。VisA 1-shot 的像素 AP 与 F1max 分别降低 0.05、0.06 个百分点，两者均超过数值积分误差。扩展条件未通过。[冻结条件](missing_part_protocol.md) · [逐类结果](metrics/missing_part_1-4/per_class_seed.csv)",
                 emit(["数据集","Shot","方法","像素 AUROC","像素 AP","AUPRO","像素 F1max"],[[x["dataset"],x["k"],x["method"],*[pct(x[f]) for f in fields]] for x in vals])]
    flow_sources={
        "visa":{1:(95.3,95.6,91.7,98.7,96.3,54.0),2:(96.1,95.9,92.8,98.9,96.6,54.3)},
        "mvtec":{1:(97.8,99.1,97.4,98.0,95.5,65.3),2:(98.4,99.4,97.7,98.3,96.0,66.2)}}
    for ds,display in (("visa","VisA12"),("mvtec","MVTec AD")):
        fr=ROOT/"flow"/ds
        if not (fr/"verified.json").is_file():
            continue
        combined=[]
        cols=("image_auroc","image_aupr","image_f1","pixel_auroc","aupro_030","pixel_f1")
        for k in (1,2,4):
            for row in read(fr/"summary.csv"):
                if row["k"]==str(k):
                    combined.append([k,row["contributors"],"HiCrop 视觉" if row["method"]=="visual" else "HiCrop + 图像判断",
                                     *[pct(row[f]) for f in cols]])
            if k in flow_sources[ds]:
                combined.append([k,3,"Flownomaly 论文",*[f"{v:.1f}" for v in flow_sources[ds][k]]])
        report+=["## "+display+" 的 Flownomaly 同参考复核",
                 "原作者的抽样代码重建了每类正常参考的有序清单。1/2-shot 对齐全部三个 seed，4-shot 对齐 42 和 43。4-shot 的 HiCrop 数值只汇总两个共同 seed。HiCrop 用各自的最终图像分数和定位热图，掩码及输出在每张图片的原始尺寸上由 Flownomaly 原版指标代码与 ADEval 1.1.0 评估。图像 AUPR 使用原评估器的积分。Flownomaly 数值取自作者主表。[参考清单](flow/"+ds+"/alignment.json) · [测量结果](flow/"+ds+"/summary.csv) · [评估代码](flow/source/flownomaly/metrics.py) · [Flownomaly 表 1](https://arxiv.org/html/2610.32964v1#S4.T1)",
                 emit(["Shot","Seed 数","方法","图像 AUROC","图像 AUPR","图像 F1max","像素 AUROC","AUPRO","像素 F1max"],combined)]
        if ds=="visa":
            report.append("VisA 同参考、同指标代码的 1/2-shot 上，带图像判断的 HiCrop 在 Flownomaly 主表报告的六项上都超过其三 seed 均值。两档图像 AUROC 为 96.72%/97.16%，Flownomaly 报告 95.3%/96.1%；定位 AUPRO 为 96.79%/97.02%，Flownomaly 报告 96.3%/96.6%。")
    ext=ROOT/"extension/metrics"
    if (ext/"verified.json").is_file():
        verified=json.loads((ext/"verified.json").read_bytes())
        common=read(ext/"common/summary.csv")
        native=read(ext/"native/summary.csv")
        cf=("image_auroc","image_ap","matched_recall","pixel_auroc","pixel_ap","aupro_030","pixel_f1_max")
        nf=("image_auroc","image_aupr","image_f1","pixel_auroc","aupro_030","pixel_f1")
        report+=["## VisA 全三 seed 的 4/8-shot 原生多模态推理",
                 f"从 {verified['nat_queries']:,} 张原始 RGB 实际计算无参考判断及三组正常参考的六次有参考判断，得到 42、43、44 三个 seed 的 4/8-shot 结果。8-shot 两个四图拼图均参与判断。前四张对应的两个已发布 seed 一并用于独立复核。4-shot 与 Flownomaly 三次抽样完全相同，8-shot 沿用相同抽样器。每张查询七个 logit 的 GPU 执行中位时间为 {verified['median_seconds_for_seven_logits']:.2f} 秒。[抽样和方法](extension_protocol.md) · [独立 logit 对照](extension/metrics/verified.json) · [逐 seed](extension/metrics/common/per_seed.csv)",
                 emit(["Shot","方法","图像 AUROC","图像 AP","同误报召回","像素 AUROC","像素 AP","AUPRO","像素 F1max"],[[r["k"],r["method"],*[pct(r[m]) for m in cf]] for r in common]),
                 "原始分辨率按 Flownomaly 作者的评估器计算。三 seed 4-shot 的 Flownomaly 论文值按原主表列入。[作者主表](https://arxiv.org/html/2610.32964v1#S4.T1)",
                 emit(["Shot","方法","图像 AUROC","图像 AUPR","图像 F1max","像素 AUROC","AUPRO","像素 F1max"],[[r["k"],r["method"],*[pct(r[m]) for m in nf]] for r in native]+[[4,"Flownomaly 论文","96.3","95.9","93.1","99.0","96.7","54.2"]])]
    direction=out/"direction_visa_1-4"
    if (direction/"verified.json").is_file():
        cols=("image_auroc","matched_recall","q95_recall","q95_fpr")
        report+=["## 从人工损伤学习特征残差方向","使用同一 K 张正常图合成局部变色、复制、模糊与划痕，以正常光照扰动和配对标签打乱作为对照。真实配对头未同时超过原图像分数及打乱读出。[学习目标与采样](direction_protocol.md) · [逐类结果](metrics/direction_visa_1-4/per_class_seed.csv)",
                 emit(["Shot","方法","图像 AUROC","同误报召回","q95 召回","q95 FPR"],[[r["k"],r["method"],*[pct(r[f]) for f in cols]] for r in read(direction/"summary.csv")])]
    if (ROOT/"metrics/repeat_visa_1-4/verified.json").is_file():
        rep=read(ROOT/"metrics/repeat_visa_1-4/summary.csv")
        cols=("image_auroc","matched_recall","pixel_ap","aupro_030")
        report+=["## 同一查询内的重复部件","同时使用基线、其他相似部件的单一响应值、其他部件经方向对齐的空间热图。启用条件、参数和每类触发情况见原始记录。[协议](repeated_protocol.md) · [逐类结果](metrics/repeat_visa_1-4/per_class_seed.csv)",
                 emit(["Shot","方法","图像 AUROC","同误报召回","像素 AP","AUPRO"],[[v["k"],v["method"],*[pct(v[f]) for f in cols]] for v in rep]),
                 "方向对齐在 1/4-shot 增加了 0.33 / 0.28 个点的同误报召回，像素 AP 降低了 0.40 / 0.49 个点，未达到扩大实验的条件。"]
    photo=out/"photometric_visa_1-4"
    if (photo/"verified.json").is_file():
        cols=("image_auroc","matched_recall","pixel_auroc","pixel_ap","aupro_030")
        report+=["## 正常参考图的局部颜色统计","按背景亮度和色度估计局部颜色差的正常分布后，1/4-shot 像素 AP 均低于固定热图，且同误报召回也下降。[协议](photometric_protocol.md) · [逐类结果](metrics/photometric_visa_1-4/per_class_seed.csv)",
                 emit(["Shot","方法","图像 AUROC","同误报召回","像素 AUROC","像素 AP","AUPRO"],[[v["k"],v["method"],*[pct(v[f]) for f in cols]] for v in read(photo/"summary.csv")])]
    sup=out/"normal_support_1-4"
    if (sup/"verified.json").is_file():
        cols=("image_auroc","matched_recall","pixel_auroc","pixel_ap","aupro_030")
        report+=["## 正常参考的前景可靠度与位置先验","三个对照共享裁块与整图分数、RGB 引导算法和参考身份，只改变对前景以外局部距离的权重。[协议](support_protocol.md) · [逐类结果](metrics/normal_support_1-4/per_class_seed.csv)",
                 emit(["数据集","Shot","方法","图像 AUROC","同误报召回","像素 AUROC","像素 AP","AUPRO"],[[v["dataset"],v["k"],v["method"],*[pct(v[f]) for f in cols]] for v in read(sup/"summary.csv")])]
    with (out/"paired_effects.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,effects[0].keys());w.writeheader();w.writerows(effects)
    (ROOT/"RESULTS.md").write_text("\n\n".join(report)+"\n")


if __name__=="__main__": main()
