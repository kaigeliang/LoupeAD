"""Assemble actual tables and reviewed observations into the separate report pack."""
from pathlib import Path
from collections import Counter
import csv,sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from research.course.common import RUN,PROTOCOL,MANIFEST,read,sha
OUT=ROOT/'research/outputs/course_p1p2'


def csv_rows(name):
    with (OUT/'tables'/name).open(newline='') as f:return list(csv.DictReader(f))


def markdown_table(columns,rows):
    return '\n'.join(['| '+' | '.join(columns)+' |','|'+'|'.join(['---']*len(columns))+'|']+['| '+' | '.join(map(str,row))+' |' for row in rows])


def percent(row,name,with_std=True):
    value=f'{100*float(row[name+"_mean"]):.2f}'
    if with_std and row[name+'_std']:value+=f' ± {100*float(row[name+"_std"]):.2f}'
    return value


def main():
    evaluation=read(OUT/'evaluation_receipt.json');assert evaluation['status']=='ALL_CONFIGURATIONS_EVALUATED' and not evaluation['binning_review_required']
    cases=read(OUT/'failure_cases.json')['cases'];assert len(cases)>=20 and all(r['review_status']=='VISUALLY_REVIEWED' and r['review_note'] for r in cases)
    assert read(OUT/'visual_review_receipt.json')['status']=='PASS'
    oracle=read(OUT/'pixel_oracle_validation.json');assert oracle['status']=='PASS'
    cost=read(OUT/'efficiency_receipt.json');assert cost['status']=='COMPLETE'
    rows=csv_rows('macro_mean_std.csv');assert len(rows)==13
    labels={'template':'Template + ECC (K4)','template_noalign':'Template, no alignment (K4)','ae':'Conv. AE','ad':'AnomalyDINO (K4)','ac':'AnomalyCLIP'}
    primary=[r for r in rows if r['track']=='common448' and (r['method']!='ad' or r['shot']=='4')]
    table=markdown_table(['Method','I-AUROC','I-AP','P-AUROC','P-AP','PRO@.05','PRO@.30','FPR','Recall'],[[labels[r['method']]]+[percent(r,n) for n in ['image_auroc','image_ap','pixel_auroc','pixel_ap','aupro_005','aupro_030','fpr','recall']] for r in primary])
    shot_table=markdown_table(['Track','K','I-AUROC','P-AP','PRO@.30','FPR','Recall'],[[r['track'],r['shot']]+[percent(r,n) for n in ['image_auroc','pixel_ap','aupro_030','fpr','recall']] for r in rows if r['method']=='ad'])
    ac_table=markdown_table(['AC input track','I-AUROC','P-AP','PRO@.30','FPR','Recall'],[[r['track']]+[percent(r,n) for n in ['image_auroc','pixel_ap','aupro_030','fpr','recall']] for r in rows if r['method']=='ac'])
    costs=csv_rows('efficiency.csv');primary_ids=['template_common448','template_noalign_common448','ae_common448','ad_common448_k4_s17','ac_common448'];lookup={r['configuration']:r for r in costs}
    def number(row,name):return 'n/a' if not row[name] else f'{float(row[name]):.2f}'
    cost_table=markdown_table(['Configuration','E2E ms','Encoder/recon GPU ms','Scoring + map ms','ECC ms','Peak GPU MiB','Bank MiB','Bank build s'],[[cid]+[number(lookup[cid],n) for n in ['mean_e2e_ms','mean_encoder_or_reconstruction_gpu_ms','mean_scoring_and_map_ms','mean_registration_ms','max_peak_allocated_mib','bank_mib','bank_build_seconds']] for cid in primary_ids])
    stress=read(OUT/'p1_stress.json');stress_table=markdown_table(['Configuration','Condition','False alarms /48','FPR (%)','Clean OK → false alarm'],[[r['configuration'],r['condition'],r['false_alarms'],f'{100*r["fpr"]:.2f}',r['clean_ok_to_stress_false_alarms']] for r in stress['summary']])
    training=[]
    for folder in sorted((RUN/'ae').iterdir()):
        r=read(folder/'training_complete.json');curve=read(folder/'learning_curve.json');best=min(curve,key=lambda x:x['validation_normal_mse'])
        training.append([folder.name,r['training_images'],r['validation_images'],r['epochs'],best['epoch'],f'{r["best_normal_validation_mse"]:.7f}',f'{r["wall_seconds"]:.2f}'])
    train_table=markdown_table(['Category','Normal fit','Normal val','Epochs','Best epoch','Best normal-val MSE','Train wall s'],training)
    gt=read(OUT/'mask_resolution_audit.json')['totals'];counts=Counter(r['reviewed_category'] for r in cases)
    category_table=markdown_table(['Reviewed category','Selected cases'],sorted(counts.items()))
    notes='\n\n'.join(f'**{r["case_id"]} — {r["configuration"]}, {r["class_name"]}, {r["result"]}** (`{r["image"]}`): {r["review_note"]}' for r in cases)
    original_rows=csv_rows('area_group_component_recall.csv');grouped=[]
    for cid in primary_ids:
        for size in ['<=1patch','<=4patches','>4patches']:
            values=[r for r in original_rows if r['configuration']==cid and r['resolution']=='original_GT_bilinear_map' and r['size_group']==size];n=sum(int(r['regions']) for r in values);hit=sum(int(r['detected_any']) for r in values)
            coverage=sum(float(r['mean_region_coverage'])*int(r['regions']) for r in values)/n if n else 0
            grouped.append([cid,size,n,f'{100*hit/n:.2f}' if n else 'n/a',f'{100*coverage:.2f}'])
    region_table=markdown_table(['Configuration','Equivalent448 area group','Original regions','Any-pixel recall (%)','Mean coverage (%)'],grouped)
    text=f'''# P1/P2 报告结果包

本包保存已完成六类课程基线的真实结果与逐例审阅材料。最终跨机器哈希、保护文件和Git推送核验另见 completion_receipt.json；这份文字本身不是最终验收凭据。所有实验数字属于 OUR_EXPERIMENT；统计单位、输入与信息预算以冻结协议为准。

## 主结果：共同448输入

{table}

指标为百分数，六类等权macro mean。只有AD的±表示三次随机参考选择的sample SD（ddof1），先按类平均再跨seed统计；其他方法是固定配置单次结果。AE使用2261张正常fit图及384张正常validation图，不是K-shot同预算。模板固定K4/seed17；AD K4的主表平均seeds17/29/43。AC使用MVTec辅助监督训练的prompt，目标reference=0；其FPR/Recall阈值轨额外使用每类100张目标正常校准图，不能称为完全target-data-free部署。

所有方法每类用100张互斥正常校准图的第96顺位分数定阈值，严格score>threshold为NG。FPR与Recall是该固定阈值下的实际测试结果，5%是校准目标。逐类Wilson区间、阈值、FP/FN计数在 [完整类别表](tables/per_class_all_configurations.csv) 与 [误差/全局局部表](tables/error_counts_and_global_local.csv)。主表LaTeX为 [primary_comparison.tex](tables/primary_comparison.tex)。最终结果解释见 [RESULT_INTERPRETATION.md](RESULT_INTERPRETATION.md)。

## Shot稳定性与原生设置

{shot_table}

{ac_table}

共同448是统一bilinear square RGB帧；AD原生轨是bicubic短边448/crop-to14，AC原生轨是bicubic square518，统一映射到448评估。AD原生map在原图大小上做sigma4平滑后再到448，AC原生在518上平滑后再到448；主轨sigma4在448上进行。原生轨包含几何、插值、token数、平滑尺度及算力差异，不能从其差值单独推断某个组件的因果作用。随机参考嵌套无放回；更多参考使同一query的nearest-normal距离不增，但排序指标、校准阈值及固定点Recall不保证单调。原始逐seed结果和逐类mean/std保留在tables/中。

![AD shot curves](figures/ad_shot_curves.png)

## Part1 训练、配准与敏感性

{train_table}

六个AE都达到预设150 epoch cap，按最小正常validation MSE选择checkpoint；达到上限不证明收敛。结构、优化器、无augmentation和预算见 [REPORT_METHODS.md](REPORT_METHODS.md)。[配准诊断](tables/registration_diagnostics.csv)披露ECC identity fallback；[学习曲线](figures/ae_learning_curves.png)保留训练及正常validation轨迹。

{stress_table}

该诊断是固定48正常图的配对合成变换，所有模型及clean-normal阈值冻结。ECC对所测(+12,-8)平移的误报为2/48，no-alignment为14/48；亮度变化使ECC与AE出现明显误报。各方法使用各自正常阈值，属于操作点比较；不宣称自然分布shift泛化或Part3确认。逐样本记录、paired flips与Wilson区间保留在p1_stress.json。

![P1 sensitivity](figures/p1_normal_stress.png)

## 小缺陷与GT分辨率边界

原始600张异常GT含{gt['original_regions']}个8-connected二值区域，nearest448后有{gt['lost_original_regions_448']}个完全无像素代表（{100*gt['lost_original_regions_448']/gt['original_regions']:.2f}%）。重采样还会造成fragmentation/merge，448二值区域总数为{gt['binary_regions_448']}；不能只用总数差估计丢失数。[逐类统计](tables/mask_resolution_summary.csv)与mask_resolution_audit.json保留该过程。

{region_table}

上述表按原始GT区域数合并六类，使用上采样至原始GT大小的448预测图和正常map-max阈值，另列any-pixel检出与区域平均coverage。面积分组是≤196、197–784、>784等效448像素；“1patch”仅是14×14面积参照，不表示缺陷一定落在单个token。Any-pixel hit对大区域较宽松，且插值没有恢复模型原先未输出的细节；该补充分析不是原始分辨率的AUPRO。主AUPRO保持448官方GT、等区域权重，积分上限.05及.30。

Pixel指标为65536-bin近似并做131072-bin敏感性检查；42个固定8图子集的独立exact tied-score oracle最大绝对差为{oracle['max_abs_error']:.8f}（数值范围0–1）。这不等于全数据exact或形式化误差界。Image AUROC/AP精确计算。核验见pixel_oracle_validation.json与evaluation_receipt.json。

## 推理成本

{cost_table}

平台RTX A6000，batch1/float32/TF32 off，Torch CPU4线程、OpenCV2线程。每配置6类×8图，另2张warmup/class；测量文件预读进OS cache，计时内重新decode/preprocess，无特征cache。E2E包括预处理、推理、评分、CPU map与operating mask，模型load和bank build分列；“Scoring + map”含GPU检索或文本匹配及CPU后处理。AE GPU阶段包括重建残差计算；模板无neural encoder。Peak为torch allocated，不含CUDA context或其他进程；原始前后GPU占用快照在benchmarks/中。AD成本只测seed17各K，科学指标仍用三seed。完整GPU kernel、模型load、每图耗时与bank items在tables/efficiency*.csv和benchmarks/。

![Efficiency](figures/efficiency.png)

## 已审查FP/FN

{category_table}

共{len(cases)}个不同图像，覆盖六类与四条主方法，保留FP/FN。为解释行为，按类别/方法覆盖与相对阈值margin选择，属于post-hoc案例；类别频数不估计总体失败比例。描述性归类与可能原因分开，未证明所有模型共享同一失效机制。完整字段、数值与原始map路径在failure_cases.json；逐页图位于 [failures/](figures/failures/)。VisA来源：Zou et al., SPot-the-Difference, ECCV2022，CC BY4.0；导出图应保留归属信息。

{notes}

![Same six images across methods](figures/six_class_qualitative.png)

## 方法、数据与可复现性

- [方法/预算/英文写作材料](REPORT_METHODS.md)、[方法流程图](figures/baseline_pipeline.svg)、[完整复现命令](../../../docs/COURSE_REPRODUCTION.md)。
- 冻结protocol SHA256 `{sha(PROTOCOL)}`；manifest SHA256 `{sha(MANIFEST)}`。数据source/权重/官方代码版本在research/course/和setup/；AE checkpoint哈希与学习曲线在execution/。
- 29个全数据配置、174个类别配置、45240个calibration/test预测记录；主测试图960、正常校准600、正常validation384、正常fit2261。原始图、map、checkpoint、RNG/optimizer保存在服务器 `runs/course_p1p2_v1/`，不进Git。
- 当前官方test包含48张旧labelled development及912张旧reserved图；原历史清单不变，当前benchmark全套作为后续研究的development evidence，不作为Part3独立确认。未用测试标签定阈值、选择epoch或调整既定模型参数。
- P3改进、ReMP补训/缺失投影、12类扩展、最终报告PDF、Overleaf同步、公开仓库/Canvas/arXiv不属于本次P1/P2完成声明；当前受保护报告保持原样。
'''
    (OUT/'REPORT_READY.md').write_text(text)


if __name__=='__main__':main()
