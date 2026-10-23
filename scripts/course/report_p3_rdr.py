"""Evidence-bound RDR report and final cost gate; never retunes scores."""
import sys,csv,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np
from research.course.common import read,save,sha
from research.course.p3_rdr_v1 import ARMS
from research.course.p3_af import CONDITIONS
from scripts.course.run_p3_rdr import OUT,WORK,gzread
from scripts.course.evaluate_p3_rdr import csvwrite
NAMES=['AD-P','旧A双尺度','原图672 A','query自差分','独立NN差分','锁定对应无source中心','完整RDR','打乱参考响应']
def main():
 m=read(OUT/'macro.json');gate=read(OUT/'gate_receipt.json');b=read(OUT/'benchmark.json');v=read(OUT/'independent_verification.json');diag=read(OUT/'mechanism_diagnostics.json');normal=read(OUT/'normal_check.json')
 assert v['status']=='PASS' and read(OUT/'image_replay_verification.json')['status']=='PASS' and read(OUT/'evaluation_receipt.json')['metric_rows']==576
 snapshots=[r['resource_start']['processes'] for r in b['records']]+[b['end']['processes']]
 other=any(line.strip() and line.split(',')[0].strip()!=str(b['pid']) for s in snapshots for line in s.splitlines())
 cost=dict(b['summary'],R6_over_R1_p95=b['R6_over_R1_p95'],sampled_external_GPU_process=other,peak_allocated_mib=b['peak_gpu_allocated_bytes']/2**20,peak_reserved_mib=b['peak_gpu_reserved_bytes']/2**20,peak_cpu_rss_mib=b['peak_cpu_rss_mib'],reference_matrix_mib=dict(R0=48,R1=156,R6=264),reference_matrix_scope='logical float32 384D banks: 448 base +672 L (+672 response); encoder/workspace/query excluded',new_feature_forwards=read(OUT/'feature_receipt.json')['new_forwards'],normal_extra_forwards=60,benchmark_forwards=b['new_query_forwards'],max_fresh_score_error=max(r['frozen_score_abs_error'] for r in b['records']))
 gate['checks']['cost_p95_le_2x_same_load']=bool(b['cost_gate']);gate['failed']=[k for k,ok in gate['checks'].items() if not ok];gate['status']='NO_GO' if gate['failed'] else 'GO_S2'
 if gate['status']=='NO_GO':gate['S2']=gate['S3']='NOT_RUN_PRESET_GATE_FAILED'
 cost['H_cache_gib']=sum((ROOT/n).stat().st_size for n in gzread(OUT/'feature_inventory.json.gz'))/2**30;cost['raw_cache_gib']=sum((ROOT/n).stat().st_size for n in gzread(OUT/'raw_inventory.json.gz'))/2**30
 save(OUT/'cost_summary.json',cost);save(OUT/'gate_receipt.json',gate)
 aggregate=[]
 for c in CONDITIONS:
  for a,name in zip(ARMS,NAMES):
   q=m[c][a];aggregate.append(dict(condition=c,arm=a,name=name,**{k:100*q[k]['mean'] for k in ['image_auroc','image_ap','recall','fpr','pixel_ap','aupro_030','small_region_hit_rate']},**q['counts_sum_3seeds']))
 csvwrite(OUT/'summary.csv',aggregate)
 with (OUT/'paired_deltas.csv').open() as f:paired=list(csv.DictReader(f))
 with (OUT/'paired_flips.csv').open() as f:flips=list(csv.DictReader(f))
 lines=['# D048 RDR：六类三个seed八臂完整消融','',f"状态：EXECUTION_COMPLETE / {gate['status']}。576行主指标、90行clean细节单图定位指标；独立来源、数值及image指标复核通过。",'',
 '固定协议：K4；seeds 17/29/43；六类；clean、dim0.7、bright1.3、shift；每类原50 fit+50 threshold，rank49严格>且扰动沿用clean阈值。冻结DINOv2-S/14，无训练。960张已暴露development图像，跨三seed计数是重复决策，不是2880个独立样本；bootstrap按图像同步跨seed，2000次。', '',
 'H从原始RGB直接672；L复用canonical448再放大672，使用同L前景掩码和同token网格。R6锁定L近邻对应，比较query与参考H−L响应，扣除每source正常中心再做固定max融合。H/L亮度量化、旋转与重采样并不交换，响应不能全部归因于物理细节。地图与整图分数各有正常校准，分别评价。','']
 for c in CONDITIONS:
  lines += ['## '+c,'','| 臂 | 方法 | AUROC% | AP% | Recall% | macro FPR% | FP / FN | Pixel AP% | 联合GT命中 |','|---|---|---:|---:|---:|---:|---:|---:|---:|']
  for r in aggregate:
   if r['condition']==c:lines.append(f"| {r['arm']} | {r['name']} | {r['image_auroc']:.3f} | {r['image_ap']:.3f} | {r['recall']:.3f} | {r['fpr']:.3f} | {r['FP']} / {r['FN']} | {r['pixel_ap']:.3f} | {r['joint_tp']} |")
  lines.append('')
 lines+=['## 每个seed与逐类保护','', '| 条件 | seed | R0 FP/FN | R6 FP/FN |','|---|---:|---:|---:|']
 for c in CONDITIONS:
  for x,y in zip(m[c]['R0']['seeds'],m[c]['R6']['seeds']):lines.append(f"| {c} | {x['seed']} | {x['FP']}/{x['FN']} | {y['FP']}/{y['FN']} |")
 lines+=['','逐类FPR上升超过2pp与其他逐项失败详见gate_receipt.json；不以macro均值掩盖类别代价。','','## 整图翻转分解','','| 条件 | 救回FN | 损失TP | 新增FP | 纠正FP |','|---|---:|---:|---:|---:|']
 for c in CONDITIONS:
  rr=[r for r in flips if r['condition']==c and r['arm']=='R6' and r['anchor']=='R0'];vv={k:sum(int(r[k]) for r in rr) for k in ['rescued_FN','lost_TP','added_FP','removed_FP']};lines.append(f"| {c} | {vv['rescued_FN']} | {vv['lost_TP']} | {vv['added_FP']} | {vv['removed_FP']} |")
 lines+=['','## 机制对照','','下表为R6减去对照，clean/dim/bright平均变化；各条件95%成对区间保留在paired_deltas.csv。均值不替代预设逐条件FP保护或seed一致性门槛。','','| 对照 | Recall变化pp | Pixel AP变化pp | 三条件平均Recall差95%CI(pp) |','|---|---:|---:|---|']
 for a in ['R2','R3','R4','R5','R7']:
  gain=np.mean([m[c]['R6']['recall']['mean']-m[c][a]['recall']['mean'] for c in CONDITIONS[:3]])*100;pixel=np.mean([m[c]['R6']['pixel_ap']['mean']-m[c][a]['pixel_ap']['mean'] for c in CONDITIONS[:3]])*100;r=next(r for r in paired if r['condition']=='mean_clean_dim_bright' and r['arm']=='R6' and r['anchor']==a)
  lines.append(f"| {a} {NAMES[int(a[1])]} | {gain:+.3f} | {pixel:+.3f} | [{100*float(r['recall_ci95_low']):+.3f}, {100*float(r['recall_ci95_high']):+.3f}] |")
 lines+=['','## 细节单图：clean定位与正常热点','','细节分支单独呈现，未用GT选参数。小区域≤196个448等效像素，大区域>784；any-hit不是IoU，也不能等价于整图检出。此处正常FP是单图地图max超正常阈值，不是主系统整图FP。','','| 分支 | Pixel AP% | 小区域命中 | 大区域命中 | 正常map FP |','|---|---:|---:|---:|---:|']
 for a,r in diag['summary'].items():lines.append(f"| {a} | {100*r['pixel_ap']:.3f} | {r['small_hits']}/{r['small_regions']} | {r['large_hits']}/{r['large_regions']} | {r['normal_FP']}/{r['normal_N']} |")
 lines+=['',f"H/L独立NN的有效token完全一致率：{100*diag['token_agreement']:.3f}%；source一致率{100*diag['source_agreement']:.3f}%。退化分支数{len(diag['disabled_branches'])}；source中心fallback数{diag['source_fallbacks']}。颜色缺陷语义子类没有冻结标注，本轮未猜测类别后再挑结果。",'',
 '## 正常前置与可靠性','',f"12次L特征重放max误差{max(r['low_feature_max_error'] for r in normal['parity']):.3g}；H/L RGB MAE范围{min(r['RGB_MAE'] for r in normal['parity']):.3f}–{max(r['RGB_MAE'] for r in normal['parity']):.3f}。72次leave-one-original-reference-out排除全部自身旋转；正常光度诊断24对。正常检查通过只说明链路可运行，不代表缺陷判别能力。",'',
 f"独立float64 NN/响应oracle {v['NN_points']}个点，source中心逐项复算；所有输入、H feature及13320 raw文件hash核验，旧AF raw及clean地图重核。R0/R1全分数和阈值对齐旧版本，576行×6 image指标独立实现重放。像素使用65,536/131,072双精度直方图及exact子集检查，差异>.001自动全量精确排序；逐配置修复保留。",'',
 '## 部署成本','',f"R0 p50/p95 {b['summary']['R0']['p50_ms']:.2f}/{b['summary']['R0']['p95_ms']:.2f} ms；R1 {b['summary']['R1']['p50_ms']:.2f}/{b['summary']['R1']['p95_ms']:.2f} ms；R6 {b['summary']['R6']['p50_ms']:.2f}/{b['summary']['R6']['p95_ms']:.2f} ms。R6/R1 p95={b['R6_over_R1_p95']:.3f}。",
 f"每臂144次有效batch1、36次warmup，同负载交替顺序；包含预处理/编码/PCA/匹配/整图和地图读出，排除RGB磁盘解码和bank构建。fresh分数最大误差{cost['max_fresh_score_error']:.3g}。采样外部GPU进程={other}；若存在并发，倍率仅表示本次交替共享负载，不能声称独占延迟。峰值allocator {cost['peak_allocated_mib']:.1f} MiB。参考矩阵逻辑存储R0/R1/R6=48/156/264 MiB，不含模型和工作区。",
 f"本轮新增H特征前向{cost['new_feature_forwards']}，正常额外60，成本测试1080，合计{cost['new_feature_forwards']+1140}；无foundation训练。缓存仅节省实验成本，不抹去部署三次query编码。",'',
 f"新H特征磁盘{cost['H_cache_gib']:.3f} GiB，raw响应/索引{cost['raw_cache_gib']:.3f} GiB；CPU峰值RSS {cost['peak_cpu_rss_mib']:.1f} MiB，CUDA reserved峰值{cost['peak_reserved_mib']:.1f} MiB。",'',
 '## 预设门槛与下一阶段','',f"**{gate['status']}**。失败项："+', '.join(gate['failed'])+'。',f"S2={gate['S2']}；S3={gate['S3']}。固定矩阵失败时不扩分辨率/source划分或参数，不换一个臂改名成功。",'',
 '## 结果入口','', '- `summary.csv` / `macro.json`：全条件八臂及seed SD。','- `per_class.csv`：576行主结果。','- `paired_deltas.csv` / `paired_flips.csv`：2000次paired bootstrap、净收益构成。','- `detail_only_clean.csv` / `correspondence_clean.csv`：90行细节定位及对应关系。','- `evaluation_parts/`：原始组件定位、exact修复。','- `normal_check.json` / `independent_verification.json` / `image_replay_verification.json`：核验回执。','- `benchmark.json` / `cost_summary.json`：实测耗时、资源、fresh重放。','- `figures/`：主指标和24例固定规则选图，各panel独立色阶不可比较强度。','- `RUN_CONCLUSION.md`：读取产物后的科学判断与限制。','',
 '服务器runs/course_p3_rdr_v1保留新特征、raw距离/近邻/来源索引、日志；旧D043/D046结果未改。来源SHA与封存时间见execution_protocol、freeze_receipt、score_receipt和evaluation_protocol。']
 (OUT/'README.md').write_text('\n'.join(lines)+'\n');save(OUT/'report_receipt.json',dict(status='COMPLETE',source_sha256=sha(Path(__file__)),gate=gate['status']))
if __name__=='__main__':main()
