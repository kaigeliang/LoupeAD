"""Evidence-bound summary of the frozen RHPM experiment."""
import sys,csv,gzip,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np
from research.course.common import read,save,sha
from research.course.p3_rhpm_v1 import ARMS
from research.course.p3_af import CONDITIONS
from scripts.course.run_p3_rhpm import OUT,WORK,gzread
NAMES=['AD-P','AugBank','Shared','RHPM','Mean','Wide','Random exclusion','Paired projection','Random projection']
def main():
 m=read(OUT/'macro.json');gate=read(OUT/'gate_receipt.json');bench=read(OUT/'benchmark.json');verify=read(OUT/'independent_verification.json')
 assert verify['status']=='PASS';assert read(OUT/'evaluation_receipt.json')['metric_rows']==648
 costs={}
 for arm in ['C0','C3']:
  r=[v for v in bench['records'] if v['arm']==arm]
  costs[arm]={k:float(np.quantile([x['total_ms'] for x in r],q)) for k,q in [('p50_ms',.5),('p95_ms',.95)]}
 ratio=costs['C3']['p95_ms']/costs['C0']['p95_ms']
 snapshots=[r['resource_start']['processes'] for r in bench['records']]+[bench['end']['processes']]
 def external(s):return [line for line in s.splitlines() if line.strip() and line.split(',')[0].strip()!=str(bench['pid'])]
 other=any(external(s) for s in snapshots)
 costs.update(p95_ratio=ratio,sampled_external_GPU_process=other,bank_mib=dict(C0=48,C3=336,C5=432),new_reference_forwards=read(OUT/'reference_receipt.json')['new_forwards'],synthetic_forwards=144,benchmark_forwards=bench['new_query_forwards'])
 gate['checks']['cost_p95_le_2x']=bool(ratio<=2 and not other)
 if not gate['checks']['cost_p95_le_2x'] and 'cost_p95_le_2x' not in gate['failed']:gate['failed'].append('cost_p95_le_2x')
 gate['status']='NO_GO' if gate['failed'] else 'GO_S2'
 if gate['status']=='NO_GO':gate['S2']=gate['S3']='NOT_RUN_PRESET_GATE_FAILED'
 save(OUT/'cost_summary.json',costs);save(OUT/'gate_receipt.json',gate)
 aggregate=[]
 for c in CONDITIONS:
  for a,name in zip(ARMS,NAMES):
   v=m[c][a];r=dict(condition=c,arm=a,name=name,**{k:100*v[k]['mean'] for k in ['image_auroc','image_ap','recall','fpr','pixel_ap','aupro_030']},**v['counts_sum_3seeds']);aggregate.append(r)
 with (OUT/'summary.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(aggregate[0]));w.writeheader();w.writerows(aggregate)
 lines=['# D046 RHPM：六类三个seed九臂消融','',f"状态：EXECUTION_COMPLETE / {gate['status']}。全部648个类别级主配置已完成；独立数值与来源复核通过。",'',
 '协议：K4、seeds17/29/43、冻结DINOv2-S/14、共同448、八旋转、九臂及四条件；每类同50 fit/50 clean threshold，rank49严格>，所有扰动沿用clean阈值。原960图为已暴露development；三seed重复使用同一图像，不是独立样本。','',
 '九臂分别检验identity、直接扩库、全图共享、区域留出、均值、宽范围、随机排除、配对方向投影及等秩随机投影。C7不代表NFAD完整复现。','']
 for c in CONDITIONS:
  lines += [f'## {c}','', '| Arm | 方法 | I-AUROC% | I-AP% | Recall% | macro FPR% | FP / FN | Pixel AP% | 联合命中 |','|---|---|---:|---:|---:|---:|---:|---:|---:|']
  for r in [r for r in aggregate if r['condition']==c]:lines.append(f"| {r['arm']} | {r['name']} | {r['image_auroc']:.3f} | {r['image_ap']:.3f} | {r['recall']:.3f} | {r['fpr']:.3f} | {r['FP']} / {r['FN']} | {r['pixel_ap']:.3f} | {r['joint_tp']} |")
  lines.append('')
 lines += ['## 推进门槛','',f"结论：**{gate['status']}**。未通过项："+', '.join(gate['failed'])+'。','',
 '结果不通过时停止当前固定版本，不扩大曝光范围/块数/normal池、不挑另一个臂改名成功。S2新扰动及384正常审计的状态见gate_receipt.json；未通过门槛时不运行。','',
 '## 成本与复核','',f"新参考view前向{costs['new_reference_forwards']}；S0合成query前向144；成本测量前向{costs['benchmark_forwards']}。正式S1 query沿用已验证缓存，没有新query前向。",
 f"C0端到端p50/p95={costs['C0']['p50_ms']:.2f}/{costs['C0']['p95_ms']:.2f} ms；C3={costs['C3']['p50_ms']:.2f}/{costs['C3']['p95_ms']:.2f} ms，p95比={ratio:.2f}。采样时发现其他GPU进程={other}。计时包含query encoder、mask、匹配和读出，排除RGB磁盘读取；bank预驻留，不代表冷启动或连续独占。",'',
 f"验证：5079输入文件hash；36个identity预检；C0全13320分数重放；{verify['NN_points']}个float64 NN点、72个投影点及18整图区域选择独立复算；所有{verify['files_verified']}份raw/retained/audit文件hash。像素评价采用nested histogram和exact subset检查，超阈值自动全量exact；详细修复逐项保留。",'',
 '## 文件','', '- `per_class.csv`：648行逐类/seed/condition/arm及定位、FP/FN。','- `macro.json` / `summary.csv`：均值、SD与重复决策计数。','- `paired_deltas.csv`：相对C0/C1/C2的2000次图像成对bootstrap。','- `paired_flips.csv`：救回FN、损失TP、新增FP、纠正FP。','- `gate_receipt.json`：逐项门槛和S2/S3状态。','- `cost_summary.json` / `benchmark.json`：部署耗时与资源快照。','- `synthetic_diagnostics.json.gz`：已知合成干预，仅作机制诊断。','- `independent_verification.json`：独立oracle及产物完整性。','',
 '原始距离、近邻索引、各状态排序及区域选择保留在服务器runs/course_p3_rhpm_v1；排序ID前缀按各臂trim比例给出全部保留patch，C3/C4/C5共享区域外排序。没有修改旧冻结结果。']
 (OUT/'README.md').write_text('\n'.join(lines)+'\n')
 save(OUT/'report_receipt.json',dict(status='COMPLETE',source_sha256=sha(Path(__file__)),gate=gate['status'],new_perturbation=gate['S2'],normal_audit=gate['S3']))
if __name__=='__main__':main()
