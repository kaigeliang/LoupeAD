"""Produce the local evidence gallery and a standalone diagnostic plot."""
import argparse
import html
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ap=argparse.ArgumentParser();ap.add_argument('--root',required=True,type=Path);a=ap.parse_args();P=a.root
e=json.loads((P/'evaluation.json').read_text());sel=json.loads((P/'selection.json').read_text())
points=json.loads((P/'result/points.json').read_text())
fig,axes=plt.subplots(1,2,figsize=(11,4.4),sharey=True)
for ax,arm in zip(axes,['CenterNormal','ContextNormal']):
    pairs=e['pairwise'];x=np.arange(1,9)
    normal=np.array([r[arm]['normal_R'] for r in pairs]);defect=np.array([r[arm]['defect_R'] for r in pairs])
    ax.vlines(x,np.minimum(normal,defect),np.maximum(normal,defect),color='#ccd3d9',lw=2)
    ax.scatter(x,normal,label='Normal point',s=52,color='#1673b8',zorder=3)
    ax.scatter(x,defect,label='GT defect point',s=58,marker='^',color='#c84a38',zorder=3)
    ax.axhline(sel['thresholds'][arm]['t_ctr'],ls='--',color='#59636d',lw=1,label='Frozen center threshold')
    ax.set(title=f"{arm}: local AUROC {e['all_point_metrics'][arm]['AUROC']:.3f}",xlabel='Fixed location pair',xticks=x,ylim=(0,.85))
    ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.15)
axes[0].set_ylabel('Center cosine distance R (max over two donors)')
handles,labels=axes[1].get_legend_handles_labels()
fig.legend(handles,labels,loc='lower center',ncol=3,frameon=False,fontsize=9)
fig.suptitle('16 oracle-located points; development diagnosis, not image detection performance',fontsize=11)
fig.tight_layout(rect=(0,.10,1,.94));fig.savefig(P/'local_distances.png',dpi=180);plt.close(fig)

font=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',17)
ab=[r for r in points if r['label']]
for start in [0,4]:
    sheet=Image.new('RGB',(1400,720),'white');draw=ImageDraw.Draw(sheet)
    for j,q in enumerate(ab[start:start+4]):
        x=(j%2)*700;y=(j//2)*360;t,r,c=q['cell'];box=q['metadata']['boxes_native_half_open'][t]
        im=Image.open(P/'raw'/q['image_id']).convert('RGB').crop(box).resize((448,448),Image.Resampling.BILINEAR)
        mask=Image.open(P/'raw'/q['image_id'].replace('/Images/','/Masks/').replace('.JPG','.png')).convert('L').crop(box).resize((448,448),Image.Resampling.NEAREST)
        arr=np.array(im);m=np.array(mask)>0;overlay=arr.copy();overlay[m]=(arr[m]*.45+np.array([240,0,80])*.55).astype('uint8');ov=Image.fromarray(overlay)
        for view in [im,ov]:
            dv=ImageDraw.Draw(view);dv.rectangle(((c-2)*14,(r-2)*14,(c+3)*14-1,(r+3)*14-1),outline='cyan',width=2)
            dv.rectangle((c*14,r*14,(c+1)*14-1,(r+1)*14-1),outline='#ff00ff',width=2)
        draw.text((x+10,y+8),f"{q['point_id']} {Path(q['image_id']).name} center GT {q['center_GT_fraction']:.3f} / ring GT {q['ring_GT_fraction']:.3f}",font=font,fill='black')
        sheet.paste(im.resize((300,300)),(x+10,y+45));sheet.paste(ov.resize((300,300)),(x+330,y+45))
    sheet.save(P/f'GT_check_{start//4+1}.jpg',quality=94)

esc=html.escape
body=['<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>ContextNormal 局部机制验证</title><style>body{font:16px/1.7 system-ui;max-width:1100px;margin:32px auto;padding:0 24px;color:#17212b}img{max-width:100%;height:auto}table{width:100%;border-collapse:collapse}td,th{border:1px solid #ccd3da;padding:8px}details{border:1px solid #ccd3da;padding:12px;margin:12px 0}summary{cursor:pointer}.note{padding:16px;background:#eef3f8}a{color:#135fa0}</style>',
      '<h1>ContextNormal：局部机制验证</h1><p>2026-10-25 · 8正常＋8缺陷 · candle / clean · 50张正常参照 · 固定DINOv2 H缓存与原阈值</p>',
      '<p class="note"><b>本轮没有建立Context的额外收益。</b>结构匹配更合理，但固定局部位置的区分能力未超过直接中心检索；正常外围/异常中心的严格机制仍受样本适用范围限制。当前ContextNormal路线不晋级，不扩大实验。</p>',
      '<p>按SHA固定抽样，排除前两轮已记录视觉检查的query身份。全部来自已暴露development；GT用于指出诊断位置，不能称检测性能、独立测试或正常训练过程。视觉判断先遮住中心3×3，隐藏分数与方法，提交封存后才揭示；由同一Codex完成，非独立人工gold。</p>',
      '<h2>结果</h2><table><tr><th>指标</th><th>ContextNormal</th><th>CenterNormal</th></tr>']
body.append(f"<tr><td>全部16点局部AUROC</td><td>{e['all_point_metrics']['ContextNormal']['AUROC']:.3f}</td><td>{e['all_point_metrics']['CenterNormal']['AUROC']:.3f}</td></tr>")
body.append('<tr><td>两个Context参照均可靠的12点（7正常/5缺陷）</td><td>1.000</td><td>1.000</td></tr><tr><td>参照结构可靠 / 存疑 / 错误（各32个）</td><td>27 / 5 / 0</td><td>15 / 6 / 11</td></tr><tr><td>原局部门槛支持：正常 / 缺陷</td><td>6 / 0</td><td>7 / 1</td></tr></table>')
body.append('<p>成对bootstrap的AUROC差值（Context−Center）为−0.109，95%区间[−0.375, 0.031]；小样本不支持宣称普遍优劣。结构可靠子集是视觉条件选择，不是无偏估计；没有为了这批点选择新阈值。</p><img src="local_distances.png" alt="16个固定点的中心距离">')
body.append('<h2>为什么不能归结为眼睛不行</h2><p>同一特征用于直接中心检索，已能把多数正常与缺陷点分开。Context确实降低了粗结构错配，但正常0964的中心距离达到0.776，超过本轮全部缺陷点；正常0648的距离0.540也超过冻结中心阈值。对应结构大体正确，不代表中心token的精确位置和特征可比。</p>')
body.append('<h2>机制适用范围</h2><p>8个缺陷图中，仅020.JPG存在“中心有GT、外环完全无GT”的完整网格候选；另外7例所选环有6.5%–28.8%的像素被GT覆盖，其他完整网格也未找到同时满足中心有GT、外环无GT的点。检查前固定的回退规则保留了这些例子，没有换样本。因此本轮能讨论局部对应和区分，不能声称充分验证了纯正常周围推断异常中心。DINO环特征还可能通过全局attention看到中心，即使像素环无GT也不等于信息隔离。</p><img src="GT_check_1.jpg" alt="前四例GT与网格"><img src="GT_check_2.jpg" alt="后四例GT与网格">')
body.append('<h2>逐点记录</h2><p>每项含先前封存的视觉判断、揭示后的原始距离，以及遮分版本。灰色中心仅用于视觉审阅，不对模型输入做修改。</p>')
for r in e['rows']:
    opaque=r['opaque_id'];body.append(f'<details><summary>{r["point_id"]} · {Path(r["image_id"]).name} · {"缺陷" if r["label"] else "正常"}</summary><p>{esc(r["visual_note"])}</p>')
    for arm in ['ContextNormal','CenterNormal']:
        x=r[arm];body.append(f'<p>{arm}: C={x["C"]:.6f}, R={x["R"]:.6f}; ratings={esc(str(x["ratings"]))}; 原局部支持={x["original_point_support"]}</p>')
    body.append(f'<a href="blinded/{opaque}.jpg">原遮分图</a><img loading="lazy" src="revealed/{opaque}.jpg" alt="{r["point_id"]}"></details>')
body.append('<h2>可核验记录</h2><p>CPU匹配150.86秒，峰RSS约133MiB，0新encoder、0GPU；66份特征file/payload哈希和16图/64视图像素哈希通过；64个参照的独立FP64距离复算最大误差3.71e−7。这里“独立复算”指不同数值计算路径，由同一任务执行，不是另一人审核。</p><p><a href="evaluation.json">全部数值</a> · <a href="visual_annotations.json">揭示前视觉记录</a> · <a href="result/receipt.json">CPU回执</a> · <a href="selection.json">固定选样</a></p></html>')
(P/'review.html').write_text(''.join(body))
print('Created local_distances.png, two GT panels, and review.html')
