# 官方源码静态审查

访问2026-10-20。仅阅读源码/配置、Git元数据、文件哈希；没有import第三方库、模型前向、训练或GPU作业。固定版本见 `code_manifest.json`，不是默认跟随main。全部结论为CODE_OBSERVATION，未执行的后果仍属假设。

|模型|官方仓库|固定commit|源码许可证|
|---|---|---|---|
|AnomalyDINO|https://github.com/dammsi/AnomalyDINO|`b9d1c2648e3a5247437d4d953d907a8f3d994457`|LICENSE Apache-2.0|
|AnomalyCLIP|https://github.com/zqhang/AnomalyCLIP|`3911738c0867544f545a076ad78f3f11d9ecbfdf`|LICENSE MIT|
|ReMP-AD|https://github.com/cshcma/ReMP-AD|`d3fbc46adfd91406859b90dece65c221343096c7`|LICENSE MIT|

上述为仓库LICENSE文本核对；数据/CLIP/DINO权重及第三方代码许可须独立记录，不自动沿用顶层LICENSE。

## AnomalyDINO

|位置/函数|直接可见行为|证据与诊断接口|
|---|---|---|
|[utils.get_dataset_info](https://github.com/dammsi/AnomalyDINO/blob/b9d1c2648e3a5247437d4d953d907a8f3d994457/src/utils.py#L144-L168)|VisA agnostic全类mask+rotation，informed/masking_only关rotation|ADC01；不要发明“原版没有mask”|
|[detection.run_anomaly_detection](https://github.com/dammsi/AnomalyDINO/blob/b9d1c2648e3a5247437d4d953d907a8f3d994457/src/detection.py#L70-L101)|按sorted文件名的seed*K连续块选参考；8角度增强来自utils；mask_ref_images默认False|ADC02；random无放回另列controlled设置|
|[DINOv2Wrapper](https://github.com/dammsi/AnomalyDINO/blob/b9d1c2648e3a5247437d4d953d907a8f3d994457/src/backbones.py#L93-L174)|torch.hub加载，最后层tokens；小边等比例resize，裁右/下边到patch整数；PCA threshold10，中心35%判断翻转，dilate/close|ADC05；导出原图到grid变换与mask|
|[scoring/save](https://github.com/dammsi/AnomalyDINO/blob/b9d1c2648e3a5247437d4d953d907a8f3d994457/src/detection.py#L163-L196)|L2-normalized search距离/2=cosine distance，1NN；query mask后距离填0；存npy原生网格、可存tiff|ADC03；match2to1可导出但现未保存来源|
|[utils.augment_image/dists2map](https://github.com/dammsi/AnomalyDINO/blob/b9d1c2648e3a5247437d4d953d907a8f3d994457/src/utils.py#L7-L30)|0到315度步45八视角；bilinear+sigma4|ADC04；只增强reference，不是query TTA|
|[post_eval.mean_top1p](https://github.com/dammsi/AnomalyDINO/blob/b9d1c2648e3a5247437d4d953d907a8f3d994457/src/post_eval.py#L293-L303)|floor1%与max fallback，平滑map max为另一个函数|ADC06；full-grid分母要保留|

已查范围：README、两个runner、src/backbones/detection/utils/post_eval。该few-shot调用链未发现learned adapter、prompt融合、coreset或多输入尺度融合；这只是所读路径范围结论。448/672分开跑不是多尺度fusion。AD01、ADC01–ADC06。

运行前还需固定DINOv2上游commit/权重SHA与FAISS版本；官方CPU FAISS只意味着检索能在CPU，detection仍有torch.cuda.synchronize调用（line185），不能直接承诺整条pipeline在无CUDA机器可运行。

## AnomalyCLIP

|位置/函数|已有机制与版本|证据|
|---|---|---|
|[train](https://github.com/zqhang/AnomalyCLIP/blob/3911738c0867544f545a076ad78f3f11d9ecbfdf/train.py#L35-L105)|Adam只优化prompt learner；图像CE、mask focal+Dice，视觉特征在no_grad|ACC02|
|[Dataset](https://github.com/zqhang/AnomalyCLIP/blob/3911738c0867544f545a076ad78f3f11d9ecbfdf/dataset.py#L40-L53)|默认mode=test，train.py调用未覆盖；辅助test partition训练符合原文|ACC05 AC01|
|[test](https://github.com/zqhang/AnomalyCLIP/blob/3911738c0867544f545a076ad78f3f11d9ecbfdf/test.py#L66-L112)|checkpoint prompt_learner，DPAM20，global probability整图；local层相似度相加，最后Gaussian|ACC01|
|[AnomalyCLIP_forward](https://github.com/zqhang/AnomalyCLIP/blob/3911738c0867544f545a076ad78f3f11d9ecbfdf/AnomalyCLIP_lib/AnomalyCLIP.py#L270-L308)|逐层clone不同tensor；V-V/原Q-K双路径见同文件71–94|ACC04|
|[test.sh](https://github.com/zqhang/AnomalyCLIP/blob/3911738c0867544f545a076ad78f3f11d9ecbfdf/test.sh#L1-L39)|features_list24，518，epoch15；训练shell对应MVTec→VisA|ACC03|
|[similarity-map](https://github.com/zqhang/AnomalyCLIP/blob/3911738c0867544f545a076ad78f3f11d9ecbfdf/AnomalyCLIP_lib/model_load.py#L222-L235)|先native softmax，再bilinear到输入尺寸|ACC01的细化接口|

审查README、train/test脚本、prompt_ensemble、dataset、utils、model_load、AnomalyCLIP.py。已有text prompt learning、deep text refinement、DPAM、可选multi-layer sum、bilinear+Gaussian；在该test路径未见target normal memory、foreground PCA或query TTA。不能将这些缺席推广到所有fork/所有脚本。

纸面与代码版本：AC06记录v8四层/lambda1与v12 top-layer/lambda4差异；当前train.py lam=4，shell layer24。README作者声明2025-04修复中间输出。复现实验以当前固定源码+正确checkpoint为一组，不拼接历史数字。

`model_load.py`26–38记录OpenAI CLIP下载URL及作者机器cache路径；不要直接运行下载。clone自带30个prompt .pth，未加载。用于VisA候选`9_12_4_multiscale_visa/epoch_15.pth`22MB，SHA见阅读卡。它是MVTec训练的脚本对应版本，二进制监督历史仍不能仅凭文件名独立证明；未来应记录训练配置或权重发布说明。克隆时macOS警告两个大小写冲突的pyc，均是缓存文件；源码审查不受影响，运行前应隔离环境并清缓存。

## ReMP-AD

|位置/函数|已有机制/接口|证据|
|---|---|---|
|[memory](https://github.com/cshcma/ReMP-AD/blob/d3fbc46adfd91406859b90dece65c221343096c7/few_shot.py#L5-L46)|目标normal patch/class tokens，按4层存memory|RMC01相关输入|
|[ICTR](https://github.com/cshcma/ReMP-AD/blob/d3fbc46adfd91406859b90dece65c221343096c7/modules/ICTR.py#L4-L51)|CTB权重=(1-min reference similarity+query similarity)^2；hard shrink lambda；prototype cosine +1NN cosine；bilinear|RMC01；可分别导出CTB/prototype/NN而不是只看final map|
|[scoring](https://github.com/cshcma/ReMP-AD/blob/d3fbc46adfd91406859b90dece65c221343096c7/modules/scoring.py#L16-L144)|VPK稀有性mask，LPK文本mask，交集CC≥2cell，region mean，0.2region+0.8patch|RMC02；base path仍保留|
|[transformer](https://github.com/cshcma/ReMP-AD/blob/d3fbc46adfd91406859b90dece65c221343096c7/open_clip/transformer.py#L319-L358)|12/18/24层已有VPK attention weighting|RMC07|
|[test branch fusion](https://github.com/cshcma/ReMP-AD/blob/d3fbc46adfd91406859b90dece65c221343096c7/test.py#L178-L219)|query分别weighted和unweighted编码；text/global与sum(memory+language maps)|RMC03|
|[final score](https://github.com/cshcma/ReMP-AD/blob/d3fbc46adfd91406859b90dece65c221343096c7/test.py#L240-L270)|map max按每类整个test cohort min-max后与global等权；F1取PR最优|RMC04；静态可见transductive normalization，需部署替代规范|
|[sampling](https://github.com/cshcma/ReMP-AD/blob/d3fbc46adfd91406859b90dece65c221343096c7/dataset.py#L10-L35)|torch.randint可重复选参考|RMC05|
|[config](https://github.com/cshcma/ReMP-AD/blob/d3fbc46adfd91406859b90dece65c221343096c7/config/visa.yaml#L1-L29)|MVTec auxiliary、3epoch、518、4层、lambda0.72|RMC06；run_visa.sh先train后test，未执行|

另读 `train.py`81–165（默认Dataset test，mask focal/Dice），`model.py`4–19（paper称MLP，实际每层nn.Linear），`data/visa.py`7–40（1cls.csv映射），README/LICENSE。未发现当前config路径所需`result/visa/epoch_3.pth`随仓分发；这是checkpoint获取阻塞，不代表官方从未发布。未执行import，不声称运行就绪。
现有模块已包括memory relevance weighting、prototype reconstruction、区域融合、多层feature fusion、mask attention和分支aggregation。`cal_ano_map_`有局部窗口代码，但被调用的是`cal_ano_map`，不能因死/备用代码宣称default multi-scale inference。未在所读default test调用链找到Gaussian smoothing/coreset/query TTA；不推断整个仓库没有。

## 各模型的B问题接口

|阶段|AnomalyDINO|AnomalyCLIP|ReMP-AD|
|---|---|---|---|
|raw feature/scoring|unmasked query+NN match/source（需instrument）|global+native每层text probability|CTB weights、prototype/NN、VPK/LPK区域支持|
|native grid|已存mask后的npy|插值前sm[:,:,2]|ICTR local距离与VL_seg插值前logits|
|postprocess|mask→bilinear→sigma4|layer sum→bilinear→sigma4|各支bilinear+sum，无default Gaussian|
|image score|raw-grid top1%，Gaussian无作用|global head，Gaussian无作用|global+test-cohort归一化map max|

可接入不等于共享失效因果；这里仅定义未来记录接口。H02未验证。
