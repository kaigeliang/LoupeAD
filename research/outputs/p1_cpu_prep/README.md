# P1 CPU 准备交接 · 2026-10-21

历史状态：**PREPARED_WAIT_FOR_USER_GPU_COMMAND**（2026-10-21）。此前未进行真实模型forward；2026-10-27 用户已明确授权新的独立首轮诊断，旧准备文件和冻结样本继续作为输入。当前运行见[RotRef minimal v1](../rotref_minimal_v1/README.md)及其[冻结协议](../rotref_minimal_v1/protocol.json)。
主比较只包含A0原版八角度旋转与A1关闭旋转。它们共享query、reference IDs、PCA mask与评分方式。本轮没有真实模型forward、特征提取、检测指标或算法有效性结论。

## 资产与数据

|项目|实际状态|
|---|---|
|官方AnomalyDINO|固定b9d1c2648e3a5247437d4d953d907a8f3d994457，未修改官方源码|
|官方DINOv2|固定7764ea0f912e53c92e82eb78a2a1631e92725fc8；实际import源文件均留SHA|
|官方VisA split|spot-diff固定2a692ab575001cbde74d402d897a7286086c6199；1cls.csv固定SHA|
|模型权重|DINOv2-S/14，88,283,115字节；SHA256 b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9|
|结构检查|CPU上weights_only加载，strict全部键匹配，22,056,576参数，tensor均finite，forward0|
|VisA传输来源|官方1,929,840,640字节tar缓存；SHA256 2eb8690c803ab37de0324772964100169ec8ba1fa3f7e94291c9ca673f40f362|
|解包范围|仅271张选中图像+48张异常mask，约61MiB；其他图片未解包/解码|
|开发query|pcb1/macaroni1/capsules/cashew，每类12normal+12anomaly，总96|
|正常校准|每类32，共128；与reference和开发query不重叠|
|reference|K1/4，seeds17/29/43，nested无放回；跨seed共47张unique图（capsules11，其他各12）|
|本分支确认候选预留|2066张official test图的路径已登记，本分支初次准备未解包/解码；历史独立资格未成立，见下方更正|

官方归档整体下载只作为数据传输与来源验证；选择仅使用官方CSV路径/标签和预注册seed/hash，不通过全train池图像/特征挑选有利reference。官方公开源未提供本轮可独立核对的SHA256签名；这里是HTTPS来源、ETag/长度与本地SHA冻结，不冒充publisher SHA证明。

完整文件级SHA、尺寸、角色见prepared_files.json与selection_manifest.json。GT描述只在固定IDs后生成，没有据此换样本。CPU geometry audit检查官方448小边、保比例、裁到14倍数：所选异常无整块GT被裁没；裁后共86个≤196px开发GT连通域。这是数据描述，不是86个漏检，也不是异常机制证据。

## 对照与追踪代码

配置：`research/p1/configs/rotation_diagnostic.json`。

- A0 angles=[0,45,90,135,180,225,270,315]，A1=[0]；query及其PCA mask两组复用，reference masking关闭。
- 继承官方图像变换/PCA和旋转函数；官方normalized L2/2的1NN距离、mask后零填充、完整grid top1%与sigma4 map保持一致。
- controlled difference：课程随机reference清单替代官方sorted连续块；PCA RNG固定0并复用mask；不能称完整原论文逐数字复现。
- nearest bank index可还原reference图ID、角度、source patch row/col、逆仿射回原图的patch中心。反射边界来源显式标记，中心映射不是完整感受野或严格像素因果解释。
- 每个query保存pre-mask距离、native grid、post map、mask及来源；保存d_no_rotation-d_augmented，只有strict distance reduction才区别于同距离tie。非零角度匹配本身不证明有害。
- 默认runner拒绝执行；`--preflight`只做文件/源码哈希检查。GPU执行必须等新用户命令，且需要显式execution flag与授权文字；这些参数的存在不构成自动授权。
- 已准备future CPU分析入口：image AUROC/AP、32normal校准阈值下FPR/FNR、异常GT cell的匹配来源/距离差；pixel AP/AUPRO完整汇总仍待后续接入，不声称已完成评估器。

A2重复bank、A3随机/coreset容量对照继续DEFERRED，不会随A0/A1自动运行；若no-rotation足够，停止额外模块创新主张。

## CPU 验证

16项检查通过，包括官方top1%精确一致、八角度中0°为identity、bank包含关系、重复bank距离不变、来源解码/逆warp边界、mask几何、seed/划分稳定与默认执行闸门。
另在两组路径中使用无学习的合成features运行官方CPU检索逻辑，与新追踪器的scores/native grids一致。测试只替换原函数的无条件CUDA synchronize为空操作；没有调用真实DINO forward或GPU。

发现过测试夹具把JPEG编码前像素与官方JPEG解码后像素比较的问题，已改为双方读取同一JPEG；未放宽数值容差。日志中的FAISS SWIG及matplotlib/pyparsing deprecation warnings不影响本轮断言，不代表CUDA可运行性已验证。

CPU环境是本机Python3.11.15 / torch2.5.1 / torchvision0.20.1 / numpy1.26.4 / faiss-cpu1.9.0.post1，完整版本见environment_receipt与requirements-macos-arm64.lock.txt。
未来Linux CUDA环境尚未建立；requirements-gpu-linux.in仅是版本输入，需在选定GPU主机冻结平台依赖并检查兼容性，不能拿macOS测试代替CUDA smoke test。

## 可重复的CPU检查命令

在repo根目录运行（不加载真实模型forward）：

```bash
CUDA_VISIBLE_DEVICES='' .venv/bin/python scripts/p1/run_diagnostic.py --preflight
CUDA_VISIBLE_DEVICES='' .venv/bin/python -m pytest -q tests/test_p1_preparation.py
```

`prepare_environment.py`允许CPU严格加载权重结构但不forward；`prepare_data.py`再次运行应保持同一选中清单，变动资产时拒绝静默覆盖。

## 信息预算和后续边界

每个run仅K reference。使用32目标normal校准时叫“K reference+32 calibration”，不叫严格总预算K-shot。另有每类12开发normal和12开发anomaly已用于诊断，须在研究总账披露；跨三seed消费的normal是reference并集+32calibration+12dev，即capsules55、其余56。confirmation与开发集合隔离。
GPU配置上限608张forward（由冻结清单算出的实际请求数600）、15分钟wallclock、0训练更新；重启/超时不自动追加。actual wallclock是否足够取决于未来硬件，届时先受限验证再决定，不自动扩大预算。
当前不填任何检测结果表，不断言关闭旋转已经更好或已足够。收到新GPU命令后，先核对主机/环境和文件SHA，再执行A0/A1并检查失败patch来源；若有必要，再请求范围内后续容量/warp控制。

## 2026-10-27 项目级历史暴露更正

本分支准备/筛查未加载预留图，但[跨项目身份审计](../miss_atlas_diagnostic_v1/attempt01/confirmation_exposure_audit.json)发现全部2066个ID出现在既有十二类课程test清单并有解码哈希，其中462个也在已有V2完整推理test清单。此前“独立确认保留”只描述当时本分支的预留意图，不能证明项目级未暴露、采集组独立或最终确认资格。冻结selection和旧回执不改；仍禁止将这些预留ID用于开发选择。
