# 局部缺陷是否污染光照校正：Stage A

状态：**COMPLETE / VERIFIED / STOP_CURRENT_PHOTOMETRIC_LEARNING_MOTIVATION**。这是用户于 2026-10-29 要求开始尝试的报告内 CVPR 候选资格实验。2,304 个配对干预、13,824 行方法结果全部完成，208.80秒、0 GPU、0训练。独立实现复算通过；固定区域排除未胜过强简单鲁棒拟合，因此当前版本停止，不启动学习模块或扩大实验。

## 实际结果

科学源码先冻结于 `8b393e5e26c8779e3528a201c5d27b3957ff854e`，再运行。来源与结果哈希见 [运行回执](run/receipt.json)，全部标量见 [metrics.csv](run/metrics.csv)，完整类别/背景汇总与门槛见 [summary.json](run/summary.json)。以下为局部色差 primary 的配对方向响应，不是准确率、召回率或真实缺陷检测性能。

| 方法 | 缺陷方向响应（理想100%） | 重拟合导致的平均响应损失 | 相对缺陷重建误差 |
|---|---:|---:|---:|
| 已知光照 oracle | 100.0000% | ≈0% | ≈0 |
| OLS | 97.5895% | 2.4093% | 0.025397 |
| Huber | 99.3210% | 0.6778% | 0.007230 |
| trimmed10 | **99.9887%** | **0.0107%** | **0.000478** |
| 固定区域排除 block OLS | 98.5172% | 1.4820% | 0.015487 |

`OUR_EXPERIMENT`：自污染在该受控模型中存在：152/1,152个 primary 情形（13.19%）中，OLS相对固定clean参数损失≥5%。但普通trimmed10已经接近oracle；block在24/24背景中的平均方向响应都低于Huber和trimmed10，没有背景达到预定额外+.03门槛，缺陷重建误差为两者的2.14×和32.39×。失败的是额外收益门槛，不能据此引入更复杂模型。

机制分解：block在完全落于块内的色差干预中保留99.9995%方向响应；跨四块边界时降至97.0349%。块外拟合仍会纳入其余块的缺陷，所以固定块的数学独立性不保证整个缺陷被保护。即使缺陷在一个块内，其余15个块的校正也会受它影响，造成区域外泄漏。边界结果与泄漏均完整保留。

全部正常质量与负对照门槛通过：block的edited-normal绝对p99仅比trimmed10高约0.58%，clean RMSE接近oracle，棋盘格每背景平均gain最大偏离1为0.000114。输入越界比例0、最小参考强度方差0.001975，未出现饱和或低方差退化。工程正常不等于方法晋级；最终仍按两个收益门槛失败停止。

**结论边界**：只对全局RGB affine、局部合成edit、同图privileged reference成立。没有读取真实异常/GT，没有独立产品参考、DINO特征、真实AUROC/Pixel AP或学习模型结果。不能推广为否定全部区域排除方法，也没有建立CVPR级贡献。

## 问题、范围与来源

假设 `OUR_HYPOTHESIS`：query 的局部缺陷会拉动共享校正参数，继而减少缺陷响应；待检区域不参与参数估计可能保留证据。课程对应 [P3 Robustness & Reliable Decisions](../../../docs/COURSE_REQUIREMENTS.md)，保留既有少样本正常参考、单图检测与像素定位主任务。当前报告的误报/门控失败不自动支持这个假设。

“异常会干扰域对齐”已有 [RoDA](https://arxiv.org/html/2503.14910v1) 等工作；留区独立性也不作为新理论主张。配准、鲁棒拟合和区域排除本身不是本文候选的创新证明。本轮的用途是决定是否值得进一步研究缺陷独立校正，而非给既有技术换名。

## 冻结设计

- [机器协议](protocol.json)、[输入身份与哈希](input_manifest.json)。从既有 VisA manifest 的六类 `normal_fit[:4]` 选取共 24 张官方 train normal。其项目角色为 calibration，全部是 `old_six_development`，不是独立确认。未读取真实异常图或 GT。
- 使用同图干净背景作 **privileged paired reference**，不是独立产品间的 K-shot 检索。Pillow bilinear resize 到 256²，再将 RGB 范围压缩至 `[.15,.8]` 以避免饱和。已知逐通道 affine 加噪声；局部 edit 在光照变换前加入。保留 float64，不 clipping；clean/edit 共用噪声。
- 24 背景 × 4 光照（含 identity）× 3 面积（边长 8/16/32）× 2 幅度 × 2 图案 × 2 固定位置 = **2,304 个配对干预**。固定位置分别在 4×4 网格块内、四块交界，独立于图像/缺陷标签。局部色差为 primary；2×2 零均值棋盘格为负对照，两者均完整报告。
- 对照：不校正、已知光照 oracle、OLS、Huber、trimmed10、固定 4×4 block OLS。所有方法使用同一 paired reference；block OLS 为每个块用其他15块拟合并只校正待检块，完整执行16次拟合。估计器不接收 edit mask。mask 只用于评价。
- Huber/trimmed 按通道从 OLS 初始化，最多50轮且参数变化≤1e-9时停止；trimmed固定保留 `max(1,floor(.9N))` 个绝对残差最小像素。共同 slope 范围 `[.5,2]`；加权 reference variance <1e-10 时 fallback gain1。实现与测试见 [核心](../../../scripts/research/photometric_contamination.py)、[runner](../../../scripts/research/run_photometric_contamination.py)、[测试](../../../tests/test_photometric_contamination.py)。
- 指标以 `corrected(edit)-corrected(clean)` 与已知 edit 比较，记录方向增益、缺陷重建误差、区域外泄漏、参数漂移，以及绝对正常区 p99 / clean RMSE。共享噪声差分只测校正对缺陷的响应，不意味着真实检测信噪比提高。

## 投入门槛与停止条件

阈值在运行前固定，是保守预算门槛，不是统计显著性标准。统计单位为24个原始背景，同图变体不视为独立样本。全部门槛通过才 `GO_TO_REAL_DEVELOPMENT`：

1. Primary 中至少10%的 OLS 情形，重新拟合相对固定 clean 参数损失≥5%缺陷方向响应，表明此模型下自污染足够明显。固定 clean 参数对照无需额外拟合，避免把原本的光照估计误差误判为缺陷污染。
2. 至少18/24背景中，block OLS 的 primary 平均 gain 同时比 Huber、trimmed10 高≥.03；primary 平均相对重建误差同时至少低20%。
3. 全部变体的 clean RMSE、clean正常区 p99、edited正常区 p99 均不超过两个强鲁棒对照的1.05倍。直接比较绝对 p99，不以比值的比值代替。
4. 跨块 gain 的5th percentile≥.90；棋盘格每背景平均 gain 距 oracle1不超过.02。

失败则 `STOP_CURRENT_PHOTOMETRIC_LEARNING_MOTIVATION`；不得在本轮扩大缺陷、调参数或弱化鲁棒对照以造收益。工程/来源/数值核验失败则 `INCONCLUSIVE`。即使通过，也仅允许判断需要真实开发数据与独立正常参考验证；没有训练或 CVPR 录用结论。

## 执行与复核

本机 CPU，4进程，每进程数值库线程为1；worker计算总墙钟限900秒，父进程超时终止本轮全部子进程。0 GPU、0训练。只保留输入哈希、协议、源码、逐项标量结果、汇总与运行/独立审核回执，不提交原始 RGB、模型或缓存。

运行前：核心与指标分离29项测试通过；独立agent审查后补了棋盘格负对照、绝对 p99、固定clean参数诊断和父进程预算终止。运行后独立重算全部门槛，并在预先指定的24组（每类首图×4光照、side32、amplitude.06、color_offset、boundary）检查50/200轮鲁棒拟合稳定性和保存指标。若数值不稳定，不能把弱基线当作方法收益。[工程验证](validation/README.md)保留原环境失败日志；项目规定的干净CI环境合计170 passed、7 skipped，来源/链接/保存分数检查通过。

[独立审计回执](audit.json)与[审计程序](../../../scripts/research/audit_photometric_contamination.py)：不导入producer模块，完整检查13,824行身份、所有结果/源码/24源图字节哈希；288个数值汇总字段差0，判定一致。预定24组×6方法共1,728个标量独立复算，最大绝对差1.142e-11；48个鲁棒对照对的clean/edit在50与200轮下参数和gain差均0。审计用时18.38秒。此为同一AI的独立实现审核，非人工验收；没有独立重跑其余2,280组，收敛稳定性也只对指定子集成立。

从仓库根目录，使用安装了 `scripts/ci/requirements.txt` 的 Python（本实验只依赖 NumPy/Pillow）：

```bash
python -m pytest -q tests/test_photometric_contamination.py
python scripts/research/run_photometric_contamination.py \
  --archive /path/to/VisA_20220922.tar \
  --run-dir /path/to/new-run-directory
python scripts/research/audit_photometric_contamination.py \
  --archive /path/to/VisA_20220922.tar \
  --out /path/to/new-audit.json
```

runner 拒绝覆盖现有运行目录，并核验所有输入哈希。重建输入身份时另传一个新 `--input-manifest` 路径并加 `--prepare`；该步骤只读取已指定正常图，不计算科学结果。既有协议、输入、源码与结果冻结后保持原字节。正式 few-shot、真实缺陷、DINO特征和所有模型训练均 **NOT_RUN**。
