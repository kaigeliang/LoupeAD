# 工程验证回执

2026-10-29，科学源码冻结 `8b393e5e26c8779e3528a201c5d27b3957ff854e`。

- 新增核心与指标分离测试：`python -m pytest -q -p no:cacheprovider tests/test_photometric_contamination.py`，**29 passed**。
- 项目原有 `.venv` 执行 `bash scripts/ci/check.sh`：首批71 passed；第二批93 passed、7 skipped、6 failed，均为旧 ContextNormal 测试检测到 `CPU helper imported torch`。原始失败日志保留在 [initial_environment_ci.log](initial_environment_ci.log)，未改旧测试以掩盖失败。
- 按 `scripts/ci/requirements.txt` 创建不含 PyTorch 的独立 Python 3.11 CI 环境，以相同 `bash scripts/ci/check.sh` 复核：首批71 passed，第二批99 passed、7 skipped，来源/链接与保存分数审计也通过，exit 0。完整日志见 [clean_environment_ci.log](clean_environment_ci.log)。合计 **170 passed、7 skipped**；14条既有 warnings 保留。
- 暂存/分支检查将标准 `csv.writer` CRLF及原始pytest失败格式中的行尾空格识别为空白。为保持证据原字节，沿用仓库已有做法，仅为本轮 `run/metrics.csv` 设置 `-text whitespace=cr-at-eol`、原失败日志设置 `-text whitespace=-blank-at-eol`；不转换CSV、清洗原日志或回写回执。随后完整分支diff空白检查通过。

环境兼容检查与科学结论分开：上述检查不代表真实检测性能。临时 CI 环境、安装日志及临时日志副本在验证完成后清理；本目录保存的原始失败和成功日志保持不变。
