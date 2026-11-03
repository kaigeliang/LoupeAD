# CoinDefect6k 制造缺陷子集：开发数据接入

**状态：FROZEN / NOT_DOWNLOADED。** 为减少反复使用相同VisA/MVTec开发图片导致的适应性偏差，预登记[Zenodo作者发布](https://zenodo.org/records/18773634)的制造缺陷公开ZIP为**开发数据**，不作独立确认。该记录元数据为开放访问、CC BY 4.0；ZIP的发布者大小591,808,561字节、MD5 `f410e4bb200e8e8efe7c0256778f3930`。另一circulation子集和未公开约20%均不获取、不用于选择，也不自动认定为独立确认。

[获取协议](protocol.json)限制远端仅`kliang-server/kgliang033`，读取完整ZIP字节并核发布者大小/MD5及记录本地SHA-256；下载阶段不列出、提取或解码ZIP内图像，不执行模型。读取ZIP字节含开发测试图压缩数据，不能称完全未接触。有限项目文本/路径搜索没有发现该名称，不证明历史或预训练无重叠；实物/采集组划分、许可文件、像素掩码及可用性仍待核查。所有样本仅供开发，正式确认另行审核并在方法冻结后执行。

## First acquisition attempt: failed, preserved

On 2026-10-27 the remote fetch ended after 287.86 seconds with `PUBLISHER_SIZE_OR_MD5_MISMATCH`. It received 6,245,180 bytes instead of the publisher's 591,808,561 bytes. The later HEAD response advertised the expected full length; the cause of the early EOF is not established. The stopped attempt's `failure.json`, partial file, and log remain under `/data/disk1/home/kgliang033/runs/luna_coindefect_dev_prep_v1_20261027`. No archive was verified, listed, extracted, decoded, or used. The frozen protocol specifies no automatic retry.
