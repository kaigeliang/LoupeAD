# ContextMixture第一阶段小规模验证

用户2026-11-07明确授权实现、CPU和官方一致性通过后仅跑阶段A，禁止第二阶段/全量。固定设计见[架构入口](../reference_difference_design_v1/README.md)，执行合同[contract.json](contract.json)。新合同覆盖旧设计execution=false的授权状态，不改变算法/参数或旧冻结文件。

当前进度以[TASKPLAN](../../../TASKPLAN.md)为准；实现/资格尚未完成，尚无实验结果或科学GO。A实现运行，B独立评价器/CPU及pre-run复核，A复核B评价器。阶段A四类379test含全部251normal/128anomaly，16ref/80cal；12臂。

CPU资格、实现来源、正式运行与评价回执将集中在本入口，原设计/旧裁块结果保持。预算仅本阶段15187次fullDINO/7200秒/24GiB GPU/64GiB RAM/30GiB新盘；不得借阶段B额度。
