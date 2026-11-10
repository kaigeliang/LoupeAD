# Fixed-K4 File-Level Replacement Diagnostic

状态：四类实际资格通过，完整251正常query诊断运行准备中。用户在视觉审计后同意文件级诊断；来源是图像文件身份，不假装物理对象或scene独立，不继承 Phase 1 的来源独立 GO。固定seed0四参考、每次以seed1/2之一替换一个，每类32组、每源8旋转，原B2各类各层q95不重校准；251 historical normal query，L12主、L9次。阈值、query keep、native top1、模型及grid不变。0 encoder/GPU/training/GT/anomaly query，8032图像-bank组合/16064层分数均是重复测量。

资格：四类各首张正常query、两层，每类两个替换bank直接完整四文件FAISS对照，共16项；逐格误差0，原baseline重放误差0。[资格回执](qualification01/qualification_receipt.json)、[逐项](qualification01/parity_checks.json)。这不是全量替换的独立重算，主执行保持同代码及合同SHA。
