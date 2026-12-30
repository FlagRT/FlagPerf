<!-- Copyright 2026 Suscom Lab, The Hong Kong University of Science and Technology (Guangzhou) -->
# 训练文档入口

[FlagScale 训练实战：从原始 ZIP 跑 LightGCN / DIN](examples/flagscale-sar/README.md) · [训练 Profile 接口与五项常见问题](profile.md)

| 任务 | 从这里开始 |
| --- | --- |
| 已经有训练循环，想选几个更新看算子、通信和重叠 | [训练 Profile 快速上手](profile.md)（本分支源码） |
| 运行标准案例、检查点、DDP、对比训练结果 | [Training v2](v2.md)、[验证记录](v2-validation.md) |
| 在 FlagScale 中保留阶段、探针和 Store | [集成示例](FlagScale使用FlagPerf最佳实践.md)；使用包内 ObservationSession |
| 核对三平台旧交付范围 | [历史报告](FlagPerf训练适配完成报告.md)，不代表新增接口已验收 |
| 维护旧集群 benchmark | [传统训练入口](../../training/README.md)、[launcher](launcher.md) |

训练运行代码位于 `inference/flagprof/training/`。训练不是由目录名区分的：导入 `flagprof.training` 不会启动推理。协调仓只提供交付说明；原始日志、失败记录和数据集位置不随发行包发布。
