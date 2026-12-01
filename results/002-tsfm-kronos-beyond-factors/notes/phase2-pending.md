# T6 阶段二（Chronos 对比）：进行中

截至 2026-12-01，本研究只收入了 T6 阶段一。阶段二按 `PREREG_T6.md` 在 Aletheia 中进行：
- 模型：Chronos-T5-small（20 条路径，取中位数）与 Chronos-Bolt-small（0.5 分位），输入为 64 日前复权收盘价，与 `pilots/O4-forecast-collapse/pilot2.py` 一致；
- 与 Kronos 相同的 184 个调仓日、相同合资格股票周；
- 对每个模型重复阶段一的 1B 拆解，比较各自的因子暴露与扣除后的残差 RankIC。

阶段二完成后，以补充提交的方式加入本目录（`tables/decomp/`、`paper.md` 第三部分），并在 `DEVIATIONS.md` 记录。届时需要在同一版本代码上复跑阶段一，确认表格不变。

## 与其他台账条目的关系
- **O4′（预测趋平）**：已并入本研究，作为机制分析，不单独预注册。可行性检验结果见 `pilots/O4-forecast-collapse/PILOT2.md`。
- **O5（分布校准）**：本研究的 H5 只覆盖 Kronos 一个模型，结论是区间过窄；Chronos 等模型、以及与 GARCH 的对比仍未做。
