# 预注册之后的修改记录

| 日期 | 文件 | 修改 | 原因 | 影响 |
|---|---|---|---|---|
| 2026-11-30 | `src/themis/weekly.py` `_ac1` | 原实现是先删去缺失值再算 pandas `autocorr(1)`，改为向量化计算相邻交易日收益对的相关系数。停牌造成的缺口不再被拼接成相邻对 | 原实现逐列循环，全市场运行时间不可接受 | 只影响描述性指标 `ac1`，不参与任何判定；在合成数据上改动前后都已跑通 |
| 2026-11-30 | （迁移） | 研究从 Themis 迁入 ManhattanQuant。`PREREG.lock` 中的路径按 Themis 的目录布局记录：`research/PREREG.md` 对应本目录的 `PREREG.md`，`src/themis/*` 对应 `code/src/themis/*` | 仓库改组 | 迁移后核对：`PREREG.md`、`events.py`、`inference.py` 的哈希与锁定时一致；`weekly.py` 的差异只来自上面第一行记录的 `_ac1` 修改 |
| 2026-11-30 | 数据源 | 面板改为从 Plutus `finData/cn_ashare` 读取（`code/scripts/make_panel.py`） | 统一数据规范 | 与原面板逐列一致，只多出 sz.302132 一只股票；所有检验系数的差异为 0 |
