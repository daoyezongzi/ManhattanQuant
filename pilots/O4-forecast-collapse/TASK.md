# 任务：O4 可行性检验（预测趋平能否推广到 A 股日频）

背景请先读：`../../NORMS.md`（尤其是 §2 的可行性检验规则）、`../../litchecks/O4-forecast-collapse.md`、`../../open-problems.md` 中的 O4。原论文是 arXiv 2608.14106（Wan et al., 2026），可以在 https://arxiv.org/abs/2608.14106 阅读。

## 硬性规则
- **不得查看结果变量。** 禁止计算预测与未来实际收益之间的任何关联：IC、RankIC、R²、命中率、多空收益、CRPS、PIT，都在禁止之列。只允许使用预测本身，以及预测时点（含）之前的历史数据。
- 只能写入本目录 `<工作区>\ManhattanQuant\pilots\O4-forecast-collapse\`。大文件放在 `out/`（已在 gitignore 中）。
- `<工作区>\Aletheia`、`<工作区>\Plutus` 两个目录**只读**。行情数据从 Plutus 的 `finData/cn_ashare/` 读取（字段见 `finData/cn_ashare/README.md`）。
- 允许从 Hugging Face 官方仓库下载模型权重，缓存放在 `out/hf_cache/`。不得调用任何行情或数据的网络接口。
- 报告中的每个数字都必须来自实际运行的命令。

## 可用材料
- Aletheia 已有的 Kronos-small 周度预测：`<工作区>\Aletheia\outputs\kronos\small\<date>.parquet`（列：date、code、pred_close_mean_h1..h5、kronos_ret5、kronos_ret5_median、kronos_ret5_std）以及 `<date>.samples.parquet`（每只股票 10 条路径）。覆盖 2023-01-06 至 2026-08-07，共 142 个周五，每次约 800 只中证 800 成分股。生成方式见 `<工作区>\Aletheia\outputs\kronos\DEVIATIONS.md` 和 `<工作区>\Aletheia\REPORT_T3.md`。

## 要检验的内容（只看预测侧）
1. **幅度**：每个周五计算 `kronos_ret5` 的截面标准差，与同一时点之前 5 日实际收益的截面标准差之比（后者是已知的历史量）。给出这个比值的分布和时间序列；统计预测绝对值小于 0.1% 的股票比例。
2. **幅度与历史波动的关系**：计算单只股票的预测幅度 |kronos_ret5| 和路径标准差 kronos_ret5_std，与它过去 60 日波动率之间的截面相关和回归斜率。如果模型只是在输出"波动率乘以噪声"，这一点就能看出来。
3. **截面结构**：每周预测收益截面的有效维度（例如前 3 个主成分的解释比例，可以用 10 条路径或跨周的预测矩阵计算），以及预测排名的周间稳定性（相邻两周预测的 Spearman 相关）。这些都只用预测本身。
4. **扩展所需的算力**：在本机 GPU 上试跑一个第二模型（优先 `amazon/chronos-bolt-small`，其次 `google/timesfm-2.0-500m-pytorch`）：取 100 只股票 × 3 个周五做零样本预测，测量吞吐量。据此估算：（a）全 A 股约 5,000 只 × 2019–2026 每周的零样本推理需要多少 GPU 小时；（b）对一个小模型做 CalibRank 风格的微调（损失 = 平方误差 + λ × 截面相关），在 **2019-01 至 2021-12** 的数据上跑 1 个 epoch 需要多久。微调试跑只用于计时，不得在 2022 年及以后的数据上评估。
5. **样本量与功效所需的输入**：可用的周数、每周股票数；如果扩展到全 A 股，这两项各是多少。

## 交付
- `pilot.py`（可以拆分为多个脚本），以及 `PILOT.md`（中文）。`PILOT.md` 写明：每项检验的结果表；对"幅度是否被压低、截面结构是否退化"的**描述性**判断，不能涉及预测好坏；算力估算；结论（通过 / 有条件通过 / 不通过）及理由；立项后预注册应该包含的检验清单。
- 完成后列出所有新增文件。不要提交 git。
