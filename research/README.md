# 从一次访问到购买预测 · 独立复现实验

本目录可脱离 Streamlit 使用。建议 Windows x64、Python 3.14.2，在可写的父目录下保留 research 文件夹。首次执行须联网，从 UCI 读取数据。请留出模型、临时文件和图表所需的磁盘空间。

```powershell
python -m venv .venv
.venv/Scripts/python -m pip install -r research/requirements.txt
.venv/Scripts/python -m pip check
.venv/Scripts/python research/reproduce.py
```

macOS 或 Linux 将 .venv/Scripts/python 改为 .venv/bin/python，跨系统结果尚待验证。完整入口会重新训练，每次创建新的 run-*/project，不要在冻结目录内手动执行分阶段脚本。

## 运行顺序与产物

1. 01 通过 ucimlrepo 获取 UCI 468，写入原始 CSV 后按入口内固定 SHA-256 验证。若下载失败检查网络与上游版本，遇到不匹配请停止，保留 trace.txt，不修改校验值。
2. 02 探索行为变量。03 建立重复特征组并划分训练和测试集，计算商品页数量占比、时长占比和平均时长。核对 data/processed 四份划分与 results/03_split_summary.csv。
3. 04 固定种子 2026，四种特征配置各比较六种算法，按训练集五折分层分组交叉验证 AP 均值选模。比较含与不含 PageValues 的同算法结果。05 汇总训练折外概率选 F1、F2 阈值。06 对入选模型做 SHAP 归因。阶段结果见 results、figures 和 models。
4. 08_reliability 以训练折外预测拟合校准器，按组重采样估计门槛稳定性，计算分群及成本结果。09_decision_engine 构建本轮决策资产，再评价贝叶斯决策和 Top-K。图表按阶段生成，论文合版排版另行完成。
5. compare.py 最后才读取 reference.json。检查运行目录下 timing.csv、trace.txt 与 comparison.csv。若失败先核对首个差异、数据版本、库版本与记录顺序，切勿以历史表覆盖重算结果。

仅核对已经生成的研究结果时执行以下命令，替换 RUN 为实际目录名。命令在 project 同级写 comparison.csv，请在副本执行以保留旧对照。

```text
python research/compare.py RUN/project
```

冻结模型推理使用已发布决策引擎加载资产，不检验训练过程。应用体验另见仓库首页，运行应用也不执行上述研究流程。

数据来源为 C. Sakar 与 Y. Kastro (2018)，[UCI Online Shoppers Purchasing Intention](https://doi.org/10.24432/C5F88Q)，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。本研究转换标签、派生特征并汇总结果。请勿将会话记录、逐条预测和运行日志加入仓库。代码保留权利。

## 公开参考值与本地分群结果

为避免小分群统计被直接读取或由其他分组反推，公开 reference.json 不含分群表。运行第八阶段仍会生成 08_reliability/08_subgroup_results.csv。完整表留在本地，尤其不要上传少于 10 条会话的分组。该处理减少披露，不构成匿名化保证。

本地历史基准含 171 项检查。公开比较器读取 11 张汇总表的 148 列及 6 份文件摘要，共 154 项。分群表的 17 列不在公开自动对照范围内。对照通过不能证明这些分群与历史逐项相同。请勿提交 run-* 或 comparison.csv。
