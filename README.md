# Commerce Intelligence — ML Decision Engine

**电商购买意图预测与经营决策支持** · 朱妍的个人机器学习课程项目

[![在线体验](https://img.shields.io/badge/Streamlit-Live%20Demo-00796B?style=flat-square&logo=streamlit&logoColor=white)](https://ml-commerce-intelligence.streamlit.app/)
![Python 3.12](https://img.shields.io/badge/Python-3.12-285586?style=flat-square&logo=python&logoColor=white)
![scikit-learn 1.8.0](https://img.shields.io/badge/scikit--learn-1.8.0-285586?style=flat-square)
![SHAP](https://img.shields.io/badge/SHAP-TreeExplainer-285586?style=flat-square)

[**打开在线工作台 ↗**](https://ml-commerce-intelligence.streamlit.app/)　·　[三分钟案例](#三分钟案例)　·　[研究发现](#研究发现)　·　[本地运行](#快速开始)

## 如果今天只能复核 10% 的访问，会选哪一批？

运营团队有两种常见的任务。人手固定时，需要把更可能购买的会话排到前面。漏判代价变高时，则需要知道放宽筛选门槛会多选多少条、少漏掉多少条。

在 2,466 条历史测试会话中，按分数选前 246 条，基础模型识别出 **200 条**实际购买会话。去掉页面价值后，同样名额只识别出 **105 条**。这个差距让一个问题变得关键：做决策的那一刻，模型能看到哪些信息？

[![线上工作台的分析结果，展示模拟批次的概率、策略候选与名额名单](assets/readme/results.png)](https://ml-commerce-intelligence.streamlit.app/)

*线上工作台预览 · 30 条模拟会话，仅展示操作流程。上文数据来自历史测试集。*

## 项目概览

| 历史会话 | 实际购买 | 训练 / 测试 | 模型比较 | 决策研究 |
|---:|---:|---:|---:|---:|
| 12,330 | 1,908（15.47%） | 9,864 / 2,466 | 6 种算法 × 4 种方案 = 24 组 | 308 组策略 · 20 组名额 |

预测单位是一次访问。历史标签 `Revenue` 记录该会话是否成交，不能直接测量心理意愿，也不能将会话数换算为独立人数。[查看样本划分](results/03_split_summary.csv)

## 研究框架

```mermaid
flowchart TD
    A["会话清洗与分组留出"] --> B["四种特征方案 × 六种分类器"]
    B --> C["五折分组验证 · 按平均 AP 选模"]
    C --> D["特征消融与 SHAP 归因"]
    C --> E["训练集折外预测"]
    E --> F["概率校准与阈值选择"]
    D --> G["固定测试集评价 · 排序、校准、成本与名额"]
    F --> G
    G --> H["双视图应用 · 新会话推理与历史证据查询"]
```

按 16 个共同输入字段识别重复特征组，整组划入同一折。`group_id` 只参与分组，`Revenue` 只作标签。每折单独拟合标准化和独热编码。五折平均 AP 用于选算法，合并后的训练集折外分数（OOF）用于选阈值和拟合校准器。测试集只用于评价。

## 研究发现

### 01　模型能把购买会话排到前面吗？

![基础特征下六种分类器的五折与测试 AP，梯度提升树和随机森林居前](assets/readme/classifiers.png)

AP（Average Precision）综合考察逐步扩大名单时的精确率和召回率。图中两列分别来自训练集五折验证和固定测试集。原始表的 `PR-AUC` 采用平均精确率口径，不用梯形积分。

在基础方案中，梯度提升树的五折 AP 为 **0.74383**，随机森林为 **0.72916**。去掉页面价值后，梯度提升树在验证中仍领先（0.36139 对 0.35434），测试集上却是森林更高（0.38226 对 0.36162）。保留验证时选出的模型，避免根据测试成绩反向选模。

<details>
<summary>展开四种特征方案的入选结果</summary>

| 信息条件 | 入选模型 | 五折 AP | 测试 AP |
|---|---|---:|---:|
| 基础 · 17 项 | 梯度提升树 | 0.74383 | 0.75598 |
| 增强 · 20 项 | 梯度提升树 | 0.74505 | 0.75069 |
| 基础去页面价值 · 16 项 | 梯度提升树 | 0.36139 | 0.36162 |
| 增强去页面价值 · 19 项 | 随机森林 | 0.36776 | 0.36477 |

[查看 24 组模型对照](results/04_model_comparison.csv)

</details>

### 02　关键特征有多重要？

固定梯度提升树，移除 `PageValues` 后，基础方案的测试 AP 从 **0.75598 降至 0.36162**。页面价值的生成时间缺少可核实的快照，无法确定预测时能否取得，也不能据此断言已发生信息泄漏。在线演示默认使用不含该字段的基础模型。

增强方案中，商品页访问次数占比、停留时长占比、平均单页时长分别占模型内平均绝对 SHAP 贡献的 **7.51%、5.23%、0.47%**。模型使用了这些比值，但它们由已有变量计算而来。五折 AP 略升，测试 AP 却从 0.75598 降到 0.75069，未观察到稳定的样本外优势。[查看特征归因](results/06_shap_global_importance.csv)

### 03　少漏掉 211 条购买会话，需要多复核多少条？

基础去页面价值方案使用原始概率。将默认门槛换成训练集 OOF 选出的 F1 门槛后，测试名单从 65 条扩大到 730 条。

| 门槛 | 命中 | 误报 | 漏报 | 精确率 | 召回率 | F1 |
|---|---:|---:|---:|---:|---:|---:|
| 0.50 | 31 | 34 | 351 | 47.69% | 8.12% | 0.13870 |
| 0.20 | 242 | 488 | 140 | 33.15% | 63.35% | 0.43525 |

多复核 **665 条**，其中 211 条确实购买，另有 454 条误报。分数次序没有改变，AP 仍为 0.36162。[核对判定记录](09_decision_engine/results/09_bayesian_decision_results.csv)

### 04　排序变弱，决策损失为什么还能下降？

在保留页面价值的基础模型上，假设误报一次损失 1，漏报一次损失 3。按贝叶斯规则，预测概率严格超过 25% 才入选。

| 概率处理 | 测试 AP ↑ | Brier ↓ | 分箱校准误差 ECE ↓ | 误报 / 漏报 | 假设总损失 ↓ |
|---|---:|---:|---:|---:|---:|
| 原始 | 0.75598 | 0.06909 | 0.02445 | 206 / 83 | 455 |
| Platt | 0.75598 | 0.06911 | 0.02271 | 206 / 84 | 458 |
| Isotonic 保序 | 0.73762 | 0.06931 | 0.01770 | 245 / 68 | 449 |

保序校准会让不同分数并列，排序分辨力可能下降。在这个门槛上，它多报 39 条、少漏 15 条，损失变化为 **39 − 3 × 15 = −6**。若两种错误代价相同，原始与保序的损失分别为 243 和 259，次序反转。比较规则时必须固定成本条件。

[概率校准结果](08_reliability/08_calibration_results.csv) · [11 档成本对照](09_decision_engine/results/09_bayesian_decision_results.csv)

### 05　固定名额能覆盖多少购买会话？

![五档名额下的 Top-K 购买覆盖率，前 10% 名额分别覆盖 52.36% 和 27.49%](assets/readme/top-k.png)

回到开头的 246 个名额。基础模型命中 200 条，**名单命中率**为 200 / 246 = 81.30%，**购买覆盖率**为 200 / 382 = 52.36%。去掉页面价值后，两项指标分别为 42.68% 和 27.49%。这些比例描述历史购买行为，不能推算发券或触达的增量收益。[查看 Top-K 结果](09_decision_engine/results/09_topk_evaluation.csv)

## 系统实景

以下截图来自[公开应用](https://ml-commerce-intelligence.streamlit.app/)。业务视图用于处理当前批次，研究视图用于查看模型、指标口径和历史证据。点击图片可放大。

| [![访客预测与模板下载](assets/readme/predict.png)](assets/readme/predict.png) | [![增长导向与五个复核名额](assets/readme/strategy.png)](assets/readme/strategy.png) |
|---|---|
| **访客预测** · 校验 CSV 或载入演示数据 | **经营决策** · 设置相对代价和名额 |

[**分析结果**](assets/readme/results.png) 见页首，按会话查看排名、策略候选与名额顺序。

<details>
<summary>研究视图 · 从历史样本分布追溯模型证据</summary>

[![线上研究视图历史概览](assets/readme/research.png)](assets/readme/research.png)

</details>

## 三分钟案例

**为什么只有 2 条候选，却能导出 5 条复核名单？** 打开工作台即可复现，无需准备文件。

1. **预测。** 保留默认「基础版 · 不含页面价值」，点击「开始访客预测」→「一键预测 30 条演示数据」。也可下载模拟 CSV 后上传校验，再运行批量预测。
2. **定策略。** 点击「调整运营策略与名额」，选择「增长导向」。系统切换到原始概率和贝叶斯规则，误报、漏报相对代价分别为 1、3。
3. **定名额。** 将「最多复核会话数」设为 5，点击「查看分析结果与导出」。本次线上体验的平均预测概率为 **12.30%**，严格超过 25% 的有 **2 条**。
4. **比较并导出。** 「导出策略候选」得到过门槛的 2 条。「导出名额名单」按原始概率独立取前 5 条，同分保留输入顺序。选一个会话编号，点「解释这条会话」查看推动原始分数变化的因素。

> 这 30 条是固定生成的无标签模拟会话，分数由真实模型计算。仅用于体验操作，不能计算实际购买命中率。系统不执行触达。

## 快速开始

**在线体验**　[打开 Commerce Intelligence](https://ml-commerce-intelligence.streamlit.app/)。首次唤醒可能需要等待。请用内置示例，或只上传匿名、无订单信息的 CSV。切换模型后请重新下载对应模板。

<details>
<summary>本地运行 · Python 3.12</summary>

下载本仓库后，在仓库根目录使用独立的 Python 3.12 环境运行：

```bash
python -m pip install -r 10_web_app/requirements.txt
python -m pip check
python -B -m streamlit run 10_web_app/app.py --server.address 127.0.0.1
```

访问 http://127.0.0.1:8501 。无需付费 API 或密钥。仅加载可信来源的模型文件。首次请求实时解释需要访问 UCI。

</details>

## 项目结构与复现范围

| 路径 | 内容 |
|---|---|
| [10_web_app](10_web_app/) | Streamlit 双视图、会话输入与 Plotly 图表 |
| [09_decision_engine](09_decision_engine/) | 模型注册、校准、成本门槛、Top-K、实时 SHAP |
| [models](models/) | 四套 scikit-learn 预测流水线 |
| [results](results/) · [08_reliability](08_reliability/) | 划分、模型对照、归因、校准与分群汇总 |
| [技术依赖](10_web_app/requirements.txt) | NumPy、pandas、scikit-learn、SHAP、Streamlit 等 |

公开版本支持加载已训练模型、复现演示推理和核对汇总结果。仓库不包含原始训练集、逐条折外预测、内部审计记录或课程报告全文，不能仅凭这些文件从头复现全部训练过程。

<details>
<summary>决策规则、解释背景与可靠性边界</summary>

- 默认、F1、F2、经验成本门槛都应用于原始分数。贝叶斯门槛为 `C_FP / (C_FP + C_FN)`，要求概率可靠、误判代价固定且正确分类损失为零。模拟代价不代表真实财务数据。
- 实时解释从 [UCI 官方归档](https://archive.ics.uci.edu/static/public/468/online+shoppers+purchasing+intention+dataset.zip) 重建 100 条训练背景记录。服务器不向 UCI 发送访客输入。下载或哈希校验失败时暂停实时解释，预测仍可用。SHAP 描述模型归因，不证明因果。
- [Bootstrap 门槛区间](08_reliability/08_threshold_stability.csv) 基于固定折外分数，未计入重训变异。固定测试集经多次研究比较，不能替代未来月份验证。去掉页面价值仍需核对累计访问行为的可用时点。
- 公开分群和可靠性分箱隐藏不足 10 条的记录。历史名额页展示汇总，不导出历史访问名单。

</details>

## 作者、数据与使用范围

**朱妍** · 个人机器学习课程项目  
《基于机器学习的电商购买意图预测与决策研究——特征依赖、概率校准与成本权衡》

C. Sakar 与 Y. Kastro（2018），[Online Shoppers Purchasing Intention Dataset](https://doi.org/10.24432/C5F88Q)，[UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset)，采用 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。项目使用该数据进行了标签处理、分组划分、特征派生、建模与统计汇总。此处未分发原始会话数据。

项目自有代码保留全部权利，暂不授予开源许可。数据集许可不延伸到自有代码。公开展示不授予模型及实验成果的通用再分发许可。第三方软件按各自许可使用。
