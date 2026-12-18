"""展示层术语。键始终使用原始列名，不参与模型计算。"""
from pathlib import Path
import csv

# 原名 | 中文名称 | 业务含义 | 数据类型 | 限制
SPEC="""session_id|会话编号|关联输入与预测结果|文本|可选，批内唯一，非空，不进入模型
group_id|重复特征组编号|将相同特征的记录放入同一数据分组|整数|仅分组元数据，上传后剔除，不能进入模型
Revenue|历史购买标签|该会话最终是否购买|布尔或 0/1|仅历史评价，上传后剔除，不作为预测特征
Administrative|账户管理页数|本次会话访问的账户管理类页面数量|整数|非负，按预测时点累计
Administrative_Duration|账户管理页停留时长|账户管理类页面的累计浏览时长|数值（秒）|非负有限数，预测时须可得
Informational|信息页数|访问介绍或说明类页面的数量|整数|非负，按预测时点累计
Informational_Duration|信息页停留时长|信息类页面的累计浏览时长|数值（秒）|非负有限数，预测时须可得
ProductRelated|商品相关页数|访问商品相关页面的数量|整数|非负，按预测时点累计
ProductRelated_Duration|商品页停留时长|商品相关页面累计停留时长|数值（秒）|非负有限数，预测时须可得
BounceRates|跳出率|浏览页面关联的跳出比例|小数|0 至 1，百分之五填写 0.05，核实统计时间窗
ExitRates|退出率|浏览页面关联的退出比例|小数|0 至 1，须核实预测时点是否可用
PageValues|页面价值|与页面浏览、目标及交易价值相关的历史统计|数值|仅研究基准，非负有限数；时间窗口未知，存在时间泄漏风险，不得用零补缺
SpecialDay|特殊日期接近度|当前访问日期接近特殊购物日期的程度|小数|0 至 1，沿用原数据编码，不是剩余天数
Month|访问月份|会话发生月份的原始缩写|文本类别|沿用 Feb、June 等原值，未见类别会告警
OperatingSystems|操作系统编码|访客设备操作系统所属类别|正整数类别|类别代码无大小含义，未见类别会告警
Browser|浏览器编码|浏览器所属类别|正整数类别|类别代码无大小含义，未见类别会告警
Region|地区编码|访客来源地区类别|正整数类别|不对应可直接推断的地名，未见类别会告警
TrafficType|流量来源编码|访客进入网站的渠道类别|正整数类别|未提供渠道名称映射，未见类别会告警
VisitorType|访客类型|区分新访客、回访访客及其他访客|文本类别|使用原始类别，不代表独立用户身份
Weekend|是否周末|会话是否发生在周末|布尔|True / False 或 1 / 0
ProductRelatedPageShare|商品页访问占比|商品页数占三类页面总访问数的比例|派生小数|引擎计算，分母为零时置零，无需上传
ProductRelatedDurationShare|商品页时长占比|商品页停留时长占三类页面总时长的比例|派生小数|引擎计算，分母为零时置零，无需上传
AverageProductPageDuration|商品页平均停留时长|商品页总时长除以商品页数|派生数值（秒）|引擎计算，分母为零时置零，无需上传
source_row|输入行号|对应原文件的数据行位置|整数|从 0 开始，不含表头，不进入模型
model_id|模型标识|注册表内唯一模型标识|文本|只可使用已登记模型
model_version|模型版本|历史模型文件对应的版本标记|文本|不代表线上部署版本
raw_probability|原始购买概率|模型输出的购买正类概率|小数|0 至 1，并非实际转化率
probability|当前购买概率|当前所选概率尺度的结果|小数|0 至 1，不能当成营销增量
probability_type|概率类型|原始、逻辑校准或保序校准|类别|历史阈值仅对应原始概率
probability_version|概率版本|模型或校准映射的版本|文本|对比时须核对概率尺度
decision_threshold|判定阈值|当前规则判为可能购买的分界值|小数|严格大于才判正，仅展示时无阈值
predicted_label|预测标签|模型规则判定的购买意向类别|整数 0/1|1 为超过阈值，0 为未超过，均非真实结果
decision_policy|判定规则|所选规则决定如何使用分数|类别|校准分数仅展示或贝叶斯模拟
c_fp|误报成本|将实际未购买会话判为购买的假设损失|数值|严格正且有限，非真实财务成本
c_fn|漏报成本|将实际购买会话判为未购买的假设损失|数值|严格正且有限，非真实财务成本
warnings|风险与提示|输入范围、概率及模型使用限制|文本|非致命警告，需自行判断适用性
rank|候选排名|按购买概率降序的会话位置|正整数|同分按输入行序，不能代表干预收益
Accuracy|准确率|正确分类的会话比例|小数|需要真实标签，类别不平衡时不能单独判断
Precision|查准率|判为购买的会话中实际购买的比例|小数|无判正时可能无定义
Recall|召回率|实际购买中被识别的比例|小数|无实际正样本时无定义
F1|综合分数 F1|查准率与召回率的调和平均|小数|越高越好，取决于阈值
F2|召回优先分数 F2|比 F1 更重视召回率|小数|越高越好，取决于阈值
AP|平均精确率 AP|按召回增量加权的查准率|小数|历史 PR-AUC 采用 AP，受正类比例影响
ROC_AUC|区分能力 ROC-AUC|模型把正样本排在负样本前的能力|小数|越高越好，不能衡量概率校准
Brier|概率均方误差|预测概率与真实标签之差的平方均值|数值|越低越好，需真实标签
LogLoss|对数损失|对高置信度误判惩罚更大的概率误差|数值|越低越好，端点裁剪影响结果
ECE|期望校准误差|各分箱预测均值与实际购买率差值的绝对值加权平均|小数|越低越好，依赖分箱方式
Intercept|校准截距|诊断整体概率偏移|实数|理想为 0，受端点裁剪影响
Slope|校准斜率|诊断概率分布过度或不足分散|实数|理想为 1，受端点裁剪影响
EndpointN|极端概率数|概率恰为 0 或 1 的会话数|整数|极端值不代表必然事件
Precision@K|候选购买率|入选会话中的实际购买比例|小数|仅有真实标签的历史记录可计算
Recall@K|购买覆盖率|入选的购买会话占所有购买会话的比例|小数|需历史真实标签
Lift@K|购买率倍数|候选购买率除以总体购买率|数值|衡量排序集中度，不是营销增量
SHAP|特征归因|相对背景基准的原始预测贡献|实数|梯度提升使用对数几率，随机森林使用概率，非因果解释
OOF|折外预测|训练集中由未使用该记录所属组拟合的模型生成的验证分数|小数|用于历史阈值估计，不能代表线上效果
TN|正确识别未购买|真实未购买且判负|整数|仅历史数据
FP|误报次数|真实未购买但判正|整数|仅历史数据
FN|漏报次数|真实购买但判负|整数|仅历史数据
TP|正确识别购买|真实购买且判正|整数|仅历史数据
MeanAbsSHAP|平均绝对贡献|各条会话绝对贡献的平均值|数值|不同模型输出尺度不可直接比较
SharePct|贡献占比|本模型各特征平均绝对贡献归一化|百分数|仅限模型内部描述
Q025|区间下界|重抽样阈值的第 2.5 百分位|小数|固定折外分数，未考虑重训
Q975|区间上界|重抽样阈值的第 97.5 百分位|小数|固定折外分数，未考虑重训
ExactRate|原阈值复现比例|重抽样最优阈值等于原阈值的频率|小数|不表示新数据上的最优性
Raw|原始概率|原模型输出的购买分数|小数|历史阈值对应此尺度
Platt|逻辑校准|对原始概率的对数几率做逻辑校准|小数|仅展示或理论决策
Isotonic|保序校准|用单调非降映射调整概率|小数|可能出现同分、0 或 1，仅展示或理论决策"""
FIELDS={k:(name,meaning,kind,limit) for k,name,meaning,kind,limit in (l.split('|') for l in SPEC.splitlines())}
NAMES={k:v[0] for k,v in FIELDS.items()}
NAMES.update(dict(Policy='判定规则',Score='概率类型',Probability='购买概率',Threshold='阈值',Label='判定',Ratio='漏报成本 / 误报成本',
 OOF_Label='经验判定',Bayes_Label='理论判定',OOF='经验阈值',Bayes='理论阈值',Selected='入选会话数',Capacity='资源比例',Captured='命中购买数',
 MeanScore='平均购买概率',Method='校准方式',Scheme='特征方案',Model='分类模型',Feature='特征',Rank='排名',Unit='解释尺度',Field='分群维度',
 Group='群体',N='样本量',Positive='正样本数',PositiveRate='购买率',Status='适用范围',Rule='规则',Original='原阈值',Draws='重抽样次数',
 Mean='均值',Median='中位数',SD='标准差',Width='区间宽度',K='候选数',Fraction='资源上限',Lift='购买率倍数',Prevalence='历史购买率',
 PrecisionAtK='候选购买率',RecallAtK='购买覆盖率',LiftAtK='购买率倍数',PR_AUC='平均精确率 AP',MeanP='平均预测概率',Observed='观察购买率',
 CV_AP='交叉验证 AP',CV_AP_SD='折间标准差',Dataset='数据集',Samples='会话数',Negative='未购买',Positive_Rate_Pct='购买率（%）',Unique_Groups='独立特征组'))
RULE_ZH={'default':'默认阈值','f1':'平衡查准与召回（F1）','f2':'优先减少漏判（F2）','empirical':'经验成本最优','bayes':'贝叶斯理论决策','display':'仅查看概率'}
PROB={k.lower():NAMES[k]+'（'+k+'）' for k in ('Raw','Platt','Isotonic')}
VALUES={'Raw':PROB['raw'],'Platt':PROB['platt'],'Isotonic':PROB['isotonic'],
 'Default':'默认阈值','F1 Optimized':RULE_ZH['f1'],'F2 Optimized':RULE_ZH['f2'],'Empirical Cost':RULE_ZH['empirical'],
 'Bayesian Decision':RULE_ZH['bayes'],'OOF F1':'折外 F1','OOF F2':'折外 F2','OOF cost':'经验成本',
 'Bayes raw':'理论 · 原始','Bayes Platt':'理论 · 逻辑校准','Bayes isotonic':'理论 · 保序校准',
 'Gradient Boosting':'梯度提升树','Random Forest':'随机森林','Offline demo':'本地演示','Research Benchmark':'研究基准',
 'New_Visitor':'新访客','Returning_Visitor':'回访访客','Other':'其他访客','True':'是','False':'否','Undefined':'无定义',
 'Standard':'常规统计','Descriptive only':'仅描述','log odds':'对数几率','probability':'概率','Train':'训练集','Test':'测试集',
 'Base':'基础方案','Engineered':'增强方案','Base without PageValues':'基础方案 · 不含页面价值','Engineered without PageValues':'增强方案 · 不含页面价值'}
VALUES.update(dict(zip('Jan Feb Mar Apr May June Jul Aug Sep Oct Nov Dec'.split(),[str(i)+' 月' for i in range(1,13)])))


def help_for(k):
    if k not in FIELDS: return k
    name,meaning,kind,limit=FIELDS[k]
    return f'{name} · {k}  /  {kind}。{meaning}。{limit}。'


def export():
    path=Path(__file__).resolve().parent/'results/round1/中文字段字典.csv'
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow(['原始字段','中文名称','业务含义','数据类型','使用限制'])
        for k,v in FIELDS.items(): w.writerow([k,*v])

if __name__=='__main__':
    export()
