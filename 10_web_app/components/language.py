from dictionary import FIELDS,NAMES,VALUES,RULE_ZH,PROB
from config import LABELS

GUIDES={
 '经营总览':('了解历史研究结果，找到分析入口','可直接使用本地演示数据','从左侧选择模型，再进入对应步骤'),
 '单条访客分析':('估计一次访问的购买意向','选择示例或填写本次访问记录','提交后查看概率与判定，并同步给模拟和解释页'),
 '批量访客筛选':('筛选一批可能购买的访问会话','下载模板并填写，或使用演示数据','校验通过后点击筛选，可下载逐行结果'),
 '运营策略模拟':('比较不同误报和漏报代价下的判定','沿用单条分析会话，填写两个正成本','调整参数即更新判定、阈值和对照表'),
 '触达资源分配':('在名额有限时按购买倾向排序','选择历史汇总档位，或为新批次设定名额','历史仅提供汇总，新批次可下载名单'),
 '预测解释与可信度':('了解预测依据和历史表现','先提交访客会话，也可直接使用示例','查看全局贡献或校准记录，单条解释需联网核验 UCI 背景'),
 '数据与实验档案':('核对字段口径、研究来源与使用边界','输入中文名称或英文字段，也可直接浏览','筛选后查看定义，下载完整字典或查看实验记录')
}

def translate(value):
    return VALUES.get(str(value),value)

def warning(msg):
    result=[]
    for chunk in str(msg).split(' | '):
        if 'Research Benchmark' in chunk:
            result.append('研究基准，页面价值存在时间泄漏风险')
        elif 'Offline demo' in chunk:
            result.append('本地演示，需核实会话统计时点')
        elif 'unknown category' in chunk:
            result.append(NAMES.get(chunk.split(':')[0],chunk.split(':')[0])+'为未知类别，已按原编码器忽略')
        elif 'outside training range' in chunk:
            result.append(NAMES.get(chunk.split(':')[0],chunk.split(':')[0])+'超出训练范围')
        elif 'Isotonic' in chunk:
            result.append('保序校准可能产生同分或 0、1 极端值')
        elif 'Bayes' in chunk:
            result.append('理论决策要求概率可靠、成本固定、正确分类无损失')
        else: result.append(chunk)
    return '；'.join(result)

def local_error(exc):
    msg=str(exc)
    meanings={'missing value':'缺少有效值','expected text':'请填写非空文本',
        'expected true/false or 0/1':'请填写是或否（True / False 或 1 / 0）',
        'expected finite nonnegative values':'请填写非负有限数值','expected [0,1]':'请填写 0 到 1 之间的比例',
        'invalid count or category code':'请使用非负整数计数或正整数类别代码',
        'boolean not numeric':'此处需要数值，不能填布尔值',
        'session_id must be nonempty and unique':'会话编号不可为空或重复',
        'Both costs must be finite positive numbers':'两项成本都必须是有限正数',
        'SHAP unavailable: install pinned requirements':'缺少解释依赖，请按说明安装指定版本的 SHAP',
        'Feature outside supported numeric range':'特征数值超出此模型支持的范围'}
    for k,v in meanings.items(): msg=msg.replace(k,v)
    for k in sorted(FIELDS,key=len,reverse=True):
        if k in msg:
            msg=msg.replace(k,FIELDS[k][0]+'（'+k+'）',1)
            break
    return msg

def pretty(d):
    for k in d:
        if k in ('Feature','Field'): d[k]=d[k].map(lambda s:NAMES.get(s,s))
        elif k=='warnings': d[k]=d[k].map(warning)
        elif k=='probability_type': d[k]=d[k].map(PROB)
        elif k=='decision_policy': d[k]=d[k].map(RULE_ZH)
        elif k=='model_id': d[k]=d[k].map(LABELS)
        elif k in ('Model','Scheme','Rule','Group','Status','Method','Policy','Score','VisitorType','Month','Weekend','Unit','Dataset'):
            d[k]=d[k].map(translate)
        elif k in ('Precision','AP','Recall','F1') and d[k].dtype.kind not in 'fiu':
            d[k]=d[k].map(lambda a:'无定义' if a=='Undefined' else f'{float(a):.4f}')
    return d
