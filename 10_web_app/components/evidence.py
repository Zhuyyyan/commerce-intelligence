"""Fixed research sources. Only public historical tables enter shared caches."""
import json
import pandas as pd
import streamlit as st
from config import ROOT,HERE,MODELS,LABELS
from components.ui import table

R='08_reliability/'
D='09_decision_engine/results/'
SOURCES={
 '模型与工程特征对照':('results/04_model_comparison.csv',24),
 '校准误差与区分能力':(R+'08_calibration_results.csv',12),
 '分群泛化':(R+'08_subgroup_results.csv',108),
 '分组重抽样区间':(R+'08_threshold_stability.csv',8),
 '成本敏感性':(R+'08_cost_sensitive_results.csv',176),
 '贝叶斯与经验决策':(D+'09_bayesian_decision_results.csv',308),
 '理论与经验阈值':(D+'09_theoretical_empirical_thresholds.csv',44),
 '名额约束实验':(D+'09_topk_evaluation.csv',20),
 '预测概率复核':(D+'09_inference_validation.csv',12),
 '全局特征贡献':('results/06_shap_global_importance.csv',72),
 '工程特征贡献':('results/06_feature_contribution.csv',6),
}
@st.cache_data(show_spinner=False)
def evidence(name):
    path,n=SOURCES[name]
    d=pd.read_csv(ROOT/path,float_precision='round_trip')
    if len(d)!=n:
        raise ValueError(f'{name}记录数与历史清单不符，请核查源文件。')
    return d

def explorer(e,default):
    st.divider()
    st.subheader('研究证据库')
    st.caption('五折分层分组验证，按训练折 PR-AUC 选模。原始 17 列与新增三项商品页特征对照，并分别移除页面价值。测试集重复使用，仅作探索性比较。')
    a,b=st.columns([2,1])
    name=a.selectbox('选择实验记录',list(SOURCES),index=list(SOURCES).index(default),key='file_'+default)
    d=evidence(name)
    if name=='分群泛化': st.caption('公开子集已略去少于 10 次访问的分组。')
    scheme=b.selectbox('特征方案',['所有方案',*MODELS],format_func=lambda k:LABELS.get(k,k),key='scope_'+default)
    if scheme in MODELS:
        d=d[d.ModelID==scheme] if 'ModelID' in d else d[d.Scheme==MODELS[scheme]]
    st.caption(f'来源 · {SOURCES[name][0]}　当前 {len(d):,} 条 / 共 {SOURCES[name][1]:,} 条 · 下载保留原始字段。')
    if d.empty:
        st.info('该方案没有此类记录，请选择其他方案。')
    else:
        table(d,410)
        st.download_button('下载当前研究表格',d.to_csv(index=False).encode('utf-8-sig'),name+'.csv','text/csv')
    st.caption('Bootstrap 按 group_id 配对有放回抽样，2,000 次 × 4 方案。固定 OOF 分数，分位数用经验逆分布，不含重训变异。分群中小样本仅描述，不可跨维度加总。')
    with st.expander('独立审计结论与局限',expanded=default=='预测概率复核'):
        st.write('第八阶段附条件通过。审计对七张 CSV 独立复算，五张图按表重绘后 RGB 一致。原执行轨迹和外部泛化仍无法验证。')
        st.caption('公开版不分发课程报告。分群表与校准分箱仅保留样本数至少 10 的原记录，整体指标沿用完整历史实验。')
