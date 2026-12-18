from components.ui import record_table,tips
import streamlit as st
from components.ui import init_session,controls,decision,table,line
from services.engine_service import lab,sensitivity
from services.history_service import history
from config import NINE
import pandas as pd


PRESETS={'平衡经营':(1.,1.),'增长导向':(1.,3.),'优先减少漏判':(1.,9.),'控制资源浪费':(3.,1.)}

def apply_preset(title):
    state=st.session_state
    state.labfp,state.labfn=PRESETS[title]
    state.lab_kind='raw'
    state.lab_rule_raw='bayes'


def show(e):
    _,row=init_session(e)
    st.caption('当前输入来自「单条访客分析」。成本为假设单位，调整成本只改变决策规则，不会重新训练模型。')
    with st.expander('查看当前会话'):
        record_table(row)
    st.subheader('试选运营目标')
    st.caption('误报是选中未购买的会话，漏报是错过实际购买的会话。按钮会切换为原始概率与贝叶斯规则，填入假设相对损失，可继续手动修改。数值不代表真实营销成本或干预效果。')
    for col,(title,(a,b)) in zip(st.columns(4),PRESETS.items()):
        col.button(title,on_click=apply_preset,args=(title,),width='stretch',help=f'误报 {a:g}，漏报 {b:g}，理论门槛 {a/(a+b):.0%}')
    opt,fp,fn=controls('lab',True)
    decision(e,row,opt)
    from components.ui import next_page
    next_page('下一步 · 分配关注名额','触达资源分配','名额按原始分数独立排序，选择新批次即可使用示例。')
    st.caption(f'当前漏报 / 误报成本比 {fn/fp:.4g}。默认、F1 和 F2 使用固定原始阈值。')
    with st.container(border=True):
        st.subheader('决策边界随成本比的变化')
        st.caption('11 个预设场景 · 经验阈值来自训练集折外预测（OOF），理论阈值用于当前选择的概率尺度。')
        data=sensitivity(e,row,opt['probability_type'])
        line(data,'Ratio',['OOF','Bayes'],'漏报成本 / 误报成本','.0%')
        with st.expander('查看每个场景的阈值和预测标签'):
            table(data)
    st.subheader('同一会话的七种决策组合')
    choices=lab(e,row,fp,fn)
    st.write(f"七种组合中有 {int(choices.Label.sum())} 种把当前会话列为候选。分歧大时可优先人工复核。")
    table(choices)
    tips('OOF','c_fp','c_fn','predicted_label')
    st.info('经验规则最小化训练折外预测的误判损失。贝叶斯阈值为 误报成本 ÷（误报成本 + 漏报成本），假设后验概率可靠、误判成本固定、正确分类损失为零。')
    with st.expander('历史测试集 · 每会话假设损失'):
        d=pd.read_csv(NINE/'results/09_bayesian_decision_results.csv')
        d=d[d.ModelID==e.info['model_id']].pivot(index='Ratio',columns='Rule',values='CostPerSession').reset_index()
        line(d,'Ratio',['OOF cost','Bayes raw','Bayes Platt','Bayes isotonic'],'漏报成本 / 误报成本')
        st.caption('历史假设成本不代表真实收益，不使用测试集重新优化阈值。')
