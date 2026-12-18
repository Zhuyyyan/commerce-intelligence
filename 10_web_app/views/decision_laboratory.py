from components.ui import record_table,tips
import streamlit as st
from components.ui import init_session,controls,decision,table,line
from services.engine_service import lab,sensitivity
from services.history_service import history
from config import NINE
import pandas as pd


def show(e):
    _,row=init_session(e)
    st.caption('当前输入来自「单条访客分析」。成本为假设单位，调整成本只改变决策规则，不会重新训练模型。')
    with st.expander('查看当前会话'):
        record_table(row)
    opt,fp,fn=controls('lab',True)
    decision(e,row,opt)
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
