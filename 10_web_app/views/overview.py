from components.ui import html_block,tips
from components.language import translate
import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from config import MODELS,LABELS,RULES
from commerce_intelligence.model_registry import get_model_info
from config import ROOT
from components.evidence import evidence
from components.ui import research
import numpy as np

@st.cache_data(show_spinner=False,max_entries=4)
def distribution(model_id,version,_engine):
    bins=pd.read_csv(ROOT/'public_stats/distribution.csv').set_index('version')
    return bins.loc[version].to_numpy(dtype=int)

from services.history_service import history
from components.ui import kpis,plot,table,BLUE,TEAL,GOLD,COLORS


def show(e):
    from components.ui import next_page
    with st.container(border=True):
        st.subheader('新手快速体验 · 3 分钟')
        st.write('① 左侧保留默认模型　② 载入一个较高倾向的示例　③ 点击「分析这位访客」')
        st.write('④ 比较两种运营策略　⑤ 为 12 个示例分配 3 个名额　⑥ 查看单客预测解释')
        next_page('开始体验 · 选择示例','单条访客分析','无需上传文件，示例来自分组汇总。')
    split,perf,top=history()
    i=e.get_model_info()
    records=[]
    for k,s in MODELS.items():
        info=get_model_info(k)
        r=perf.loc[s]
        records.append({'模型':LABELS[k],'状态':'已注册','分类器':translate(info['model_name']),'特征':info['feature_count'],
                        '模型版本':info['model_version'],'定位':translate(info['role']),'ROC-AUC':r['Test_ROC-AUC'],
                        'PR-AUC':r['Test_PR-AUC'],'默认 F1':r['Test_F1-score']})
    steps=['访客数据','购买意向预测','决策策略','资源分配','结果解释']
    r=perf.loc[i['scheme']]
    n=split.Samples.sum()
    num=len(evidence('贝叶斯与经验决策'))
    topn=len(top)
    kpis([('历史会话',f'{n:,}',f'训练 {split.Samples.iloc[0]:,}  ·  测试 {split.Samples.iloc[1]:,}'),
          ('实际购买会话',f'{split.Positive.sum():,}',f'历史购买率 {split.Positive.sum()/n:.2%} · 未按人去重'),
          ('已注册模型',f'{len(records)} 个','2 个演示方案 · 2 个研究基准'),
          ('决策与资源实验',f'{num+topn} 组',f'策略 {num} 组 · 名额 {topn} 组')])
    html_block('<div class="route">'+'<b>→</b>'.join(f'<span><i>0{j}</i>{x}</span>' for j,x in enumerate(steps,1))+'</div>')
    col,side=st.columns([1.45,1])
    with col.container(border=True):
        st.subheader('购买意向分布')
        st.caption('当前模型 · 横轴为购买分数区间，纵轴为历史测试会话数')
        counts=distribution(i['model_id'],i['model_version'],e)
        fig=go.Figure(go.Bar(x=np.arange(5,100,10),y=counts,marker_color=[BLUE]*5+[TEAL]*5,
            text=counts,textposition='outside',cliponaxis=False,
            customdata=[f'{j*10}% 至 {(j+1)*10}%' for j in range(10)],
            hovertemplate='%{customdata}<br>%{y} 次会话<extra></extra>'))
        fig.update_xaxes(tickvals=list(range(0,101,20)),ticksuffix='%',range=[-1,101])
        fig.update_yaxes(range=[0,max(counts)*1.18],nticks=5)
        plot(fig,220,bargap=.12)
    with side.container(border=True):
        st.subheader('当前模型表现')
        st.caption('历史测试集 · 默认阈值 0.50 · 仅供内部比较')
        for label,metric in [('名单购买命中率','Precision'),('潜在购买者覆盖率','Recall'),('综合分数 F1','F1-score'),('区分能力 ROC-AUC','ROC-AUC'),('平均精确率 PR-AUC','PR-AUC')]:
            value=r['Test_'+metric]
            val=f'{value:.2%}' if metric in ('Precision','Recall') else f'{value:.4f}'
            html_block(f'<div class="score"><span>{label}</span><b>{val}</b></div>')
    st.caption('每次访问单独计数。分布为历史原始分数的离线分箱，绿色从 50% 起，实际判正须严格超过阈值。')
    st.subheader('四种特征方案对比' if research() else '历史方案表现')
    left,right=st.columns(2)
    with left.container(border=True):
        st.subheader('模型区分能力')
        st.caption('历史测试集 · 去价值表示不含页面价值字段')
        fig=go.Figure()
        for metric,color in [('ROC-AUC',BLUE),('PR-AUC',TEAL)]:
            vals=[v[metric] for v in records]
            fig.add_bar(x=['基础版','增强版','基础去价值','增强去价值'],y=vals,name={'ROC-AUC':'区分能力 ROC-AUC','PR-AUC':'平均精确率 AP'}[metric],
                        marker_color=color,text=[f'{x:.3f}' for x in vals],textposition='outside',textfont_size=11)
        fig.update_yaxes(range=[0,1.12],nticks=6)
        plot(fig,278,bargap=.35,bargroupgap=.1)
    with right.container(border=True):
        st.subheader('资源覆盖与购买召回')
        st.caption('历史排序 · 横轴为可关注的会话比例，纵轴为已覆盖的购买比例')
        fig=go.Figure()
        for j,(k,name) in enumerate(zip(MODELS,['基础版','增强版','基础去价值','增强去价值'])):
            v=top[top.ModelID==k]
            fig.add_scatter(x=v.Fraction,y=v.RecallAtK,name=name,mode='lines+markers',
                            line=dict(color=COLORS[j],width=3 if k==i['model_id'] else 1.8,dash='dot' if j%2 else 'solid'))
        fig.update_xaxes(tickformat='.0%',tickvals=top.Fraction.unique())
        fig.update_yaxes(tickformat='.0%')
        plot(fig,278)
    st.caption(f'历史数据共 {split.Positive.sum():,} 次购买，购买率 {split.Positive.sum()/n:.2%}。指标来自历史测试集，不能用于判断新会话的预测准确率。')
    tips('Precision','Recall','AP','ROC_AUC','F1','Recall@K')
    st.subheader('模型与研究用途')
    table(pd.DataFrame(records).rename(columns={'ROC-AUC':'区分能力 ROC-AUC','PR-AUC':'平均精确率 PR-AUC'}))
    st.caption('含页面价值的模型仅作研究基准，无法排除时间泄漏。')
    st.subheader('第一次使用')
    st.write('先在「单条访客分析」提交示例，再去「运营策略模拟」比较 5 种规则。已有访问记录时，可从「批量访客筛选」下载模板。')
    st.write('名额有限时用「触达资源分配」查看排名。进入「预测解释与可信度」可对照原始、逻辑校准与保序校准概率，并查看特征归因（SHAP）。')
