from components.ui import record_table,tips
from components.language import translate
from dictionary import PROB,NAMES
from config import ROOT
import streamlit as st
import plotly.graph_objects as go
import pandas as pd
from components.ui import init_session,kpis,table,plot,BLUE,TEAL,GOLD,scores
from services.history_service import calibration


def show(e):
    _,row=init_session(e)
    h=e.reliability()
    st.caption('沿用「单条访客分析」已提交会话。历史统计只描述既有实验，不是当前会话的真实准确率。')
    a,b,c=st.tabs(['查看特征贡献（SHAP）','查看概率校准','查看历史可靠性'])
    with a:
        st.write('当前会话',row['session_id'])
        with st.expander('会话字段'):
            record_table(row)
        token=(e.info['model_version'],str(row))
        if st.button('解释本次预测',type='primary',help='SHAP 将预测与背景平均水平比较，显示各字段把原始输出推高或拉低了多少。首次计算需联网，贡献不代表因果。'):
            st.session_state.pop('explanation',None)
            with st.spinner('核对 UCI 背景并计算本次预测的特征贡献…'):
                try:
                    st.session_state['explanation']=(token,e.explain(row))
                except (RuntimeError,ValueError,AssertionError,ImportError):
                    st.warning('实时 SHAP 暂不可用。背景获取、模型解释或一致性检查失败。预测仍有效，可稍后重试或查看历史全局贡献。')
        last,x=st.session_state.get('explanation',(None,None))
        if last==token:
            unit=translate(x['scale'])+('（Log Odds）' if x['scale']=='log odds' else '（Probability）')
            st.success('加和校验通过 · '+unit)
            kpis([('购买概率',f"{x['raw_probability']:.2%}",'原始概率'),('基准值',f"{x['baseline']:.5f}",unit),
                  ('模型输出',f"{x['output']:.5f}",unit),('加和残差',f"{x['residual']:.1e}",'上限 1e-4')])
            val=pd.Series(x['contributions']).rename(index=NAMES).sort_values(key=abs)
            fig=go.Figure(go.Bar(y=val.index,x=val,orientation='h',marker_color=[BLUE if i>=0 else GOLD for i in val]))
            fig.update_xaxes(title='特征贡献 · '+unit)
            plot(fig,490)
            st.caption('蓝色正向，橙色负向。对数几率贡献不可直接作为概率百分点；归因不代表因果作用。')
        else:
            st.info('点击按钮实时计算当前输入的贡献，不复用历史样本解释。')
        tips('SHAP','MeanAbsSHAP','SharePct')
        with st.expander('历史全局重要性与工程特征贡献',expanded=last!=token):
            table(h['importance'])
            if h['engineering']: table(h['engineering'])
    with b:
        p=scores(e,row)
        st.subheader('当前会话 · 概率对照')
        kpis([(PROB[k],f'{v:.2%}','当前会话') for k,v in p.items()]+[('样本',row['session_id'],'当前会话')])
        st.subheader('历史测试集 · 可靠性曲线')
        bins=calibration(e.info['scheme'])
        fig=go.Figure()
        fig.add_scatter(x=[0,1],y=[0,1],name='理想校准',mode='lines',line=dict(dash='dot',color='#8391A4'))
        for color,(label,d) in zip([BLUE,TEAL,GOLD],bins.groupby('Method',sort=False)):
            fig.add_scatter(x=d.MeanP,y=d.Observed,customdata=d.N,mode='markers',name=translate(label),
                            hovertemplate='分箱预测 %{x:.2%}<br>实测 %{y:.2%}<br>样本 %{customdata}',line_color=color)
        fig.update_xaxes(title='平均预测概率',tickformat='.0%')
        fig.update_yaxes(title='实际购买比例',tickformat='.0%')
        plot(fig,355)
        table(pd.DataFrame(h['calibration'])[['Method','Brier','LogLoss','ECE','Intercept','Slope','ROC_AUC','AP','EndpointN']])
        st.caption('10 个等宽分箱，仅展示至少 10 条记录的分箱，完整指标未重算。保序校准可能导致并列分数和极端概率。')
        tips('Brier','LogLoss','ECE','Intercept','Slope','EndpointN','ROC_AUC','AP')
    with c:
        st.subheader('历史分群表现')
        g=pd.DataFrame(h['subgroups'])
        field=st.selectbox('分群维度',g.Field.unique(),format_func=lambda k:NAMES[k]+' · '+k)
        table(g[g.Field==field].drop(columns=['Scheme','Field']))
        st.caption('已隐藏少于 10 条的分组。“仅描述”表示小样本；“无定义”表示分母为零或仅有一类样本。群体差异不证明因果关系。')
        st.subheader('折外阈值稳定性（OOF）')
        table(h['stability'])
        st.warning('固定折外分数的分组重抽样未覆盖模型重训。测试集多次使用，无时间外验证。页面价值（PageValues）的可用时点尚未确认，移除它也不保证其他会话字段在实时预测时可得。')
        tips('OOF','Precision','Recall','F1','AP','Q025','Q975','ExactRate')
