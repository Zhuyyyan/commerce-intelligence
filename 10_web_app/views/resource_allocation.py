from components.ui import tips
import streamlit as st
import plotly.graph_objects as go
from components.ui import upload,table,kpis,line,download,plot,BLUE,TEAL
from services.data_service import capacity
from services.history_service import history


def show(e):
    st.caption('按原始（Raw） 购买倾向降序排列，同分按输入顺序。历史命中不代表真实营销增量收益。')
    from components.ui import next_page
    st.caption('体验 Top-K：选「新批次 · 无标签」，无需上传，把最多关注会话数改为 3。系统从 12 个示例中选分数最高的 3 条，独立于策略门槛。')
    next_page('下一步 · 解释单客预测','预测解释与可信度','返回已提交的单条会话，查看哪些行为推高或拉低分数。')
    source=st.radio('数据来源',['历史测试集','新批次 · 无标签'],horizontal=True)
    if source=='历史测试集':
        top=history()[2]
        t=top[top.ModelID==e.info['model_id']].reset_index(drop=True)
        j=st.selectbox('已核验的历史名额比例',range(len(t)),index=2,format_func=lambda x:f'{t.Fraction.iloc[x]:.0%}')
        r=t.iloc[j]
        kpis([('选中会话',int(r.K),f'实际购买 {int(r.Captured)} 次'),
              ('名单购买命中率（Precision@K）',f'{r.PrecisionAtK:.2%}','名单中实际购买的会话占比'),
              ('潜在购买者覆盖率（Recall@K）',f'{r.RecallAtK:.2%}','名单覆盖全部实际购买会话的比例'),
              ('购买率倍数',f'{r.LiftAtK:.2f}×','相对全体购买率')])
        tips('Precision@K','Recall@K','Lift@K')
        st.caption('第九阶段历史测试集五档汇总。公开版不提供历史名单，切换到新批次可按数量或比例排序。')
        st.subheader('资源容量对照')
        line(t,'K',['PrecisionAtK','RecallAtK'],'选中会话数','.0%',250)
        table(t.drop(columns='ModelID'))
        return
    else:
        d,y=upload(e,'alloc'),None
    a,b=st.columns(2)
    mode=a.radio('资源约束',['限定数量（K）','按比例'],horizontal=True)
    if mode=='限定数量（K）':
        param={'k':b.number_input('最多关注会话数',min_value=0,max_value=len(d),value=min(100,len(d)),step=1)}
    else:
        param={'fraction':b.slider('最多关注比例 (%)',0,100,10)/100}
    selected=e.top_k(d,**param)
    n=len(selected)
    if not n:
        st.info('当前上限允许选择 0 条记录。比例按总行数向下取整。')
    elif y is not None:
        hits=int(y[selected.source_row.to_numpy()].sum())
        kpis([('选中会话',n,f'实际命中 {hits} 次购买'),('名单购买命中率（Precision@K）',f'{hits/n:.2%}','名单中实际购买的会话占比'),
              ('潜在购买者覆盖率（Recall@K）',f'{hits/y.sum():.2%}','名单覆盖全部实际购买会话的比例'),('购买率倍数',f'{hits/n/y.mean():.2f}×','相对全体购买率')])
    else:
        st.success(f'已从 {len(d)} 条会话中选出 {n} 条。无真实标签，仅展示预测和排序。')
    if y is not None and n:
        st.write(f'优先复核 {n} 次访问，可覆盖历史 {int(y.sum())} 次购买中的 {hits} 次。其余 {n-hits} 次入选访问未购买。')
    if y is not None: tips('Precision@K','Recall@K','Lift@K')
    with st.spinner('正在对照五档名额…'):
        compare=capacity(e,d,y)
    with st.container(border=True):
        st.subheader('资源容量对照')
        if y is not None:
            line(compare,'Selected',['Precision','Recall'],'选中会话数','.0%',250)
        else:
            fig=go.Figure(go.Bar(x=compare.Capacity,y=compare.Selected,marker_color=BLUE))
            fig.update_xaxes(tickformat='.0%',tickvals=compare.Capacity)
            fig.update_yaxes(title='候选会话数')
            plot(fig,240)
        compare['Capacity']=compare.Capacity.map(lambda v:f'{v:.0%}')
        table(compare)
    if n:
        st.subheader('候选会话 · 按概率排序')
        table(selected[['rank','session_id','source_row','probability','model_id','warnings']])
        st.download_button('下载候选会话 CSV',download(selected),'review_queue.csv','text/csv')
