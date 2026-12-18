"""Read-only research archive. Files are fixed local sources, never user paths."""
import streamlit as st
import pandas as pd
from config import ROOT,NINE,HERE
from components.ui import table,kpis
from dictionary import FIELDS
from services.history_service import history

def show(e):
    split,_,top=history()
    policy=pd.read_csv(NINE/'results/09_bayesian_decision_results.csv')
    kpis([('训练会话',f'{split.Samples.iloc[0]:,}','用于历史模型训练'),
          ('测试会话',f'{split.Samples.iloc[1]:,}','多次研究共用'),
          ('决策对照',f'{len(policy)} 组','假设成本场景'),
          ('名额对照',f'{len(top)} 组','历史排序评价')])
    a,b,c=st.tabs(['查询字段含义','查看数据来源与划分','查阅实验与审计记录'])
    with a:
        d=pd.DataFrame([[v[0],k,*v[1:]] for k,v in FIELDS.items()],columns=['中文名称','英文原名','业务含义','数据类型','使用限制'])
        query=st.text_input('搜索字段',placeholder='例如：商品页、Revenue、SHAP').strip()
        hits=d[d.apply(lambda r:query.casefold() in ' '.join(r).casefold(),axis=1)]
        st.caption(f'找到 {len(hits)} 项。表头可排序，输入 CSV 请使用英文原名。')
        if len(hits):
            table(hits,480)
        else: st.info('没有匹配字段，请换一个关键词。')
        st.download_button('下载完整中文字段字典',d.rename(columns={'英文原名':'原始字段'})[['原始字段','中文名称','业务含义','数据类型','使用限制']].to_csv(index=False).encode('utf-8-sig'),'中文字段字典.csv','text/csv')
        st.warning('历史购买标签 Revenue 和分组编号 group_id 不参与预测。页面价值 PageValues 无法排除时间泄漏。')
    with b:
        st.write('来源：UCI 在线购物者购买意向数据集（Online Shoppers Purchasing Intention，编号 468）。每行表示一次访问会话。')
        table(split)
        st.caption('依据第三阶段分组划分结果。相同特征组不跨训练与测试集；没有新的时间外验证样本。')
        st.write('历史结果来自第三阶段数据划分、第四阶段模型比较、第五阶段阈值搜索、第六阶段特征解释、第八阶段可靠性研究及第九阶段资源排序实验。')
        st.write('当前模型使用的字段')
        table(d[d['英文原名'].isin(e.info['feature_schema'])])
    with c:
        st.info('两轮独立审计均为附条件通过。研究视图提供汇总表、核验边界和已知问题。原始课程报告未纳入公开目录。')
        st.write('来源为 Sakar 与 Kastro 的 UCI Online Shoppers Purchasing Intention Dataset，CC BY 4.0。')
        st.link_button('查看数据集来源与许可','https://doi.org/10.24432/C5F88Q')
