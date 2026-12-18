from dictionary import PROB
from components.ui import tips
import streamlit as st
from components.ui import editor,controls,decision,table,scores


def show(e):
    st.caption('按一次访问会话分析。更换示例或编辑字段后，请点击「分析这位访客」更新下方结果。')
    key,row,submit=editor(e)
    if submit:
        e.predict_one(row)
        st.session_state[key]=row
        st.success('输入校验通过，当前会话已更新。')
    opt,_,_=controls('single')
    current=st.session_state[key]
    st.subheader('已提交会话的预测结果')
    decision(e,current,opt)
    st.caption('购买概率是模型对本次访问的估计。决策阈值是入选门槛，必须严格超过才入选。')
    from components.ui import next_page
    next_page('下一步 · 比较运营策略','运营策略模拟','沿用已提交的会话，未提交的编辑不会带入。')
    p=scores(e,current)
    table([{'概率类型':PROB[k],'购买概率':v,'版本':e.info['calibrators'].get(k,{}).get('version',e.info['model_version'])} for k,v in p.items()])
    st.caption('校准概率用于对照，保序校准可能出现 0、1 或同分。标签 1 表示严格超过当前决策阈值。')
    tips('Raw','Platt','Isotonic','predicted_label','decision_threshold')
