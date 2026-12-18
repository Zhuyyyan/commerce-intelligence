from dictionary import NAMES,PROB
import streamlit as st
from components.ui import upload,controls,kpis,table,download,fields


def show(e):
    st.caption('保留会话编号和从 0 开始的输入行号。历史购买标签（Revenue）、分组编号（group_id）和额外列均排除。')
    with st.expander('输入字段与格式'):
        st.write('、'.join(NAMES[k]+'（'+k+'）' for k in fields(e)))
        st.caption('可选 session_id 必须唯一。分类编码为正整数，计数为非负整数，比率为 0–1，时长非负。')
    d=upload(e,'batch')
    st.caption('先预览前 20 行。结果表中「不适用」表示所选规则无需该参数，导出文件保留原始英文列名。')
    table(d.head(20),215)
    opt,_,_=controls('batch')
    token=(e.info['model_id'],str(opt),d.to_csv(index=False))
    import hashlib
    token=hashlib.sha256(str(token).encode()).hexdigest()
    if st.button('开始筛选访客',type='primary'):
        with st.spinner('正在逐行评估购买可能性…'):
            st.session_state['batch_result']=(token,e.predict_batch(d,**opt))
    last,result=st.session_state.get('batch_result',(None,None))
    if token==last:
        st.success('预测完成 · 未使用真实标签')
        labeled=opt['policy']!='display'
        kpis([('输入行数',len(d),'全部处理'),('平均概率',f'{result.probability.mean():.2%}',PROB[opt['probability_type']]),
              ('最高概率',f'{result.probability.max():.2%}','当前批次'),('超过阈值',int(result.predicted_label.sum()) if labeled else '—','预测值，非真实购买数')])
        table(result)
        st.download_button('下载筛选结果 CSV',download(result),'commerce_predictions.csv','text/csv')
        st.caption('仅保留本次浏览器会话中的最新结果。导出时为可能触发表格公式的文本增加安全前缀。')
