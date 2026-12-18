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

# Business workflow. Only the active browser session owns its batch.
from services.data_service import parse, fields
from services.engine_service import kwargs
from dictionary import RULE_ZH
from views.decision_laboratory import PRESETS
import pandas as pd


def demo(e):
    import random
    rng=random.Random(2026)
    rows=[]
    for i in range(30):
        a,b,p=rng.randrange(6),rng.randrange(3),rng.randint(1,65)
        bounce=rng.choice([0,.005,.012,.025,.04])
        rows.append(dict(session_id=f'DEMO-{i+1:02}',Administrative=a,
            Administrative_Duration=a*rng.randint(8,55),Informational=b,
            Informational_Duration=b*rng.randint(10,80),ProductRelated=p,
            ProductRelated_Duration=p*rng.randint(10,65),BounceRates=bounce,
            ExitRates=round(bounce+rng.uniform(.005,.065),5),SpecialDay=0,
            PageValues=rng.choice([0,0,0,0,2,5,8]),Month=rng.choice(['May','Mar','Nov','Dec','Aug']),
            OperatingSystems=rng.choice([1,2,3]),Browser=rng.choice([1,2,4]),
            Region=rng.randint(1,7),TrafficType=rng.choice([1,2,3,4]),
            VisitorType=rng.choice(['New_Visitor','Returning_Visitor']),Weekend=i%4==0))
    return pd.DataFrame(rows)[['session_id']+fields(e)]


def goto(page):
    st.session_state.active=page
    st.rerun()


def submit(e,data,source):
    s=st.session_state
    with st.spinner('正在用当前模型预测购买倾向…'):
        pred=e.predict_batch(data)
    s.flow=dict(model=e.info['model_id'],data=data,source=source,pred=pred,k=min(3,len(data)))
    s.serial=s.get('serial',0)+1
    goto('分析结果')


def intake(e):
    from components.ui import editor
    mode=st.radio('选择分析方式',['批量预测','单条预测'],horizontal=True)
    if mode=='单条预测':
        st.caption('载入示例或输入一条会话，提交后查看购买概率，再决定是否复核。')
        key,row,ok=editor(e)
        if ok:
            e.predict_one(row)
            st.session_state[key]=row
            submit(e,pd.DataFrame([row]),'单条输入')
        return
    st.write('用一行表示一次访问。直接运行演示，或下载文件、填表并上传。预测完成后可调整策略和名额。')
    data=demo(e)
    x,y,z=st.columns(3)
    x.download_button('下载空白 CSV 模板',download(data.head(0)),'blank.csv','text/csv',width='stretch')
    y.download_button('下载模拟数据 · 30 条',download(data),'demo30.csv','text/csv',width='stretch')
    if z.button('一键预测 30 条演示数据',type='primary',width='stretch'):
        submit(e,parse(download(data),e)[0],'模拟演示')
    st.caption('模拟会话由固定规则生成，分数由真实模型计算。仅用于体验，不能评价模型性能。')
    with st.expander('如何填写模板？'):
        st.write('保留表头，每行使用唯一匿名编号。访问次数填非负整数，时长填非负秒数，比率填 0 到 1。周末填 True 或 False。工程特征自动生成。换模型后请重新下载对应模板。')
        st.table(pd.DataFrame([{'字段':k,'含义':NAMES.get(k,k),'类别示例':'、'.join(map(str,e.info['categories'].get(k,[])[:5]))} for k in data]))
    st.subheader('上传并检查')
    st.caption('仅上传匿名数据。请勿包含个人信息、订单、Revenue 或 group_id。UTF-8 CSV，最多 30,000 行、12 MB。')
    file=st.file_uploader('选择填好的 CSV 或刚下载的模拟数据',type=['csv'],key='intake_'+e.info['model_id'])
    if file is None:return
    blob=file.getvalue()
    try:
        frame,ignored,n=parse(blob,e)
    except ValueError as ex:
        st.error(str(ex))
        return
    st.success(f'校验通过 · {len(frame)} 条会话')
    if ignored:st.warning('已排除额外字段：'+'、'.join(ignored))
    if n:st.warning(f'{n} 行含未知类别或超出训练范围，请先复核。')
    table(frame.head(5),215)
    if st.button('运行批量预测',type='primary'):
        submit(e,frame,'模拟文件' if blob==download(data) else '匿名上传')


def preset(title,tag):
    state=st.session_state
    state[tag+'fp'],state[tag+'fn']=PRESETS[title]
    state[tag+'_kind']='raw'
    state[tag+'_rule_raw']='bayes'


def strategy(e,b):
    st.write('同一批会话，试算漏掉买家与误选访客的代价。选择场景后可微调，再设置最多复核几条。')
    st.caption('按钮会使用原始概率与贝叶斯规则。误报是选中了未购买者，漏报是错过了购买者。相对代价仅供假设推演。')
    tag='plan'+str(st.session_state.serial)
    for col,title in zip(st.columns(4),PRESETS):
        col.button(title,on_click=preset,args=(title,tag),width='stretch')
    if tag+'_kind' not in st.session_state:
        st.session_state.update(b.get('choices',{}))
    opt,fp,fn=controls(tag,True)
    kind=opt['probability_type']
    b['choices']={tag+'_kind':kind,tag+'_rule_'+kind:opt['policy'],tag+'fp':fp,tag+'fn':fn}
    b['k']=st.number_input('最多复核会话数',0,len(b['data']),b['k'],key=tag+'limit')
    b['pred']=e.predict_batch(b['data'],**opt)
    st.caption('修改后立即重算。固定阈值规则不随成本变化。名额按原始分数独立分配，不要求超过策略门槛。')
    if st.button('查看分析结果与导出',type='primary'):goto('分析结果')


def report(e,b):
    from components.ui import warning
    r=b['pred'].copy()
    first=r.iloc[0]
    ranked=r.sort_values(['probability','source_row'],ascending=[False,True]).copy()
    pos=(ranked.probability.rank(method='average')-.5)/len(r)
    ranked['level']=pos.map(lambda v:'较低' if v<1/3 else ('中等' if v<2/3 else '较高')) if len(r)>1 else '单条不分档'
    selected=e.top_k(b['data'],k=int(b['k']))
    ranked['priority_rank']=ranked.source_row.map(selected.set_index('source_row')['rank']).astype('Int64')
    ranked['source']=b['source']
    ranked['capacity']=b['k']
    st.write('先看本批平均概率，再看超过门槛的候选数。若复核人手有限，可调整策略或名额，最后下载名单。')
    st.caption(f"{b['source']} · {PROB[first.probability_type]} · {RULE_ZH[first.decision_policy]} · 严格超过 {first.decision_threshold:.2%} 才是策略候选")
    kpis([('总会话数',len(r),'按访问次数计'),('平均预测概率',f'{r.probability.mean():.2%}','当前模型估计'),('策略候选',int(r.predicted_label.sum()),'超过策略门槛'),('名额名单',len(selected),'原始分数前 K 条')])
    st.caption('历史训练中约 15.5% 的会话产生购买。低于 50% 仍可能在本批靠前。行为组合和模型选择都会影响分数，不能仅凭浏览量判断。候选为零时也可按名额复核。')
    if st.session_state.active=='分析结果' and st.button('调整运营策略与名额',type='primary'):goto('经营决策')
    st.subheader('会话排名')
    st.caption('按当前概率从高到低。本批相对倾向按平均名次分三档，同分同档。名额按原始概率排序，同分保留输入顺序。策略和名额是两种独立名单。')
    display=pd.DataFrame({'会话编号':ranked.session_id,'购买概率':ranked.probability.map(lambda p:f'{p:.2%}'),'相对倾向':ranked.level,'策略候选':ranked.predicted_label.map({1:'是',0:'否'}),'名额顺序':ranked.priority_rank})
    st.dataframe(display,hide_index=True,width='stretch',height=min(365,42+36*len(r)))
    x,y,z=st.columns(3)
    for col,title,part,file in [(x,'导出全部预测',ranked,'scores'),(y,'导出策略候选',ranked[ranked.predicted_label==1],'candidates'),(z,'导出名额名单',ranked.dropna(subset=['priority_rank']).sort_values('priority_rank'),'topk')]:
        col.download_button(title,download(part),file+'.csv','text/csv',disabled=part.empty,width='stretch')
    st.subheader('这条会话为什么得到这个分数？')
    ix=st.selectbox('按会话编号查看依据',ranked.source_row.tolist(),format_func=lambda i:str(r.session_id.iloc[i]),key='reason'+str(st.session_state.serial))
    row=b['data'].iloc[ix].to_dict()
    item=r.iloc[ix]
    st.write(f"商品页访问 {row['ProductRelated']} 次，累计 {row['ProductRelated_Duration']:.0f} 秒，退出率 {row['ExitRates']:.1%}。原始分数 {item.raw_probability:.2%}，当前概率 {item.probability:.2%}。")
    st.caption('以上是输入摘要。点击下方按钮查看真实模型归因。校准可调整分数，解释只针对原始输出。')
    if item.warnings:st.caption(warning(item.warnings))
    if st.button('解释这条会话',help='首次需联网读取 UCI 背景。SHAP 衡量各项行为把模型输出推高或拉低的幅度。'):
        with st.spinner('正在核验背景并计算贡献…'):
            try:ex=e.explain(row)
            except (RuntimeError,ValueError,AssertionError,ImportError):
                st.warning('实时解释暂不可用，请稍后重试。预测结果仍有效。')
            else:
                vals=sorted(ex['contributions'].items(),key=lambda t:-abs(t[1]))[:5]
                st.success('加和校验通过 · 影响最大的五项')
                st.table([{'因素':NAMES.get(k,k),'方向':'推高' if v>0 else ('拉低' if v<0 else '无变化'),'贡献':f'{v:+.5f}'} for k,v in vals])
                st.caption(('单位为对数几率。' if ex['scale']=='log odds' else '单位为概率。')+'贡献相对背景平均输出，不代表改变行为会带来购买。')


def business(e,page):
    s=st.session_state
    b=s.get('flow')
    if b and b['model']!=e.info['model_id']:
        s.pop('flow')
        b=None
        st.info('模型已切换，请按新模型重新预测。')
    if page=='经营工作台':
        st.subheader('从一批访问中，找出值得优先复核的会话')
        st.write('无需准备文件即可体验。使用自己的数据时，请先移除个人信息。')
        for col,title,desc in zip(st.columns(3),['01　访客预测','02　经营决策','03　分析结果'],['上传 CSV 或使用示例，查看每次访问的购买概率。','选择误判代价和名额，比较候选数量。','复核入选原因，导出供人工查看的名单。']):
            with col.container(border=True):
                st.markdown('**'+title+'**')
                st.write(desc)
        if st.button('开始访客预测',type='primary'):goto('访客预测')
        st.caption('仅供研究演示，不执行营销触达。查看历史实验、模型比较与校准证据，请切换到研究视图。')
    elif page=='访客预测':
        intake(e)
    elif not b:
        st.info('请先提交会话。运行预测后，这里将沿用同一批输入。')
        if st.button('前往访客预测'):goto('访客预测')
    else:
        if page=='经营决策':strategy(e,b)
        report(e,b)
    if b and page in ('访客预测','经营工作台'):
        st.caption(f"上次已提交 · {b['source']} · {len(b['data'])} 条。新输入须运行后才替换。")
        if st.button('继续查看上次结果'):goto('分析结果')
