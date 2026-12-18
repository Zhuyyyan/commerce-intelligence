from components.language import GUIDES,translate,warning,pretty
from dictionary import NAMES,FIELDS,PROB,RULE_ZH,help_for,VALUES
from config import PRODUCT,SUBTITLE
import html
import json
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from config import PAGES,LABELS,DEFAULT,RULES,COUNTS,CODES,CFG
from services.engine_service import options,kwargs,scores
from services.data_service import fields,examples,parse,download

BLUE='#2556BA'
TEAL='#038680'
GOLD='#CF752F'
INK='#19335B'
COLORS=[BLUE,TEAL,GOLD,'#8059BD']
esc=lambda x:html.escape(str(x))

def html_block(s):
    st.markdown(s,unsafe_allow_html=True)


ACTIONS={
 '经营总览':'从左侧进入单条访客分析试用示例，或进入批量访客筛选核对优先关注名单。',
 '单条访客分析':'点击「分析这位访客」后，结合分数与误判代价决定是否列入人工复核。切换视图前请提交表单。',
 '批量访客筛选':'点击「开始筛选访客」，再下载筛选结果。按会话编号复核高分记录，勿上传个人身份信息。',
 '运营策略模拟':'输入两项成本并按回车。漏判代价更高时，比较七种规则中哪些会把当前会话列入候选。',
 '触达资源分配':'新批次设置名额后点击「下载候选会话 CSV」。比较历史命中率和覆盖率，为人工复核安排工作量。',
 '预测解释与可信度':'参考历史特征贡献，优先核查输入值。改变这些值不保证能增加购买。',
 '数据与实验档案':'输入字段名并按回车，或点击「下载完整中文字段字典」，准备批量上传前核对格式。'}
def research():
    return st.session_state.get('perspective')=='研究视图'

def nav():
    state=st.session_state
    state.setdefault('active','经营总览')
    with st.sidebar:
        html_block("""<div class="brand"><span class="mark"><svg width="28" height="28" viewBox="0 0 32 32"><path d="M5 25V16M13 25V10M21 25V5" stroke="white" stroke-width="4" stroke-linecap="round"/><circle cx="27" cy="23" r="3" fill="#63E4CE"/></svg></span>Commerce<br>Intelligence</div>
        <div class="eyebrow">运营工作台</div>""")
        st.radio('切换视图',['业务视图','研究视图'],horizontal=True,key='perspective',label_visibility='collapsed')
        pages=PAGES if research() else dict(zip(['经营工作台','访客预测','经营决策','分析结果'],[('space_dashboard',0),('person_search',1),('tune',2),('analytics',3)]))
        if state.active not in pages:
            state.active=next(iter(pages))
        for label,(icon,_) in pages.items():
            if st.button(label,icon=f':material/{icon}:',key='nav_'+label,
                         type='primary' if state.active==label else 'tertiary',width='stretch'):
                state.active=label
                st.rerun()
        st.divider()
        key=st.selectbox('选择分析模型',list(LABELS),index=list(LABELS).index(DEFAULT),
                         format_func=LABELS.get,key='model',help='初次体验可保留默认模型。切换后示例会按新模型重新评分。')
        st.caption('历史研究演示 · 不执行真实触达')
    return state.active,key


def header(page,e):
    i=e.get_model_info()
    html_block(f"""<div class="topline"><b>Commerce Intelligence <span>— ML Decision Engine</span></b>
    <div class="status"><span>{esc(LABELS[i['model_id']])}</span><span class="live">● &nbsp;研究演示 · 模型已加载</span></div></div>""")
    with st.sidebar:
        st.caption(f"{translate(i['model_name'])} · {i['feature_count']} 个特征")
        if research(): st.code(i['model_version'],language=None)
        if 'PageValues' in i['feature_schema']:
            st.warning('研究基准 · 页面价值统计时点未确认。')
    if 'PageValues' in i['feature_schema']:
        st.warning('仅限研究基准。页面价值（PageValues）可能依赖预测时点之后的信息，无法排除时间泄漏，也未证实已发生泄漏。不可直接用于实时部署。')
    st.title(page)
    if not research():return
    if page=='经营总览': html_block(f'<div class="intro">{SUBTITLE}</div>')
    blocks=''.join(f'<div><b>{label}</b><span>{esc(body)}</span></div>' for label,body in zip(['能做什么','需要准备','操作后会怎样'],GUIDES[page]))
    html_block(f'<section class="guide">{blocks}</section>')
    if research():
        st.caption(f"研究视图 · {i['model_version']} · {i['scheme']} · 正类 Revenue = 1 · 详细证据见页末")
    else:
        st.caption(ACTIONS[page])


def kpis(items):
    blocks=''.join(f'<div class="tile"><div class="cap">{esc(k)}</div><div class="val">{esc(v)}</div><div class="hint">{esc(t)}</div></div>' for k,v,t in items)
    html_block(f'<div class="tiles">{blocks}</div>')


def plot(fig,height=300,**kwargs):
    fig.update_layout(template='plotly_white',font=dict(family='Segoe UI, Microsoft YaHei, sans-serif',size=12,color=INK),
        margin=dict(l=8,r=18,b=8,t=12),height=height,hovermode='closest',paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',legend=dict(orientation='h',y=-.21,x=0,font_size=11),**kwargs)
    fig.update_xaxes(gridcolor='#ECF0F6',zerolinecolor='#C5D1E3',automargin=True)
    fig.update_yaxes(gridcolor='#ECF0F6',zerolinecolor='#C5D1E3',automargin=True)
    st.plotly_chart(fig,theme=None,width='stretch',config={'displayModeBar':False,'scrollZoom':False,'locale':'zh-CN'})


def line(d,x,ys,xtitle='',ytick=None,height=305):
    fig=go.Figure()
    for j,c in enumerate(ys):
        fig.add_scatter(x=d[x],y=d[c],name=NAMES.get(c,VALUES.get(c,c)),mode='lines+markers',line=dict(width=2.6,color=COLORS[j]))
    fig.update_xaxes(title=xtitle)
    if ytick: fig.update_yaxes(tickformat=ytick)
    plot(fig,height)


def table(df,limit=380):
    d=pd.DataFrame(df).copy()
    if d.empty:
        st.info('当前范围没有记录，请检查筛选条件。')
        return
    if not research() and 'raw_probability' in d:
        d=d[['session_id','source_row','probability','decision_threshold','predicted_label','warnings']]
    d=pretty(d)
    for c in ('c_fp','c_fn','decision_threshold','predicted_label'):
        if c in d and d[c].isna().all():
            d[c]='不适用'
    captions={'ModelID':'模型标识','Gap':'阈值差','AbsGap':'绝对差','Empirical':'经验阈值','TotalCost':'总成本','CostPerSession':'每会话成本','MaxError':'最大误差','WithinTolerance':'容差内','OOF_FP':'折外误报','OOF_FN':'折外漏报','TestPerSession':'测试单位成本','TestTotal':'测试总成本','OOFPerSession':'折外单位成本','Rows':'抽样行数','Draw':'抽样序号','Selected':'选中','PrecisionAtK':'名单购买命中率','RecallAtK':'潜在购买者覆盖率'}
    def heading(c):
        label=captions.get(c,NAMES.get(c,translate(c)))
        return f'{label} · {c}' if research() and label!=c else label
    config={c:st.column_config.Column(label=heading(c),help=help_for(c) if c in FIELDS else (c if c in NAMES else None)) for c in d.columns}
    st.dataframe(d,hide_index=True,width='stretch',column_config=config,height=min(limit,39+35*len(d)))


def tips(*keys):
    with st.expander('查看指标含义与使用限制'):
        for k in keys:
            st.write(help_for(k))


def record_table(row):
    table([{'字段':NAMES.get(k,k),'原名':k,'当前取值':str(translate(v))} for k,v in row.items()])


def init_session(e):
    state=st.session_state
    key='current_'+e.info['model_id']
    if key not in state:
        state[key]=examples(e).iloc[0].to_dict()
    return key,state[key]


def next_page(label,target,tip):
    if st.button(label,help=tip):
        st.session_state.active=target
        st.rerun()


def profile_labels(e,sample):
    scores=e.predict_proba(sample)
    labels={}
    for (_,r),p in zip(sample.iterrows(),scores):
        rank=(sum(scores<p)+sum(scores==p)/2)/len(scores)
        level='较低' if rank<1/3 else ('中等' if rank<2/3 else '较高')
        pages=int(r.ProductRelated)
        scene='快速浏览' if pages<=5 else ('多页浏览' if pages<=30 else '密集浏览')
        labels[r.session_id]=f'{scene} · 商品页 {pages} 次 · {level}倾向 · {p:.2%} · {r.session_id}'
    return labels


def editor(e):
    key,old=init_session(e)
    sample=examples(e)
    if 'PageValues' in fields(e):
        st.caption('示例使用分组汇总值，页面价值仅作离线基准。')
    else:
        st.caption('示例由训练群体的汇总统计构成，不对应真实访客。工程特征自动生成。')
    name=st.selectbox('载入示例或已提交的会话',['当前会话']+sample.session_id.tolist(),key='sample_'+key,format_func=(lambda n,labels=profile_labels(e,sample):labels.get(n,n)),help='选择后自动填表，点击分析才会更新会话。')
    st.caption('按当前模型对 12 个示例的原始概率分三档，同分同档。较高只表示组内靠前。浏览名称描述商品页访问次数，编辑后请以下方提交结果为准。')
    row=old if name=='当前会话' else sample[sample.session_id==name].iloc[0].to_dict()
    with st.form('edit_'+key+name):
        new={'session_id':st.text_input('会话编号 · session_id',str(row['session_id']),help=help_for('session_id'),key=key+name+'id')}
        cats=e.info['categories']
        for title,group in [('页面行为',[c for c in fields(e) if c not in cats]),('访客与环境',list(cats))]:
            st.markdown('**'+title+'**')
            cols=st.columns(3)
            for j,c in enumerate(group):
                with cols[j%3]:
                    wid=key+name+c
                    label=NAMES[c]+' · '+c
                    if c in cats:
                        choices=cats[c]
                        if row[c] not in choices: choices=choices+[row[c]]
                        new[c]=st.selectbox(label,choices,help=help_for(c),format_func=lambda v: str(translate(v)) if str(translate(v))==str(v) else f"{translate(v)} · {v}",index=choices.index(row[c]),key=wid,accept_new_options=c!='Weekend')
                    elif c in COUNTS:
                        new[c]=st.number_input(label,help=help_for(c),value=int(row[c]),step=1,key=wid)
                    else:
                        new[c]=st.number_input(label,help=help_for(c),value=float(row[c]),step=.01,format='%.8f',key=wid)
        submit=st.form_submit_button('分析这位访客',type='primary',help='用当前表单计算购买倾向，并将本次会话带到策略和解释页。')
    return key,new,submit


def controls(prefix,lab=False):
    a,b=st.columns(2)
    kind=a.selectbox('概率类型',['raw','platt','isotonic'],help='购买概率是模型估计的购买可能性。校准用历史结果修正分数，让相近分数更贴近实际购买比例。原始概率可用于全部规则。逻辑和保序校准只支持概率展示或贝叶斯决策。',format_func=PROB.get,key=prefix+'_kind')
    offered=options(kind)
    if lab: offered=[k for k in offered if k!='display']
    policy=b.selectbox('决策规则',offered,help='概率严格超过阈值才判为 1。F1 平衡查准率和召回率，F2 更重视召回。经验成本使用训练集折外分数，理论决策依赖可靠概率。',format_func=RULE_ZH.get,key=prefix+'_rule_'+kind)
    fp,fn=1.,3.
    if lab or policy in ['empirical','bayes']:
        a,b=st.columns(2)
        fp=a.number_input('误报成本 · C_FP',help='选中了最终未购买的会话，每次多占多少相对资源。',value=1.,format='%.4f',key=prefix+'fp')
        fn=b.number_input('漏报成本 · C_FN',help='错过最终购买的会话，每次算多少相对损失。',value=3.,format='%.4f',key=prefix+'fn')
        if fp<=0 or fn<=0:
            raise ValueError('两项成本均须为有限正数。')
    if kind!='raw': st.caption('校准概率不适用原始阈值。保序校准可能产生 0、1 和同分。')
    return kwargs(kind,policy,fp,fn),fp,fn


def decision(e,row,opt):
    r=e.predict_one(row,**opt)
    t=r['decision_threshold']
    kpis([('原始概率',f"{r['raw_probability']:.2%}",r['model_version'] if research() else '模型直接给出的购买分数'),
          ('当前购买可能性',f"{r['probability']:.2%}",PROB[r['probability_type']]),
          ('决策阈值','—' if t is None else f'{t:.4f}',RULE_ZH[r['decision_policy']]),
          ('预测标签','未分类' if t is None else ('可能购买 · 1' if r['predicted_label'] else '未超阈值 · 0'),'会话 '+str(row['session_id']))])
    if not research():
        st.write('仅查看分数，未作名单判定。' if t is None else ('建议列入候选，再结合可用名额复核。' if r['predicted_label'] else '当前规则未选中。低分仍可能购买。'))
    st.caption(warning(r['warnings']))
    return r


def upload(e,prefix):
    demo=examples(e)
    st.download_button('下载填写模板',download(demo),'session_template.csv','text/csv',key=prefix+'_template')
    file=st.file_uploader('上传 UTF-8 CSV，最多 30,000 行',type=['csv'],key=prefix+'_file')
    if file is None:
        st.caption('未上传时使用分组统计示例。仅限脱敏输入，禁止上传个人身份或真实客户记录。')
        return demo
    d,ignored,n=parse(file.getvalue(),e)
    st.success(f'已通过字段检查 · {len(d):,} 行')
    if ignored: st.info('以下列已从推理输入排除：'+'、'.join(NAMES.get(x,x) for x in ignored))
    if n: st.warning(f'{n} 行有未知类别或超出训练范围。请查看结果中的风险与提示。')
    return d
