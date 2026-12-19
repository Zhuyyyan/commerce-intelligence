"""Run python -B 08_reliability/08_advanced_experiments.py. No base estimator fitting."""
import os,sys,hashlib,platform
from pathlib import Path
from importlib.metadata import version
D=Path(__file__).resolve().parent
P=D.parent
os.environ['MPLCONFIGDIR']=str(D)
os.environ['MPLBACKEND']='Agg'
import numpy as np
import pandas as pd
import joblib
from scipy.special import logit,expit
from scipy.optimize import minimize
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn import metrics as m
import matplotlib.pyplot as plt
from PIL import Image

SEED=2026
B=2000
T=np.arange(1,100)/100
S=['Base','Engineered','Base without PageValues','Engineered without PageValues']
short=['Base','Engineered','Base no PV','Engineered no PV']
fields=['Month','VisitorType','Weekend','TrafficType']
methods=['Raw','Platt','Isotonic']
rules=['Default','OOF F1','OOF F2','OOF Cost']
ratios=[.25,.5,1,2,3,4,5,8,10,15,20]
colors=['#345581','#bd5328','#008276','#775494']
logfile=D/'08_run_log.txt'
def log(*a):
    print(*a,flush=True)
    with logfile.open('a',encoding='utf8') as f: print(*a,file=f)
def check(x,msg):
    if not x: raise ValueError(msg)
def equal(a,b):
    np.testing.assert_allclose(a,b,rtol=1e-10,atol=1e-10)
def hashes():
    return {str(p.relative_to(P)):hashlib.sha256(p.read_bytes()).hexdigest()
            for p in P.rglob('*') if p.is_file() and D not in p.parents}
def read(name):
    return pd.read_csv(P/'results'/(name+'.csv'),float_precision='round_trip')
def data(split,n):
    a,b=[pd.read_csv(P/'data'/'processed'/f'{split}_{k}.csv') for k in ('base','engineered')]
    pd.testing.assert_frame_equal(a,b[a.columns],check_exact=True)
    check(len(a)==n and a.shape[1]==19 and b.shape[1]==22 and not b.isna().any().any() and set(a.Revenue)=={0,1},split)
    return a,b
def save(df,name,n):
    path=D/f'08_{name}.csv'
    check(len(df)==n and not df.isna().any().any() and np.isfinite(df.select_dtypes('number')).all().all(),name)
    df.to_csv(path,index=False,encoding='utf-8-sig')
    out=pd.read_csv(path,float_precision='round_trip',keep_default_na=False)
    for c in df:
        if pd.api.types.is_numeric_dtype(df[c]): equal(df[c],out[c])
        elif c in ['Precision','Recall','F1','AP']:
            valid=df[c]!='Undefined'
            check(np.array_equal(valid,out[c]!='Undefined'),c)
            equal(df.loc[valid,c].astype(float),out.loc[valid,c].astype(float))
        else: check(df[c].astype(str).tolist()==out[c].astype(str).tolist(),c)
    log('PASS CSV',path.name,len(out))
def sub(df,s):
    return df[df.Scheme==s].reset_index(drop=True)

def logits(p):
    return logit(np.clip(p,1e-6,1-1e-6))
def logistic_line(p,y):
    # Two-parameter MLE. Diagnostic estimates never feed into predictions.
    X=np.column_stack((np.ones(len(y)),logits(p)))
    def objective(ab):
        z=X@ab
        return (np.logaddexp(0,z)-y*z).mean(), X.T@(expit(z)-y)/len(y)
    opt=minimize(objective,[0.,1.],jac=True,method='BFGS',tol=1e-10)
    check(max(abs(opt.jac))<1e-7,'MLE convergence')
    return opt.x

def counts(y,bin_id,w):
    # bin k means exactly k thresholds are strictly smaller than this probability.
    def tail(v):
        return np.bincount(bin_id,weights=v,minlength=100)[::-1].cumsum()[::-1][1:]
    tp=tail(w*y)
    return tp,tail(w*(1-y)),(w*y).sum()-tp

def choose(values):
    return min(np.flatnonzero(values==values.max()),key=lambda j:(abs(j-49),j))
def best(tp,fp,fn):
    return [choose((1+b)*tp/((1+b)*tp+fp+b*fn)) for b in [1,4]]

def lock(s,o,train,old):
    y=o.Revenue.to_numpy()
    p=o.Probability.to_numpy()
    equal(o.Row,np.arange(len(train)))
    equal(o.group_id,train.group_id)
    equal(y,train.Revenue)
    check(((p>=0)&(p<=1)).all() and len(set(y))==2,'OOF values')
    for j,(a,b) in enumerate(StratifiedGroupKFold(5,shuffle=True,random_state=SEED).split(train,y,o.group_id),1):
        equal(np.flatnonzero(o.Fold==j),b)
        check(set(o.group_id.iloc[a]).isdisjoint(o.group_id.iloc[b]),'fold overlap')
    ab=logistic_line(p,y)
    iso=IsotonicRegression(out_of_bounds='clip').fit(p,y)
    bins=np.searchsorted(T,p,side='left')
    tp,fp,fn=counts(y,bins,np.ones(len(y)))
    a,b=best(tp,fp,fn)
    base=[.5,T[a],T[b]]
    equal(base,old.set_index('Rule').loc[rules[:3],'Threshold'])
    for j,t in enumerate(T):
        z=p>t
        equal([tp[j],fp[j],fn[j]],[y[z].sum(),(1-y[z]).sum(),y[~z].sum()])
    policy={}
    for r in ratios:
        loss=fp+r*fn
        j=choose(-loss)
        policy[r]=base+[T[j]]
        check(loss[j]==loss.min(),'OOF cost minimum')
    groups=pd.factorize(o.group_id)[0]
    ng=groups.max()+1
    rng=np.random.default_rng(SEED)
    sims=[]
    while len(sims)<B:
        w=np.bincount(rng.integers(ng,size=ng),minlength=ng)[groups]
        pos=(w*y).sum()
        if not 0<pos<w.sum(): continue
        a,b=best(*counts(y,bins,w))
        sims.append([s,len(sims)+1,int(w.sum()),int(pos),T[a],T[b]])
    stats=[]
    for j in (1,2):
        v=np.array([row[j+3] for row in sims])
        lo,mid,hi=np.quantile(v,[.025,.5,.975],method='inverted_cdf')
        stats.append([s,rules[j],base[j],len(v),v.mean(),mid,v.std(ddof=1),lo,hi,hi-lo,(v==base[j]).mean()])
    log('LOCK',s,'Platt',ab,'isotonic knots',len(iso.X_thresholds_),'original',base,'cost',[(r,v[-1]) for r,v in policy.items()])
    return (ab,iso,policy,tp,fp,fn),sims,stats

def calibration(s,key,p,y,curves):
    check(np.isfinite(p).all() and ((p>=0)&(p<=1)).all(),key)
    ids=np.minimum((p*10).astype(int),9)
    ece=0
    for j in np.unique(ids):
        h=ids==j
        gap=abs(y[h].mean()-p[h].mean())
        curves.append([s,key,j/10,(j+1)/10,h.sum(),y[h].sum(),p[h].mean(),y[h].mean(),gap])
        ece+=gap*h.mean()
    equal(ece,abs(np.bincount(ids,weights=y-p)).sum()/len(y))
    bs=m.brier_score_loss(y,p)
    ll=m.log_loss(y,p)
    equal(bs,np.mean((p-y)**2))
    eps=np.finfo(float).eps
    q=np.clip(p,eps,1-eps)
    equal(ll,-np.mean(y*np.log(q)+(1-y)*np.log1p(-q)))
    a,b=logistic_line(p,y)
    return [s,key,len(y),y.sum(),p.mean(),bs,ll,ece,a,b,m.roc_auc_score(y,p),m.average_precision_score(y,p),int(((p==0)|(p==1)).sum())]

def groups(s,frame,y,p,t):
    out=[]
    for field in fields:
        for name,ids in frame.groupby(field,observed=True).indices.items():
            a=y[ids]; q=p[ids]; z=q>t
            n=len(a); pos=a.sum()
            tn,fp,fn,tp=m.confusion_matrix(a,z,labels=[0,1]).ravel()
            def ratio(v,d):
                return v/d if d else 'Undefined'
            ap=m.average_precision_score(a,q) if 0<pos<n else 'Undefined'
            bs=m.brier_score_loss(a,q,labels=[0,1])
            equal(bs,np.mean((q-a)**2))
            check(tp+fn==pos and tn+fp==n-pos,'group CM')
            status='Descriptive only' if n<100 or min(pos,n-pos)<20 else 'Standard'
            out.append([s,field,str(name),t,n,pos,pos/n,ratio(tp,tp+fp),ratio(tp,pos),
                        ratio(2*tp,2*tp+fp+fn),ap,bs,tn,fp,fn,tp,status])
    return out

def evaluate(s,model,df,locked,old,cal,bins,subgroups,costs):
    y=df.Revenue.to_numpy()
    cols=list(model.feature_names_in_)
    excluded={'Revenue','group_id'}|({'PageValues'} if 'without' in s else set())
    check(set(cols)==set(df)-excluded and list(model.classes_)==[0,1],s)
    p=model.predict_proba(df[cols])[:,1]
    (a,b),iso,pol,tp,fp,fn=locked
    pr=[p,expit(a+b*logits(p)),iso.predict(p)]
    for key,q in zip(methods,pr):
        cal.append(calibration(s,key,q,y,bins))
    for row in old.to_dict('records'):
        equal(m.confusion_matrix(y,p>row['Threshold']).ravel(),[row[k] for k in ['TN','FP','FN','TP']])
        equal([row['ROC-AUC'],row['PR-AUC']],[cal[-3][10],cal[-3][11]])
    subgroups.extend(groups(s,df,y,p,pol[1][1]))
    for r,decisions in pol.items():
        for rule,t in zip(rules,decisions):
            j=np.flatnonzero(T==t).item()
            tn,fpos,fneg,tpos=m.confusion_matrix(y,p>t).ravel()
            loss=fpos+r*fneg
            equal(loss,np.where(p>t,1-y,r*y).sum())
            costs.append([s,r,rule,t,int(fp[j]),int(fn[j]),(fp[j]+r*fn[j])/9864,
                          tn,fpos,fneg,tpos,loss,loss/len(y)])
    return pd.DataFrame(dict(Scheme=s,TestRow=np.arange(len(y)),Revenue=y,Raw=p,Platt=pr[1],Isotonic=pr[2]))

def finish(fig,stem):
    path=D/f'08_{stem}.png'
    fig.savefig(path,dpi=300,bbox_inches='tight')
    plt.close(fig)
    with Image.open(path) as im:
        check(abs(im.info['dpi'][0]-300)<1 and np.asarray(im.convert('L')).std()>5,stem)
    log('PASS PNG',path.name)

def figures(cal,bins,g,draw,cost):
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
                         'axes.grid':True,'axes.axisbelow':True,'grid.alpha':.2})
    fig,ax=plt.subplots(2,2,figsize=(12,9),layout='constrained')
    for v,s in zip(ax.flat,S):
        v.plot([0,1],[0,1],'--',color='#77808c')
        for key,c in zip(methods,colors):
            h=bins[(bins.Scheme==s)&(bins.Method==key)]
            v.plot(h.MeanP,h.Observed,'o-',ms=4,color=c,label=key)
        v.set(title=s,xlabel='Mean predicted probability',ylabel='Observed purchase rate',xlim=(-.02,1.02),ylim=(-.02,1.02))
        v.legend(loc='upper left')
    fig.suptitle('Test reliability | ten equal-width bins, occupied bins only',fontsize=15)
    finish(fig,'calibration_curves')
    fig,ax=plt.subplots(3,1,figsize=(11,9),layout='constrained')
    for v,k in zip(ax,['Brier','LogLoss','ECE']):
        for j,method in enumerate(methods):
            bars=v.bar(np.arange(4)+(j-1)*.26,cal.loc[cal.Method==method,k],.25,color=colors[j],label=method)
            v.bar_label(bars,fmt='%.4f',fontsize=9,padding=2)
        v.set_xticks(range(4),short)
        v.set(ylabel=k,ylim=(0,cal[k].max()*1.3))
    ax[0].legend(ncol=3,loc='upper left')
    fig.suptitle('Test probability errors | lower is better',fontsize=15)
    finish(fig,'calibration_comparison')
    fig,ax=plt.subplots(2,2,figsize=(13,10),layout='constrained',gridspec_kw={'height_ratios':[2,1]})
    for v,k in zip(ax.flat,['Month','TrafficType','VisitorType','Weekend']):
        h=g[g.Field==k]
        labels=h[h.Scheme==S[0]]
        for j,s in enumerate(S):
            a=h[h.Scheme==s]
            val=pd.to_numeric(a.AP,errors='coerce')
            v.scatter(val,np.arange(len(a))+(j-1.5)*.15,color=colors[j],label=short[j],s=25,marker=['o','s','^','D'][j])
        v.set_yticks(range(len(labels)),[f"{r.Group}  ({r.Positive}/{r.N})"+(' *' if r.Status!='Standard' else '') for r in labels.itertuples()],fontsize=9)
        v.invert_yaxis()
        v.set(xlabel='Average precision',title=k,xlim=(-.02,1.02))
    ax[0,0].legend(fontsize=8,ncol=2,loc='lower center',bbox_to_anchor=(.5,1.05))
    fig.suptitle('Test subgroups (positive / total) | * small group, single-class AP omitted',fontsize=14)
    finish(fig,'subgroup_performance')
    fig,ax=plt.subplots(2,2,figsize=(12,8),layout='constrained')
    for v,s in zip(ax.flat,S):
        for j,k in enumerate(['F1','F2']):
            h=sub(draw,s)[k].value_counts(normalize=True).sort_index()
            v.bar(h.index,h.values,width=.009,color=colors[j],label=k,alpha=.78)
        v.set(title=s,xlabel='OOF threshold',ylabel='Bootstrap frequency',xlim=(0,max(.6,draw.F1.max()+.02,draw.F2.max()+.02)))
        v.legend()
    fig.suptitle('Threshold stability | 2,000 resamples of training groups',fontsize=15)
    finish(fig,'threshold_bootstrap')
    fig,ax=plt.subplots(4,2,figsize=(13,13),layout='constrained')
    for (v,w),s in zip(ax,S):
        for j,rule in enumerate(rules):
            h=cost[(cost.Scheme==s)&(cost.Rule==rule)]
            for panel,key in [(v,'Threshold'),(w,'TestPerSession')]:
                panel.plot(h.Ratio,h[key],marker=['o','s','^','D'][j],color=colors[j],ms=4,label=rule)
                panel.set_xscale('log')
                panel.set_xticks([.25,.5,1,2,5,10,20],['0.25','0.5','1','2','5','10','20'])
        v.set(title=s,ylabel='OOF decision threshold')
        w.set(title=s,ylabel='Test cost per session')
    ax[0,0].legend(ncol=2,fontsize=8)
    for v in ax[-1]: v.set_xlabel('Assumed cost ratio (FN / FP)')
    fig.suptitle('Hypothetical error costs | one false positive = one unit',fontsize=15)
    finish(fig,'cost_sensitivity')

def table(df):
    def fmt(x): return f'{x:.5f}' if isinstance(x,float) else str(x)
    return '\n'.join('| '+' | '.join(map(fmt,line))+' |' for line in [df.columns,['---']*len(df.columns),*df.values.tolist()])

def report(cal,g,stats,cost,bins,versions):
    h=sub(g,S[1])
    a=sub(cost,S[1])
    lines=['# 第八阶段 · 购买意图预测的可靠性与决策分析',
    '## 1 研究目的与证据范围',
    '考察概率是否可信、哪些群体存在性能差异、第五阶段阈值对训练样本构成的敏感程度，以及假设误判代价如何影响决策。仅分析第四阶段留存的四个最佳 Pipeline，未重训或改选。第七阶段列出的其他 20 个组合缺少逐例分数，不补造历史结果。',
    '训练 9864 条（1526 正类），独立测试 2466 条（382 正类）。使用 data/processed 四张表、04_model_comparison、05_oof_predictions、05_threshold_summary、05_test_threshold_results、06_business_decision_summary 与 models/04_*。历史文件无完整测试概率，按原列序重新推理，核对原 AP、ROC 和 12 个混淆矩阵。所有阈值和校准映射在测试评价前锁定。测试结果仅作描述，未据此选型。',
    '## 2 概率校准',
    '对原概率 p 采用 Platt 型 sigmoid(a+b·logit(p))，用训练 OOF 标签极大似然拟合，logit 输入裁至 [10⁻⁶,1−10⁻⁶]。另用 OOF 拟合单调非降保序回归（Isotonic，越界取端点）。同一模型比较三组概率。Brier 为均方误差，LogLoss 使用自然对数和双精度机器精度裁剪。ECE 为十个等宽箱的预测均值与购买率绝对差按样本量加权，左闭右开且末箱含 1。',
    'Intercept、Slope 是在测试集上对标签与各概率 logit 联合估计的诊断统计量，理想值 0 和 1。诊断参数不用于变换概率或决策。AP 表示 Average Precision。EndpointN 为概率恰为 0 或 1 的记录数。',
    table(cal.drop(columns=['N','Positive'])),
    '![可靠性曲线](08_calibration_curves.png)','![误差比较](08_calibration_comparison.png)']
    for s in S:
        d=sub(cal,s).set_index('Method')
        lines.append(f"{s} 相对原始概率，"+'，'.join(f"{k} 的 Brier 变化 {d.loc[k,'Brier']-d.loc['Raw','Brier']:+.5f}、ECE 变化 {d.loc[k,'ECE']-d.loc['Raw','ECE']:+.5f}" for k in methods[1:])+'。')
    lines+= [f'曲线越贴近对角线，分箱平均值越接近实测频率。共 {len(bins)} 个非空箱，{sum(bins.N<20)} 个不足 20 条，尾部波动需谨慎解释。保序回归可能引入并列分数或极端概率，排序和对数损失可能变化。不同指标不一定同向变化，未指定测试集赢家。',
    '## 3 分群表现',
    '在未校准概率上沿用各自第五阶段 OOF F1 阈值，严格大于阈值才判正。按字段分别切分，不能将不同维度加总。N<100 或任一类少于 20 条标记 Descriptive only。无预测正例时精确率、无真实正例时召回率、单类时 AP、分母为零时 F1 记 Undefined。以下展示 Engineered，四方案详见 CSV。',
    table(h[['Field','Group','N','Positive','PositiveRate','Precision','Recall','F1','AP','Brier','Status']]),
    '![分群表现](08_subgroup_performance.png)']
    for k in fields:
        a1=h[(h.Field==k)&(h.Status=='Standard')].sort_values('AP')
        if len(a1)>1:
            l,u=a1.iloc[0],a1.iloc[-1]
            lines.append(f'{k} 中达到样本标准的组，Engineered AP 从 {l.Group} 的 {l.AP:.4f}（{l.Positive}/{l.N}）到 {u.Group} 的 {u.AP:.4f}（{u.Positive}/{u.N}）。')
    lines+=['这些差异同时受正类比例和样本构成影响。没有据此调整分群阈值或推断因果关系。',
    '## 4 训练集阈值稳定性',
    '每方案使用相同种子 2026 和相同的组抽样序列。每次有放回抽取 9766 个 group_id，保留组内全部记录，故每次行数可变。固定已有 OOF 概率，保留双类样本，2000 次有效重复。搜索 0.01–0.99，间隔 0.01。Fβ=(1+β²)TP/[(1+β²)TP+β²FN+FP]。所有并列最优先取距 0.50 最近，再取较小阈值。报告样本标准差、经验分布 2.5% 和 97.5% 分位数及复现原阈值的频率。',
    table(stats),'![阈值分布](08_threshold_bootstrap.png)']
    for key,d in stats.groupby('Rule'):
        z=d.sort_values('SD')
        lines.append(f'{key} 的阈值标准差最小为 {z.iloc[0].Scheme}（{z.SD.min():.4f}），最大为 {z.iloc[-1].Scheme}（{z.SD.max():.4f}）。区间反映给定 OOF 样本构成的变化，未包含重训、换折和模型选择的不确定性。')
    lines+=['## 5 假设误判成本',
    '令单次误报为 1 单位，漏报为 r 单位。每个 r 用未校准 OOF 的 FP+r×FN 在同一网格上求最小，再在测试集计算总损失和每会话损失。成本比为预设情景，非企业财务数据。下表为 Engineered 的测试集每会话成本。',
    table(a.pivot(index='Ratio',columns='Rule',values='TestPerSession')[rules].assign(CostThreshold=a[a.Rule=='OOF Cost'].set_index('Ratio').Threshold).reset_index()),
    '![假设误判成本](08_cost_sensitivity.png)']
    for s in S:
        d=sub(cost,s)
        t=d[d.Rule=='OOF Cost']
        lines.append(f'{s} 的 OOF 成本阈值从 r=0.25 时的 {t.Threshold.iloc[0]:.2f} 变为 r=20 时的 {t.Threshold.iloc[-1]:.2f}。在 11 个场景中，有 {sum(t.TestTotal.values>d.groupby("Ratio").TestTotal.min().values)} 个场景的测试损失高于至少一种固定规则。')
    lines+=['第六阶段 Engineered 规则由 F1 转向 F2 时，误报增加 180，漏判减少 58。固定两条规则的测试成本交点为 180/58≈3.10。该交点只解释已有结果，不用于搜索阈值。OOF 成本最小不保证在测试上也最小。实际购买命中不能解释为新增转化。',
    '## 6 研究限制与第九阶段建议',
    '保留 PageValues 的两组与不依赖它的两组均已列出。现有文件无法确认交易结果进入该变量的时点，既不能确认已泄漏，也不能认可其线上可用。增强消融同时改变算法。原测试集已在前期反复评价，且此前做过全样本 EDA。本阶段没有新的时间外样本。校准学习与阈值搜索复用既有 OOF，不能把本次结果当成独立部署验证。',
    '后续决策引擎宜先评估不依赖 PageValues 的方案，核对浏览时长、退出率等会话统计在决策时点是否可用。保留概率版本、规则版本、成本比和触达上限的记录。当前阈值仅对应原始概率，不能直接套在校准分数上。若更换概率尺度，应在新训练验证流程中重新验证阈值。用新增时间段监测分群漂移及可靠性，并以真实成本和对照实验验证增量效果。',
    '## 7 复现与验收',versions,'项目根目录运行 python -B 08_reliability/08_advanced_experiments.py。使用 float_precision=round_trip 读取 OOF。详见 08_run_log.txt 的版本、样本与完整性检查。']
    (D/'08_methodology.md').write_text('\n\n'.join(lines)+'\n',encoding='utf8')

def main():
    logfile.write_text('',encoding='utf8')
    versions='Python '+platform.python_version()+' | '+' | '.join(k+' '+version(k) for k in ['numpy','pandas','scikit-learn','joblib','scipy','matplotlib','Pillow'])
    log(versions,'Seed',SEED)
    start=hashes()
    train=data('train',9864)[1]
    oo=read('05_oof_predictions')
    old=read('05_threshold_summary')
    cv=read('04_cv_results')
    names=cv[cv.Selected].set_index('Scheme').Model
    check(len(oo)==39456 and not oo.isna().any().any() and train.group_id.nunique()==9766 and train.Revenue.sum()==1526,'training')
    maps=[];draw=[];stats=[]
    for s in S:
        o=sub(oo,s)
        check(set(o.Model)==set(sub(old,s).Model)=={names[s]},s)
        info,sim,st=lock(s,o,train,sub(old,s))
        maps.append(info)
        draw+=sim;stats+=st
    log('PASS 4 x 9864 OOF, fold groups and row labels, all 396 grid counts, F1/F2 references, 8000 group bootstrap draws; locked before test.')
    boot=pd.DataFrame(draw,columns=['Scheme','Draw','Rows','Positive','F1','F2'])
    stable=pd.DataFrame(stats,columns='Scheme Rule Original Draws Mean Median SD Q025 Q975 Width ExactRate'.split())
    for s in S:
        for k in ('F1','F2'):
            v=sub(boot,s)[k]
            r=stable[(stable.Scheme==s)&(stable.Rule=='OOF '+k)].iloc[0]
            equal([v.mean(),sorted(v)[999]],[r.Mean,r.Median])
            equal([v.std(),sorted(v)[49],sorted(v)[1949]],[r.SD,r.Q025,r.Q975])
    save(boot,'bootstrap_draws',4*B)
    save(stable,'threshold_stability',8)
    test=data('test',2466)
    te=test[1]
    check(set(te.group_id).isdisjoint(train.group_id) and te.Revenue.sum()==382,'test')
    prev=read('05_test_threshold_results')
    biz=read('06_business_decision_summary')
    pd.testing.assert_frame_equal(prev,biz[prev.columns])
    cmp=read('04_model_comparison')
    pred=[];cal=[];bins=[];g=[];cost=[]
    for i,s in enumerate(S):
        model=joblib.load(P/'models'/('04_'+s.replace(' ','_')+'.joblib'))
        ref=sub(prev,s)
        check(names[s].replace(' ','')+'Classifier'==type(model[-1]).__name__ and set(ref.Model)=={names[s]} and len(ref)==3,s)
        equal(ref.Threshold,maps[i][2][1][:3])
        pred.append(evaluate(s,model,test[i%2],maps[i],ref,cal,bins,g,cost))
        a=cmp[(cmp.Scheme==s)&cmp.Selected].iloc[0]
        check(a.Model==names[s],s)
        equal([a['Test_ROC-AUC'],a['Test_PR-AUC']],cal[-3][10:12])
    log('PASS 4 pipelines, 04 AUC/AP, 05/06 decisions, 12 confusion matrices, disjoint test groups, Brier/log loss/ECE and cost formulas.')
    cal=pd.DataFrame(cal,columns='Scheme Method N Positive MeanP Brier LogLoss ECE Intercept Slope ROC_AUC AP EndpointN'.split())
    bins=pd.DataFrame(bins,columns='Scheme Method Lower Upper N Positive MeanP Observed AbsGap'.split())
    g=pd.DataFrame(g,columns='Scheme Field Group Threshold N Positive PositiveRate Precision Recall F1 AP Brier TN FP FN TP Status'.split())
    cost=pd.DataFrame(cost,columns='Scheme Ratio Rule Threshold OOF_FP OOF_FN OOFPerSession TN FP FN TP TestTotal TestPerSession'.split())
    for df,keys in [(bins,['Scheme','Method']),(g,['Scheme','Field'])]:
        totals=df.groupby(keys)[['N','Positive']].sum()
        check((totals.N==2466).all() and (totals.Positive==382).all(),'partition')
    for (s,k),h in g.groupby(['Scheme','Field']):
        r=prev[(prev.Scheme==s)&(prev.Rule=='OOF F1')].iloc[0]
        for c in ['TN','FP','FN','TP']: equal(h[c].sum(),r[c])
        equal(np.average(h.Brier,weights=h.N),sub(cal,s).Brier.iloc[0])
    for (s,r),v in cost.groupby(['Scheme','Ratio']):
        equal(v.OOFPerSession.iloc[-1],v.OOFPerSession.min())
    log('PASS subgroup totals, weighted scores, bins, OOF minima. Undefined cells',int((g=='Undefined').sum().sum()))
    save(pd.concat(pred,ignore_index=True),'test_probabilities',9864)
    save(cal,'calibration_results',12)
    save(bins,'calibration_bins',len(bins))
    save(g,'subgroup_results',len(S)*sum(te[f].nunique() for f in fields))
    save(cost,'cost_sensitive_results',4*4*len(ratios))
    figures(cal,bins,g,boot,cost)
    report(cal,g,stable,cost,bins,versions)
    check((D/'08_methodology.md').stat().st_size>2000 and hashes()==start,'Report or protected files')
    log('PASS report, SHA-256 unchanged',len(start),'complete')
    print(cal.round(5).to_string(index=False),stable.round(5).to_string(index=False),sep='\n')

if __name__=='__main__':
    main()

