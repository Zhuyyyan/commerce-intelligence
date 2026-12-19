"""From stage root: python -B -m experiments.evaluate"""
import json
import os
import time
from commerce_intelligence.config import HOME,ROOT,ART,OUT,MODELS,CFG,DESIGN,read,sha,inventory,checked
os.environ['MPLCONFIGDIR']=str(ART)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
import numpy as np
import pandas as pd
from sklearn import metrics as m
from commerce_intelligence import Engine
from commerce_intelligence.decision_policy import threshold
from commerce_intelligence.resource_allocator import allocate

LOG=OUT/'09_run_log.txt'
rules=CFG['rules']
ratios=CFG['ratios']
fractions=CFG['fractions']
names=['Default','F1','F2','OOF cost','Bayes raw','Bayes Platt','Bayes isotonic']
palette=['#44546b','#077970','#cc5424','#77529b']
titles=['Base','Engineered','Base without PageValues','Engineered without PageValues']


def log(*args):
    print(*args,flush=True)
    with LOG.open('a',encoding='utf8') as f:
        print(*args,file=f)


def save(df,name,n):
    path=OUT/f'09_{name}.csv'
    if len(df)!=n or df.isna().any().any() or not np.isfinite(df.select_dtypes('number')).all().all():
        raise ValueError(name)
    df.to_csv(path,index=False,encoding='utf-8-sig')
    pd.testing.assert_frame_equal(df.reset_index(drop=True),read(path),check_dtype=False)
    log('PASS',path.name,len(df))


def evaluate_labels(y,p,t,r):
    # Only this historical evaluation layer has access to the target vector.
    z=p>t
    tn,fp,fn,tp=map(int,m.confusion_matrix(y,z,labels=[0,1]).ravel())
    loss=fp+fn*r
    assert loss==np.where(z,1-y,r*y).sum()
    # Zero when there are no predicted positives (explicit convention).
    return dict(Threshold=t,Precision=tp/max(1,tp+fp),Recall=tp/(tp+fn),
                F1=2*tp/(2*tp+fp+fn),F2=5*tp/(5*tp+fp+4*fn),
                TP=tp,FP=fp,FN=fn,TN=tn,Selected=tp+fp,TotalCost=loss,CostPerSession=loss/len(y))


def history_topk(scores,y):
    if y is None or len(y)!=len(scores) or set(y)!={0,1}:
        raise ValueError('Historical evaluation requires aligned binary labels')
    for f in fractions:
        d=allocate(scores,fraction=f)
        n=len(d)
        hits=int(y[d.source_row.to_numpy()].sum())
        assert n==int(len(scores)*f)
        yield dict(Fraction=f,K=n,Captured=hits,PrecisionAtK=hits/n,RecallAtK=hits/y.sum(),
                   LiftAtK=(hits/n)/y.mean(),Prevalence=y.mean())


def finish(fig,name):
    path=OUT/f'09_{name}.png'
    fig.savefig(path,dpi=300,bbox_inches='tight')
    plt.close(fig)
    with Image.open(path) as im:
        assert abs(im.info['dpi'][0]-300)<1 and np.asarray(im.convert('L')).std()>5
        log('PASS',path.name,im.size,'300 DPI')


def plot(res,pairs,top):
    plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,
                         'axes.axisbelow':True,'grid.alpha':.2,'font.size':10})
    for key in ['threshold','cost']:
        fig,axes=plt.subplots(2,2,figsize=(12,8),layout='constrained')
        for ax,k,title in zip(axes.flat,MODELS,titles):
            if key=='threshold':
                d=pairs[pairs.ModelID==k]
                ax.plot(d.Ratio,d.Bayes,'o-',color=palette[0],label='Bayes theory')
                ax.plot(d.Ratio,d.Empirical,'s--',color=palette[2],label='Raw OOF empirical')
                ax.set_ylabel('Probability threshold')
            else:
                for j,label in enumerate(names[3:]):
                    d=res[(res.ModelID==k)&(res.Rule==label)]
                    ax.plot(d.Ratio,d.CostPerSession,color=palette[j],marker='os^D'[j],lw=1.4,
                            ls=['--','-',':','-.'][j],ms=4,label=label)
                ax.set_ylabel('Test error cost per session')
            ax.set_xscale('log')
            ax.set_xticks([.25,.5,1,2,3,5,10,20],['0.25','0.5','1','2','3','5','10','20'])
            ax.set(title=title,xlabel='Assumed loss ratio (FN / FP)')
            ax.legend(fontsize=9)
        fig.suptitle('Decision thresholds | historical OOF vs theory' if key=='threshold'
                     else 'Exploratory test costs | one false positive = one unit',fontsize=15)
        finish(fig,'threshold_comparison' if key=='threshold' else 'calibration_costs')
    for metric in ['Recall','Lift']:
        fig,ax=plt.subplots(figsize=(9,5.5),layout='constrained')
        for j,(k,title) in enumerate(zip(MODELS,titles)):
            d=top[top.ModelID==k]
            ax.plot(d.Fraction*100,d[metric+'AtK'],color=palette[j],marker='os^D'[j],
                    ls=['-','--',':','-.'][j],ms=6,label=title)
        ax.plot(np.array(fractions)*100,fractions if metric=='Recall' else np.ones(len(fractions)),
                color='#888888',ls='--',label='Random ranking (expected)')
        ax.set(title=metric+' at fixed review capacity | raw test probabilities',
               xlabel='Maximum share of sessions reviewed (%)',ylabel=metric+'@K')
        ax.set_xticks(np.array(fractions)*100)
        ax.legend(fontsize=9)
        finish(fig,'topk_'+metric.lower())


def table(df):
    def fmt(v): return f'{v:.5f}' if isinstance(v,float) else str(v)
    return '\n'.join('| '+' | '.join(map(fmt,row))+' |' for row in [df.columns,['---']*len(df.columns),*df.values.tolist()])


def report(res,pairs,top,validation,protected):
    lines=['# Commerce Intelligence · 机器学习推理与成本敏感决策',
    '## 1 研究范围与输入',
    '四条第四阶段 Pipeline 全部保留，训练集 9,864 条，测试集 2,466 条（382 次购买）。默认 base_no_pv 为工程演示配置，engineered_no_pv 可选。另两条仅 Research Benchmark。输入由白名单按原顺序提取，Revenue、group_id、session_id 均排除。商品页数量占比、时长占比和每页平均时长按第三阶段重算，零分母置零。PageValues 缺失时基准模型拒绝推理。',
    '本次沿用先前反复查看的同一测试集和已知成本比率，属探索性扩展。设计、映射与 OOF 网格在第九阶段测试结果评价前固定，未根据新增测试结果改选规则。阈值和概率不能解释为发放优惠带来的增量效果。',
    '## 2 概率及政策边界',
    '只对第五阶段训练 OOF 分数重拟合校准映射。Platt 为 sigmoid(a+b logit(p))，裁剪至 [10⁻⁶,1−10⁻⁶]，BFGS 极大似然。保序回归越界取最近端点，可产生 0、1 和并列分数。各映射记录拟合来源、模型哈希、内容哈希与版本。默认原概率，校准分数只能展示或进入明确标注的贝叶斯实验。SHAP 仅解释原模型，梯度提升为正类对数几率，随机森林为正类概率。历史分群与校准结果不是当前会话的准确率。',
    table(validation),
    '## 3 理论推导与经验规则',
    '设 p 为给定当前可用信息的可靠后验购买概率，正确分类损失均为 0，误报与漏报的单位损失固定、有限且严格为正，各会话独立决策且没有总量约束。判正的条件风险为 (1−p)C_FP，判负为 p C_FN。判正风险更小等价于 C_FP < p(C_FP+C_FN)，得到 p > C_FP/(C_FP+C_FN)。相等时判负。若概率未校准、先验漂移或损失随会话变化，该理论规则不保证经验最优。资源受限时另作 Top-K 分析。',
    '经验规则仅在训练 OOF 上最小化 FP×C_FP+FN×C_FN，网格 0.01 至 0.99，步长 0.01，严格大于判正，平局先近 0.50 再取较低点。原始 0.50、F1、F2 与经验规则作为对照。设 C_FP=1，11 种假设比率来自第八阶段。没有企业财务数据。若无预测正例，评价表按约定 Precision 记 0，可用 Selected 识别。',
    '## 4 七种决策的测试对照',
    '下表为假设漏报成本为误报 3 倍时的每会话损失，全部 308 组保存在结果 CSV。',
    table(res[res.Ratio==3].pivot(index='ModelID',columns='Rule',values='CostPerSession')[names].reset_index()),
    '![阈值](09_threshold_comparison.png)','![成本](09_calibration_costs.png)']
    for k in MODELS:
        d=pairs[pairs.ModelID==k]
        a=res[res.ModelID==k].pivot(index='Ratio',columns='Rule',values='TotalCost')
        words=[]
        for key in names[3:]:
            if key==names[4]: continue
            delta=a[key]-a[names[4]]
            words.append(f'{key} 为 {(delta<0).sum()}/{(delta==0).sum()}/{(delta>0).sum()}')
        lines.append(f"{k} 的经验与理论阈值平均绝对差 {d.AbsGap.mean():.4f}。相对 Bayes raw，损失更低/持平/更高的场景数分别为 "+'，'.join(words)+f"。OOF 成本规则在 {(a['OOF cost']>a[names[:3]].min(axis=1)).sum()} 个场景下比至少一种传统规则损失更高。")
    lines+=['经验阈值反映有限样本及离散网格，理论阈值依赖概率可靠性。校准会移动决策边界，降低分箱误差不保证每个成本场景损失下降。11 个比率共享会话，场景胜负数不构成显著性检验。',
       '## 5 资源上限模拟',
       '按原始概率递减，同分按原始输入行号递增。K 为比例乘批次行数后向下取整，最多选 K 条。Precision@K=捕获正类/K，Recall@K=捕获正类/全部正类，Lift@K=Precision@K/全体购买率。无标签批次仅给候选顺序。等分时仅在输入顺序固定时复现。',
       table(top.drop(columns=['Prevalence'])),'![召回](09_topk_recall.png)','![提升倍数](09_topk_lift.png)',
       '## 6 风险与解释']
    d=top[top.Fraction==.1].set_index('ModelID')
    for k in ['base','engineered']:
        lines.append(f'10% 资源上限，{k} 含 PageValues 时捕获 {d.loc[k,"Captured"]} 次实际购买，去除后为 {d.loc[k+"_no_pv","Captured"]} 次。')
    lines+=['PageValues 可用时点未确认，不能断定已泄漏，也不能直接用于实时推理。增强方案消融还更换了算法。去掉该字段仍需核实 ExitRates、浏览总时长等是否能在决策时取得。没有新时间段验证，未证明营销干预、收益、上线可靠性或真实成本最优。',
        '## 7 验收与后续接口',
        f'历史文件基线 {protected} 项。详见 09_run_log.txt、09_test_report.txt 与 artifacts/protected.json。第八阶段的 176 条固定和经验规则逐项核对。原始与校准概率验证容差 1e-10。单条解释依赖 SHAP 环境且须通过 1e-4 加和检查。',
        '下一阶段可在受控服务内封装模型列表、预测、成本试算、候选排序、解释和历史可靠性六类只读接口。请求显式区分概率版本、成本假设和批次 ID，拒绝上传序列化模型；响应保留风险提示，标签评价应与一般运营推理隔离。上线前还需鉴权、数据脱敏、容量和漂移验证。']
    (OUT/'09_methodology.md').write_text('\n\n'.join(lines)+'\n',encoding='utf8')


def run():
    start=time.perf_counter()
    LOG.write_text('',encoding='utf8')
    baseline=json.loads((ART/'protected.json').read_text())
    assert baseline==inventory()
    lock=json.loads((ART/'lock.json').read_text())
    checked(DESIGN,lock['design'])
    log('Design and artifacts',lock)
    engines={k:Engine(k) for k in MODELS}
    # Freeze all test policies before loading evaluation data.
    cuts={(k,r,j):threshold(e.info,rule,kind,1,r) for k,e in engines.items()
          for r in ratios for j,(rule,kind) in enumerate(rules)}
    log('Locked',len(cuts),'decisions')
    test=pd.read_csv(ROOT/'data/processed/test_base.csv')
    y=test.Revenue.to_numpy()
    features=test.drop(columns=['Revenue','group_id'])
    historical=read(ROOT/'08_reliability/08_test_probabilities.csv')
    previous=read(ROOT/'08_reliability/08_cost_sensitive_results.csv')
    results=[]; pairs=[]; top=[]; checks=[]
    for k,s in MODELS.items():
        e=engines[k]
        h=historical[historical.Scheme==s]
        np.testing.assert_array_equal(h.TestRow,features.index)
        np.testing.assert_array_equal(h.Revenue,y)
        ps={}
        for kind in ['raw','platt','isotonic']:
            p=e.predict_proba(features,kind)
            ps[kind]=p
            diff=np.abs(h[kind.title()].to_numpy()-p)
            np.testing.assert_allclose(diff,0,atol=1e-10)
            checks.append(dict(ModelID=k,Probability=kind,N=len(p),MaxError=float(diff.max()),WithinTolerance=True))
        scoring=e.predict_batch(features,policy='display')
        for row in history_topk(scoring,y):
            top.append(dict(ModelID=k,**row))
        for r in ratios:
            a,b=cuts[k,r,3],cuts[k,r,4]
            pairs.append(dict(ModelID=k,Ratio=r,Empirical=a,Bayes=b,Gap=a-b,AbsGap=abs(a-b)))
            for j,(policy,kind) in enumerate(rules):
                t=cuts[k,r,j]
                metrics=evaluate_labels(y,ps[kind],t,r)
                if j<4:
                    prev=previous[(previous.Scheme==s)&(previous.Ratio==r)&
                                  (previous.Rule==['Default','OOF F1','OOF F2','OOF Cost'][j])].iloc[0]
                    np.testing.assert_allclose([t,metrics['TotalCost'],metrics['CostPerSession']]+[metrics[c] for c in ['TN','FP','FN','TP']],
                        [prev.Threshold,prev.TestTotal,prev.TestPerSession,prev.TN,prev.FP,prev.FN,prev.TP])
                results.append(dict(ModelID=k,Ratio=r,Rule=names[j],Policy=policy,Probability=kind,**metrics))
        log('PASS',k,e.info['model_version'],'positive class and probabilities, 44 historical policies')
    results,pairs,top,checks=map(pd.DataFrame,[results,pairs,top,checks])
    for df,name,n in [(results,'bayesian_decision_results',308),(pairs,'theoretical_empirical_thresholds',44),
                      (top,'topk_evaluation',20),(checks,'inference_validation',12)]:
        save(df,name,n)
    assert not results.duplicated(['ModelID','Ratio','Rule']).any()
    assert (results.TP+results.FN==382).all() and (results.TN+results.FP==2084).all()
    plot(results,pairs,top)
    report(results,pairs,top,checks,len(baseline))
    assert baseline==inventory()
    log('PASS protected files',len(baseline),'elapsed',round(time.perf_counter()-start,2))
    print(top[top.Fraction==.1].round(5).to_string(index=False))
    print(results[results.Ratio==3].pivot(index='ModelID',columns='Rule',values='TotalCost').to_string())


if __name__=='__main__':
    run()
