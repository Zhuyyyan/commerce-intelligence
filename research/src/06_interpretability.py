"""Run python 06_interpretability.py. No fitting or threshold search."""
from pathlib import Path
import os, sys, hashlib, platform

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
import numpy as np
import pandas as pd
import joblib, sklearn, shap
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, average_precision_score, roc_auc_score
from scipy.special import expit

root = Path(__file__).resolve().parent
R,F = root/"results",root/"figures"
logfile = R/"06_run_log.txt"
report = root/"06_methodology.md"
seed = 2026
names = ["Base","Engineered","Base without PageValues","Engineered without PageValues"]
tags = ["base","engineered","without_pagevalues","engineered_without_pagevalues"]
extra = ["ProductRelatedPageShare","ProductRelatedDurationShare","AverageProductPageDuration"]
colors = ["#215878","#008478","#be531e"]
plt.rcParams.update({"font.size":11,"axes.spines.top":False,"axes.spines.right":False})
outputs = [Path(__file__).resolve(),logfile,report]


def inventory():
    return {p:hashlib.sha256(p.read_bytes()).hexdigest() for p in root.rglob("*")
            if p.is_file() and not p.name.startswith("06_")}


def log(*args):
    print(*args,flush=True)
    with logfile.open("a",encoding="utf8") as f:
        print(*args,file=f)


def require(ok,msg):
    if not ok:
        raise ValueError(msg)


def save(df,name):
    path = R/("06_"+name+".csv")
    require(not df.isna().any().any() and np.isfinite(df.select_dtypes("number")).all().all(),name)
    df.to_csv(path,index=False,encoding="utf-8-sig")
    pd.testing.assert_frame_equal(df.reset_index(drop=True),pd.read_csv(path,float_precision="round_trip"),
                                  check_dtype=False,check_exact=True)
    outputs.append(path)


def finish(fig,name):
    path = F/("06_"+name+".png")
    fig.savefig(path,dpi=300,bbox_inches="tight",pad_inches=.2)
    plt.close(fig)
    with Image.open(path) as im:
        require(abs(im.info["dpi"][0]-300)<1 and im.width>1200,name)
        im.load()
        require(np.asarray(im.convert("L")).std()>5,name)
    outputs.append(path)


def load(split,n):
    a,b = [pd.read_csv(root/"data"/"processed"/f"{split}_{k}.csv") for k in ("base","engineered")]
    pd.testing.assert_frame_equal(a,b[a.columns],check_exact=True)
    require(len(a)==n and set(b)-set(a)==set(extra) and not b.isna().any().any(),split)
    return a,b


def sample(df,n):
    return np.sort(train_test_split(np.arange(len(df)),test_size=n,stratify=df.Revenue,random_state=seed)[1])


def plots(i,x,phi,rank,unit,cats):
    # Stack nearby observations in horizontal bins. Nominal categories have no low/high order.
    fig,ax = plt.subplots(figsize=(11,8))
    rng = np.random.default_rng(seed)
    for j,f in enumerate(rank.Feature[::-1]):
        v = phi[f].to_numpy()
        bins = np.rint(v/(np.abs(phi.to_numpy()).max()/65))
        ypos = np.zeros(len(v))
        for k in np.unique(bins):
            ids = rng.permutation(np.flatnonzero(bins==k))
            ypos[ids] = (np.arange(len(ids))-(len(ids)-1)/2)*min(.087,.76/len(ids))
        if f in cats:
            ax.scatter(v,j+ypos,color="#68788b",s=7,alpha=.65)
        else:
            c = x[f].rank(pct=True).to_numpy()
            sc = ax.scatter(v,j+ypos,c=c,cmap="coolwarm",vmin=0,vmax=1,s=7,alpha=.75)
    ax.set_yticks(range(len(rank)),rank.Feature[::-1])
    ax.axvline(0,color="black",lw=.7,zorder=0)
    ax.set(title="Positive-class SHAP distribution | "+names[i],xlabel=f"SHAP contribution ({unit})")
    fig.colorbar(sc,ax=ax,shrink=.7,label="Numeric feature percentile (gray = categorical)")
    finish(fig,"shap_summary_"+tags[i])
    fig,ax = plt.subplots(figsize=(10,7))
    d = rank.iloc[::-1]
    bars = ax.barh(d.Feature,d.SharePct,color=[colors[2] if f in extra else colors[0] for f in d.Feature])
    ax.bar_label(bars,fmt="%.2f",padding=4,fontsize=9)
    ax.set(xlim=(0,d.SharePct.max()*1.18),xlabel="Share of total mean absolute SHAP (%)",
           title="Global feature importance | "+names[i])
    finish(fig,"shap_bar_"+tags[i])


def explain(i,model,tr,te,bg,idx,previous,business):
    s = names[i]
    cols = list(model.feature_names_in_)
    omit = {"Revenue","group_id"} | ({"PageValues"} if i>=2 else set())
    require(set(cols)==set(tr)-omit and len(cols)==len(set(cols)) and list(model.classes_)==[0,1],s)
    pre,tree = model.steps[0][1],model.steps[-1][1]
    require(type(tree).__name__==previous.Model.replace(" ","")+"Classifier" and list(tree.classes_)==[0,1],s)
    x = te[cols].iloc[idx]
    z,b = pre.transform(x),pre.transform(tr[cols].iloc[bg])
    encoded = pre.get_feature_names_out()
    require(len(set(encoded))==z.shape[1]==tree.n_features_in_ and np.isfinite(z).all() and np.isfinite(b).all(),s)
    mapping = []
    cats = set()
    for part,op,fields in pre.transformers_:
        if part=="remainder":
            require(len(fields)==0,"Unexpected columns")
            continue
        if hasattr(op,"categories_"):
            cats.update(fields)
            mapping.extend(f for f,levels in zip(fields,op.categories_) for _ in levels)
        else:
            mapping.extend(fields)
    require(len(mapping)==len(encoded) and set(mapping)==set(cols) and all(
        a.split("__",1)[1]==f or a.split("__",1)[1].startswith(f+"_") for a,f in zip(encoded,mapping)),s)
    p = model.predict_proba(te[cols])[:,1]
    np.testing.assert_allclose(p[idx],tree.predict_proba(z)[:,1])
    np.testing.assert_allclose([roc_auc_score(te.Revenue,p),average_precision_score(te.Revenue,p)],
                               [previous["Test_ROC-AUC"],previous["Test_PR-AUC"]])
    for _,row in business.iterrows():
        np.testing.assert_array_equal(confusion_matrix(te.Revenue,p>row.Threshold).ravel(),
                                      row[["TN","FP","FN","TP"]].to_numpy(int))
    log("Explaining",s,previous.Model,len(cols),len(encoded))
    # sklearn trees evaluate float32 inputs against double thresholds.
    z,b = z.astype(np.float32),b.astype(np.float32)
    np.testing.assert_allclose(tree.predict_proba(z)[:,1],p[idx])
    source = tree
    original_z,original_b = z,b
    if not hasattr(tree,"decision_function"):
        # Encode split outcomes exactly. For each feature, k thresholds strictly
        # below x implies x <= threshold[j] iff k <= j. Use half-integer splits.
        # No change to the fitted forest or any coalition of these input columns.
        trees = [est.tree_ for est in tree.estimators_]
        cuts = [np.unique(np.concatenate([t.threshold[t.feature==j] for t in trees])) for j in range(z.shape[1])]
        def code(arr):
            return np.column_stack([np.searchsorted(c,arr[:,j].astype(float)) for j,c in enumerate(cuts)]).astype(float)
        z,b = code(z),code(b)
        forest = []
        for t in trees:
            thresholds = t.threshold.copy()
            for j in np.unique(t.feature[t.feature>=0]):
                mask = t.feature==j
                thresholds[mask] = np.searchsorted(cuts[j],thresholds[mask])+.5
                for raw,encoded_x in [(original_z,z),(original_b,b)]:
                    np.testing.assert_array_equal(raw[:,j,None].astype(float)<=t.threshold[mask],
                                                  encoded_x[:,j,None]<=thresholds[mask])
            val = t.value[:,0,1:2]/t.value[:,0,:].sum(axis=1,keepdims=True)
            forest.append(dict(children_left=t.children_left,children_right=t.children_right,
                               children_default=t.children_left,features=t.feature,thresholds=thresholds,
                               values=val/len(trees),node_sample_weight=t.weighted_n_node_samples))
        source = dict(trees=forest,base_offset=0.0,tree_output="probability")
        log("PASS exact RF split equivalence, every node, background and test. Output = class 1.")
    expl = shap.TreeExplainer(source,data=b,feature_perturbation="interventional",model_output="raw")
    log("Tree backend vs sklearn",np.max(abs(expl.model.predict(z).reshape(len(z),-1)[:,-1] -
        (tree.decision_function(z) if hasattr(tree,"decision_function") else p[idx]))))
    v = np.asarray(expl.shap_values(z,check_additivity=False))
    if hasattr(tree,"decision_function"):
        unit = "log odds"
        baseline = np.asarray(expl.expected_value).item()
        target = tree.decision_function(z)
        np.testing.assert_allclose(expit(target),p[idx])
        reference = tree.decision_function(b).mean()
    else:
        unit = "probability"
        np.testing.assert_allclose(expl.model.predict(z).ravel(),p[idx],atol=1e-12)
        baseline = np.asarray(expl.expected_value).item()
        target = p[idx]
        reference = tree.predict_proba(original_b)[:,1].mean()
    require(v.shape==z.shape and np.isfinite(v).all(),"Invalid SHAP")
    np.testing.assert_allclose(baseline,reference,atol=1e-6)
    phi = pd.DataFrame(v,columns=mapping).T.groupby(level=0).sum().T[cols]
    residual = target-baseline-phi.sum(axis=1).to_numpy()
    err = abs(residual).max()
    require(err<1e-4,f"Additivity error {err}")
    log("PASS class 1, preprocessing, feature map, AP/AUC, 3 confusion matrices, baseline and additivity",unit,err)
    imp = phi.abs().mean().sort_values(ascending=False)
    rank = pd.DataFrame(dict(Scheme=s,Model=previous.Model,Unit=unit,Rank=np.arange(1,len(cols)+1),
                             Feature=imp.index,MeanAbsSHAP=imp.values,SharePct=100*imp.values/imp.sum()))
    log(rank[["Rank","Feature","MeanAbsSHAP","SharePct"]].round(6).to_string(index=False))
    case = pd.DataFrame(dict(Scheme=s,TestRow=idx,Revenue=te.Revenue.to_numpy()[idx],Probability=p[idx],
                             Unit=unit,Baseline=baseline,Output=target,Residual=residual))
    plots(i,x,phi,rank,unit,cats)
    return rank,pd.concat([case,phi.add_prefix("SHAP_")],axis=1).melt(
        id_vars=list(case),var_name="Term",value_name="SHAP"),err

def comparisons(ranks,cases,biz,te):
    pivot = ranks.pivot(index="Feature",columns="Scheme",values="SharePct")[names]
    pivot = pivot.loc[pivot.max(axis=1).sort_values(ascending=False).index]
    fig,ax = plt.subplots(figsize=(10,8))
    ax.imshow(np.sqrt(pivot.to_numpy()),cmap="Blues",aspect="auto")
    ax.set_xticks(range(4),["Base","Engineered","Base without\nPageValues","Engineered without\nPageValues"])
    ax.set_yticks(range(len(pivot)),pivot.index)
    for j,row in enumerate(pivot.values):
        for k,v in enumerate(row):
            ax.text(k,j,"-" if np.isnan(v) else f"{v:.2f}",ha="center",va="center",
                    color="white" if v>pivot.max().max()*.36 else "#163753")
    ax.set_title("Within-model importance (%) | darker indicates higher share, dash = excluded",pad=14)
    finish(fig,"shap_feature_comparison")
    fig,axes = plt.subplots(1,2,figsize=(12,5),sharey=True)
    for ax,s in zip(axes,names[:2]):
        d = cases[(cases.Scheme==s)&(cases.Term=="SHAP_PageValues")]
        ax.scatter(np.log1p(te.PageValues.iloc[d.TestRow]),d.SHAP,s=15,alpha=.55,color=colors[0])
        ax.axhline(0,color=colors[2],ls="--")
        ax.set(title=s,xlabel="log(1 + PageValues)")
    axes[0].set_ylabel("PageValues SHAP contribution (log odds)")
    fig.suptitle("PageValues dependence on the held-out sample")
    finish(fig,"pagevalues_analysis")
    fig,axes = plt.subplots(1,2,figsize=(13,5),layout="constrained")
    for ax,cols,title in zip(axes,[["Precision","Recall","F1-score"],["TP","FP","FN"]],
                            ["Classification score","Number of sessions"]):
        for j,key in enumerate(cols):
            bars = ax.bar(np.arange(3)+(j-1)*.26,biz[key],.25,label=key,color=colors[j])
            ax.bar_label(bars,fmt="%.3f" if ax==axes[0] else "%d",fontsize=9,padding=3)
        ax.set_xticks(range(3),[f"{a}\n{b:.2f}" for a,b in zip(biz.Rule,biz.Threshold)])
        ax.set(ylabel=title,xlabel="Decision rule and threshold",ylim=(0,biz[cols].max().max()*1.26))
        ax.legend(ncol=3,loc="upper center",frameon=False)
    fig.suptitle("Engineered | Decisions on the independent test set",fontsize=15)
    finish(fig,"business_decision_comparison")


def main():
    initial = inventory()
    logfile.write_text("",encoding="utf8")
    log("Python",platform.python_version(),"sklearn",sklearn.__version__,"shap",shap.__version__,
        "numpy",np.__version__,"pandas",pd.__version__,"matplotlib",matplotlib.__version__)
    tr,te = load("train",9864),load("test",2466)
    require(set(tr[0].group_id).isdisjoint(te[0].group_id),"Group overlap")
    bg,idx = sample(tr[0],100),sample(te[0],500)
    log("Stratified seed 2026, train background 100, test 500; positives",
        tr[0].Revenue.iloc[bg].sum(),te[0].Revenue.iloc[idx].sum())
    with logfile.open("a") as f: print("Background rows",bg.tolist(),file=f)
    cv = pd.read_csv(R/"04_model_comparison.csv")
    best = cv[cv.Selected].set_index("Scheme").loc[names]
    summary = pd.read_csv(R/"05_threshold_summary.csv")
    biz = pd.read_csv(R/"05_test_threshold_results.csv")
    keys = ["Scheme","Model","Rule","Threshold"]
    require(len(biz.merge(summary[keys],on=keys,validate="one_to_one"))==len(biz)==12,"OOF rules")
    biz["Flagged"] = biz.TP+biz.FP
    ranks,cases,errors = [],[],[]
    for i,s in enumerate(names):
        d = biz[biz.Scheme==s]
        require(d.Rule.tolist()==["Default","OOF F1","OOF F2"] and set(d.Model)=={best.loc[s,"Model"]}
                and best.loc[s,"PR-AUC_mean"]==cv.loc[cv.Scheme==s,"PR-AUC_mean"].max(),s)
        model = joblib.load(root/"models"/("04_"+s.replace(" ","_")+".joblib"))
        rank,case,err = explain(i,model,tr[i%2],te[i%2],bg,idx,best.loc[s],d)
        ranks.append(rank)
        cases.append(case)
        errors.append(err)
    rank,case = pd.concat(ranks,ignore_index=True),pd.concat(cases,ignore_index=True)
    eng = biz[biz.Scheme=="Engineered"]
    contribution = rank[rank.Feature.isin(extra)]
    log("Engineered variables",contribution.to_string(index=False))
    log("PageValues",rank[rank.Feature=="PageValues"].to_string(index=False))
    log("Ablation and decisions",biz.round(5).to_string(index=False))
    save(rank,"shap_global_importance")
    save(contribution,"feature_contribution")
    save(case,"case_explanations")
    save(biz,"business_decision_summary")
    comparisons(rank,case,eng,te[0])
    write_report(ranks,best,biz,errors,te[0])
    require(inventory()==initial,"Prior files changed")
    require(len(outputs)==18 and all(p.stat().st_size for p in outputs),"Output files")
    for path in outputs:
        log(path)
    log("Stage 6 complete. PASS: four models, numeric finiteness, 4 CSV round trips, 11 PNGs at 300 dpi, prior SHA256 unchanged.")

def table(df):
    def val(x):
        return f"{x:.5f}" if isinstance(x,float) else str(x)
    return "\n".join(["| "+" | ".join(df.columns)+" |","|"+"---|"*len(df.columns)]+
                     ["| "+" | ".join(map(val,r))+" |" for r in df.values])


def write_report(ranks,best,biz,errors,test):
    r = pd.concat(ranks)
    pv = r[r.Feature=="PageValues"]
    ex = r[r.Feature.isin(extra)]
    a,b = [d.set_index("Feature").Rank for d in ranks[:2]]
    diff = pd.DataFrame({"Base":a,"Engineered":b[a.index]})
    diff["RankChange"] = diff.Base-diff.Engineered
    moved = diff.loc[diff.RankChange.abs().sort_values(ascending=False).index]
    group = test.groupby(test.PageValues.gt(0)).Revenue.agg(["size","sum","mean"])
    e = biz[biz.Scheme=="Engineered"]
    lines = ["# 模型可解释性与业务决策分析",
        "## 1 研究问题",
        "模型如何利用浏览行为与页面价值？工程变量是否提供额外的预测信号？移除页面价值后，决策阈值可以弥补哪些损失？以一次会话为单位衡量不同决策规则的误报与漏判。",
        "## 2 方法与解释尺度",
        "SHAP 按特征加入不同子集时的边际变化加权分摊预测相对背景均值的差异。"
        "采用 TreeExplainer 的 interventional 模式，缺失维度取自背景记录。先将同一原始变量的独热列逐行有符号相加，再取样本平均绝对值，除以本模型各变量平均绝对值之和得到占比。"
        "这是一种列归并统计，与直接对整组变量求 Shapley 值有区别。蜂群图每点为一个会话，灰色为无自然顺序的类别。"
        "梯度提升解释 Revenue=1 的对数几率，随机森林解释类别索引 1 的概率。不可跨尺度比较绝对值，占比仅描述各模型内部依赖。",
        "## 3 数据与模型来源",
        "第三阶段的四份 processed CSV，9864 条训练、2466 条测试。按 04_model_comparison.csv 的训练折平均 AP 最大值复核 Selected，直接读取 models 中的四条 Pipeline。"
        "第五阶段 summary 与 test_threshold_results 的方案、模型、规则及阈值逐项匹配。未拟合模型或搜索阈值。PR-AUC 按 Average Precision 计算。",
        table(best.reset_index()[["Scheme","Model","PR-AUC_mean","PR-AUC_std","Test_ROC-AUC","Test_PR-AUC"]]),
        "## 4 抽样与复现",
        "分别调用 train_test_split，按 Revenue 分层，随机种子 2026。训练背景 100 行，独立测试解释 500 行，四方案共用相同行号。"
        "全测试集用于复核决策。按原 Pipeline 输入顺序 transform，排除 group_id 和 Revenue。案例表 TestRow 和日志背景索引从 0 开始，案例表同一会话的 Baseline 仅加一次。",
        f"随机森林直接解释时加和误差达到 0.0198。为避免边界数值问题，按每列原树切点的严格小于计数编码，切点改用半整数，保留树结构和正类叶概率。逐节点核对背景和解释集的全部分支条件，替换任意列也保留路径。未重新训练。四个模型的最大加和误差分别为 {', '.join(f'{v:.3g}' for v in errors)}，均低于 1e-4。"
        "项目根目录执行 python 06_interpretability.py。环境版本见 results/06_run_log.txt。在相同基础环境中另装 shap==0.54.1、cloudpickle==3.1.3、slicer==0.0.8，可放在 %LOCALAPPDATA%/ML_Final_06_shap_0541。",
        "## 5 工程变量贡献",
        table(ex[["Scheme","Feature","Rank","MeanAbsSHAP","SharePct"]])]
    for s in names[1::2]:
        part = ex[ex.Scheme==s]
        lines.append(f"{s} 的三个工程变量合计占 {part.SharePct.sum():.2f}%，其中 {part.Feature.iloc[0]} 排名最高。")
    lines += ["原变量排名变化如下，正值表示排名上升，排名包括新加入的特征。",
              table(moved.rename_axis("Feature").reset_index()),
              "工程变量概括商品页数量、停留时长与平均时长之间的比例，部分信息已存在于原始计数和时长中。非零归因说明模型使用了它，不能证明独立增益。"
              "加入工程变量后平均验证 AP 仅增加约 0.0012，小于各自折间标准差，测试 AP 下降约 0.0053。"
              "样本波动、相关变量间归因重新分配均为可能解释，未检验显著性。默认和优化阈值下 F1 排序不同，也说明决策点影响比较。",
              "## 6 PageValues 与消融",
              table(pv[["Scheme","Rank","MeanAbsSHAP","SharePct"]]),
              f"全测试集 PageValues 为零的 {group.iloc[0,0]:.0f} 条会话购买率为 {group.iloc[0,2]:.2%}，正值的 {group.iloc[1,0]:.0f} 条购买率为 {group.iloc[1,2]:.2%}。这是观测关联。",
              "[UCI 数据说明](https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset) 将其描述为完成交易前访问页面的平均价值。"
              "[Google Analytics 官方旧版定义](https://support.google.com/analytics/answer/2695658?hl=en) 以相关交易收入与目标价值之和除以唯一浏览量。"
              "页面访问发生在交易前，计入该笔交易的价值则须等结果记录后才能计算。这种指标能概括页面与转化的历史关联。"
              "公开说明没有给出本数据每行的统计窗口、更新时点或是否包含当次交易，无法据此断言泄漏。部署前需按预测时点回溯，仅用当时已有的历史快照和已浏览页面，并验证其他会话汇总变量也可取得。",
              table(biz[biz.Rule!="OOF F2"][["Scheme","Rule","Threshold","F1-score","ROC-AUC","PR-AUC"]]),
              "同规则比较，默认 F1 分别从 0.6543、0.6487 降至 0.1387、0.1312；各自 OOF F1 阈值下从 0.6758、0.6841 降至 0.4353、0.4248。"
              "剩余变量只能部分补偿。降低决策门槛能减少漏判，但没有改变概率排序，因此同模型 ROC-AUC 与 AP 不变。增强方案消融还伴随模型更换，不能把差值全部归于单一变量。",
              "## 7 业务决策场景",
              table(e[["Rule","Threshold","Accuracy","Precision","Recall","F1-score","F2-score","TP","FP","FN","TN","Flagged"]]),
              "事实：默认、F1、F2 分别标记 324、422、660 次会话。相较默认，F1 多识别 46 次购买并增加 52 次误报。由 F1 转为 F2 再多识别 58 次购买，同时增加 180 次误报。",
              "业务推论：触达能力有限时可以偏重控制误报；需平衡查准与查全时考虑 F1；漏判代价高时考虑 F2。"
              "在简单线性损失下，以 FP×单次误报损失 + FN×单次漏判损失比较。由 F1 转向 F2 需漏判单位损失超过误报的 180/58 ≈ 3.10 倍才降低此项损失。未估计实际收益。",
              "## 8 主要发现",
              *[f"- {s} 前三位为 "+ "、".join(d.Feature.iloc[:3]) for s,d in zip(names,ranks)],
              "排序能力、阈值决策与解释归因回答不同问题。高归因反映当前模型对变量的依赖，无法证明主动改变浏览行为会增加购买。",
              "## 9 限制",
              "分层样本与有限背景会影响排名。相关特征及独热变量在干预替换时可能形成罕见组合。测试集已经用于前两阶段评价，缺少新的时间外验证。"
              "会话数不能直接解释为独立用户数，命中已有购买也不等于新增转化。实际投放前需验证预测时点、资源约束和干预增量。"]
    report.write_text("\n\n".join(lines)+"\n",encoding="utf8")


if __name__=="__main__":
    main()

