"""Stage 5. Run python 05_threshold_optimization.py from the project."""
from pathlib import Path
import platform
import numpy as np
import pandas as pd
import joblib
import sklearn
from sklearn import metrics as m
from sklearn.base import clone
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

ROOT = Path(__file__).resolve().parent
R, F = ROOT / "results", ROOT / "figures"
NAMES = ["Base", "Engineered", "Base without PageValues", "Engineered without PageValues"]
LABELS = [s.replace(" without", "\nwithout") for s in NAMES]
MET = ["Accuracy", "Precision", "Recall", "F1-score", "F2-score", "Specificity", "Balanced Accuracy"]
CM = ["TN", "FP", "FN", "TP"]
RULES = ["Default", "OOF F1", "OOF F2"]
COLORS = ["#596779", "#006c80", "#bb501b"]


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def data(split, n):
    a, b = [pd.read_csv(ROOT / "data" / "processed" / f"{split}_{k}.csv")
            for k in ("base", "engineered")]
    pd.testing.assert_frame_equal(a, b[a.columns], check_exact=True)
    check(a.shape == (n, 19) and b.shape == (n, 22) and not b.isna().any().any()
          and set(b.Revenue) == {0, 1}, split)
    return a, b


def measures(y, p, t):
    # Strict > reproduces sklearn's binary argmax tie at 0.50.
    z = p > t
    tn, fp, fn, tp = map(int, m.confusion_matrix(y, z, labels=[0, 1]).ravel())
    sp, rec = tn/(tn+fp), tp/(tp+fn)
    values = [(tp+tn)/len(y), tp/max(tp+fp, 1), rec, 2*tp/(2*tp+fp+fn),
              5*tp/(5*tp+fp+4*fn), sp, (sp+rec)/2]
    ref = [m.accuracy_score(y,z), m.precision_score(y,z,zero_division=0),
           m.recall_score(y,z), m.f1_score(y,z), m.fbeta_score(y,z,beta=2),
           m.recall_score(y,z,pos_label=0), m.balanced_accuracy_score(y,z)]
    np.testing.assert_allclose(values, ref, atol=1e-12, rtol=0)
    np.testing.assert_array_equal(np.bincount(2*y+z, minlength=4), [tn,fp,fn,tp])
    return dict(zip(MET+CM, values+[tn,fp,fn,tp]))


def save(df, name):
    path = R / f"05_{name}.csv"
    df.to_csv(path, index=False, encoding="utf-8-sig")
    pd.testing.assert_frame_equal(df, pd.read_csv(path, float_precision="round_trip"),
                                  check_dtype=False, check_exact=True)


def probabilities(pipe, x):
    check(list(pipe.classes_) == [0,1], "Class order")
    p = pipe.predict_proba(x)[:,1]
    check(((p >= 0) & (p <= 1)).all(), "Invalid probability")
    return p


def run():
    train = data("train", 9864)
    y, g = train[0].Revenue.to_numpy(), train[0].group_id.to_numpy()
    folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=2026).split(train[0], y, g))
    cv = pd.read_csv(R/"04_cv_results.csv")
    old = pd.read_csv(R/"04_cv_folds.csv")
    models, predictions, curves, choices = {}, [], [], []
    for i, s in enumerate(NAMES):
        c = cv[cv.Scheme == s]
        name = c.loc[c["PR-AUC_mean"].idxmax(), "Model"]
        check(c.loc[c.Selected, "Model"].item() == name, "Selection mismatch")
        print("OOF", s, name, flush=True)
        model = joblib.load(ROOT/"models"/("04_"+s.replace(" ","_")+".joblib"))
        check(type(model[-1]).__name__ == name.replace(" ","")+"Classifier", name)
        cols = list(model.feature_names_in_)
        df = train[i%2]
        excluded = {"Revenue","group_id"} | ({"PageValues"} if i>=2 else set())
        check(set(cols) == set(df)-excluded, s)
        models[s] = model
        p, ids = np.full(len(y), np.nan), np.zeros(len(y), int)
        for k,(a,b) in enumerate(folds,1):
            check(not np.intersect1d(g[a],g[b]).size and not ids[b].any(), "Fold overlap")
            fitted = clone(model).fit(df[cols].iloc[a], y[a])
            p[b] = probabilities(fitted, df[cols].iloc[b])
            ids[b] = k
            prev = old[(old.Scheme==s)&(old.Model==name)&(old.Fold==k)]
            np.testing.assert_allclose(m.average_precision_score(y[b],p[b]),prev["PR-AUC"].item(),atol=1e-12,rtol=0)
        check(ids.min()>0 and np.isfinite(p).all() and sum(len(b) for _,b in folds)==len(y), s)
        info = dict(Scheme=s, Model=name)
        predictions.append(pd.DataFrame(dict(**info, Row=np.arange(len(y)), group_id=g,
                                             Fold=ids, Revenue=y, Probability=p)))
        grid = pd.DataFrame([dict(**info, Threshold=t, **measures(y,p,t)) for t in np.arange(1,100)/100])
        curves.append(grid)
        for rule, metric in zip(RULES,[None,"F1-score","F2-score"]):
            subset = grid[grid.Threshold==.5] if metric is None else grid[grid[metric]==grid[metric].max()]
            best = min(subset.index, key=lambda j:(abs(j-49),j))
            choices.append(dict(Rule=rule,Ties=len(subset),**grid.loc[best].to_dict()))
    oof = pd.concat(predictions,ignore_index=True)
    check(not oof.duplicated(["Scheme","Row"]).any() and not oof.isna().any().any(), "OOF coverage")
    curve, summary = pd.concat(curves,ignore_index=True), pd.DataFrame(choices)
    save(oof,"oof_predictions")
    save(curve,"threshold_curve")
    save(summary,"threshold_summary")
    print("Thresholds locked", flush=True)
    test = data("test",2466)
    check(not np.intersect1d(g,test[0].group_id).size, "Train/test overlap")
    yt = test[0].Revenue.to_numpy()
    previous = pd.read_csv(R/"04_test_results.csv")
    comparison = pd.read_csv(R/"04_model_comparison.csv")
    rows = []
    for i,s in enumerate(NAMES):
        model = models[s]
        x = test[i%2][list(model.feature_names_in_)]
        p = probabilities(model,x)
        np.testing.assert_array_equal(model.predict(x), p>.5)
        auc, ap = m.roc_auc_score(yt,p), m.average_precision_score(yt,p)
        for r in summary[summary.Scheme==s].itertuples():
            row = dict(Scheme=s,Model=r.Model,Rule=r.Rule,Threshold=r.Threshold,
                       **measures(yt,p,r.Threshold),**{"ROC-AUC":auc,"PR-AUC":ap})
            if r.Rule=="Default":
                base = previous[(previous.Scheme==s)&(previous.Model==r.Model)]
                other = comparison[(comparison.Scheme==s)&comparison.Selected]
                check(other.Model.item()==r.Model, s)
                for key in MET[:4]+CM+["ROC-AUC","PR-AUC"]:
                    col = key if key in CM else "Test_"+key
                    np.testing.assert_allclose([base[key].item(),other[col].item()],row[key],rtol=0,atol=1e-12)
            rows.append(row)
    result = pd.DataFrame(rows)
    save(result,"test_threshold_results")
    print(result.round(5).to_string(index=False),flush=True)
    plot(curve,result)
    report(summary,result,y,yt)

def finish(fig,name):
    path = F/f"05_{name}.png"
    fig.savefig(path,dpi=300)
    plt.close(fig)
    with Image.open(path) as im:
        check(abs(im.info["dpi"][0]-300)<1, name)
        im.verify()


def plot(curve,result):
    plt.rcParams.update({"font.size":11,"axes.spines.top":False,"axes.spines.right":False})
    for pr in [False,True]:
        fig,axes = plt.subplots(2,2,figsize=(12,8),layout="constrained")
        fig.suptitle("Out-of-fold "+("precision and recall" if pr else "F1-score")+" by decision threshold",fontsize=16)
        for ax,s in zip(axes.flat,NAMES):
            d = curve[curve.Scheme==s]
            for j,key in enumerate(["Precision","Recall"] if pr else ["F1-score"]):
                ax.plot(d.Threshold,d[key],color=COLORS[j+1],label=key,lw=2)
            for j,t in enumerate(result[result.Scheme==s].Threshold):
                ax.axvline(t,ls=[":","--","-."][j],color=COLORS[j],label=f"{RULES[j]} = {t:.2f}")
            ax.set(title=s,xlabel="Decision threshold",ylabel="Score",xlim=(0,1),ylim=(0,1.04))
            ax.grid(axis="y",alpha=.2)
            ax.legend(loc="upper right",fontsize=8,framealpha=.93)
        finish(fig,"precision_recall_threshold" if pr else "f1_threshold_curves")
    fig,ax = plt.subplots(figsize=(12,5),layout="constrained")
    for j,rule in enumerate(RULES):
        bars = ax.bar(np.arange(4)+(j-1)*.26,result[result.Rule==rule]["F1-score"],.25,
                      color=COLORS[j],label=rule)
        ax.bar_label(bars,fmt="%.3f",padding=3,fontsize=10)
    ax.set_xticks(range(4),LABELS)
    ax.set(title="Test F1-score by threshold selection rule",ylabel="F1-score",xlabel="Feature set",ylim=(0,.83))
    ax.legend(ncol=3,loc="upper right")
    finish(fig,"f1_comparison")
    fig,axes = plt.subplots(2,4,figsize=(15,8),layout="constrained")
    fig.suptitle("Test confusion matrices at OOF-selected thresholds",fontsize=17)
    for i,s in enumerate(NAMES):
        for j,r in enumerate(result[result.Scheme==s].iloc[1:].to_dict("records")):
            ax = axes[j,i]
            mat = np.array([r[k] for k in CM]).reshape(2,2)
            m.ConfusionMatrixDisplay(mat,display_labels=["No","Yes"]).plot(
                ax=ax,cmap="Blues",colorbar=False,values_format="d",im_kw={"vmin":0,"vmax":2100})
            ax.set(title=f"{LABELS[i]}\n{r['Rule']} threshold = {r['Threshold']:.2f}",
                   xlabel="Predicted purchase",ylabel="Actual purchase")
    finish(fig,"test_confusion_matrices")


def report(summary,result,y,yt):
    lines = ["# 第五阶段 · 购买意图分类阈值优化",
        f"训练集 {len(y)} 行（正类 {y.mean():.2%}），测试集 {len(yt)} 行（正类 {yt.mean():.2%}）。",
        "按第四阶段训练折平均 AP 最大值确定模型。用 clone 清除拟合状态，保留所有参数。"
        "StratifiedGroupKFold(5, shuffle=True, random_state=2026) 按 group_id 分组，组号和标签均不参与特征。"
        "每折只在折内训练部分拟合完整预处理与分类器，未重采样。逐折 AP 与第四阶段核对。"
        "每方案每行恰有一次折外预测，Row 为训练文件从零开始的数据行号。训练与测试、各折训练与验证均无组交叉。",
        "在合并的 OOF 正类概率上搜索 0.01 至 0.99（间隔 0.01）。概率严格大于阈值判为购买，"
        "与保存模型在 0.50 时的 predict 核对一致。分别最大化 F1 和 F2，平局优先最接近 0.50，再取较低值。"
        "锁定后用第四阶段全训练集模型评估测试集。summary 为 OOF 指标，test_threshold_results 为测试指标。",
        "Accuracy 为判对比例，Precision 为预测购买中的真阳性比例（无预测阳性时记零），Recall 为实际购买中的检出率。"
        "Specificity 为真阴性率，Balanced Accuracy 为召回率与特异度的均值。"
        "Fβ = (1+β²)TP / [(1+β²)TP + β²FN + FP]。F2 更重视漏判。"
        "ROC-AUC 与 PR-AUC（Average Precision）均由同一概率向量计算，不随阈值变化。"]
    for title,df in [("训练集 OOF",summary),("独立测试集",result)]:
        keys = ["Scheme","Model","Rule","Threshold"]+MET+([] if title.startswith("训练") else ["ROC-AUC","PR-AUC"])+CM
        table = [" | ".join(keys)," | ".join(["---"]*len(keys))]
        for row in df[keys].values:
            table.append(" | ".join(f"{v:.4f}" if isinstance(v,float) else str(v) for v in row))
        lines.extend(["## "+title,"\n".join(table)])
    lines.append("## 测试集变化与限制")
    for s in NAMES:
        a,b,c = result[result.Scheme==s].to_dict("records")
        lines.append(f"- {s} 切换到 OOF F1 阈值后，F1 变化 {b['F1-score']-a['F1-score']:+.4f}，"
                     f"误报变化 {b['FP']-a['FP']:+d}，漏报变化 {b['FN']-a['FN']:+d}。"
                     f"改用 OOF F2 阈值时召回率为 {c['Recall']:.2%}，精确率为 {c['Precision']:.2%}。")
    lines.extend(["阈值只能改变分类决策，无法恢复移除 PageValues 后损失的排序能力。"
                  "最优仅指给定网格和 OOF 样本。选模型和选阈值复用了同一组折，OOF 最优值可能偏乐观。"
                  "测试集在第四阶段已评估，未参与本次搜索。单次划分不能证明差异具有统计显著性。"
                  "实际部署前需确认 PageValues 在预测时可得，并按误报与漏报代价验证决策规则。",
                  f"项目根目录运行 python 05_threshold_optimization.py。Python {platform.python_version()}，"
                  f"scikit-learn {sklearn.__version__}，NumPy {np.__version__}，pandas {pd.__version__}，"
                  f"matplotlib {matplotlib.__version__}，joblib {joblib.__version__}。保留第四阶段逐折结果用于复核。"])
    path = ROOT/"05_methodology.md"
    path.write_text("\n\n".join(lines)+"\n",encoding="utf-8")
    check(path.stat().st_size>0,"Report")
    print("All checks passed.")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run()

