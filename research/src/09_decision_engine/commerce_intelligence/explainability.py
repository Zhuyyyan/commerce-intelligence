"""Group signed one-hot terms. Explain the original model, never the calibrator."""
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.model_selection import train_test_split
from .config import ROOT,CFG


def require(condition,message):
    if not condition:
        raise RuntimeError(message)


def explain(model,x,info):
    import shap
    pre,tree=model[0],model[-1]
    cols=list(x.columns)
    train=pd.read_csv(ROOT/'data/processed/train_engineered.csv')
    bg=np.sort(train_test_split(np.arange(len(train)),test_size=100,stratify=train.Revenue,
                               random_state=CFG['seed'])[1])
    z,b=pre.transform(x),pre.transform(train[cols].iloc[bg])
    mapping=[]
    for part,op,fields in pre.transformers_:
        if hasattr(op,'categories_'):
            mapping.extend(f for f,levels in zip(fields,op.categories_) for _ in levels)
        else:
            mapping.extend(fields)
    require(len(mapping)==z.shape[1] and set(mapping)==set(cols),'Invalid feature mapping')
    p=model.predict_proba(x)[:,1]
    idx=np.array([0])
    s=info['scheme']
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

    expl = shap.TreeExplainer(source,data=b,feature_perturbation="interventional",model_output="raw")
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


    return dict(scale=unit,baseline=float(baseline),output=float(target[0]),raw_probability=float(p[0]),
                contributions=phi.iloc[0].to_dict(),residual=float(residual[0]),positive_class=1,
                note='Raw model attribution; no causal or calibrated score interpretation')
