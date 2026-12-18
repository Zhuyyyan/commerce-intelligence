from config import Engine, RULES, CFG
import streamlit as st
import pandas as pd

@st.cache_resource(show_spinner=False)
def engine(key):
    return Engine(key)


def options(kind):
    return list(RULES) if kind=='raw' else ['display','bayes']


def kwargs(kind, policy, fp=1., fn=3.):
    if policy not in options(kind):
        raise ValueError('校准概率只支持展示或贝叶斯决策。')
    out = dict(policy=policy,probability_type=kind)
    if policy in ['bayes','empirical']:
        out.update(c_fp=fp,c_fn=fn)
    return out


def scores(e, row):
    return {k:e.predict_one(row,policy='display',probability_type=k)['probability']
            for k in ['raw','platt','isotonic']}


def lab(e,row,fp,fn):
    rows=[]
    for policy,kind in CFG['rules']:
        r=e.predict_one(row,**kwargs(kind,policy,fp,fn))
        rows.append(dict(Policy=RULES[policy],Score=kind.capitalize(),Probability=r['probability'],
                         Threshold=r['decision_threshold'],Label=r['predicted_label']))
    return pd.DataFrame(rows)


def sensitivity(e,row,kind):
    rows=[]
    for ratio in CFG['ratios']:
        a=e.predict_one(row,**kwargs('raw','empirical',1,ratio))
        b=e.predict_one(row,**kwargs(kind,'bayes',1,ratio))
        rows.append(dict(Ratio=ratio,OOF=a['decision_threshold'],Bayes=b['decision_threshold'],
                         OOF_Label=a['predicted_label'],Bayes_Label=b['predicted_label']))
    return pd.DataFrame(rows)
