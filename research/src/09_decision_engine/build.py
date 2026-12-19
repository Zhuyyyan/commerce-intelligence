"""Build the fixed catalog and OOF calibrators without reading evaluation scores."""
import platform
from importlib.metadata import version
import json
import numpy as np
import pandas as pd
import joblib
from commerce_intelligence.config import ART,CFG,MODELS,ROOT,OUT,DESIGN,inventory,read,dump,sha
from commerce_intelligence.cost_optimizer import grid_counts
from commerce_intelligence.calibration import fit_oof



def build():
    snapshot=ART/'protected.json'
    if snapshot.exists():
        if json.loads(snapshot.read_text(encoding='utf8'))!=inventory():
            raise RuntimeError('Historical file change')
    else:
        dump(snapshot,inventory())
    train=pd.read_csv(ROOT/'data/processed/train_engineered.csv')
    source=ROOT/'results/05_oof_predictions.csv'
    oof=read(source)
    summary=read(ROOT/'results/05_threshold_summary.csv')
    cv=read(ROOT/'results/04_cv_results.csv')
    registry={}
    for key,s in MODELS.items():
        name=cv[(cv.Scheme==s)&cv.Selected].Model.item()
        path=ROOT/'models'/('04_'+s.replace(' ','_')+'.joblib')
        digest=sha(path)
        m=joblib.load(path)
        assert type(m[-1]).__name__==name.replace(' ','')+'Classifier' and list(m.classes_)==[0,1]
        cols=list(m.feature_names_in_)
        assert set(cols).isdisjoint({'Revenue','group_id','session_id'})
        enc=m[0].named_transformers_['category']
        cats={k:v.tolist() for k,v in zip(enc.feature_names_in_,enc.categories_)}
        num=[k for k in cols if k not in cats]
        o=oof[oof.Scheme==s]
        assert len(o)==9864 and set(o.Model)=={name} and o.Probability.between(0,1).all()
        for v,w in [(o.Row,train.index),(o.Revenue,train.Revenue),(o.group_id,train.group_id)]:
            np.testing.assert_array_equal(v,w)
        assert o.groupby('group_id').Fold.nunique().max()==1
        params=fit_oof(o)
        cal={}
        for kind,values in params.items():
            file=ART/f'{key}_{kind}.json'
            meta=dict(model_sha256=digest,kind=kind,fit_source=source.relative_to(ROOT).as_posix(),
                      source_sha256=sha(source),scheme=s,n=len(o),positive_class=1,format_version='09.1')
            dump(file,dict(**meta,parameters=values))
            cal[kind]=dict(**meta,version='09-'+sha(file)[:12],file=file.name,sha256=sha(file))
        cut=summary[summary.Scheme==s].set_index('Rule')
        assert set(cut.Model)=={name}
        benchmark='PageValues' in cols
        warning=('Research Benchmark: PageValues prediction-time availability unverified. ' if benchmark else
                 'Offline demo: session feature timing unverified even without PageValues. ')
        warning+='Not validated for live use; purchase propensity is not intervention effect.'
        ev=cv[(cv.Scheme==s)&cv.Selected].iloc[0]
        registry[key]=dict(model_id=key,scheme=s,model_name=name,model_version='04-'+digest[:12],
            feature_schema=cols,feature_count=len(cols),model_path=path.relative_to(ROOT).as_posix(),
            model_sha256=digest,positive_class=1,numeric=num,categories=cats,
            ranges={k:[float(train[k].min()),float(train[k].max())] for k in num},
            preprocessing=str(m[0]),probability_type='raw',default_threshold=float(cut.loc['Default','Threshold']),
            F1_threshold=float(cut.loc['OOF F1','Threshold']),F2_threshold=float(cut.loc['OOF F2','Threshold']),
            evaluation_metrics={'CV_AP':float(ev['PR-AUC_mean']),'CV_AP_SD':float(ev['PR-AUC_std'])},
            known_limitations=warning,role='Research Benchmark' if benchmark else 'Offline demo',
            calibrators=cal,oof_grid=grid_counts(o.Revenue,o.Probability))
    dump(ART/'registry.json',registry)
    rows=[{k:json.dumps(v) if isinstance(v,(dict,list)) else v for k,v in r.items() if k!='oof_grid'}
          for r in registry.values()]
    pd.DataFrame(rows).to_csv(OUT/'09_model_registry.csv',index=False,encoding='utf-8-sig')
    dump(ART/'lock.json',dict(design=sha(DESIGN),catalog=sha(ART/'registry.json'),seed=CFG['seed'],
         rules=CFG['rules'],ratios=CFG['ratios'],fractions=CFG['fractions'],python=platform.python_version(),
         versions={k:version(k) for k in ['numpy','scikit-learn','scipy','pandas','joblib','matplotlib']}))
    print('Fixed four original pipelines, eight OOF-only mappings and experiment design.',flush=True)


if __name__=='__main__':
    build()
