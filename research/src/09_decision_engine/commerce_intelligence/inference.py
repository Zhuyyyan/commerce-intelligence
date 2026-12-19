import numpy as np
import pandas as pd
from .config import DEFAULT,ROOT,HOME
from . import model_registry
from .feature_pipeline import prepare
from .calibration import transform
from .decision_policy import threshold
from .resource_allocator import allocate
from pathlib import Path


class Engine:
    """One trusted local Pipeline. Prediction never accepts a target as a feature."""
    def __init__(self,model_id=DEFAULT):
        self.info,self.pipeline,self.params=model_registry.load(model_id)

    def get_model_info(self):
        from copy import deepcopy
        return deepcopy(self.info)

    def _raw(self,x):
        col=list(self.pipeline.classes_).index(1)
        p=self.pipeline.predict_proba(x)[:,col]
        if not np.all((0<=p)&(p<=1)):
            raise RuntimeError('Invalid model probabilities')
        return p

    def predict_proba(self,data,probability_type='raw'):
        x,_,_=prepare(data,self.info)
        return transform(self._raw(x),probability_type,self.params)

    def predict_batch(self,data,*,policy=None,probability_type='raw',c_fp=None,c_fn=None,export=None):
        if policy is None:
            policy='default' if probability_type=='raw' else 'display'
        t=threshold(self.info,policy,probability_type,c_fp,c_fn)
        x,ids,warnings=prepare(data,self.info)
        raw=self._raw(x)
        p=transform(raw,probability_type,self.params)
        for w in warnings:
            if probability_type=='isotonic':
                w.append('Isotonic may produce 0, 1 and ties')
            if policy=='bayes':
                w.append('Experimental Bayes: reliable posterior, constant error costs, zero correct loss required')
        result=pd.DataFrame(dict(source_row=np.arange(len(x)),session_id=ids,model_id=self.info['model_id'],
            model_version=self.info['model_version'],raw_probability=raw,probability=p,probability_type=probability_type,
            probability_version=self.info['calibrators'].get(probability_type,{}).get('version',self.info['model_version']),
            decision_threshold=t,predicted_label=None if t is None else (p>t).astype(int),
            decision_policy=policy,c_fp=c_fp,c_fn=c_fn,warnings=[' | '.join(w) for w in warnings]))
        if export is not None:
            path=Path(export).resolve()
            if not path.is_relative_to((HOME/'examples').resolve()) or path.suffix.lower()!='.csv':
                raise ValueError('Export only to new CSV files under examples/')
            result.to_csv(path,index=False,encoding='utf-8-sig',mode='x')
        return result

    def predict_one(self,record,**options):
        if not isinstance(record,dict):
            raise ValueError('Provide one session dictionary')
        return self.predict_batch(record,**options).to_dict('records')[0]

    def top_k(self,data,*,k=None,fraction=None,probability_type='raw'):
        return allocate(self.predict_batch(data,policy='display',probability_type=probability_type),k,fraction)

    def explain(self,record):
        from .explainability import explain
        if not isinstance(record,dict):
            raise ValueError('Provide one session dictionary')
        x,ids,w=prepare(record,self.info)
        return dict(session_id=ids[0],warnings=w[0],model_id=self.info['model_id'],
                    **explain(self.pipeline,x,self.info))

    def reliability(self):
        from .reliability import lookup
        return lookup(self.info)
