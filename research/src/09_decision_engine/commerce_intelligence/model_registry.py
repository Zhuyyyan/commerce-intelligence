import json
import joblib
from .config import ROOT,ART,DEFAULT,checked


def get_model_info(model_id=DEFAULT):
    lock=json.loads((ART/'lock.json').read_text(encoding='utf8'))
    checked(ART/'registry.json',lock['catalog'])
    data=json.loads((ART/'registry.json').read_text(encoding='utf8'))
    if model_id not in data:
        raise ValueError('Unregistered model')
    info=data[model_id]
    if info['model_version']!='04-'+info['model_sha256'][:12]:
        raise ValueError('Version mismatch')
    return info


def load(model_id):
    info=get_model_info(model_id)
    pipeline=joblib.load(checked(ROOT/info['model_path'],info['model_sha256']))
    if list(pipeline.feature_names_in_)!=info['feature_schema'] or list(pipeline.classes_)!=[0,1]:
        raise ValueError('Pipeline schema or classes mismatch')
    params={}
    for kind,meta in info['calibrators'].items():
        obj=json.loads(checked(ART/meta['file'],meta['sha256']).read_text(encoding='utf8'))
        if obj['model_sha256']!=info['model_sha256'] or obj['kind']!=kind:
            raise ValueError('Calibrator binding mismatch')
        params[kind]=obj['parameters']
    return info,pipeline,params
