from .inference import Engine
from .model_registry import get_model_info
from .config import DEFAULT


def predict_one(record,model_id=DEFAULT,**kwargs):
    return Engine(model_id).predict_one(record,**kwargs)


def predict_batch(data,model_id=DEFAULT,**kwargs):
    return Engine(model_id).predict_batch(data,**kwargs)


def predict_proba(data,model_id=DEFAULT,**kwargs):
    return Engine(model_id).predict_proba(data,**kwargs)
