import hashlib, io, zipfile
from urllib.request import urlopen
from functools import lru_cache
import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold,train_test_split

URL='https://archive.ics.uci.edu/static/public/468/online+shoppers+purchasing+intention+dataset.zip'
def verify(data,expected):
    if hashlib.sha256(data).hexdigest()!=expected:
        raise ValueError('Background checksum mismatch')
    return data

def restore(blob):
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        with z.open('online_shoppers_intention.csv') as f:
            raw=verify(f.read(2000000),'b3055ee355f59134d851d32641183cb4a8b45def7124d2f50442a042f358e0d9')
    d=pd.read_csv(io.BytesIO(raw))
    d['Revenue']=d.Revenue.astype(int)
    groups=d.groupby([c for c in d if c not in ('Revenue','PageValues')],sort=False,dropna=False).ngroup()
    idx=next(StratifiedGroupKFold(5,shuffle=True,random_state=2026).split(d,d.Revenue,groups))[0]
    d.insert(0,'group_id',groups)
    names=['Administrative','Informational','ProductRelated']
    def ratio(a,b):
        return a.div(b.mask(b.eq(0))).mask(b.eq(0),0.)
    d['ProductRelatedPageShare']=ratio(d.ProductRelated,d[names].sum(axis=1))
    d['ProductRelatedDurationShare']=ratio(d.ProductRelated_Duration,d[[k+'_Duration' for k in names]].sum(axis=1))
    d['AverageProductPageDuration']=ratio(d.ProductRelated_Duration,d.ProductRelated)
    data=d.iloc[idx].to_csv(index=False,lineterminator='\r\n').encode('utf-8-sig')
    t=pd.read_csv(io.BytesIO(verify(data,'09516823f5d469ff24f7d955c3769cf2733aca476955edaf55519f42b116fb99')))
    positions=np.sort(train_test_split(np.arange(len(t)),test_size=100,stratify=t.Revenue,random_state=2026)[1])
    sample=t.iloc[positions]
    verify(sample.to_csv(index=False,lineterminator='\n').encode(),'09e53e0ebb3aee2bdab4919e60986fc0aa50683ec72d6dc7e244713457751293')
    return sample.drop(columns=['Revenue','group_id']).reset_index(drop=True)

@lru_cache(maxsize=1)
def _verified():
    from http.client import HTTPException
    for attempt in range(2):
        try:
            with urlopen(URL,timeout=20) as response:
                blob=response.read(2000000)
            break
        except (OSError,HTTPException) as exc:
            if attempt:
                raise RuntimeError('UCI archive unavailable') from exc
    return restore(blob)

def background():
    try:
        return _verified().copy()
    except (OSError,ValueError,KeyError,zipfile.BadZipFile,EOFError) as exc:
        raise RuntimeError('UCI 背景下载或校验失败，本次无法生成实时解释。请稍后重试。') from exc
