import csv
import io
import numpy as np
import pandas as pd
from config import NINE, ROOT, EXTRA
from commerce_intelligence.feature_pipeline import prepare


def fields(e):
    return [f for f in e.info['feature_schema'] if f not in EXTRA]


def examples(e):
    d=pd.read_csv(ROOT/'public_stats/profiles.csv',float_precision='round_trip')
    return d[['session_id']+fields(e)].copy()


def parse(blob,e):
    try:
        content=blob.decode('utf-8-sig')
        if '\x00' in content:
            raise ValueError('不支持二进制或 NUL 字符。')
        reader=csv.reader(io.StringIO(content,newline=''),strict=True)
        head=next(reader,[])
        if not head or any(not h.strip() for h in head) or len(head)!=len(set(head)):
            raise ValueError('文件为空，或存在重复、空白列名。')
        for index,row in enumerate(reader,1):
            if len(row)!=len(head):
                raise ValueError(f'第 {index} 条记录列数与表头不一致。')
            if index>30000:
                raise ValueError('单批最多 30,000 行，请分批上传。')
        d=pd.read_csv(io.StringIO(content),dtype={'session_id':str},keep_default_na=False,
                      float_precision='round_trip',skip_blank_lines=False)
    except (UnicodeError,csv.Error,pd.errors.ParserError) as err:
        raise ValueError('请上传 UTF-8 编码且列数一致的 CSV。') from err
    keep=['session_id']+fields(e)
    ignored=[k for k in d if k not in keep]
    d=d[[k for k in d if k in keep]].copy()
    missing=[k for k in fields(e) if k not in d]
    if missing:
        raise ValueError('缺少字段：'+', '.join(missing))
    if d.empty:
        raise ValueError('没有数据行。')
    for col in d:
        bad=d[col].astype(str).str.strip().eq('')
        if col!='session_id':
            bad |= d[col].astype(str).str.strip().str.lower().isin(['na','null','nan','none','inf','-inf','+inf','infinity'])
        if bad.any():
            raise ValueError(f'{col} 第 {int(np.flatnonzero(bad)[0])+1} 条记录为空或无效。')
    try:
        _,_,warnings=prepare(d,e.info)
    except (TypeError,ValueError,OverflowError) as exc:
        raise ValueError('字段校验失败：'+str(exc)) from exc
    return d,ignored,sum(len(w)>1 for w in warnings)


def download(df):
    # Guard spreadsheet readers against untrusted formula-like identifiers.
    out=df.copy()
    for c in out.select_dtypes(include=['object','string']).columns:
        out[c]=out[c].map(lambda v:"'"+v if isinstance(v,str) and v.lstrip().startswith(('=','+','-','@')) else v)
    return out.to_csv(index=False).encode('utf-8-sig')


def capacity(e,df,y=None):
    rows=[]
    for f in [0.01,0.05,0.1,0.2,0.3]:
        out=e.top_k(df,fraction=f)
        n=len(out)
        r={'Capacity':f,'Selected':n}
        if y is not None:
            hits=int(y[out.source_row.to_numpy()].sum())
            r.update(Captured=hits,Precision=hits/n,Recall=hits/y.sum(),Lift=hits/n/y.mean())
        else:
            r.update(MeanScore=out.probability.mean() if n else None)
        rows.append(r)
    return pd.DataFrame(rows)
