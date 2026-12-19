import numpy as np
from .schemas import validate, COUNTS, DURATIONS, EXTRA


def prepare(data, info):
    d, ids, warnings = validate(data, info)
    cols = info['feature_schema']
    if EXTRA[0] in cols:
        p, t = d.ProductRelated, d.ProductRelated_Duration
        for k, a, b in zip(EXTRA, [p,t,t], [d[COUNTS].sum(axis=1), d[DURATIONS].sum(axis=1), p]):
            d[k] = a.div(b.mask(b.eq(0))).mask(b.eq(0), 0.0)
            lo, hi = info['ranges'][k]
            for i in d.index[~d[k].between(lo,hi)]:
                warnings[i].append(k + ': outside training range')
    if not np.isfinite(d[info['numeric']].to_numpy(float)).all() or (d[info['numeric']]>np.finfo('float32').max).any().any():
        raise ValueError('Feature outside supported numeric range')
    return d[cols], ids, warnings
